# Copyright (c) 2026 Vasanth Pragash
"""Deterministic table validation, alternate alignment and OCR recovery without generative models.

Table checks decide whether a visual inspection is needed, not whether the
financial values themselves are correct."""
import base64
import json
import os
import re
import subprocess
import zlib
from collections import Counter
from pathlib import Path
from statistics import median

import fitz

from .amounts import number
from .layout import Cell, extract, header, line_text, pdf_rows
from .periods import MONTH
from .regions import area, compact, parse_tables, Region, region_text, render_region, scan_ocr


def windows_ocr(page):
    """Use the installed Windows OCR engine, with the image passed in memory."""
    if os.name != "nt":
        raise RuntimeError("Windows OCR is only available on Windows")
    # Invoke our own fixed PowerShell commands; no execution-policy changes,
    # downloaded code, shell interpolation or temporary PNGs are involved.
    script = Path(__file__).with_name("windows_ocr.ps1").read_text(encoding="utf-8-sig")
    image = render_region(page, page.rect, max_side=2400)
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        input=base64.b64encode(image), capture_output=True, timeout=45,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError(compact(result.stderr.decode("utf-8", errors="replace"))[:250])
    return compact(result.stdout.decode("utf-8", errors="replace"))


def readable_scan(text):
    """Clearly continuous OCR prose can be indexed without a vision model.

    A scan with charts, tables, short callouts, or uncertain reading order
    is not automatically accepted merely because OCR found many characters.
    """
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if len(text or "") < 800 or len(lines) < 5:
        return False
    if re.search(r"\b(chart|graph|figure|diagram|legend|infographic|breakdown)\b", text, re.I):
        return False
    prose = [line for line in lines if len(line.split()) >= 8
             and len(re.findall(r"\d[\d,.]*", line)) <= 2]
    # OCR line boundaries retain many typical scanned tables. Require a
    # majority of labelled rows with repeated numeric cells and no graph
    # indicators; retain the exact OCR lines as review evidence, not facts.
    rows = [line for line in lines if re.search(r"[A-Za-z]{3,}", line)
            and len(re.findall(r"(?<![A-Za-z])[-+]?\d[\d,.]*(?:%|\b)", line)) >= 2]
    return (len(prose) / len(lines) >= .80 or
            (len(rows) >= 6 and len(rows)/len(lines) >= .75))


def requires_raster_ocr(page, regions, native):
    """OCR cannot recover relationships which are already native PDF text.

    It is valuable on image-only pages, raster plots, or regions with little
    selectable text. Avoid launching a Windows process on each native chart.
    """
    if len(native) < 40:
        return True
    boxes = [fitz.Rect(r["box"]) for r in regions] or [page.rect]
    if any(len(region_text(page, box)) < 40 for box in boxes):
        return True
    return any(area(fitz.Rect(image["bbox"]) & box) >= area(box)*.025
               for image in page.get_image_info() for box in boxes)


def static_recovery(page, regions, tessdata=None, existing_tables=(), existing_ocr=""):
    """Keep native text, positional rows, reconstructed grids and offline OCR.

    Positional lines are evidence, not verified label/value associations.
    OCR is performed once per failed page, not once per failed visual chunk.
    """
    issues = []
    try:
        native = compact(page.get_text(sort=True))
        aligned = "\n".join(" | ".join(cell.text for cell in row)
                            for row in pdf_rows(page))
    except Exception as exc:
        native, aligned = "", ""
        issues.append(f"native positional recovery unavailable: {str(exc)[:150]}")
    tables = list(existing_tables)
    try:
        candidates = [Region(tuple(r["box"]), "table", "static recovery") for r in regions
                      if r.get("kind") == "table"]
        if candidates and not tables:
            tables = parse_tables(page, candidates, 0)
    except Exception as exc:
        issues.append(f"native grid recovery unavailable: {str(exc)[:150]}")
    ocr = existing_ocr
    needs_ocr = bool(ocr) or requires_raster_ocr(page, regions, native)
    method = "existing CPU OCR" if ocr else "" if needs_ocr else "native positional PDF rows"
    if needs_ocr and not ocr and tessdata:
        try:
            ocr, _ = scan_ocr(page, tessdata)
            method = "Tesseract" if ocr else ""
        except Exception as exc:
            issues.append(f"Tesseract OCR unavailable: {str(exc)[:150]}")
    if needs_ocr and not ocr and os.name == "nt":
        try:
            ocr = windows_ocr(page)
            method = "Windows OCR" if ocr else ""
        except Exception as exc:
            issues.append(f"Windows OCR unavailable: {str(exc)[:150]}")
    if needs_ocr and not ocr:
        issues.append("offline OCR returned no text; image-only values may be missing")
    # Do not duplicate the native body verbatim; aligned rows and OCR may
    # reveal text and relationships missing in the original reading order.
    sections = []
    if aligned:
        sections.append("Static positional PDF rows (review):\n" + aligned)
    if native and not aligned:
        sections.append("Static native PDF text:\n" + native)
    if ocr and compact(ocr) != compact(existing_ocr):
        sections.append(f"{method} transcription (review):\n" + ocr)
    return dict(text="\n\n".join(sections), tables=list(dict.fromkeys(tables)),
                ocr_method=method, ocr_chars=len(ocr), native_chars=len(native),
                issues=issues)


# Dated table shape and alternate native alignment

PERIOD_HINT = re.compile(
    rf"\b(?:Q[1-4]|H[12]|[369]M|12M|FY)(?:\s*[-/]?\s*(?:FY\s*)?\d{{2,4}})?\b"
    rf"|\b(?:19|20)\d{{2}}\b|\b{MONTH}[- /]+\d{{2,4}}\b", re.I)
UNIT_HINT = re.compile(
    r"%|[$€£₹]|\b(?:percent(?:age)?|bps?|basis points?|INR|USD|EUR|GBP|Rs\.?|"
    r"crores?|lakhs?|millions?|billions?|thousands?|units?|days|times)\b", re.I)


def dated_header(text):
    """Two period markers on one line, including stacked/merged headers."""
    return any(len(PERIOD_HINT.findall(line)) >= 2 for line in text.splitlines())


def table_shape(rows, fiscal_end):
    """Count amounts in real dated table sections, not year-rich prose.

    Evidence of a table requires a period header and repeated labelled numeric
    rows below it. Limit unit evidence to the relevant table/header itself.
    """
    expected = row_count = 0
    units_printed = False
    active = False
    for i, row in enumerate(rows):
        text = line_text(row)
        date_markers = len(PERIOD_HINT.findall(text))
        if date_markers >= 2 and len(text.split()) <= 24:
            columns = header(rows, i, fiscal_end)
            # The header may be merged and impossible to parse, but must still
            # look like a column heading rather than a narrative sentence.
            compact_header = date_markers >= 3 and len(text.split()) <= 2 * date_markers + 4
            if len(columns) >= 2 or compact_header:
                active = True
                units_printed |= bool(UNIT_HINT.search(" ".join(line_text(r) for r in rows[max(0, i-3):i+4])))
                continue
        if not active or not row:
            continue
        if len(row) == 1 and len(text.split()) > 18:
            active = False
            continue
        if re.search(r"[A-Za-z]", row[0].text) and date_markers < 2:
            amounts = sum(number(cell.text) is not None for cell in row[1:])
            if amounts >= 2:
                expected += amounts
                row_count += 1
                units_printed |= bool(UNIT_HINT.search(text))
    return expected, row_count, units_printed


def source_grids(page, pdf_page):
    """Prefer the coordinates already stored by native ingestion."""
    try:
        if page.get("native_layout"):
            return [[[Cell(*cell) for cell in row] for row in table]
                    for table in json.loads(zlib.decompress(page["native_layout"]))]
    except (ValueError, TypeError, zlib.error):
        pass
    return [pdf_rows(pdf_page)]


def usable_cells(facts):
    """A printed number alone is not a successfully extracted observation."""
    return [f for f in facts if f.get("reported") is not None
            and f.get("base") is not None and f.get("status") == "parsed"]


def table_issue(page, pdf_page, facts):
    """Return a routing reason only for meaningful unresolved numeric layouts.

    Undated administrative matrices and tables with no printed unit are not
    automatically sent to the GPU. Re-test legacy rows with the current parser
    before escalating, so a parser improvement can resolve a cached page.
    """
    body = page.get("body", "")
    if not dated_header(body):
        return ""
    grids = source_grids(page, pdf_page)
    shapes = [table_shape(rows, page.get("fiscal_end", 3)) for rows in grids]
    expected = sum(shape[0] for shape in shapes)
    row_count = sum(shape[1] for shape in shapes)
    relevant = [f for f in facts if f.get("reported") is not None
                and not str(f.get("label", "")).startswith("[")]
    # A few missing placeholders or a legitimately unitless administrative
    # table should not trigger a model. Require substantive dated evidence.
    if row_count < 2:
        return ""
    if not any(shape[2] for shape in shapes) and not any(f.get("unit") not in {None, "", "unknown"} for f in relevant):
        return ""
    valid = usable_cells(relevant)
    if len(valid) == len(relevant) and len(valid) >= expected * .85:
        return ""
    reparsed = [f for rows in grids for f in extract(rows, page.get("fiscal_end", 3), page.get("location", ""))
                if f.get("reported") is not None and not f.get("label", "").startswith("[")]
    current = usable_cells(reparsed)
    if len(current) == len(reparsed) and len(current) >= max(len(relevant), expected * .85):
        return ""
    invalid = Counter(issue.strip() for f in (reparsed or relevant) if f.get("status") != "parsed"
                      for issue in str(f.get("status", "")).split(",") if issue.strip())
    if invalid.get("duplicate period"):
        return "unresolved dated table: ambiguous period alignment"
    if invalid.get("unknown unit"):
        return "unresolved dated table: printed units not associated"
    if expected and len(current or valid) < expected * .85:
        return "unresolved dated table: incomplete numeric row coverage"
    return ""


def word_rows(page):
    """Independent word-level rows for a PDF extractor's merged text runs.

    Preserve measured coordinates; split only at physical inter-column gaps.
    This is intentionally a fallback for targeted source pages, not a second
    costly parser on every ingested page.
    """
    words = page.get_text("words")
    groups = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        center = (word[1] + word[3]) / 2
        height = word[3] - word[1]
        if not groups or abs(center - groups[-1][0]) > max(1, height * .4):
            groups.append((center, [word]))
        else:
            groups[-1][1].append(word)
    rows = []
    for _, group in groups:
        gap_limit = max(3, median(w[3] - w[1] for w in group) * .6)
        cells = []
        for word in sorted(group, key=lambda w: w[0]):
            x0, _, x1, _, text = word[:5]
            if cells and x0 - cells[-1].right <= gap_limit:
                previous = cells.pop()
                cells.append(Cell(previous.left, max(previous.right, x1), previous.text + " " + text))
            else:
                cells.append(Cell(x0, x1, text))
        rows.append(cells)
    return rows
