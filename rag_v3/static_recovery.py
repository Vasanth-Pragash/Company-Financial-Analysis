# Copyright (c) 2026 Vasanth Pragash
"""Static recovery of otherwise unreadable pages; no generative model."""
import base64
import os
import re
from pathlib import Path

import fitz
import subprocess

from .layout import pdf_rows
from .regions import area, compact, parse_tables, render_region, Region, scan_ocr, region_text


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
