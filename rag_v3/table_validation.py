"""Low-cost checks for dated numeric tables and alternate PDF row alignment.

These checks decide whether to inspect a source visually, not whether a
financial value is correct. No industry-specific metric dictionary is needed.
"""
import json
import re
import zlib
from collections import Counter
from statistics import median

from .amounts import number
from .layout import Cell, extract, header, line_text, pdf_rows
from .periods import MONTH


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
