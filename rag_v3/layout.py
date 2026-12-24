# Copyright (c) 2026 Vasanth Pragash
"""Convert PDF text runs or native table cells into aligned rows."""
import re
from typing import NamedTuple

from .amounts import MISSING, PAIRS, clean, currencies, is_caption, number, units
from .periods import DURATION, period


class Cell(NamedTuple):
    left: float
    right: float
    text: str

    @property
    def center(self):
        return (self.left + self.right) / 2


def pdf_rows(page, *, tolerance=.42):
    # A PDF line typically contains one cell, even where get_text() loses
    # the layout. Keep its bounds and remove only marked superscript notes.
    runs = []
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            if line["dir"][0] < 0.95:  # vertical navigation in page margins
                continue
            x, y, right, bottom = line["bbox"]
            text = "".join(s["text"] for s in line["spans"]
                           if not (s["flags"] & 1 and s["text"].strip().isdigit()))
            if text.strip():
                runs.append(((y + bottom) / 2, bottom - y, Cell(x, right, text.strip())))

    # Use the local font height so the same logic works on slides and reports.
    rows = []
    for y, height, cell in sorted(runs):
        if not rows or y - baseline > min(height, line_height) * tolerance:
            baseline, line_height = y, height
            rows.append([])
        rows[-1].append(cell)
    return [sorted(row) for row in rows]


def grid_rows(matrix):
    # Native spreadsheets and slides already define the column boundaries.
    return [[Cell(i * 100, i * 100 + 70, str(v).strip())
             for i, v in enumerate(row) if v is not None and str(v).strip()]
            for row in matrix]


def line_text(row):
    return " ".join(c.text for c in row)


TITLES = {
    "balance_sheet": r"balance sheets?|statements? of financial position",
    "income_statement": r"(?:statements? of )?profit (?:and|&) loss(?: account| statement)?|income statements?|statements? of (?:income|operations|earnings)",
    "cash_flow": r"cash ?flow statements?|statements? of cash ?flows?",
}


def statement_title(text):
    # Avoid tagging cross-references in schedules as primary statements.
    text = " ".join(text.split())
    if re.search(r"\(cash ?flow statement\)", text, re.I):
        return "cash_flow"
    for key, pattern in TITLES.items():
        if re.match(rf"^(?:(?:standalone|consolidated|condensed|interim|audited|unaudited|group) )*(?:{pattern})(?:$|\s*\(| (?:as |at |for |-))", text.strip(), re.I):
            return key
    return ""


def expanded_header_cells(rows, i, fiscal_end):
    """Split a merged PDF date run only when repeated numeric column geometry
    independently identifies exactly the same number of left-to-right columns.
    A run such as 'Q4-2025 Q3-2026 Q4-2026' is not one fiscal period.
    """
    output = []
    for cell in rows[i]:
        tokens = cell.text.split()
        if len(tokens)<2 or not all(period(token, fiscal_end=fiscal_end) for token in tokens):
            output.append(cell)
            continue
        anchors = []
        for row in rows[i+1:i+7]:
            inside = sorted(c.center for c in row if cell.left <= c.center <= cell.right and number(c.text) is not None)
            if len(inside)==len(tokens):
                anchors.append(inside)
        if len(anchors)<2:
            output.append(cell)
            continue
        centers = [sum(group)/len(group) for group in zip(*anchors)]
        spacing = min((b-a for a,b in zip(centers,centers[1:])),default=0)
        if spacing<=0 or any(abs(center-x)>spacing*.18 for row in anchors for center,x in zip(centers,row)):
            output.append(cell)
            continue
        output.extend(Cell(x-spacing*.25,x+spacing*.25,token) for x,token in zip(centers,tokens))
    return output


def header(rows, i, fiscal_end):
    """Pair date columns with the closest parent heading, e.g. Quarter vs H1."""
    above = rows[max(0, i-3):i]
    groups = []
    for row in reversed(above):
        groups = [c for c in row if re.fullmatch(rf"(?:{DURATION}|[QH][1-4])-?", c.text, re.I)]
        if groups:
            break
    columns = []
    for cell in expanded_header_cells(rows,i,fiscal_end):
        group = min(groups, key=lambda g: abs(g.center - cell.center), default=None)
        parent = group.text if group else ""
        name = cell.text
        # Some slides stack "Q2-" directly over "2026".
        if re.fullmatch(r"(?:Q[1-4]|H[12]|9M)-?", parent, re.I) and re.fullmatch(r"\d{4}", name):
            name = parent.rstrip("-") + " " + name
        # A transcription may combine the parent and child on one line.
        combined = re.match(rf"^({DURATION})\s+(.+)", name, re.I)
        # An explicit fiscal shorthand such as '9M FY2026' is already a
        # complete period. Splitting off 9M would silently turn it into FY2026.
        if combined and not (period(name, fiscal_end=fiscal_end) or "").startswith(("Q", "H", "9M")):
            parent, name = combined.groups()
        key = period(name, parent, fiscal_end)
        if key:
            columns.append((cell, key, (parent + " " + cell.text).strip()))
    # A prior FY column can sit halfway up a stacked quarterly header.
    if len(columns) >= 2 and above:
        for c in above[-1]:
            if c.right < columns[0][0].left and re.fullmatch(r"FY\s*\d{2,4}", c.text, re.I):
                columns.insert(0, (c, period(c.text), c.text))
    return columns


def unit_heading(text):
    """Recognize explicit isolated units, not arbitrary metric descriptions."""
    text = text.strip().strip("()").strip()
    if re.fullmatch(r"%|percent(?:age)?",text,re.I):
        return "%"
    if re.fullmatch(r"bps?|basis points?",text,re.I):
        return "bps"
    if len(text.split()) <= 6 and is_caption(text) and units(text,"","")[1] is not None:
        return text
    return ""


def column_units(rows, i, columns, stop):
    """Map isolated units in header rows by x position; do not read value rows."""
    positions = [c.center for c,_,_ in columns]
    spacing = min((b-a for a,b in zip(positions,positions[1:])),default=100)
    candidates = [[] for _ in columns]
    below = []
    for row in rows[i+1:min(i+4,stop)]:
        if not row or any(not unit_heading(c.text) for c in row):
            break
        below.append(row)
    for row in [*rows[max(0,i-3):i],*below]:
        for cell in row:
            unit = unit_heading(cell.text)
            if not unit:
                continue
            j = min(range(len(positions)),key=lambda k:abs(positions[k]-cell.center))
            if abs(positions[j]-cell.center) < spacing*.44:
                candidates[j].append(unit)
    return [values[0] if len(set(values))==1 else "" for values in candidates]


def cell_units(caption, column_unit, label, raw):
    """Explicit row units override a repeated table header (EPS is not %)."""
    own, factor = units("",label,raw)
    if factor is not None and (own in {"%","bps","count","multiple","days"} or "per share" in own):
        return own,factor,"row"
    if column_unit:
        # A currency disagreement must not combine a currency and scale from
        # different columns. A row with an explicit compatible unit can inherit.
        row_currencies, column_currencies = currencies(label+" "+raw), currencies(column_unit)
        if row_currencies and column_currencies and row_currencies != column_currencies:
            return "unknown",None,"unresolved"
        if column_unit=="bps" and factor is None:
            return "bps",number("0.0001"),"column header"
        unit, multiplier = units(column_unit,label,raw)
        if multiplier is not None:
            return unit,multiplier,"column header"
    unit,multiplier = units(caption,label,raw)
    return unit,multiplier,"rules" if multiplier is not None else "unresolved"


def qualification(text):
    """Interpret explicit disclosure language, not a metric name or an amount."""
    adjusted = bool(re.search(r"\b(?:excluding|exclude[sd]?|adjusted for|adjusted|normalised|normalized|underlying)\b",text,re.I))
    unadjusted = bool(re.search(r"\b(?:including|inclusive of|unadjusted|before adjustment)\b",text,re.I))
    if adjusted and not unadjusted:
        return "adjusted"
    if unadjusted and not adjusted:
        return "unadjusted"
    return "unspecified"


MARKERS = r"[*#~^\u2020\u2021]+"


def table_footnotes(rows):
    notes = {}
    for row in rows:
        text = line_text(row).strip()
        match = re.match(rf"^({MARKERS}(?:/{MARKERS})*)\s*(\S.*)$",text)
        if match and re.search(r"[a-zA-Z]",match[2]):
            for marker in re.findall(r"\*+|[#~^\u2020\u2021]",match[1]):
                notes.setdefault(marker,[]).append(match[2])
    return notes


def row_qualification(raw, label, notes):
    # Match exact markers: '*' and '**' may identify distinct adjustments.
    markers = re.findall(r"\*+|[#~^\u2020\u2021]",raw+" "+label)
    text = "; ".join(dict.fromkeys(note for marker in markers for note in notes.get(marker,[])))
    return qualification(text+" "+label),text


def assign(row, columns, note_x):
    """Match by geometry, never by the ordinal number of a numeric token."""
    positions = [col.center for col, _, _ in columns]
    spacing = min((b-a for a, b in zip(positions, positions[1:])), default=100)
    fields = [[] for _ in columns]
    labels, notes = [], []
    for cell in row:
        j = min(range(len(columns)), key=lambda k: abs(positions[k] - cell.center))
        if note_x is not None and abs(cell.center - note_x) < min(30, spacing * .36):
            notes.append(cell)
        elif cell.center < positions[0] - spacing * .48:
            labels.append(cell)
        elif abs(cell.center - positions[j]) < spacing * .48:
            fields[j].append(cell)
    return line_text(labels), line_text(notes), fields


def extract(rows, fiscal_end=3, title=""):
    """Yield a flat audit record for each period of each plausible data row."""
    if not rows:
        return
    lines = [line_text(row) for row in rows]
    kind = statement_title(title)
    for text in lines[:10]:
        kind = kind or statement_title(text)
    starts = []
    for i, row in enumerate(rows):
        if not any(re.search(r"\d{2}", c.text) for c in row):
            continue
        cols = header(rows, i, fiscal_end)
        if len(cols) >= 2 or (len(cols) == 1 and (kind or re.search(
                r"particulars|description|metric|line item|^item\b", lines[i], re.I))):
            starts.append((i, cols))

    for index, (i, columns) in enumerate(starts):
        # Scope comes from the table heading, never another metric's row label.
        head = " ".join([title,*lines[max(0,i-4):i+1]]).lower()
        scopes = set(re.findall(r"\b(?:standalone|consolidated)\b",head))
        scope = next(iter(scopes)) if len(scopes)==1 else ""
        stop = starts[index+1][0] if index+1 < len(starts) else len(rows)
        if i > 16 and kind:
            continue
        previous_header = starts[index-1][0] + 1 if index else 0
        prior = rows[max(previous_header, i-5):i+1]
        note_x = next((c.center for row in reversed(prior) for c in row
                       if re.fullmatch(r"(?:schedule|notes?)(?: (?:no|ref)\.?)?", c.text, re.I)), None)
        # Bind scale only to this table's caption, not to nearby narrative.
        captions = [unit_heading(c.text) or c.text for row in prior for c in row if (is_caption(c.text) or unit_heading(c.text))
                    and (len(row)==1 or c.center < columns[0][0].left)]
        caption = " ".join(dict.fromkeys(captions))
        headers = column_units(rows,i,columns,stop)
        footnotes = table_footnotes(rows[i+1:stop])
        # Only bounded amount cells contribute evidence for the convention.
        examples = 0
        for row in rows[i+1:stop]:
            for cell in row:
                if PAIRS.fullmatch(clean(cell.text).strip("()")):
                    examples += 1
            if examples >= 2:
                break
        pairs = examples >= 2
        section = pending = ""
        for k in range(i+1, stop):
            if re.match(rf"^\s*{MARKERS}",lines[k]):
                continue
            if re.match(r"the schedules|as per our|the above cash|for and on behalf|significant accounting policies|notes on accounts", lines[k], re.I):
                break
            label, note, fields = assign(rows[k], columns, note_x)
            raw = [line_text(field) for field in fields]
            values = [number(s, pairs=pairs) for s in raw]
            # A statement can explicitly report dashes in every period.
            placeholders = kind and label and all(s and s.lower() in MISSING for s in raw)
            if not placeholders and not any(v is not None for v in values):
                if (kind or (k+1<stop and not any(raw) and label and
                             all(number(line_text(f)) is not None for f in assign(rows[k+1],columns,note_x)[2]))) and label and not any(raw):
                    if label.isupper() or re.match(
                        r"(?:[ABC] )?cash flow from|adjustments for|capital (?:&|and) liabilities|"
                        r"assets$|sources of funds|application of funds|fair value change account|current assets$", label, re.I
                    ):
                        section, pending = label, ""
                    elif not note:
                        pending = label
                continue
            if not kind and (not (label or pending) or not re.search("[a-zA-Z]", label or pending)):
                continue
            if re.match(r"^\d+\s+\D", label):
                label = re.sub(r"^\d+\s+", "", label)
                pending = ""
            label = " ".join(filter(None, (pending, label))) or "[Unlabelled subtotal]"
            pending = ""
            own_scope = re.match(r"^(standalone|consolidated)\b",label,re.I)
            row_scope = own_scope[1].lower() if own_scope else scope
            for j, (col, key, heading) in enumerate(columns):
                unit, factor, unit_source = cell_units(caption,headers[j],label,raw[j])
                value = values[j]
                basis, footnote = row_qualification(raw[j],label,footnotes)
                issues = []
                if sum(c[1] == key for c in columns) > 1:
                    issues.append("duplicate period")
                if value is None:
                    issues.append("missing" if raw[j].lower() in MISSING else "unparsed")
                if factor is None:
                    issues.append("unknown unit")
                if label.startswith("["):
                    issues.append("no label")
                # Never scale a missing or ambiguous figure.
                base = value * factor if value is not None and factor and "duplicate period" not in issues else None
                yield dict(statement=kind, scope=row_scope, section=section, label=label,
                           header_line=i+1, unit_source=unit_source,
                           note=note, line=k+1, column=j+1, heading=heading, period=key,
                           raw=raw[j], reported=str(value) if value is not None else None,
                           basis=basis, qualification=footnote,
                           caption=caption, unit=unit, multiplier=str(factor) if factor else None,
                           base=str(base) if base is not None else None,
                           status=", ".join(issues) or "parsed")
