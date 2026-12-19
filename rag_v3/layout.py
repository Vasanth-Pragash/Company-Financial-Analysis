# Copyright (c) 2026 Vasanth Pragash
"""Convert PDF text runs or native table cells into aligned rows."""
import re
from typing import NamedTuple

from .amounts import MISSING, PAIRS, clean, is_caption, number, units
from .periods import period


class Cell(NamedTuple):
    left: float
    right: float
    text: str

    @property
    def center(self):
        return (self.left + self.right) / 2


def pdf_rows(page):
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
        if not rows or y - baseline > min(height, line_height) * 0.42:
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


def header(rows, i, fiscal_end):
    """Pair date columns with the closest parent heading, e.g. Quarter vs H1."""
    above = rows[max(0, i-3):i]
    groups = []
    for row in reversed(above):
        groups = [c for c in row if re.fullmatch(
            r"quarter(?:ly| ended)?|half[- ]year(?:ly| ended)?|(?:three|six) months(?: ended)?|year ended|[QH][1-4]-?", c.text, re.I)]
        if groups:
            break
    columns = []
    for cell in rows[i]:
        group = min(groups, key=lambda g: abs(g.center - cell.center), default=None)
        parent = group.text if group else ""
        name = cell.text
        # Some slides stack "Q2-" directly over "2026".
        if re.fullmatch(r"[QH][1-4]-?", parent, re.I) and re.fullmatch(r"\d{4}", name):
            name = parent.rstrip("-") + " " + name
        # A transcription may combine the parent and child on one line.
        combined = re.match(r"^(quarter(?:ly)?|half[- ]year)\s+(.+)", name, re.I)
        if combined:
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
    head = " ".join(lines[:10]).lower()
    scope = next((s for s in ("consolidated", "standalone") if s in head), "")
    starts = []
    for i, row in enumerate(rows):
        if not any(re.search(r"\d{2}", c.text) for c in row):
            continue
        cols = header(rows, i, fiscal_end)
        if len(cols) >= 2 or (len(cols) == 1 and (kind or re.search(
                r"particulars|description|metric|line item|^item\b", lines[i], re.I))):
            starts.append((i, cols))

    for index, (i, columns) in enumerate(starts):
        stop = starts[index+1][0] if index+1 < len(starts) else len(rows)
        if i > 16 and kind:
            continue
        previous_header = starts[index-1][0] + 1 if index else 0
        prior = rows[max(previous_header, i-5):i+1]
        note_x = next((c.center for row in reversed(prior) for c in row
                       if re.fullmatch(r"(?:schedule|notes?)(?: (?:no|ref)\.?)?", c.text, re.I)), None)
        # Bind scale only to this table's caption, not to nearby narrative.
        captions = [c.text for row in prior for c in row if is_caption(c.text)]
        caption = " ".join(dict.fromkeys(captions))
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
            if re.match(r"the schedules|as per our|the above cash|for and on behalf|significant accounting policies|notes on accounts", lines[k], re.I):
                break
            label, note, fields = assign(rows[k], columns, note_x)
            raw = [line_text(field) for field in fields]
            values = [number(s, pairs=pairs) for s in raw]
            # A statement can explicitly report dashes in every period.
            placeholders = kind and label and all(s and s.lower() in MISSING for s in raw)
            if not placeholders and not any(v is not None for v in values):
                if kind and label and not any(raw):
                    if label.isupper() or re.match(
                        r"(?:[ABC] )?cash flow from|adjustments for|capital (?:&|and) liabilities|"
                        r"assets$|sources of funds|application of funds|fair value change account|current assets$", label, re.I
                    ):
                        section, pending = label, ""
                    elif not note:
                        pending = label
                continue
            if not kind and (not label or not re.search("[a-zA-Z]", label)):
                continue
            if re.match(r"^\d+\s+\D", label):
                label = re.sub(r"^\d+\s+", "", label)
                pending = ""
            label = " ".join(filter(None, (pending, label))) or "[Unlabelled subtotal]"
            pending = ""
            for j, (col, key, heading) in enumerate(columns):
                unit, factor = units(caption, label, raw[j])
                value = values[j]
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
                yield dict(statement=kind, scope=scope, section=section, label=label,
                           header_line=i+1, unit_source="rules" if factor else "unresolved",
                           note=note, line=k+1, column=j+1, heading=heading, period=key,
                           raw=raw[j], reported=str(value) if value is not None else None,
                           caption=caption, unit=unit, multiplier=str(factor) if factor else None,
                           base=str(base) if base is not None else None,
                           status=", ".join(issues) or "parsed")
