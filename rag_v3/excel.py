# Copyright (c) 2026 Vasanth Pragash
"""Write a new workbook. Keep report figures separate from normalized inputs."""
import re
from decimal import Decimal
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .checks import checks
from .lookup import STATEMENTS, lookup, requested
from .store import ROOT

NAMES = {"balance_sheet": "Balance Sheet", "income_statement": "Income Statement",
         "cash_flow": "Cash Flow", "metrics": "Metrics"}
NUMBER = '#,##0.00##;[Red](#,##0.00##);"-"'
INTEGER = '#,##0;[Red](#,##0);"-"'


def write_row(ws, values, *, fill="FFFFFF", color="16324A", bold=False, height=31):
    """Treat all document strings as literal text, even if they begin with '='."""
    ws.append([None] * len(values))
    row = ws.max_row
    ws.row_dimensions[row].height = height
    for col, value in enumerate(values, 1):
        cell = ws.cell(row, col)
        if isinstance(value, Decimal):
            # Excel rounds beyond 15 significant digits. Preserve those as text.
            if len(value.normalize().as_tuple().digits) > 15:
                value = format(value, "f")
            else:
                cell.number_format = INTEGER if value == value.to_integral() else NUMBER
        if isinstance(value, str):
            cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)
            cell.data_type = "s"
        else:
            cell.value = value
        cell.fill = PatternFill("solid", fgColor=fill)
        cell.font = Font(name="Calibri", size=11, bold=bold, color=color)
        cell.alignment = Alignment(vertical="center", wrap_text=True)


def sheet(book, name, subtitle, headers, widths, freeze="C4"):
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = freeze
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:3"
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for i, (text, bg, fg) in enumerate([(name, "142F49", "FFFFFF"), (subtitle, "E1F2F0", "175D5C")], 1):
        write_row(ws, [text], fill=bg, color=fg, bold=True, height=29)
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(headers))
    write_row(ws, headers, fill="136A71", color="FFFFFF", bold=True)
    return ws


def wide_sheet(book, title, data):
    # Include source, scope and line in the key. Two rows called TOTAL or
    # two differently rounded reports must not overwrite each other.
    periods = list(dict.fromkeys(data.period))
    headers = ["Company", "Line item", "Section", "Reported unit", *periods,
               "Scope", "Source", "Location", "Note", "Review"]
    widths = [16, 51, 32, 19] + [20] * len(periods) + [17, 52, 16, 10, 29]
    ws = sheet(book, title, "Reported figures / Blank means missing or requires source review. Verify all figures before valuation.",
               headers, widths)
    keys = ["company", "source", "page", "line", "label", "unit", "scope"]
    for _, group in data.groupby(keys, sort=False):
        row = group.iloc[0]
        values = {}
        for r in group.itertuples():
            values[r.period] = None if "duplicate period" in r.status else r.reported
        flags = ", ".join(dict.fromkeys(s for s in group.status if s != "parsed"))
        total = bool(re.match(r"^(?:total\b|net cash flow|net profit$)", row.label, re.I))
        bg = "DDEDEB" if total else ("F1F6FA" if ws.max_row % 2 else "FFFFFF")
        write_row(ws, [row.company, row.label, row.section, row.unit,
                       *[values.get(p) for p in periods], row.scope, row.source,
                       row.location, row.note, flags], fill=bg, bold=total, height=39)


def export_excel(path, question=None, *, company="KVB", **filters):
    """Use explicit filters, a plain-English request, or both."""
    plan = requested(question) if question else {}
    plan.update(filters)
    data = lookup(company, **plan)
    if data.attrs["missing"]:
        raise LookupError(f"No matches for {data.attrs['missing']}. Check labels before exporting.")

    target = Path(path)
    if not target.is_absolute():
        target = ROOT / "exports_v3" / target
    if target.suffix.lower() != ".xlsx":
        raise ValueError("Use a new .xlsx filename.")
    target.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    book.remove(book.active)
    if plan.get("statements"):
        for kind in STATEMENTS:
            subset = data[data.statement == kind]
            if not subset.empty:
                wide_sheet(book, NAMES[kind], subset)
    else:
        wide_sheet(book, NAMES["metrics"], data)

    # Stable long format for future template imports. Do not expose a
    # guessed base amount when the table unit or date is ambiguous.
    fields = ["company", "label", "period", "base", "unit", "reported", "multiplier",
              "status", "raw", "heading", "caption", "statement", "scope", "section",
              "source", "location", "line", "column", "note", "unit_source",
              "kind", "source_quote", "extraction_model", "basis", "qualification"]
    for field in fields:
        if field not in data:
            data[field] = ""
    ws = sheet(book, "Inputs", "Base = reported x multiplier. Review candidates have blank numeric inputs. Parsed does not mean human-audited.",
               fields, [16, 51, 19, 24, 19, 22, 17, 26, 19, 27, 28, 21, 18, 35, 55, 16, 10, 10, 10, 29, 17, 65, 22, 20, 65])
    for row in data[fields].itertuples(index=False):
        bg = "FFF0D0" if row.status != "parsed" else ("F1F6FA" if ws.max_row % 2 else "FFFFFF")
        write_row(ws, row, fill=bg, height=39)
        if row.unit in {"%", "bps"}:
            ws.cell(ws.max_row, 4).number_format = "0.0000%"

    comparisons = list(checks(data)) if plan.get("statements") else []
    if comparisons:
        ws = sheet(book, "Checks", "Base units  /  Only comparable rows are checked. Review differences against the original report.",
                   ["Company", "Period", "Comparison", "First amount", "Second amount",
                    "Difference", "Result", "Scope", "Source"], [15, 17, 40, 24, 24, 18, 12, 17, 47])
        for result in comparisons:
            write_row(ws, result, fill="FFF0D0" if result[5] else "E9F5F3")
    ws = sheet(book, "Sources", "Use the file fingerprint to identify the exact report edition.",
               ["Company", "Source file", "SHA-256", "Extracted cells", "Review flags"], [17, 58, 72, 18, 18])
    for (ticker, source, checksum), group in data.groupby(["company", "source", "digest"]):
        write_row(ws, [ticker, source, checksum, len(group), int((group.status != "parsed").sum())])
    # A workbook may contain native figures even if its model pass is incomplete.
    # Make that explicit; completion is not a guarantee of extraction accuracy.
    ws = sheet(book, "Coverage", "Page-read status for selected sources. Failed or pending pages may contain additional data.",
               ["Company", "Source file", "Pages", "Complete", "Failed", "Pending"],
               [16, 60, 14, 14, 14, 14])
    for item in data.attrs.get("coverage", []):
        write_row(ws, [item[k] for k in ("company", "source", "pages", "complete", "failed", "pending")],
                  fill="FFF0D0" if item["failed"] or item["pending"] else "E9F5F3")
    for ws in book:
        ws.auto_filter.ref = f"A3:{get_column_letter(ws.max_column)}{ws.max_row}"
    # Exclusive create protects existing exports as well as DCF templates.
    with target.open("xb") as output:
        book.save(output)
    return target
