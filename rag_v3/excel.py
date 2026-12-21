# Copyright (c) 2026 Vasanth Pragash
"""Financial workbook export, consistency checks and DCF template evidence staging."""
import re
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

from openpyxl import load_workbook, Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter, range_boundaries

from .lookup import lookup, requested, STATEMENTS
from .search import document_chunks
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


# Financial consistency checks

def checks(data):
    # Generated alternatives can duplicate a native subtotal. Reconcile native
    # figures only; model-only statements still need human review.
    if "origin" in data:
        data = data[data.origin != "semantic"]
    for (company, source, scope, period), group in data.groupby(
            ["company", "source", "scope", "period"], sort=False):
        def compare(name, calculated, printed):
            difference = calculated - printed
            return [company, period, name, calculated, printed, difference,
                    "Review" if difference else "OK", scope, source]

        def one(statement, pattern):
            rows = group[(group.statement == statement) &
                         group.label.str.match(pattern, flags=re.I)]
            return rows.iloc[0].base if len(rows) == 1 else None

        # For a bank, compare both reported totals AND re-add each side.
        # Do not add subtotals twice in an insurer's or industrial firm's layout.
        bs = group[group.statement == "balance_sheet"].reset_index(drop=True)
        totals = bs.index[bs.label.str.match(r"^total(?:$| assets$| capital and liabilities$)", flags=re.I)]
        if len(totals) == 2:
            a, b = totals
            if bs.base.iloc[[a, b]].notna().all():
                yield compare("Balance sheet totals", bs.base.iloc[a], bs.base.iloc[b])
            bank_heading = r"capital (?:and|&) liabilities"
            if (bs.section.str.contains(bank_heading, case=False).any()
                    or re.search(bank_heading, bs.label.iloc[a], re.I)):
                for start, end, label in [(0, a, "Capital and liabilities"), (a+1, b, "Assets")]:
                    values = bs.base.iloc[start:end]
                    if len(values) and values.notna().all() and bs.base.iloc[end] is not None:
                        yield compare(label, sum(values), bs.base.iloc[end])

        opening = one("cash_flow", r"^cash and cash equivalents at (?:the )?beginning")
        change = one("cash_flow", r"^net increase.*cash and cash equivalents")
        closing = one("cash_flow", r"^cash and cash equivalents at (?:the )?end")
        if None not in (opening, change, closing):
            yield compare("Opening cash plus net change", opening + change, closing)

        profit = one("income_statement", r"^net profit$")
        cash_profit = one("cash_flow", r"^net profit as per (?:profit and loss|P&L) account")
        if None not in (profit, cash_profit):
            yield compare("Net profit vs cash flow opening profit", profit, cash_profit)


# DCF template inspection and evidence export

DEFAULT_DCF_TEMPLATE = "3 Statement Model & DCF.xlsx"


def inspect_dcf_template(workbook_path=DEFAULT_DCF_TEMPLATE,max_rows=30,max_cols=15):
    with _workbook(workbook_path) as book:
        return {"workbook":str(workbook_path),"sheets":[dict(name=sheet.title,max_row=sheet.max_row,
                max_column=sheet.max_column,preview=[list(row) for row in sheet.iter_rows(min_row=1,
                max_row=min(sheet.max_row,max_rows),min_col=1,max_col=min(sheet.max_column,max_cols),values_only=True)])
                for sheet in book.worksheets]}


@contextmanager
def _workbook(path, formulas=True):
    book = load_workbook(path,data_only=not formulas,keep_vba=Path(path).suffix.lower()==".xlsm")
    try:
        yield book
    finally:
        book.close()


def read_template_range(sheet_name,cell_range,workbook_path=DEFAULT_DCF_TEMPLATE,formulas=True):
    with _workbook(workbook_path,formulas) as book:
        left,top,right,bottom = range_boundaries(cell_range)
        return [list(row) for row in book[sheet_name].iter_rows(min_row=top,max_row=bottom,min_col=left,max_col=right,values_only=True)]


def append_literal(sheet, values):
    sheet.append([None]*len(values))
    for column,value in enumerate(values,1):
        cell = sheet.cell(sheet.max_row,column)
        cell.value = ILLEGAL_CHARACTERS_RE.sub("",value) if isinstance(value,str) else value
        if isinstance(value,str): cell.data_type="s"


def export_evidence_to_workbook(question,workbook_path=DEFAULT_DCF_TEMPLATE,output_path=None,**options):
    """Copy a workbook with staging sheets only. Never overwrite model formulas."""
    from .query import inspect_retrieval, unique_pages

    source = Path(workbook_path)
    target = Path(output_path) if output_path else source.with_name(source.stem+" - RAG Evidence"+source.suffix)
    if target.resolve()==source.resolve() or target.exists():
        raise FileExistsError("Choose a new evidence workbook; existing files are protected.")
    if target.suffix.lower()!=source.suffix.lower():
        raise ValueError("Keep the original workbook extension.")
    retrieved = inspect_retrieval(question,**options)
    with _workbook(source) as book:
        for name in ("RAG_Selected_Files","RAG_Evidence"):
            if name in book.sheetnames:
                del book[name]
        files = book.create_sheet("RAG_Selected_Files")
        append_literal(files,["Company","Subquestion","File","Score","Full-file fallback"])
        for shot in retrieved["selections"]:
            for filename,score in shot["files"]:
                append_literal(files,[shot["task"].company,shot["task"].question,filename,score,shot["fallback"]])
        rows = book.create_sheet("RAG_Evidence")
        append_literal(rows,["Company","File","Location","Chunk","Evidence (verify original)"])
        for page in unique_pages(retrieved["selections"]):
            for i,chunk in enumerate(document_chunks(page,size=12000),1):
                append_literal(rows,[page["company"],page["source"],page["location"],i,chunk])
        with target.open("xb") as output:
            book.save(output)
    return target.resolve()


def ask_about_model_assumption(question,sheet_name,cell_range,workbook_path=DEFAULT_DCF_TEMPLATE,**options):
    from .query import answer_question

    values = read_template_range(sheet_name,cell_range,workbook_path,formulas=True)
    return answer_question(f"{question}\nTemplate range {sheet_name}!{cell_range} (context, not reported facts): {values}",**options)
