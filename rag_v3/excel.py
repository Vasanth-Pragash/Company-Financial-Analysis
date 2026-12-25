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

from .lookup import lookup, requested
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
                # Display every printed decimal place; avoid visual rounding
                # even where Excel retains the exact underlying amount.
                decimals = max(0, -value.as_tuple().exponent)
                fmt = "#,##0" + ("." + "0"*decimals if decimals else "")
                cell.number_format = f'{fmt};[Red]({fmt});"-"'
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
    if plan.get("statements"):
        # Keep the original API, but use the same mandatory model-led strict
        # query workflow for complete financial statements.
        from .query import answer_question
        request = question or "Export the requested full financial statements to Excel"
        return answer_question(request, company=company, excel=path, **plan)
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


def statement_periods(table, column, requested):
    """Display balance-sheet dates under the requested fiscal period, not a flow."""
    from .statement_export import target_match
    actual = table.periods[column]
    if table.kind == "balance_sheet":
        matched = [p for p in requested if target_match(actual, p, table.kind, table.page["fiscal_end"])]
        if matched:
            return matched
    return [actual]


def line_key(label):
    return re.sub(r"[^\w]+", " ", str(label).casefold().replace('&',' and ')).strip()


def statement_unit(rows):
    """Use one monetary scale; EPS and non-currency rows have their own label."""
    from collections import Counter
    from .amounts import currencies
    monetary = [(row["unit"], row["factor"]) for row in rows if row["values"]
                and currencies(row["unit"]) and "per share" not in row["unit"]]
    if not monetary:
        raise LookupError("No monetary unit established for the financial statement.")
    if len({tuple(sorted(currencies(unit))) for unit, _ in monetary}) != 1:
        raise LookupError("The statement contains multiple currencies. An exchange rate cannot be assumed.")
    return Counter(monetary).most_common(1)[0][0]


def statement_matrix(tables, requested):
    """One row per exact source label/section, one column per reported period.

    Repeated labels (e.g. Total) retain their section and occurrence. A new
    disclosure is a separate row, not a guessed semantic match or a zero.
    """
    from collections import defaultdict
    from .query_plan import period_sort
    from .amounts import currencies
    all_rows = [row for table, _ in tables for row in table.rows]
    unit, factor = statement_unit(all_rows)
    records, periods = {}, set()
    order, previous = [], {}
    counts = defaultdict(int)
    fiscal = tables[0][0].page["fiscal_end"]
    for table, columns in tables:
        page = table.page
        for j in columns:
            for key_period in statement_periods(table, j, requested):
                periods.add(key_period)
                # Continuation pages share the occurrence counter for a filing.
                for row_index,row in enumerate(table.rows):
                    heading = not row["values"]
                    dimension = "heading" if heading else (
                        unit if currencies(row["unit"]) and "per share" not in row["unit"] else row["unit"])
                    base = (line_key(row["section"]), line_key(row["label"]), dimension)
                    counter = (page["path"], key_period, base)
                    counts[counter] += 1
                    key = (*base, counts[counter])
                    # An annual filing may use sections while a condensed
                    # quarterly table does not. Align an exact, unique label
                    # only when one section is absent; never merge ambiguous totals.
                    if key not in records and not heading and counts[counter]==1 and not re.search(r"\btotal\b|unlabelled",base[1]):
                        matches=[old for old in records if old[1:3]==base[1:3]]
                        if len(matches)==1 and (not matches[0][0] or not base[0]) and key_period not in records[matches[0]]["values"]:
                            key=matches[0]
                    if key not in records:
                        prior=previous.get((page["path"],key_period))
                        if prior in order:
                            order.insert(order.index(prior)+1,key)
                        else:
                            # A new line at the beginning of a different
                            # disclosure follows the next unique shared label.
                            later=next((k for following in table.rows[row_index+1:] for k in order
                                        if k[1]==line_key(following["label"]) and sum(o[1]==k[1] for o in order)==1),None)
                            if later is not None:
                                order.insert(order.index(later),key)
                            else:
                                order.append(key)
                    previous[(page["path"],key_period)]=key
                    record = records.setdefault(key, dict(label=row["label"], section=row["section"], heading=heading,
                                                          unit=dimension, values={}, sources={}))
                    if heading:
                        continue
                    amount = row["values"][j]
                    displayed = (amount * row["factor"] / factor if dimension == unit else amount) if amount is not None else row["raw"][j]
                    if key_period in record["values"]:
                        if record["values"][key_period] != displayed:
                            raise LookupError(f"Conflicting figures for {row['label']} ({key_period}).")
                        continue
                    record["values"][key_period] = displayed
                    record["sources"][key_period] = (table, row, j)
    return sorted(periods, key=lambda p: (period_sort(p, fiscal), p)), [records[key] for key in order], unit


def cited_sources(record):
    groups = {}
    for period, (table, _, _) in record["sources"].items():
        citation = f"{table.page['source']}, {table.page['location']}"
        groups.setdefault(citation, []).append(period)
    if len(groups) == 1:
        return next(iter(groups))
    return "\n".join(f"{', '.join(periods)}: {citation}" for citation, periods in groups.items())


def statement_sheet(book, name, company, unit, periods, rows, basis, *, condensed=False):
    """Clean, conventional financial-statement view; audit detail lives elsewhere."""
    from openpyxl.styles import Border, Side
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B4"
    ws.column_dimensions["A"].width = 63
    for col in range(2, len(periods)+2):
        ws.column_dimensions[get_column_letter(col)].width = 19
    ws.column_dimensions[get_column_letter(len(periods)+2)].width = 52
    write_row(ws, [f"{company} - {name}"], bold=True, height=24)
    ws["A1"].font = Font(name="Calibri", size=16, bold=True, color="142F49")
    account_label = f" ({basis.title()} accounts)" if basis != "unspecified" else ""
    write_row(ws, [f"Amounts in {unit}{account_label}"+(" | Condensed statement as published" if condensed else "")], height=19)
    write_row(ws, ["Line item", *periods, "Source (file and page)"], fill="142F49", color="FFFFFF", bold=True, height=24)
    for cell in ws[3][1:]:
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for record in rows:
        label = record["label"]
        if record["unit"] not in {unit, "heading"}:
            label += f" ({record['unit']})"
        total = bool(re.search(r"\btotal\b|^net cash|^net profit|^profit (?:before|after|for)", label, re.I))
        cite = cited_sources(record)
        height = max(17, 14 * max(1, (len(label)+58)//59, sum(max(1,(len(line)+48)//49) for line in cite.splitlines())))
        write_row(ws, [label, *[record["values"].get(p) for p in periods], cite or None],
                  fill="E6EDF3" if record["heading"] else "FFFFFF", bold=total or record["heading"], height=height)
        for cell in ws[ws.max_row][1:-1]:
            cell.alignment = Alignment(horizontal="right", vertical="center")
        if total:
            for cell in ws[ws.max_row][:-1]:
                cell.border = Border(top=Side(style="thin", color="B7C9D7"))
        if cite:
            ws.cell(ws.max_row, len(periods)+2).font = Font(name="Calibri", size=10, color="506678")
        record["workbook_row"] = ws.max_row
    return ws


SOURCE_HEADERS = ["Company", "Statement", "Line item", "Period", "Printed heading", "Original cell", "Reported amount", "Reported unit",
                  "Multiplier", "Base units", "Workbook amount", "Source (file and page)", "Source row", "Report fingerprint", "Workbook cell"]
CHECK_HEADERS = ["Company", "Statement", "Period", "Check", "Reported", "Recomputed", "Difference", "Rounding tolerance", "Result", "Source (file and page/row)", "Source equation"]


def write_validated_statements(path, kinds, tables, audit, *, requested_periods=(), existing_workbook=None, omissions=()):
    """Write chronological statements, optionally extending an analyst's workbook."""
    from io import BytesIO
    from collections import defaultdict
    target = Path(path)
    if not target.is_absolute():
        target = ROOT / "exports_v3" / target
    if target.suffix.lower() != ".xlsx":
        raise ValueError("Use a new .xlsx filename.")
    book = Workbook()
    book.remove(book.active)
    sources, expected = [], []
    companies = list(dict.fromkeys(t.page["company"] for t, _ in tables))
    for kind in kinds:
        for company in companies:
            selected = [(t, cols) for t, cols in tables if t.kind == kind and t.page["company"] == company]
            if not selected:
                if omissions:
                    continue  # Explicit partial request; missing tabs are listed in Export Coverage.
                raise LookupError(f"Missing validated {NAMES[kind]} for {company}.")
            bases = {t.scope for t, _ in selected}
            if len(bases) != 1:
                raise LookupError("Standalone and consolidated accounts cannot be mixed in one statement.")
            periods, rows, unit = statement_matrix(selected, requested_periods)
            name = NAMES[kind] if len(companies) == 1 else f"{company[:12]} {NAMES[kind]}"[:31]
            ws = statement_sheet(book, name, company, unit, periods, rows, next(iter(bases)),
                                 condensed=any(getattr(table,"condensed",False) for table,_ in selected))
            for record in rows:
                r = record["workbook_row"]
                expected.append((name, r, len(periods)+2, cited_sources(record) or None))
                for p, (table, row, j) in record["sources"].items():
                    page = table.page
                    reported = row["values"][j]
                    c = 2+periods.index(p)
                    displayed = record["values"][p]
                    expected.append((name, r, c, displayed))
                    sources.append([company, NAMES[kind], row["label"], p, table.headings[j], row["raw"][j], reported,
                                    row["unit"], row["factor"], reported*row["factor"] if reported is not None else None,
                                    displayed, f"{page['source']}, {page['location']}", row["location"], page["digest"],
                                    f"{name}!{get_column_letter(c)}{r}"])
    ws = sheet(book, "Source Cells", "Original reported figures and exact workbook cell references.", SOURCE_HEADERS,
               [16,22,54,17,30,24,20,19,17,23,22,54,32,68,28])
    for row in sources:
        write_row(ws, row, height=27)
        for c, value in enumerate(row, 1):
            expected.append((ws.title, ws.max_row, c, value))
    ws = sheet(book, "Checks", "Accounting reconciliations in base currency units.", CHECK_HEADERS,
               [16,22,18,42,22,22,22,22,12,55,76])
    for check in audit:
        row = [check["company"], NAMES[check["statement"]], check["period"], check["name"], check["actual"], check["expected"],
               check["expected"]-check["actual"], check["tolerance"], "PASS", f"{check['file']}, {check['source']}", check["formula"]]
        write_row(ws, row, height=31)
        expected.extend((ws.title,ws.max_row,c,value) for c,value in enumerate(row,1))
    if existing_workbook:
        book, expected = extend_statement_workbook(existing_workbook, book, expected, companies, tables, target)
    if omissions:
        # Add coverage after workbook extension so new omissions are also
        # visible when appending to a previously saved analyst workbook.
        name="Export Coverage"
        suffix=2
        while name in book.sheetnames:
            name=f"Export Coverage {suffix}"
            suffix+=1
        ws=sheet(book,name,"Requested statements not exported. No values were assumed or substituted.",
                 ["Company","Period","Statement","Status","Reason"],[18,20,25,18,90])
        for item in omissions:
            row=[item["company"],item["period"],NAMES[item["statement"]],"Not exported",item["reason"]]
            write_row(ws,row,height=34)
            expected.extend((ws.title,ws.max_row,c,value) for c,value in enumerate(row,1))
    # Verify the actual saved workbook, not merely the in-memory values.
    buffer = BytesIO()
    book.save(buffer)
    buffer.seek(0)
    reopened = load_workbook(buffer, data_only=False)
    try:
        for name, r, c, value in expected:
            actual = reopened[name].cell(r, c).value
            if isinstance(value, Decimal):
                if isinstance(actual, bool) or actual is None or Decimal(str(actual)) != value:
                    raise LookupError(f"Excel precision or serialization mismatch in {name}!{get_column_letter(c)}{r}.")
            elif actual != value:
                raise LookupError(f"Excel source-cell mismatch in {name}!{get_column_letter(c)}{r}.")
    finally:
        reopened.close()
        book.close()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output:
        output.write(buffer.getvalue())
    return target


def workbook_period(value, fiscal):
    """Accept explicit fiscal labels only; dates alone do not prove a flow duration."""
    from .periods import period
    if not isinstance(value, str):
        return ""
    text = re.sub(r"(?<=\d)A$", "", value.strip(), flags=re.I)
    key = period(text, fiscal_end=fiscal)
    return key if re.fullmatch(r"(?:Q[1-4] |H[12] |9M )?FY\d{4}", key or "") else ""


STATEMENT_ALIASES = {"Balance Sheet": {"balance sheet","balance sheets","statement of financial position","bs"},
                     "Income Statement": {"income statement","profit and loss","profit loss","p l","p and l","pnl","statement of income","pl"},
                     "Cash Flow": {"cash flow","cash flows","cash flow statement","statement of cash flows","cashflow","cf"}}


def workbook_statement_kinds(path):
    """Inspect only tab names for the local model's update request."""
    if Path(path).suffix.lower() != '.xlsx':
        raise LookupError("Attach an .xlsx financial statement workbook.")
    book=load_workbook(path,read_only=True,data_only=False)
    try:
        return [kind for kind,title in NAMES.items() if title in STATEMENT_ALIASES and
                any(line_key(name) in STATEMENT_ALIASES[title] for name in book.sheetnames)]
    finally:
        book.close()


def copy_cell_style(source, target):
    """Style IDs belong to a workbook; copy actual formatting across books."""
    from copy import copy
    for attr in ('font','fill','border','alignment','protection','number_format'):
        setattr(target,attr,copy(getattr(source,attr)))


def workbook_layout(ws, fiscal):
    """Locate a conventional horizontal financial-statement header, without guesses."""
    candidates = []
    for r in range(1, min(ws.max_row, 25)+1):
        periods = {c: workbook_period(ws.cell(r,c).value, fiscal) for c in range(1,ws.max_column+1)}
        periods = {c:p for c,p in periods.items() if p}
        if not periods:
            continue
        labels = [c for c in range(1,min(periods)) if line_key(ws.cell(r,c).value) in
                  {"line item", "particulars", "description", "account", "accounts", "financial line item", "item", "metric"}]
        if len(labels) == 1:
            candidates.append((r, labels[0], periods))
        elif min(periods) == 2 and ws.cell(r,1).value is None:
            candidates.append((r, 1, periods))
    if len(candidates) != 1:
        raise LookupError(f"Cannot identify one fiscal-period header in '{ws.title}'. Use a conventional sheet with line items and explicit FY/Q labels.")
    r, label, periods = candidates[0]
    if len(set(periods.values())) != len(periods):
        raise LookupError(f"Duplicate reporting periods in '{ws.title}'.")
    sources = [c for c in range(1,ws.max_column+1) if line_key(ws.cell(r,c).value) in
               {"source", "sources", "source file and page", "source reference"}]
    if len(sources)>1:
        raise LookupError(f"Multiple source columns in '{ws.title}'; use one source column before extending.")
    return r, label, periods, sources[0] if sources else None


def workbook_scale(ws, header, label):
    """Determine the existing workbook's stated currency and scale, never assume it."""
    from .amounts import currencies, units
    captions = []
    for row in ws.iter_rows(min_row=1, max_row=header-1, max_col=min(ws.max_column,8)):
        for cell in row:
            if not isinstance(cell.value,str) or len(cell.value)>160 or len(currencies(cell.value))!=1:
                continue
            unit, factor = units(cell.value, "", "")
            if factor and unit != "unknown":
                captions.append((unit,factor))
    if len(set(captions)) != 1:
        raise LookupError(f"Specify one currency and scale above the period header in '{ws.title}' (e.g. INR million).")
    return captions[0]


def sheet_row_keys(ws, header, label, periods):
    """Index exact labels with nearby headings so repeated totals remain distinct."""
    section = ""
    rows = []
    for r in range(header+1,ws.max_row+1):
        value = ws.cell(r,label).value
        if not isinstance(value,str) or not value.strip():
            continue
        has_values = any(ws.cell(r,c).value is not None for c in periods)
        if not has_values and ws.cell(r,label).font.bold:
            section = line_key(value)
            rows.append((r,section,line_key(value),True))
        else:
            rows.append((r,section,line_key(value),False))
    return rows


def extend_statement_workbook(existing, incoming, expected, companies, tables, target):
    """Append safely to the supplied .xlsx, retaining every existing cell/formula.

    Match exact normalized labels within headings; do not let a model guess
    which row of a historical valuation workbook corresponds to a new value.
    Newly reported line items get their own rows and blank historical cells.
    """
    from copy import copy
    from .amounts import currencies
    from .query_plan import period_sort
    from .store import digest
    existing = Path(existing)
    if existing.suffix.lower() != ".xlsx" or not existing.is_file():
        raise LookupError("Select an existing .xlsx financial statement workbook.")
    if target.resolve() == existing.resolve():
        raise LookupError("Choose a new filename; the original workbook is protected.")
    if len(companies)!=1:
        raise LookupError("Extend one company's workbook at a time.")
    checksum = digest(existing)
    book = load_workbook(existing, data_only=False)
    fiscal = tables[0][0].page["fiscal_end"]
    old_values = {(ws.title,cell.row,cell.column):cell.value for ws in book for row in ws for cell in row if cell.value is not None}
    changes, mapped = {}, {}
    incoming_sources = incoming['Source Cells']
    source_by_cell = {row[14]:row for row in incoming_sources.iter_rows(min_row=4,values_only=True)}
    aliases = STATEMENT_ALIASES
    for source_ws in incoming:
        if source_ws.title not in aliases:
            continue
        names = [ws.title for ws in book if line_key(ws.title) in aliases[source_ws.title]]
        if len(names)>1:
            raise LookupError(f"Multiple sheets could be '{source_ws.title}'. Rename the intended sheet and retry.")
        if not names:
            ws = book.create_sheet(source_ws.title)
            for row in source_ws:
                for cell in row:
                    dst=ws.cell(cell.row,cell.column,cell.value)
                    copy_cell_style(cell,dst)
            for col,dim in source_ws.column_dimensions.items():
                ws.column_dimensions[col].width=dim.width
            for r,dim in source_ws.row_dimensions.items():
                ws.row_dimensions[r].height=dim.height
            ws.freeze_panes=source_ws.freeze_panes
            ws.sheet_view.showGridLines=False
            for row in source_ws.iter_rows(min_row=4):
                for cell in row:
                    mapped[f'{source_ws.title}!{cell.coordinate}']=(ws.title, cell.coordinate, cell.value)
            continue
        ws = book[names[0]]
        h, label_col, old_periods, source_col = workbook_layout(ws,fiscal)
        # Our exported title identifies the company. Reject an accidental
        # upload for another issuer rather than silently mixing statements.
        if str(ws.cell(2,1).value or '').startswith('Amounts in '):
            title=str(ws.cell(1,1).value or '')
            if ' - ' in title and line_key(title.split(' - ',1)[0])!=line_key(companies[0]):
                raise LookupError(f"'{ws.title}' belongs to a different company. Attach the matching workbook.")
        new_h, new_label, new_periods, new_source = workbook_layout(source_ws,fiscal)
        old_unit,old_factor=workbook_scale(ws,h,label_col)
        new_unit,new_factor=workbook_scale(source_ws,new_h,new_label)
        if currencies(old_unit)!=currencies(new_unit):
            raise LookupError(f"Currency differs in '{ws.title}'. No FX conversion is assumed.")
        # When a workbook identifies its accounting basis, do not change it.
        old_caption=' '.join(str(c.value or '') for row in ws.iter_rows(max_row=h-1,max_col=min(ws.max_column,6)) for c in row)
        new_caption=str(source_ws['A2'].value or '')
        old_basis=re.search(r'\b(consolidated|standalone)\b',old_caption,re.I)
        new_basis=re.search(r'\b(consolidated|standalone)\b',new_caption,re.I)
        if old_basis and (not new_basis or old_basis[1].lower()!=new_basis[1].lower()):
            raise LookupError(f"Accounting basis differs in '{ws.title}'. Choose matching accounts.")
        if any(p in old_periods.values() for p in new_periods.values()):
            raise LookupError(f"'{ws.title}' already contains a requested period. Existing figures are never overwritten.")
        if min(period_sort(p,fiscal) for p in new_periods.values()) < max(period_sort(p,fiscal) for p in old_periods.values()):
            raise LookupError(f"New periods in '{ws.title}' must be later than the existing periods.")
        old_rows = sheet_row_keys(ws,h,label_col,old_periods)
        new_rows = sheet_row_keys(source_ws,new_h,new_label,new_periods)
        # Keep existing column coordinates (including formula references) intact.
        # In our own conventional layout, only the final text source column
        # moves, never any historical numeric column.
        last=ws.max_column
        # A user may have written formulas referencing the source column.
        # Leave its coordinate unchanged when any existing formula is present.
        move_source = source_col == last and ws.cell(h,source_col).value == 'Source (file and page)' and str(ws.cell(2,1).value or '').startswith('Amounts in ') and not any(isinstance(value,str) and value.startswith('=') for value in old_values.values())
        first=last if move_source else last+1
        destination_source=first+len(new_periods) if move_source or not source_col else source_col
        if move_source:
            for r in range(h,ws.max_row+1):
                src=ws.cell(r,source_col); dst=ws.cell(r,destination_source,src.value)
                dst._style=copy(src._style)
                changes[(ws.title,r,source_col)] = None
                changes[(ws.title,r,destination_source)] = src.value
                src.value=None
            ws.column_dimensions[get_column_letter(destination_source)].width=52
        if not source_col:
            ws.cell(h,destination_source,'Source (file and page)')
            ws.column_dimensions[get_column_letter(destination_source)].width=52
        destinations={c:first+i for i,c in enumerate(new_periods)}
        for c,d in destinations.items():
            cell=ws.cell(h,d,new_periods[c]); copy_cell_style(source_ws.cell(new_h,c),cell)
            ws.column_dimensions[get_column_letter(d)].width=19
            changes[(ws.title,h,d)]=cell.value
        claimed=set()
        for nr,section,key,heading in new_rows:
            if heading:
                continue
            matching=[r for r,s,k,head in old_rows if not head and k==key and r not in claimed]
            exact=[r for r,s,k,head in old_rows if not head and k==key and s==section and r not in claimed]
            if len(exact)==1:
                matching=exact
            if len(matching)>1:
                raise LookupError(f"Ambiguous repeated line item '{source_ws.cell(nr,new_label).value}' in '{ws.title}'.")
            if matching:
                dest=matching[0]; claimed.add(dest)
            else:
                # Never silently map an unfamiliar label to an unrelated historical row.
                dest=ws.max_row+1
                copy_cell_style(source_ws.cell(nr,new_label),ws.cell(dest,label_col,source_ws.cell(nr,new_label).value))
                ws.row_dimensions[dest].height=source_ws.row_dimensions[nr].height
            for c,d in destinations.items():
                src=source_ws.cell(nr,c)
                if src.value is None:
                    continue
                value=src.value
                evidence=source_by_cell.get(f'{source_ws.title}!{src.coordinate}')
                if evidence and isinstance(value,(int,float,Decimal)) and currencies(evidence[7]) and 'per share' not in evidence[7]:
                    value=Decimal(str(evidence[9]))/old_factor
                dst=ws.cell(dest,d,value); copy_cell_style(src,dst)
                if isinstance(value,Decimal):
                    digits=max(0,-value.as_tuple().exponent)
                    fmt='#,##0'+('.'+'0'*digits if digits else '')
                    dst.number_format=f'{fmt};({fmt});"-"'
                changes[(ws.title,dest,d)]=value
                mapped[f'{source_ws.title}!{src.coordinate}']=(ws.title,dst.coordinate,value)
            cite=source_ws.cell(nr,new_source).value
            if cite:
                dst=ws.cell(dest,destination_source)
                addition=f"{', '.join(new_periods.values())}: {cite}"
                dst.value='\n'.join(filter(None,[str(dst.value) if dst.value else '',addition]))
                dst.alignment=Alignment(vertical='center',wrap_text=True)
                ws.row_dimensions[dest].height=max(ws.row_dimensions[dest].height or 17,14*len(dst.value.splitlines()))
                changes[(ws.title,dest,destination_source)]=dst.value
    # Append the new audit records, with real cell references in the updated
    # workbook. Original audit tabs with incompatible headers are preserved.
    for name,headers in [('Source Cells',SOURCE_HEADERS),('Checks',CHECK_HEADERS)]:
        src=incoming[name]
        existing_name=name
        if name in book.sheetnames and [c.value for c in book[name][3]][:len(headers)]!=headers:
            i=2
            while f'{name} {i}' in book.sheetnames: i+=1
            existing_name=f'{name} {i}'
        ws=book[existing_name] if existing_name in book.sheetnames else sheet(book,existing_name,src['A2'].value,headers,[src.column_dimensions[get_column_letter(c)].width for c in range(1,len(headers)+1)])
        for record in src.iter_rows(min_row=4,values_only=True):
            row=list(record)
            if name=='Source Cells':
                if row[14] not in mapped:
                    raise LookupError(f"No safe destination for source figure {row[14]}.")
                tab,cell,value=mapped[row[14]]
                row[10]=value; row[14]=f'{tab}!{cell}'
            write_row(ws,row,height=27)
            for c,value in enumerate(row,1):
                changes[(ws.title,ws.max_row,c)]=value
    if digest(existing)!=checksum:
        raise LookupError("The original workbook changed during processing. Retry with a stable copy.")
    expected=[(*key,value) for key,value in {**old_values,**changes}.items()]
    for tab,coord,value in mapped.values():
        cell=book[tab][coord]
        expected.append((tab,cell.row,cell.column,value))
    incoming.close()
    return book,expected
