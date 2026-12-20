# Copyright (c) 2026 Vasanth Pragash
"""Read-only DCF template inspection and evidence staging (V2 bridge)."""
from contextlib import contextmanager
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import range_boundaries
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from .query import answer_question, inspect_retrieval, unique_pages
from .search import document_chunks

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
    values = read_template_range(sheet_name,cell_range,workbook_path,formulas=True)
    return answer_question(f"{question}\nTemplate range {sheet_name}!{cell_range} (context, not reported facts): {values}",**options)
