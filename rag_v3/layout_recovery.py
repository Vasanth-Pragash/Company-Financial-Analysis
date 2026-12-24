# Copyright (c) 2026 Vasanth Pragash
"""Recover cached layouts and original statement spreads without changing indexed evidence.

Match the original row, position and printed amount uniquely before replacing a
cached observation. Corrected facts remain query-local."""
import hashlib
import json
import re
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

import fitz

from .layout import Cell, extract, line_text, pdf_rows, statement_title
from .store import digest


LAYOUT_REVISION = hashlib.sha256(Path(__file__).with_name("layout.py").read_bytes()).hexdigest()


def cell_key(record, normalize):
    return (normalize(record.get("label","")),record.get("line"),record.get("column"),
            record.get("header_line"),str(record.get("raw","")))


def relevant(record, wanted, kinds, metric_name):
    return (not wanted or metric_name(record.get("label","")) in wanted) and (
        not kinds or record.get("statement","") in kinds)


def needs_reparse(page, native, wanted, kinds, metric_name, normalize, aliases):
    matching = [cell for cell in native if relevant(cell,wanted,kinds,metric_name)]
    if matching:
        # A prior parser can have recognized some columns but missed others.
        # Re-read relevant old geometry even if the surviving values are valid.
        return (page.get("version", "")[128:192]!=LAYOUT_REVISION or
                any("basis" not in cell or cell.get("base") is None for cell in matching))
    if kinds:
        return statement_title(page.get("heading","")) in kinds
    body = " "+normalize(page.get("body",""))+" "
    # PDF text can attach a superscript footnote to the final word (margin2).
    return any(re.search(r"(?<!\w)"+re.escape(normalize(term))+r"(?:\d{1,2})?(?!\w)",body) for name in wanted
               for term in (name,*aliases.get(name,())) if normalize(term))


def reparse_records(page, records, blob, wanted, kinds, metric_name, normalize):
    if not blob:
        return records
    tables = json.loads(zlib.decompress(blob))
    recovered = []
    for table in tables:
        rows = [[Cell(*cell) for cell in row] for row in table]
        recovered.extend(extract(rows,page["fiscal_end"],page.get("bookmark") or page["location"]))
    # Preserve fields from the original parser/model where no unique layout
    # match can be demonstrated. Model facts are never promoted by this pass.
    counts = Counter(cell_key(cell,normalize) for cell in recovered)
    original = Counter(cell_key(cell,normalize) for cell in records
                       if cell.get("origin") not in {"semantic","vision"} and cell.get("header_line"))
    exact = {cell_key(cell,normalize):cell for cell in recovered if counts[cell_key(cell,normalize)]==1}
    result = []
    seen = set()
    for cell in records:
        key = cell_key(cell,normalize)
        fixed = exact.get(key)
        if (fixed and original[key]==1 and relevant(cell,wanted,kinds,metric_name)
                and cell.get("origin") not in {"semantic","vision"}):
            seen.add(key)
            # Valid native facts stay valid unless the corrected geometry
            # supplies a stronger interpretation or an explicit ambiguity.
            if fixed["status"]=="parsed" or cell["status"]!="parsed":
                cell = {**cell,**fixed,"recovery_source":"cached layout",
                        "original_period":cell.get("period",""),"original_unit":cell.get("unit",""),
                        "original_status":cell.get("status","")}
        result.append(cell)
    # An improved header can reveal a previously unrecognized row/column.
    # Only use a parsed cell unique in the original geometry; do not overwrite
    # existing values of the same source row if its identity was ambiguous.
    for key,cell in exact.items():
        if key not in seen and original[key]==0 and cell["status"]=="parsed" and relevant(cell,wanted,kinds,metric_name):
            result.append({**cell,"recovery_source":"cached layout"})
    return result


def recovered_pages(pages, *, db, wanted, kinds, metric_name, normalize, aliases):
    """Read one cache connection, and decompress only potentially useful pages."""
    connection = None
    try:
        for page in pages:
            records = json.loads(page["facts"])
            # Statement-spread recovery has already created a temporary view.
            # Don't overwrite its independently validated split-page results.
            if page.get("page_id") is not None and "query_original_facts" not in page and Path(db).is_file():
                native = json.loads(page.get("native_facts",page["facts"]))
                if needs_reparse(page,native,wanted,kinds,metric_name,normalize,aliases):
                    if connection is None:
                        connection = sqlite3.connect(db)
                        connection.execute("PRAGMA query_only=ON")
                    row = connection.execute("SELECT layout FROM artifacts WHERE page_id=?",(page["page_id"],)).fetchone()
                    if row:
                        records = reparse_records(page,records,row[0],wanted,kinds,metric_name,normalize)
            yield page,records
    finally:
        if connection is not None:
            connection.close()


# Original PDF statement recovery

OTHER_TITLE = r"(?:notes to (?:standalone|consolidated) financial statements|(?:standalone|consolidated) statement of changes in equity)"


class _Clip:
    """Expose just one physical half to the existing native geometry parser."""
    def __init__(self,page,clip):
        self.page,self.clip=page,clip

    def get_text(self,*args,**kwargs):
        return self.page.get_text(*args,clip=self.clip,**kwargs)


def _split_statements(page,fiscal_end):
    rect=page.rect
    if rect.width < rect.height*1.2:
        return []
    middle=(rect.x0+rect.x1)/2
    halves=[fitz.Rect(rect.x0,rect.y0,middle,rect.y1),fitz.Rect(middle,rect.y0,rect.x1,rect.y1)]
    results=[]
    for half in halves:
        rows=pdf_rows(_Clip(page,half))
        titles=[line_text(row) for row in rows[:10] if statement_title(line_text(row))]
        # Notes/equity statements are distinct neighbouring printed pages. We
        # don't parse them as one of the three primary financial statements.
        if not titles and any(re.match(OTHER_TITLE,line_text(row),re.I) for row in rows[:10]):
            continue
        if len(titles)!=1:
            return []
        kind=statement_title(titles[0])
        facts=[f for f in extract(rows,fiscal_end,titles[0]) if f["statement"]==kind]
        # Both halves must independently contain well-formed dated statement
        # values. Never split a wide single table or guess an absent column.
        if len({f["period"] for f in facts if f["base"] is not None})<2 or sum(f["base"] is not None for f in facts)<6:
            return []
        results.extend(facts)
    return results


def recover_statement_spreads(docs,statements):
    """Create temporary corrected page records; do not update the database."""
    if not statements:
        return docs
    recovered=[]
    checked=set()
    for doc in docs:
        # A query-local spread recovery already separated all primary tables.
        if "query_original_facts" in doc:
            recovered.append(doc)
            continue
        path=Path(doc["path"])
        if path.suffix.lower()!=".pdf":
            recovered.append(doc)
            continue
        # Only consider pages with at least two explicit statement headings
        # near the top; financial statement references in the notes don't qualify.
        head=" ".join(doc["body"].splitlines()[:20])
        titles=re.findall(r"\b(?:standalone|consolidated)\s+(?:balance sheet|statement of profit (?:and|&) loss|cash ?flow statement|statement of cash flows)",head,re.I)
        if len(titles)+len(re.findall(OTHER_TITLE,head,re.I))<2 or not any(statement_title(t) in statements for t in titles):
            recovered.append(doc)
            continue
        if path not in checked:
            if digest(path)!=doc["digest"]:
                raise ValueError(f"Source changed. Re-ingest {path.name}.")
            checked.add(path)
        with fitz.open(path) as pdf:
            facts=_split_statements(pdf[doc["page"]-1],doc["fiscal_end"])
        if not facts:
            recovered.append(doc)
            continue
        kinds={f["statement"] for f in facts}
        # Keep other evidence on that physical page plus original native cells
        # in the index. Only the temporary statement view changes.
        record=dict(doc)
        native=json.loads(doc["facts"])
        # Preserve the exact persisted retrieval input for vector revision
        # checks. The corrected facts exist only in the query-time view.
        record["query_original_facts"]=doc["facts"]
        record["facts"]=json.dumps([f for f in native if f["statement"] not in kinds]+facts,ensure_ascii=False)
        recovered.append(record)
    return recovered
