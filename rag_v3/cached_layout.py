"""Reparse indexed table geometry on demand without modifying the evidence/index.

Only replace a cached native cell when its original row, position and printed
amount can be matched uniquely. Keep original records and model review candidates
otherwise. New geometrically aligned cells remain query-local.
"""
import json
import hashlib
import re
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

from .layout import Cell, extract, statement_title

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
