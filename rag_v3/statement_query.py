# Copyright (c) 2026 Vasanth Pragash
"""Query-time native recovery of two-page financial statement spreads."""
import json
import re
from pathlib import Path

import fitz

from .layout import pdf_rows, extract, line_text, statement_title
from .store import digest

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
