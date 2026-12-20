# Copyright (c) 2026 Vasanth Pragash
"""Look up facts without asking a language model to retype or scale them."""
import json
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd

from .cached_layout import recovered_pages
from .layout import qualification
from .periods import matches
from .store import DATABASE, as_list, digest, pages as read_pages

STATEMENTS = {
    "balance_sheet": ("balance sheet", "statement of financial position"),
    "income_statement": ("income statement", "profit and loss", "profit loss", "p l"),
    "cash_flow": ("cash flow", "cashflow", "statement of cash flows"),
}
# Only use synonyms for the same measure. For example, cost of deposits
# must never satisfy a request for cost of funds.
ALIASES = {
    "nim": ("net interest margin", "net interest margins"),
    "nii": ("net interest income",),
    "roe": ("return on equity", "standalone return on equity", "consolidated return on equity", "return on average equity"),
    "roa": ("return on assets", "return on asset", "return on average assets"),
    "eps": ("earnings per share", "basic earnings per share", "diluted earnings per share"),
    "net profit": ("pat", "profit after tax", "profit for the year", "profit for the period"),
    "capital": ("share capital", "paid up capital"),
    "cost of funds": ("cost of fund",),
    "cost of deposits": ("cost of deposit",),
    "gnpa": ("gross npa", "gross npa ratio", "gnpa ratio", "gross non performing assets", "gross non performing asset ratio", "gross non performing assets ratio"),
    "nnpa": ("net npa", "net npa ratio", "nnpa ratio", "net non performing assets", "net non performing asset ratio", "net non performing assets ratio"),
    "crar": ("capital adequacy ratio", "car"), "pcr": ("provision coverage ratio",),
    "rwa": ("risk weighted assets",), "operating profit": ("ppop",),
    "deposits": ("total deposits",), "advances": ("total advances", "credit"), "interest earned": (),
    "other income": (), "total income": (), "operating expenses": ("opex",),
    "yield on advances": (), "borrowings": (), "investments": (), "fixed assets": (),
    "revenue": ("sales", "net sales", "income from operations", "topline"), "ebitda": (), "dividend paid": (), "net income": (),
    "pbt": ("profit before tax",), "npm": ("net profit margin",),
    "casa": ("casa ratio", "current account savings account"),
    "lcr": ("liquidity coverage ratio",), "cet1": ("common equity tier 1",),
    "fcf": ("free cash flow",), "gross margin": ("gross profit margin",),
    "operating margin": ("ebit margin",), "ebitda margin": (),
    "cash flow from operations": ("operating cash flow", "cash from operating activities", "cfo"),
    "capex": ("capital expenditure", "purchase of fixed assets"),
}


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def metric_name(label):
    name = normalize(label)
    name = re.sub(r" (?:in )?(?:(?:rs|inr|usd) )?(?:crores?|cr|lakhs?|mn|millions?|thousands?|percent|rs|inr|usd|bps)$", "", name)
    # Preserve adjusted/unadjusted and restated as metadata; only normalize
    # an explicit basis prefix when the remaining name is a recognized metric.
    base = re.sub(r"^(?:adjusted|unadjusted|normalized|normalised|restated) ","",name)
    if any(base==key or base in names for key,names in ALIASES.items()):
        name = base
    return next((key for key, names in ALIASES.items() if name in names), name)


def requested(question):
    """Parse common spreadsheet requests. Custom labels go in metrics=[...]."""
    q = normalize(question)
    def mentioned(names):
        return [key for key, aliases in names.items()
                if any(f" {term} " in f" {q} " for term in (key, *aliases))]
    kinds = mentioned(STATEMENTS)
    if re.search(r"\b(?:all (?:three|3)|financial) statements?\b", q):
        kinds = list(STATEMENTS)
    regex = r"\b(?:(?:Q[1-4]|H[12]|9M)\s*[- ]?\s*(?:FY)?\s*'?\d{2,4}|FY\s*'?\d{2,4}(?:\s*[-/]\s*\d{2,4})?|\d{1,2}[./-]\d{1,2}[./-]\d{4}|20\d{2}\s*[-/]\s*(?:20)?\d{2}|20\d{2})\b"
    dates = re.findall(regex, question, re.I)
    scopes = [s for s in ("consolidated", "standalone") if s in q]
    scope = scopes[0] if len(scopes)==1 else None
    quoted = re.findall(r'"([^"]+)"', question)
    # Prefer the longest overlapping metric name, e.g. net profit margin
    # is not a request for both net profit and its margin.
    spans = []
    for key, aliases in ALIASES.items():
        for alias in (key, *aliases):
            spans.extend((m.start(),m.end(),key) for m in re.finditer(r"(?<!\w)"+re.escape(alias)+r"(?!\w)",q))
    selected = []
    occupied = set()
    for start,end,key in sorted(spans,key=lambda s:(s[0]-s[1],s[0])):
        if not occupied.intersection(range(start,end)):
            selected.append((start,key))
            occupied.update(range(start,end))
    metrics = list(dict.fromkeys(key for _,key in sorted(selected)))
    if kinds == ["cash_flow"] and "cash flow from operations" in metrics and not re.search(r"cash flow statement|statement of cash flows",q):
        kinds = []
    return dict(statements=kinds, metrics=[] if kinds else quoted or metrics,
                periods=dates, scope=scope, annual_only="annual report" in q)


def withhold_review_values(cell):
    """Retain raw evidence, never expose review candidates as numeric inputs.

    Apply at read time as well as ingestion so older cached model readings
    cannot bypass this rule. A native parsed value is still not human-audited.
    """
    if (cell.get("status") != "parsed" or cell.get("origin") == "semantic"
            or cell.get("kind", "actual") not in {"actual", "historical"}):
        for field in ("reported", "multiplier", "base"):
            cell[field] = None
    return cell


def review_conflicts(records):
    """Withhold native amounts if a same-page interpretation disagrees.

    Match exact scope, section, period and unit. Do not treat different report
    editions or distinct tables as a single financial observation.
    """
    def key(row):
        return (metric_name(row["label"]), row.get("period"), row.get("unit"),
                row.get("scope", ""), normalize(row.get("section", "")))

    readings = {}
    for row in records:
        if row.get("origin") == "semantic" and row.get("reported") is not None:
            if row.get("kind") in {"actual", "historical"} and row.get("period"):
                readings.setdefault(key(row), set()).add(Decimal(row["reported"]))
    for row in records:
        if row.get("status") == "parsed" and row.get("reported") is not None:
            if readings.get(key(row), set()) - {Decimal(row["reported"])}:
                row["status"] = "conflicting readings; source review required"
        # An explicit forecast column is not a reported historical amount.
        heading = row.get("heading", "")
        if re.search(r"\b(?:forecast|estimat(?:e|ed)|project(?:ed|ion)|guidance|target|budget|pro forma)\b|\bFY\s*\d{2,4}[EF]\b", heading, re.I):
            row["kind"] = "forecast"
            row["status"] = "forecast; source review required"
    return records


def lookup(company="KVB", *, metrics=None, statements=None, periods=None, files=None,
           pages=None, scope=None, db=DATABASE, annual_only=False, include_nonactual=False,
           documents=None):
    """Preserve all candidates and source references, including restatements."""
    wanted = {metric_name(m) for m in as_list(metrics)}
    kinds = {normalize(s).replace(" ", "_") for s in as_list(statements)}
    if not kinds and not wanted:
        raise ValueError("Specify statements or metrics. Custom metrics use exact row labels.")
    rows = []
    checked = set()
    coverage = {}
    selected = read_pages(company, files=files, pages=pages, db=db) if documents is None else documents
    for page,records in recovered_pages(selected,db=db,wanted=wanted,kinds=kinds,
                                         metric_name=metric_name,normalize=normalize,aliases=ALIASES):
        if documents is not None and ((as_list(company) and page["company"] not in as_list(company))
                                      or (as_list(files) and page["source"] not in as_list(files))
                                      or (as_list(pages) and page["page"] not in as_list(pages))):
            continue
        if annual_only and "annual" not in page["source"].lower():
            continue
        # Track coverage of the entire selected source, not just matching rows.
        key = (page["company"], page["source"])
        counts = coverage.setdefault(key, dict(pages=0, complete=0, failed=0, pending=0))
        counts["pages"] += 1
        status = page.get("semantic_status")
        counts["complete" if status == "native" else status if status in {"complete", "failed"} else "pending"] += 1
        for cell in review_conflicts(records):
            cell.setdefault("unit_source", "legacy")
            cell.setdefault("kind", "actual")
            cell.setdefault("source_quote", "")
            cell.setdefault("extraction_model", "")
            cell.setdefault("basis",qualification(cell.get("label","")))
            cell.setdefault("qualification","")
            cell.setdefault("recovery_source","")
            if not include_nonactual and cell["kind"] not in {"actual", "historical"}:
                continue
            if kinds and cell["statement"] not in kinds:
                continue
            if scope and cell["scope"] != scope:
                continue
            if periods and not any(matches(cell["period"], p, page["fiscal_end"]) for p in as_list(periods)):
                continue
            if wanted and metric_name(cell["label"]) not in wanted:
                continue
            # A file may have been replaced since the last notebook run.
            if page["path"] not in checked:
                if digest(Path(page["path"])) != page["digest"]:
                    raise ValueError(f"Re-ingest changed source: {page['source']}")
                checked.add(page["path"])
            cell = withhold_review_values(cell)
            for key in ("reported", "multiplier", "base"):
                if cell[key] is not None:
                    cell[key] = Decimal(cell[key])
            source = {k: page[k] for k in ("company", "source", "page", "location", "digest")}
            rows.append({**source, **cell})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise LookupError("No matching cells. Check the file, header and period, or inspect the page with vision.")
    # Missing labels must be visible even if the other requested metrics exist.
    found = set(frame.label.map(metric_name))
    missing = (wanted - found) | (kinds - set(frame.statement))
    missing.update(set(as_list(company)) - set(frame.company))
    frame.attrs["missing"] = sorted(missing)
    frame.attrs["coverage"] = [dict(company=key[0], source=key[1], **counts)
                               for key, counts in coverage.items()]
    return frame
