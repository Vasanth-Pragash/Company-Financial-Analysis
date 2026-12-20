# Copyright (c) 2026 Vasanth Pragash
"""Natural-language query planning over the actual indexed company catalog."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .lookup import ALIASES, metric_name, normalize, requested
from .metrics import discover_metrics, metric_rule
from .periods import period, year
from .store import DATABASE, as_list, connect

# These aliases repair common ticker/name differences and historical filename typos.
# New companies are discovered from the index and filename prefixes automatically.
KNOWN_NAMES = {
    "KVB": ("Karur Vysya Bank", "Karur Vysya", "KYB"),
    "CUB": ("City Union Bank", "City Union"),
    "ICICIBANK": ("ICICI Bank",),
    "AUROPHARMA": ("Aurobindo Pharma", "Aurobindo Pharmaceutical", "Aurobindo"),
    "ICICI_Lombard": ("ICICI Lombard",),
}
TYPES = {
    "annual report": r"annual report|annual filing",
    "presentation": r"presentation|investor deck|earnings deck",
    "transcript": r"transcript|earnings call|conference call|concall|management commentary",
    "results": r"financial results|quarterly results|unaudited results",
}


def contains(text, phrase):
    return bool(normalize(phrase)) and f" {normalize(phrase)} " in f" {normalize(text)} "


def file_type(source):
    name = normalize(source)
    return next((kind for kind, pattern in TYPES.items() if re.search(pattern, name)), "document")


def catalog(db=DATABASE):
    if not Path(db).is_file():
        raise FileNotFoundError("No existing index. Run ingestion first.")
    con = connect(db)
    try:
        rows = [dict(row) for row in con.execute("SELECT company,source,fiscal_end FROM files ORDER BY company,source")]
    finally:
        con.close()
    if not rows:
        raise LookupError("No indexed reports. Run ingestion first.")
    entries = {}
    for row in rows:
        company = row["company"]
        entry = entries.setdefault(company, {"aliases": {company, *KNOWN_NAMES.get(company, ())}, "files": []})
        entry["files"].append(row["source"])
        prefix = re.split(r"\b(?:annual|investor|earnings|quarterly|financial|Q[1-4]|FY\s*\d|20\d{2})\b",
                          Path(row["source"]).stem, maxsplit=1, flags=re.I)[0].strip(" _-")
        if prefix and len(prefix) <= 80 and file_type(row["source"]) != "document":
            entry["aliases"].add(prefix)
    return entries


def query_periods(question):
    """Expand explicit fiscal/quarter ranges, not a single annual-report label 2024-25."""
    q = question.replace("–", "-").replace("—", "-")
    found = []
    def add(value):
        if value and value not in found:
            found.append(value)
    def quarters(first, last):
        for i in range(first, last + 1):
            add(f"Q{i % 4 + 1} FY{i // 4}")
    # Q1 FY24 to Q4 FY25 and Q1-Q4 FY25 (including the user's Q1-Q4 2020 phrasing).
    pattern = r"\bQ([1-4])\s*(?:FY\s*)?'?(\d{2,4})\s*(?:to|through|till|-)\s*Q([1-4])\s*(?:FY\s*)?'?(\d{2,4})\b"
    short = r"\bQ([1-4])\s*(?:to|through|till|-)\s*Q([1-4])\s*(?:of\s+)?(?:FY\s*)?'?(\d{2,4})\b"
    ranges = []
    for m in re.finditer(pattern, q, re.I):
        a, y, b, z = m.groups(); quarters(year(y)*4+int(a)-1, year(z)*4+int(b)-1); ranges.append(m.span())
    for m in re.finditer(short, q, re.I):
        a, b, y = m.groups(); quarters(year(y)*4+int(a)-1, year(y)*4+int(b)-1); ranges.append(m.span())
    fiscal_range = r"\bFY\s*'?(\d{2,4})\s*(?:to|through|till|-|/)\s*FY\s*'?(\d{2,4})\b"
    for m in re.finditer(fiscal_range, q, re.I):
        a, b = map(year, m.groups())
        for y in range(a, b+1): add(f"FY{y}")
        ranges.append(m.span())
    plain_range = r"\b(20\d{2})\s*(?:to|through|till)\s*(20\d{2})\b"
    for m in re.finditer(plain_range, q, re.I):
        a, b = map(int, m.groups())
        for y in range(a, b+1): add(f"FY{y}")
        ranges.append(m.span())
    for m in re.finditer(r"\b(20\d{2})\s*-\s*(20\d{2})\b", q):
        a,b = map(int,m.groups())
        if b-a > 1:
            for y in range(a,b+1): add(f"FY{y}")
            ranges.append(m.span())
    for m in re.finditer(r"\b(Q[1-4](?:\s*(?:,|and|&)\s*Q[1-4])+)[ ]*(?:FY\s*)?'?(\d{2,4})\b",q,re.I):
        for quarter in re.findall(r"Q[1-4]",m[1],re.I): add(f"{quarter.upper()} FY{year(m[2])}")
        ranges.append(m.span())
    # FY24 and FY26 is a list, not an interval.
    for start, end in sorted(ranges, reverse=True): q = q[:start] + " "*(end-start) + q[end:]
    for value in requested(q)["periods"]:
        add(period(value, fiscal_end=3) or value)
    if re.search(r"\b(?:quarterly|quarters|qoq|quarter by quarter)\b", question, re.I):
        expanded = []
        for value in found:
            expanded.extend([f"Q{i} {value}" for i in range(1,5)] if re.fullmatch(r"FY\d{4}", value) else [value])
        found = list(dict.fromkeys(expanded))
    return found


def period_sort(value, fiscal_end=3):
    match = re.fullmatch(r"(?:(Q[1-4]|H[12]|9M) )?FY(\d{4})", value)
    if match:
        part, y = match.groups()
        # Fiscal year ending March 2026: Q1 ends June 2025, not March 2026.
        offset = int(part[1])*3 if part and part[0]=='Q' else int(part[1])*6 if part and part[0]=='H' else 9 if part=='9M' else 12
        return (int(y)-1)*12 + fiscal_end + offset
    match = re.match(r"(\d{4})-(\d{2})", value)
    return int(match[1])*12+int(match[2]) if match else 0


@dataclass
class QueryPlan:
    question: str
    companies: list[str]
    metrics: list[str]
    periods: list[str]
    statements: list[str]
    scope: str | None
    document_types: list[str]
    files: list[str] | None
    page_numbers: list[int] | None
    latest: bool
    comparison: bool
    narrative: bool
    sub_questions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metric_overrides: dict = field(default_factory=dict)


def plan_question(question, *, company=None, files=None, db=DATABASE, metrics=None,
                  periods=None, statements=None, scope=None, pages=None, annual_only=False,
                  llm=False, model="qwen3:14b", api=None):
    registry = catalog(db)
    parsed = requested(question)
    names = [c for c, entry in registry.items() if any(contains(question, alias) for alias in entry["aliases"])]
    explicit_files = as_list(files) or list(dict.fromkeys(f for entry in registry.values() for f in entry["files"]
                                                        if f.casefold() in question.casefold()))
    if explicit_files:
        owners = [c for c, entry in registry.items() if set(explicit_files) & set(entry["files"])]
        missing = set(explicit_files) - {f for entry in registry.values() for f in entry["files"]}
        if missing: raise LookupError(f"Not indexed: {sorted(missing)}")
        names = [c for c in names if c in owners] or owners
    if company is not None:
        names = []
        for item in as_list(company):
            matches = [c for c, e in registry.items() if any(normalize(item) == normalize(a) for a in e["aliases"])]
            if len(matches) != 1: raise LookupError(f"Unknown or ambiguous company: {item}")
            names.extend(matches)
    comparison = bool(re.search(r"\b(compare|comparison|rank|ranking|peer[s]?|versus|vs|across|benchmark)\b", question, re.I))
    banks = [c for c, e in registry.items() if any(contains(a, "bank") or "bank" in a.casefold() for a in e["aliases"])]
    peer_group = bool(re.search(r"\b(?:all|other|indexed|available|multiple|peer)\s+banks?\b|\b(?:banking peers|banks|its peers)\b", question, re.I))
    inferred_banks = company is None and not explicit_files and not names and not peer_group and banks and any(metric_rule(m).sector=="banking" for m in parsed["metrics"])
    if inferred_banks:
        names = banks.copy()
    if company is None and not explicit_files and len(names)==1 and names[0] in banks and re.search(r"\bpeers\b",question,re.I):
        peer_group = True
    if company is None and not explicit_files and banks and peer_group and (len(names) < 2 or re.search(r"\ball\b", question, re.I)):
        names = list(dict.fromkeys(names + banks))
    detected = list(dict.fromkeys(names))
    notes = []
    if inferred_banks:
        notes.append("Banking metrics without a named company: comparing indexed banks.")
    if not names:
        names = list(registry)
        if not re.search(r"\b(?:all|indexed|available)\s+companies\b",question,re.I):
            notes.append("No unambiguous company name; searching the indexed corpus rather than assuming KVB.")
    doc_types = [kind for kind, pattern in TYPES.items() if re.search(pattern, question, re.I)]
    if annual_only: doc_types = ["annual report"]
    dates = query_periods(question) if periods is None else [period(str(p)) or str(p) for p in as_list(periods)]
    location = re.search(r"\b(?:page|slide)\s+(\d+)\b", question, re.I)
    narrative = bool(re.search(r"\b(why|explain|drivers?|analy[sz]e|summari[sz]e|guidance|outlook|forecast|expectations?|target|thesis|strategy|risks?|impact|affect(?:s|ed|ing)?|caus(?:e|es|ed|ing)|factors?|reasons?)\b", question, re.I))
    if metrics is None and not parsed["statements"] and (not narrative or not parsed["metrics"]):
        discovered = discover_metrics(question,db,names)
        if discovered:
            parsed = requested(question,extra_metrics=discovered)
    requested_metrics = list(dict.fromkeys(metric_name(m) for m in (as_list(metrics) if metrics is not None else parsed["metrics"])))
    plan = QueryPlan(question, names, requested_metrics,
                     dates, as_list(statements) if statements is not None else parsed["statements"], scope or parsed["scope"],
                     doc_types, explicit_files or None, as_list(pages) or ([int(location[1])] if location else None),
                     bool(re.search(r"\b(latest|most recent|newest|current)\b", question, re.I)) and not dates,
                     comparison, narrative, notes=notes)
    # Local decomposition supplements deterministic constraints; it cannot erase requested metrics or dates.
    if llm and (plan.narrative or not plan.metrics and not plan.statements or not detected or inferred_banks):
        try:
            if api is None:
                from .search import client
                api = client(timeout=90)
            aliases = {c: sorted(e["aliases"]) for c, e in registry.items()}
            prompt = ("Plan a financial RAG retrieval, not an answer. Return JSON with companies (exact catalog keys), "
                      "metrics (only explicitly requested metric names), sub_questions (independent focused evidence queries), "
                      "and unknown_companies (explicitly requested but absent names). Do not invent periods or values. "
                      f"Catalog: {json.dumps(aliases)}\nQuestion: {question}")
            response = api.chat(model=model, messages=[{"role":"user","content":prompt}], format="json",
                                options={"temperature":0,"num_predict":1500}, think=False if model.startswith("qwen3:") else None)
            data = json.loads(response["message"]["content"])
            def strings(key):
                value = data.get(key, [])
                return [s.strip() for s in value if isinstance(s,str) and s.strip()] if isinstance(value,list) else []
            selected = [c for c in strings("companies") if c in registry]
            explicit_group = peer_group or bool(re.search(r"\b(?:all|indexed|available)\s+companies\b",question,re.I))
            if (not detected or inferred_banks) and selected and company is None and not explicit_files and not explicit_group:
                plan.companies = selected
                plan.notes = ["Company scope inferred by local query planner: " + ", ".join(selected)]
            # For clearly parsed quantitative requests, do not add unasked metrics
            # that the model may have proposed as research drivers.
            if not plan.metrics and not plan.statements:
                plan.metrics = list(dict.fromkeys(metric_name(m) for m in strings("metrics")))
            plan.sub_questions = list(dict.fromkeys(strings("sub_questions")))
            unknown = strings("unknown_companies")
            if unknown:
                plan.notes.append("Not in the index: " + ", ".join(unknown))
                if (not detected or inferred_banks) and not selected and company is None and not explicit_files:
                    plan.companies = []
        except Exception as error:
            plan.notes.append(f"Local planner unavailable; deterministic planning used ({type(error).__name__}).")
    if not plan.sub_questions:
        plan.sub_questions = [question]
    return plan

