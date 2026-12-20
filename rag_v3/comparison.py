# Copyright (c) 2026 Vasanth Pragash
"""Source-backed peer comparisons; never let the language model compute ranks."""
import re
from datetime import datetime
from pathlib import Path
from decimal import Decimal
from itertools import product

import pandas as pd

from .lookup import metric_name
from .periods import matches
from .query_plan import period_sort
from .store import digest

RATIOS = {"nim", "roe", "roa", "gnpa", "nnpa", "crar", "pcr", "casa", "lcr", "cet1", "npm",
          "gross margin", "operating margin", "ebitda margin", "cost of funds", "cost of deposits", "yield on advances"}
LOWER_BETTER = {"gnpa", "nnpa", "cost of funds", "cost of deposits"}


def recover_split_date_ratios(docs, data, metrics):
    """Repair a specific native PDF read-order problem at query time.

    A three-column asset-quality table may print 'Jun 30,' above '2025'.
    The native parser can misread the second line as fiscal-year headings.
    Require all three rows (date, year and percentage) to align uniquely in
    the original fixed-width page text. No LLM or guessed quarter is involved.
    """
    if not set(metrics) & {"gnpa", "nnpa"}:
        return data
    recovered, replacements, checked = [], set(), set()
    for page in docs:
        lines = page["body"].splitlines()
        for idx, line in enumerate(lines[:-1]):
            dates = list(re.finditer(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),", line, re.I))
            years = list(re.finditer(r"\b20\d{2}\b", lines[idx+1]))
            if len(dates) < 2 or len(dates) != len(years) or len(set(y.group() for y in years)) == len(years):
                continue
            if any(abs(d.start()-y.start()) > 6 for d,y in zip(dates,years)):
                continue
            try:
                stamps = [datetime.strptime(f"{d[1]} {d[2]} {y.group()}", "%b %d %Y").date().isoformat()
                          for d,y in zip(dates,years)]
            except ValueError:
                continue
            if len(set(stamps)) != len(stamps):
                continue
            for row in lines[idx+2:idx+12]:
                # Do not accept balances, movements, combined series or arbitrary labels.
                label = re.match(r"^\s*((?:Gross|Net) NPA ratio)\s*\d*\s+", row, re.I)
                if not label or metric_name(label[1]) not in metrics:
                    continue
                numbers = list(re.finditer(r"(?<![\d.])\d{1,2}(?:\.\d+)?%", row[label.end():]))
                if len(numbers) != len(dates) or any(abs(label.end()+n.end()-d.end()) > 8 for n,d in zip(numbers,dates)):
                    continue
                if page["path"] not in checked:
                    if digest(Path(page["path"])) != page["digest"]:
                        raise ValueError(f"Source changed. Re-ingest {page['source']}.")
                    checked.add(page["path"])
                replacements.add((page["company"],page["source"],page["page"],metric_name(label[1])))
                for stamp,n in zip(stamps,numbers):
                    value = Decimal(n.group().rstrip("%"))
                    recovered.append(dict(company=page["company"],source=page["source"],page=page["page"],
                                          location=page["location"],label=label[1],period=stamp,heading=stamp,
                                          raw=n.group(),reported=value,base=value/100,unit="%",scope="",kind="actual",
                                          status="source text verified; split date header",section="",source_quote=row.strip()))
    if recovered:
        if not data.empty:
            data = data[[ (r.company,r.source,r.page,metric_name(r.label)) not in replacements for r in data.itertuples() ]]
        data = pd.concat([data,pd.DataFrame(recovered)],ignore_index=True)
    return data


def actual_period(row, wanted, fiscal_end):
    actual = row["period"] or ""
    if actual == wanted:
        return True
    # A naked closing date does not identify the duration of a flow or
    # average ratio. Only snapshot measures can use a fiscal closing date.
    snapshots = {"gnpa","nnpa","deposits","advances","borrowings","investments","fixed assets","capital","rwa","crar","cet1","casa","lcr","pcr"}
    if matches(actual,wanted,fiscal_end) and (metric_name(row["label"]) in snapshots or row.get("statement")=="balance_sheet"):
        return True
    # Point-in-time asset quality can be compared at quarter-end. A Q4 flow or
    # ratio must not be substituted for a FY figure, or vice versa.
    date = re.fullmatch(r"(\d{4})-(\d{2})(?:-\d{2})?", actual)
    if date and re.fullmatch(r"FY\d{4}", wanted) and metric_name(row["label"]) in {"gnpa", "nnpa"}:
        return int(date[1]) == int(wanted[2:]) and int(date[2]) == fiscal_end
    q = re.fullmatch(r"Q([1-4]) FY(\d{4})", wanted)
    if date and q:
        y, month = map(int, date.groups())
        fy = y + int(month > fiscal_end)
        offset = (month-fiscal_end) % 12 or 12
        heading = str(row.get("heading", "")) + " " + str(row.get("section", ""))
        return (offset == 3*int(q[1]) and fy == int(q[2]) and
                (metric_name(row["label"]) in {"gnpa", "nnpa"} or re.search(r"quarter|three months", heading, re.I)))
    return False


def display_value(row, ratio=False):
    base = row.get("base")
    if pd.isna(base):
        return None
    if ratio:
        return f"{base * Decimal(100):f}%"
    return f"{row['reported']:f} {row['unit']}"


def citation(row):
    return f"[{row['company']} | {row['source']} | {row['location']}]"


def comparison_periods(plan, rows, fiscal_ends):
    if plan.periods:
        return plan.periods
    observed = {r["period"] for r in rows if r["period"] and period_sort(r["period"])
                and re.fullmatch(r"(?:(?:Q[1-4]|H[12]|9M) )?FY\d{4}",r["period"])}
    # A point-in-time NPA ratio is a quarter-end observation even when the
    # source gives only its calendar date. This is not valid for NIM or ROE.
    if set(plan.metrics) <= {"gnpa","nnpa"}:
        for row in rows:
            date = re.fullmatch(r"(\d{4})-(\d{2})(?:-\d{2})?",row["period"] or "")
            if date:
                y,m = map(int,date.groups())
                end = fiscal_ends[row["company"]]
                offset = (m-end)%12 or 12
                fy = y+int(m>end)
                if offset%3==0: observed.add(f"Q{offset//3} FY{fy}")
                if m==end: observed.add(f"FY{fy}")
    observations = sorted(observed,
                          key=lambda p:(period_sort(p),p.startswith("Q"),p), reverse=True)
    if re.search(r"\b(?:quarterly|quarter|quarters|qoq)\b", plan.question, re.I):
        observations = [p for p in observations if p.startswith("Q")]
    elif re.search(r"\b(?:annual|yearly|fiscal years|years|yoy)\b", plan.question, re.I):
        observations = [p for p in observations if p.startswith("FY")]
    if not observations:
        return ["Unresolved period"]
    relative = re.search(r"\b(?:last|past|most recent)\s+(\d+)\s+(quarters?|(?:fiscal )?years?)\b",plan.question,re.I)
    if relative:
        quarter = relative[2].startswith("quarter")
        observations = [p for p in observations if p.startswith("Q" if quarter else "FY")]
        if not observations:
            return ["Unresolved period"]
    # A request without a date compares the latest common available period, not
    # each bank's individually latest filing. Explicit periods never get dropped.
    common = []
    for p in observations:
        if all(any(r["company"] == c and metric_name(r["label"]) == m and not pd.isna(r["base"])
                   and (m not in RATIOS or r["unit"] in {"%", "bps"})
                   and actual_period(r, p, fiscal_ends[c]) for r in rows)
               for c,m in product(plan.companies, plan.metrics)):
            common.append(p)
            if relative or plan.latest or not re.search(r"\b(trend|history|over time|across periods)\b", plan.question, re.I):
                break
    if relative:
        latest = (common or observations)[0]
        count = int(relative[1])
        if count < 1:
            raise ValueError("Relative period count must be positive.")
        if quarter:
            end = int(latest[-4:])*4+int(latest[1])-1
            return [f"Q{i%4+1} FY{i//4}" for i in range(end-count+1,end+1)]
        end = int(latest[-4:])
        return [f"FY{y}" for y in range(end-count+1,end+1)]
    return common or observations[:1]


def text_field(row, key, default=""):
    value = row.get(key,default)
    return default if pd.isna(value) or not value else str(value)


def base_unit(unit):
    """Scale is already reflected in base, but per-share units are distinct."""
    if "per share" in unit:
        return unit
    return unit.split()[0] if unit else ""


def requested_basis(question):
    if re.search(r"\bunadjusted\b|\bincluding (?:the )?(?:one[- ]offs?|exceptional items)",question,re.I):
        return "unadjusted"
    if re.search(r"\badjusted\b|\bexcluding (?:the )?(?:one[- ]offs?|exceptional items)",question,re.I):
        return "adjusted"
    return ""


def compare(plan, data, fiscal_ends, requested_periods=None):
    rows = data.to_dict("records") if not data.empty else []
    periods = requested_periods or comparison_periods(plan, rows, fiscal_ends)
    basis_request = requested_basis(plan.question)
    result = []
    for p, metric, company in product(periods, plan.metrics, plan.companies):
        ratio = metric in RATIOS and not (metric in {"gnpa", "nnpa"} and re.search(r"\b(?:npa|gnpa|nnpa)\s+(?:amount|balance|quantum)\b", plan.question, re.I))
        candidates = [r for r in rows if r["company"] == company and metric_name(r["label"]) == metric
                      and actual_period(r, p, fiscal_ends[company])
                      and r.get("kind", "actual") in {"actual", "historical"}
                      and (not plan.scope or r["scope"] == plan.scope)]
        parsed = [r for r in candidates if not pd.isna(r["base"]) and
                  (not ratio or r["unit"] in {"%", "bps"}) and
                  (not basis_request or text_field(r,"basis")==basis_request) and
                  (not ratio or metric not in {"gnpa","nnpa"} or 0 <= r["base"] <= 1)]
        # Report independent scope explicitly; prefer standalone for banks when
        # both scopes are present, without pretending unspecified is standalone.
        if not plan.scope and any(r["scope"] == "standalone" for r in parsed):
            parsed = [r for r in parsed if r["scope"] == "standalone"]
        elif not plan.scope and any(r["scope"] == "consolidated" for r in parsed):
            parsed = [r for r in parsed if r["scope"] == "consolidated"]
        values = {(r["base"], "%" if ratio else base_unit(str(r["unit"]))) for r in parsed}
        # Different restatements and definitions are not averaged or selected by value.
        status = "missing"
        value = None
        selected = None
        if len(values) == 1:
            selected = sorted(parsed, key=lambda r: (r["period"] != p, not bool(text_field(r,"qualification")),
                                                  r["source"], r["page"]))[0]
            value = selected["base"]
            status = selected["status"] if selected["status"].startswith("source text verified") else "parsed; check source"
            if text_field(selected,"recovery_source")=="cached layout":
                status = "source layout recovered; check source"
        elif parsed:
            status = "conflicting parsed values; not ranked"
        elif candidates:
            status = "review only; requested unit, scope, basis or period not verified; not ranked"
        # Retain all differing source candidates, not just a preferred value.
        evidence = list(dict.fromkeys(f"{r['raw']} {r['unit']} ({r['scope'] or 'scope not stated'}; {r['status']}; "
                                      f"{text_field(r,'basis','unspecified')}{'; '+text_field(r,'qualification') if text_field(r,'qualification') else ''}) {citation(r)}"
                                      for r in (parsed if parsed else candidates)))
        result.append(dict(company=company, metric=metric.upper(), period=p,
                           value=display_value(selected, ratio) if selected else None,
                           base=value, unit=("%" if ratio else base_unit(selected["unit"])) if selected else "",
                           scope=selected["scope"] or "unspecified" if selected else "",
                           basis=text_field(selected,"basis","unspecified") if selected else "",
                           qualification=text_field(selected,"qualification") if selected else "",
                           source_quote=text_field(selected,"source_quote") if selected else "",
                           status=status, rank=None, source=citation(selected) if selected else "",
                           candidates="; ".join(evidence)))
    frame = pd.DataFrame(result)
    for _, group in frame.groupby(["metric", "period"], sort=False):
        valid = group[group.base.notna()]
        if len(valid) < 2 or len(set(valid.unit)) != 1:
            continue
        scopes = set(valid.scope)
        if "standalone" in scopes and "consolidated" in scopes:
            frame.loc[valid.index, "status"] += "; incompatible scope, no rank"
            continue
        bases = set(valid.basis)
        if {"adjusted","unadjusted"} <= bases:
            frame.loc[valid.index,"status"] += "; incompatible adjustment basis, no rank"
            continue
        ascending = group.metric.iloc[0].lower() in LOWER_BETTER
        for idx, row in valid.iterrows():
            # Competition ranking: ties share rank and the next rank is skipped.
            rank = 1 + sum((v < row.base if ascending else v > row.base) for v in valid.base)
            frame.at[idx, "rank"] = rank
            if "unspecified" in scopes:
                frame.at[idx, "status"] += "; provisional rank (scope unconfirmed)"
            if "unspecified" in bases and len(bases)>1:
                frame.at[idx,"status"] += "; provisional rank (adjustment basis unconfirmed)"
            if len(valid) < len(group):
                frame.at[idx, "status"] += "; partial peer coverage"
    frame.attrs["periods"] = periods
    return frame


def comparison_markdown(frame, plan):
    def cell(v):
        return str(v if not pd.isna(v) else "—").replace("|", "\\|").replace("\n", " ")
    lines = ["### Reported metric comparison", "Companies: " + ", ".join(plan.companies),
             "Higher NIM/ROE/ROA and lower NPA ratios rank better. Each metric/period is ranked separately; no arbitrary overall weighting. "
             "Ranks use parsed historical figures only. Scope-unconfirmed and incomplete rankings are provisional.", "",
             "| Period | Metric | Company | Value | Rank | Scope | Basis / qualification | Status | Source |",
             "|---|---|---|---:|---:|---|---|---|---|"]
    for row in frame.itertuples():
        basis = "; ".join(filter(None,(row.basis,row.qualification)))
        lines.append("| " + " | ".join(map(cell, (row.period,row.metric,row.company,row.value,row.rank,row.scope,basis,row.status,row.source))) + " |")
    verified = frame[frame.base.notna() & frame.source_quote.ne("")]
    if not verified.empty:
        lines.extend(["", "### Source passages used to verify recovered values"])
        for row in verified.itertuples():
            lines.append(f"- {row.company}, {row.metric}, {row.period}: {row.source_quote} {row.source}")
    unresolved = frame[frame.base.isna() & frame.candidates.ne("")]
    if not unresolved.empty:
        lines.extend(["", "### Candidates requiring original-page review (not ranked)"])
        for row in unresolved.itertuples():
            lines.append(f"- {row.company}, {row.metric}, {row.period}: {row.candidates}")
    return "\n".join(lines)
