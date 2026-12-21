# Copyright (c) 2026 Vasanth Pragash
"""Reconcile financial observations, compare metrics and calculate source-backed ratios.

Ratios require compatible dimensions, periods and accounting scopes; never
evaluate user- or model-supplied Python or arithmetic expressions."""
import re
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from itertools import product
from pathlib import Path

import pandas as pd

from .metrics import comparable_unit, compatible_unit, metric_name, metric_rule, unit_kind
from .periods import matches
from .query_plan import period_sort
from .store import digest


def rule_for(plan, metric):
    rule = metric_rule(metric,plan.question,getattr(plan,"metric_overrides",{}))
    if len(plan.metrics)==1:
        direction = re.findall(r"\b(higher|lower)\s+is\s+better\b",plan.question,re.I)
        if len(set(d.lower() for d in direction))==1:
            rule = replace(rule,direction=direction[0].lower())
    return rule


def wants_rank(question):
    return bool(re.search(r"\b(?:rank(?:ing|ed)?|best|worst|highest|lowest|descending|ascending)\b",question,re.I))


def recover_split_date_ratios(docs, data, metrics):
    """Repair a specific native PDF read-order problem at query time.

    A three-column asset-quality table may print 'Jun 30,' above '2025'.
    The native parser can misread the second line as fiscal-year headings.
    Require all three rows (date, year and percentage) to align uniquely in
    the original fixed-width page text. No LLM or guessed quarter is involved.
    """
    snapshots = {m for m in metrics if metric_rule(m).period_kind=="snapshot" and metric_rule(m).unit_kind=="percent"}
    if not snapshots:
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
                label = re.match(r"^\s*(\D+?)\s*\d*\s{2,}(?=\d)", row, re.I)
                if not label or metric_name(label[1]) not in snapshots:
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


def actual_period(row, wanted, fiscal_end, rule=None):
    actual = row["period"] or ""
    if actual == wanted:
        return True
    # A naked closing date does not identify the duration of a flow or
    # average ratio. Only snapshot measures can use a fiscal closing date.
    snapshot = (rule or metric_rule(row["label"])).period_kind=="snapshot" or row.get("statement")=="balance_sheet"
    if matches(actual,wanted,fiscal_end) and snapshot:
        return True
    # Point-in-time asset quality can be compared at quarter-end. A Q4 flow or
    # ratio must not be substituted for a FY figure, or vice versa.
    date = re.fullmatch(r"(\d{4})-(\d{2})(?:-\d{2})?", actual)
    if date and re.fullmatch(r"FY\d{4}", wanted) and snapshot:
        return int(date[1]) == int(wanted[2:]) and int(date[2]) == fiscal_end
    q = re.fullmatch(r"Q([1-4]) FY(\d{4})", wanted)
    if date and q:
        y, month = map(int, date.groups())
        fy = y + int(month > fiscal_end)
        offset = (month-fiscal_end) % 12 or 12
        heading = str(row.get("heading", "")) + " " + str(row.get("section", ""))
        return (offset == 3*int(q[1]) and fy == int(q[2]) and
                (snapshot or re.search(r"quarter|three months", heading, re.I)))
    return False


def decimal_text(value):
    text = f"{value:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def display_value(row, rule):
    base = row.get("base")
    if pd.isna(base):
        return None
    if unit_kind(row["unit"])=="percent":
        value = base * Decimal(100)
        text = decimal_text(Decimal(f"{value:.4f}")) if text_field(row,"recovery_source")=="calculated" else decimal_text(value)
        whole,point,fraction = text.partition(".")
        return whole+"."+fraction.ljust(2,"0")+"%"
    if unit_kind(row["unit"])=="multiple":
        return decimal_text(base)+"x"
    return f"{decimal_text(row['reported'])} {row['unit']}"


def citation(row):
    if text_field(row,"source_refs"):
        return row["source_refs"]
    if text_field(row,"recovery_source")=="calculated":
        return ""
    return f"[{row['company']} | {row['source']} | {row['location']}]"


def comparison_periods(plan, rows, fiscal_ends):
    if plan.periods:
        return plan.periods
    observed = {r["period"] for r in rows if r["period"] and period_sort(r["period"])
                and re.fullmatch(r"(?:(?:Q[1-4]|H[12]|9M) )?FY\d{4}",r["period"])}
    # A point-in-time NPA ratio is a quarter-end observation even when the
    # source gives only its calendar date. This is not valid for NIM or ROE.
    if all(rule_for(plan,m).period_kind=="snapshot" for m in plan.metrics):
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
    groups = defaultdict(list)
    rules = {m:rule_for(plan,m) for m in plan.metrics}
    for row in rows:
        groups[row["company"],metric_name(row["label"])].append(row)
    for p in observations:
        if all(any(not pd.isna(r["base"]) and compatible_unit(rules[m],r["unit"])
                   and actual_period(r, p, fiscal_ends[c],rules[m]) for r in groups[c,m])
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
    groups = defaultdict(list)
    rules = {m:rule_for(plan,m) for m in plan.metrics}
    for row in rows:
        groups[row["company"],metric_name(row["label"])].append(row)
    for p, metric, company in product(periods, plan.metrics, plan.companies):
        rule = rules[metric]
        candidates = [r for r in groups[company,metric] if actual_period(r, p, fiscal_ends[company],rule)
                      and r.get("kind", "actual") in {"actual", "historical"}
                      and (not plan.scope or r["scope"] == plan.scope)]
        parsed = [r for r in candidates if not pd.isna(r["base"]) and
                  compatible_unit(rule,r["unit"]) and
                  (not basis_request or text_field(r,"basis")==basis_request) and
                  (not rule.allow_amount or rule.unit_kind!="percent" or 0 <= r["base"] <= 1)]
        # Report independent scope explicitly; prefer standalone for banks when
        # both scopes are present, without pretending unspecified is standalone.
        if not plan.scope and any(r["scope"] == "standalone" for r in parsed):
            parsed = [r for r in parsed if r["scope"] == "standalone"]
        elif not plan.scope and any(r["scope"] == "consolidated" for r in parsed):
            parsed = [r for r in parsed if r["scope"] == "consolidated"]
        values = {(r["base"], comparable_unit(rule,str(r["unit"]))) for r in parsed}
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
            elif text_field(selected,"recovery_source")=="calculated":
                status = "calculated from reported inputs"
        elif parsed:
            status = "conflicting parsed values; not ranked"
        elif candidates:
            status = "review only; requested unit, scope, basis or period not verified; not ranked"
        # Retain all differing source candidates, not just a preferred value.
        evidence = list(dict.fromkeys(f"{r['raw']} {r['unit']} ({r['scope'] or 'scope not stated'}; {r['status']}; "
                                      f"{text_field(r,'basis','unspecified')}{'; '+text_field(r,'qualification') if text_field(r,'qualification') else ''}) {citation(r)}"
                                      for r in (parsed if parsed else candidates)))
        result.append(dict(company=company, metric=metric.upper(), period=p,
                           value=display_value(selected, rule) if selected else None,
                           base=value, unit=comparable_unit(rule,selected["unit"]) if selected else "",
                           scope=selected["scope"] or "unspecified" if selected else "",
                           basis=text_field(selected,"basis","unspecified") if selected else "",
                           qualification=text_field(selected,"qualification") if selected else "",
                           source_quote=text_field(selected,"source_quote") if selected else "",
                           status=status, rank=None, rank_direction=rule.direction, rank_note="", source=citation(selected) if selected else "",
                           candidates="; ".join(evidence)))
    frame = pd.DataFrame(result)
    for _, group in frame.groupby(["metric", "period"], sort=False):
        valid = group[group.base.notna()]
        if not wants_rank(plan.question) or len(plan.companies)<2:
            continue
        if len(valid) < 2 or len(set(valid.unit)) != 1:
            frame.loc[group.index,"rank_note"] = "Insufficient comparable values or different units."
            continue
        if any(unit_kind(unit)=="unknown" for unit in valid.unit):
            frame.loc[group.index,"rank_note"] = "Unit definition is not comparable; rank withheld."
            continue
        if len({fiscal_ends[c] for c in valid.company})>1 and re.fullmatch(r"(?:(?:Q[1-4]|H[12]|9M) )?FY\d{4}",str(group.period.iloc[0])):
            frame.loc[group.index,"rank_note"] = "Different fiscal year ends; rank withheld."
            continue
        scopes = set(valid.scope)
        if "standalone" in scopes and "consolidated" in scopes:
            frame.loc[valid.index, "status"] += "; incompatible scope, no rank"
            frame.loc[group.index,"rank_note"] = "Standalone and consolidated results are not ranked together."
            continue
        bases = set(valid.basis)
        if {"adjusted","unadjusted"} <= bases:
            frame.loc[valid.index,"status"] += "; incompatible adjustment basis, no rank"
            frame.loc[group.index,"rank_note"] = "Adjusted and unadjusted results are not ranked together."
            continue
        direction = group.rank_direction.iloc[0]
        if direction=="none":
            frame.loc[group.index,"rank_note"] = "Ranking direction unspecified; select higher or lower."
            continue
        ascending = direction=="lower"
        counts = Counter(valid.base)
        ranks, position = {}, 1
        for value in sorted(counts,reverse=not ascending):
            ranks[value] = position
            position += counts[value]
        for idx, row in valid.iterrows():
            # Competition ranking: ties share rank and the next rank is skipped.
            frame.at[idx, "rank"] = ranks[row.base]
            if "unspecified" in scopes:
                frame.at[idx, "status"] += "; provisional rank (scope unconfirmed)"
            if "unspecified" in bases and len(bases)>1:
                frame.at[idx,"status"] += "; provisional rank (adjustment basis unconfirmed)"
            if len(valid) < len(group):
                frame.at[idx, "status"] += "; partial peer coverage"
    frame.attrs["periods"] = periods
    return frame


def comparison_markdown(frame, plan, *, audit=False):
    def cell(v):
        return str(v if not pd.isna(v) else "—").replace("|", "\\|").replace("\n", " ")
    ranked = wants_rank(plan.question) and len(plan.companies)>1
    single = len(plan.companies)==len(plan.metrics)==1
    formula_count = sum(bool(rule_for(plan,metric).formula) for metric in plan.metrics)
    calculated = formula_count==len(plan.metrics)
    value_label = "Calculated value" if calculated else "Value" if formula_count else "Reported value"
    lines = [f"### {plan.companies[0]} - {plan.metrics[0].upper()}" if single else "### Metric comparison" if formula_count else "### Reported metric comparison"]
    if single and len(frame)>1:
        ordered = frame.sort_values("period",key=lambda series:series.map(period_sort))
        first,last = ordered.iloc[0],ordered.iloc[-1]
        if pd.notna(first.base) and pd.notna(last.base) and first.unit==last.unit and first.unit=="%" and not {first.scope,last.scope} >= {"standalone","consolidated"}:
            # Avoid comparing a quarterly endpoint to a full-year average.
            if re.fullmatch(r"Q[1-4] FY\d{4}",first.period) and re.fullmatch(r"Q[1-4] FY\d{4}",last.period):
                change = (last.base-first.base)*Decimal(10000)
                verb = "increased" if change>0 else "decreased" if change<0 else "was unchanged"
                delta = f" by {decimal_text(abs(change))} bps" if change else ""
                lines.extend(["",f"{plan.metrics[0].upper()} {verb}{delta}, from **{first.value}** ({first.period}) to **{last.value}** ({last.period})."])
                if first.basis!=last.basis:
                    lines.append("The figures have different or unspecified adjustment bases; see the qualifications below.")
    fields = [("period","Period")]
    if len(plan.metrics)>1: fields.append(("metric","Metric"))
    if len(plan.companies)>1: fields.append(("company","Company"))
    fields.append(("value",value_label))
    if ranked: fields.append(("rank","Rank"))
    if len({s for s in frame.scope if s and s!="unspecified"})>0: fields.append(("scope","Scope"))
    if frame.qualification.ne("").any() or frame.basis.isin(["adjusted","unadjusted"]).any(): fields.append(("qualification","Qualification"))
    if frame.base.isna().any(): fields.append(("display_status","Coverage"))
    fields.append(("source","Source"))
    lines.extend(["","| "+" | ".join(label for _,label in fields)+" |","|"+"|".join("---:" if name in {"value","rank"} else "---" for name,_ in fields)+"|"])
    for row in frame.itertuples():
        display = row._asdict()
        display["rank"] = int(row.rank) if not pd.isna(row.rank) else None
        display["qualification"] = row.qualification or (row.basis if row.basis not in {"","unspecified"} else "")
        display["display_status"] = ("Calculated" if row.status.startswith("calculated") else "Reported") if not pd.isna(row.base) else "Conflicting disclosures" if "conflict" in row.status else "Not verified"
        lines.append("| " + " | ".join(cell(display.get(name)) for name,_ in fields) + " |")
    if frame.base.isna().any():
        lines.extend(["",f"{int(frame.base.isna().sum())} requested value(s) could not be verified. They are left blank rather than estimated."])
    if ranked:
        directions = [f"{metric}: {'highest' if direction=='higher' else 'lowest'} first" for metric,direction in frame[["metric","rank_direction"]].drop_duplicates().itertuples(index=False) if direction!="none"]
        if directions: lines.extend(["","Ranking: "+"; ".join(directions)+". Each metric and period is ranked independently."])
        if frame.status.str.contains("provisional rank|partial peer coverage").any():
            lines.append("A provisional rank may omit unavailable peers or have unconfirmed scope or adjustment basis.")
        notes = list(dict.fromkeys(note for note in frame.rank_note if note))
        if notes: lines.append(" ".join(notes))
    if audit:
        lines.extend(["",comparison_audit_markdown(frame)])
    return "\n".join(lines)


def comparison_audit_markdown(frame):
    """Keep source-backed diagnostics available, separate from client answers."""
    lines = []
    verified = frame[frame.base.notna() & frame.source_quote.ne("")]
    if not verified.empty:
        lines.extend(["", "### Source passages used to verify recovered values"])
        for row in verified.itertuples():
            lines.append(f"- {row.company}, {row.metric}, {row.period}: {row.source_quote[:1200]} {row.source}")
    unresolved = frame[frame.base.isna() & frame.candidates.ne("")]
    if not unresolved.empty:
        lines.extend(["", "### Candidates requiring original-page review (not ranked)"])
        for row in unresolved.itertuples():
            lines.append(f"- {row.company}, {row.metric}, {row.period}: {row.candidates[:3000]}")
    return "\n".join(lines)


# Explicit source-backed ratio formulas

def formula_inputs(plan):
    inputs, formulas = [], {}
    for name in plan.metrics:
        rule = rule_for(plan,name)
        if not rule.formula:
            inputs.append(name)
            continue
        numerator,denominator = map(metric_name,rule.formula)
        if rule.unit_kind not in {"percent","multiple","ratio"} or name in {numerator,denominator}:
            raise ValueError(f"Custom ratio {name} needs a percentage or multiple unit and distinct input metrics.")
        if any(rule_for(plan,m).formula for m in (numerator,denominator)):
            raise ValueError("Nested custom formulas are not supported; use source-reported input metrics.")
        formulas[name] = (numerator,denominator)
        inputs.extend((numerator,denominator))
    return list(dict.fromkeys(inputs)),formulas


def calculated_rows(plan, resolved, formulas):
    """Produce observations only after resolving both independently cited inputs."""
    indexed = {(row.company,row.metric.lower(),row.period):row for row in resolved.itertuples()}
    rows = []
    for (metric,(numerator,denominator)), company, period in product(formulas.items(),plan.companies,resolved.attrs["periods"]):
        left,right = (indexed.get((company,name,period)) for name in (numerator,denominator))
        refs = " ".join(dict.fromkeys(row.source for row in (left,right) if row is not None and row.source))
        rule = rule_for(plan,metric)
        unit = "%" if rule.unit_kind=="percent" else "multiple"
        reason = ""
        if left is None or right is None or pd.isna(left.base) or pd.isna(right.base):
            reason = "One or both formula inputs were not verified."
        elif right.base==0:
            reason = "The denominator is zero."
        elif left.unit!=right.unit or unit_kind(left.unit)=="unknown":
            reason = "Input dimensions or currencies differ."
        elif left.scope!=right.scope or left.basis!=right.basis or (left.basis=="adjusted" and left.qualification!=right.qualification):
            reason = "Input reporting scope or adjustment basis differs."
        value = None if reason else Decimal(left.base)/Decimal(right.base)
        reported = None if reason else value*(100 if unit=="%" else 1)
        quote = reason or (f"{numerator} ({left.value}) divided by {denominator} ({right.value}); no implicit annualization.")
        rows.append(dict(company=company,label=metric,period=period,heading=period,source="Calculated ratio",page=0,location="",
                         source_refs=refs,source_quote=quote,kind="actual",statement="",section="",
                         raw=quote,reported=reported,base=value,unit=unit,scope=left.scope if left is not None else "",
                         basis=left.basis if left is not None else "unspecified",qualification="Computed: "+numerator+" / "+denominator,
                         status="calculation review only" if reason else "calculated from reported inputs",recovery_source="calculated"))
    return pd.DataFrame(rows)
