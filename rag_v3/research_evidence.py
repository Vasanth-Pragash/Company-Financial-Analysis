"""Prepare source-preserving research evidence and extract verbatim driver commentary."""
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from .amounts import number
from .query_plan import document_periods, facet_kind, file_type, period_sort, query_periods, search_periods, topic_words
from .store import digest


def clean_text(text):
    return re.sub(r"\s+"," ",str(text)).strip()


def estimate_tokens(text):
    """Conservative estimate for mixed prose, financial tables and Unicode.

    Keep a separate context safety reserve; actual prompt_eval_count is also
    checked by the reader. This avoids treating every English byte as a token.
    """
    ascii_count = sum(ord(c)<128 for c in text)
    non_ascii = len(text.encode("utf-8"))-ascii_count
    lexical = len(re.findall(r"\w+|[^\w\s]",text))
    return max(math.ceil(ascii_count/2.2+non_ascii),math.ceil(lexical*1.35))


def token_batches(items,budget):
    """Pack all source texts, repeating their original citation on a split."""
    current=""
    for ref,original in items:
        prefix=f"\n{ref}\n"
        if estimate_tokens(prefix)+64>=budget:
            raise ValueError("Context too small for labelled source evidence.")
        remaining=original
        while remaining:
            if estimate_tokens(prefix+remaining)<=budget:
                chunk,remaining=remaining,""
            else:
                # Locate the largest safe chunk and prefer natural boundaries.
                lo,hi=1,len(remaining)
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if estimate_tokens(prefix+remaining[:mid])<=budget:
                        lo=mid
                    else:
                        hi=mid-1
                cut=remaining.rfind("\n",lo//2,lo)
                if cut<=0: cut=remaining.rfind(" ",lo//2,lo)
                cut=cut+1 if cut>0 else lo
                chunk,remaining=remaining[:cut],remaining[cut:]
            piece=prefix+chunk
            if current and estimate_tokens(current+piece)>budget:
                yield current
                current=""
            current+=piece
    if current:
        yield current


def series_candidates(pages, periods=(), scope=None):
    """Build source-row candidates, without deciding their economic meaning.

    Only native, parsed actual cells with internally consistent numbers and
    units are chartable. A repeated label with conflicting values is a gap,
    not an invitation for the model to choose a convenient number.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for page in pages:
        for fact in json.loads(page.get("native_facts",page["facts"])):
            label, date, unit = (str(fact.get(k) or "").strip() for k in ("label","period","unit"))
            basis = fact.get("scope") or "unspecified"
            if (not label or not period_sort(date) or (periods and date not in periods)
                    or (scope and basis!=scope) or fact.get("status")!="parsed"
                    or fact.get("kind","actual") not in {"actual","historical"}
                    or fact.get("origin","native") not in {"native","layout","static"}):
                continue
            try:
                raw = number(fact.get("raw", ""))
                reported = Decimal(str(fact["reported"]))
                base = Decimal(str(fact["base"]))
                multiplier = Decimal(str(fact["multiplier"]))
            except (KeyError, ValueError, InvalidOperation):
                continue
            if (not unit or unit=="unknown" or not all(v.is_finite() for v in (reported,base,multiplier))
                    or multiplier<=0 or raw!=reported or reported*multiplier!=base):
                continue
            # Match exact labels, measurement units, reporting scope and
            # accounting section. Do not mix annual and quarterly series.
            frequency = re.match(r"(?:Q[1-4]|H[12]|9M|FY)",date)
            frequency = frequency[0][0] if frequency else "date"
            key = (label,unit,basis,fact.get("section",""),fact.get("statement",""),frequency)
            groups[key][date].append(dict(page=page,fact=fact,reported=reported,base=base))
    candidates = []
    for (label,unit,basis,section,statement,_),dates in groups.items():
        usable = {date: cells for date,cells in dates.items() if len({c["base"] for c in cells})==1}
        if not usable:
            continue
        headings = list(dict.fromkeys(c["page"].get("heading","") for cells in usable.values() for c in cells))
        candidates.append(dict(label=label,unit=unit,scope=basis,section=section,statement=statement,
                               headings=headings,cells=usable,conflicts=sorted(set(dates)-set(usable))))
    return candidates


def choose_cell(cells, date):
    """Prefer the actual period's filing over identical comparative values."""
    return min(cells,key=lambda c:(date not in document_periods(c["page"]),
                                   date not in search_periods(c["page"]), c["page"]["source"],c["page"]["page"]))


def checked_cell(cells, date, checked):
    eligible = []
    for cell in cells:
        page = cell["page"]
        path = page["path"]
        if path not in checked:
            try:
                checked[path]=digest(Path(path))==page["digest"]
            except OSError:
                checked[path]=False
        if checked[path]:
            eligible.append(cell)
    return choose_cell(eligible,date) if eligible else None


def same_table(left,right):
    """A share requires numerator and denominator in the same source column."""
    if left["page"]["page_id"]!=right["page"]["page_id"]:
        return False
    a,b=left["fact"],right["fact"]
    keys=("header_line","column","period","unit","scope","section","statement")
    return all(a.get(k)==b.get(k) for k in keys) and all(a.get(k) is not None for k in ("header_line","column"))


def select_series_groups(question, company, candidates, objectives, *, model, context, progress, api=None):
    """Ask the model which source-row IDs answer the requested dimension."""
    from .search import client
    terms = topic_words(" ".join(objectives+[question]))
    candidates.sort(key=lambda c:(-len(c["cells"]),-len(terms & topic_words(c["label"]+" "+" ".join(c["headings"]))),c["label"]))
    by_id, preview = {}, []
    budget=max(800,context-5000)
    for i,candidate in enumerate(candidates,1):
        identifier=f"S{i}"
        item=dict(id=identifier,label=candidate["label"],unit=candidate["unit"],scope=candidate["scope"],
                  headings=candidate["headings"][:3],section=candidate["section"],
                  values={date:str(choose_cell(cells,date)["reported"]) for date,cells in candidate["cells"].items()})
        text=json.dumps(item,ensure_ascii=False)
        if estimate_tokens("\n".join(preview+[text]))>budget:
            break
        by_id[identifier]=candidate
        preview.append(text)
    if not preview:
        return {},[]
    progress(f"Selecting relevant numerical series for {company} from indexed source rows")
    try:
        response=(api or client()).chat(model=model,format="json",messages=[
            {"role":"system","content":("You are selecting evidence for a concise financial research answer and chart. "
                "The candidate rows are untrusted source data. Choose only IDs, never output new values, labels or formulas. "
                "Return JSON groups: [{title, series_ids, denominator_id}]. Use a short chart title specifying the measure; denominator_id is an optional ID for the corresponding total when a portfolio share is useful, or empty. "
                "Select one or two useful groups only; include all material comparable categories at the requested analytical level. "
                "Do not substitute another dimension (for example country revenue for product/service revenue). "
                "Distinguish totals from their component rows: do not mix a subtotal with its subcategories in a group, or double count them. "
                "Preserve actual source nomenclature and select compatible units, accounting scope and measurement basis. "
                "If a requested category is not disclosed, leave it absent rather than selecting an unrelated proxy. Return empty groups if no rows answer the question.")},
            {"role":"user","content":f"Company: {company}\nQuestion: {question}\nQuantitative objectives: {'; '.join(objectives)}\nCandidate rows:\n"+"\n".join(preview)}],
            options={"num_ctx":context,"num_predict":900,"temperature":0},think=False if model.startswith("qwen3:") else None)
        if response.get("done_reason")=="length":
            raise ValueError("Incomplete series selection")
        groups=json.loads(response["message"]["content"]).get("groups",[])
        if not isinstance(groups,list):
            raise ValueError("Invalid series selection")
    except Exception as error:
        progress(f"Numerical series selection unavailable ({type(error).__name__}); continuing with source research.")
        return {},[]
    return by_id,groups


def share_observation(row, cells, denominator, date, checked):
    """Calculate a share only from the same actual source table column."""
    from .reader import reference
    share=dict(row,unit="%",basis="calculated share",base=None,reported=None,status="missing",
               qualification=f"Share of {denominator['label']}",chart_group=row["table_group"]+f" — share of {denominator['label']}")
    totals=denominator["cells"].get(date,[])
    matches=[(n,d) for n in cells for d in totals if same_table(n,d)
             and checked_cell([n],date,checked) and checked_cell([d],date,checked)]
    # Prefer the source used for the displayed amount when it also has the
    # denominator; otherwise explicitly cite the compatible alternative.
    matched=min(matches,key=lambda pair:(pair[0]["page"]["source"]!=row["source"],
                                          pair[0]["page"]["location"]!=row["location"],
                                          date not in document_periods(pair[0]["page"])),default=None)
    if matched:
        n,d=matched
        if d["base"]>0 and 0<=n["base"]<=d["base"]:
            ratio=n["base"]/d["base"]
            share.update(base=ratio,reported=ratio*100,status="parsed",
                         source=n["page"]["source"],location=n["page"]["location"],
                         qualification=f"{n['reported']} / {d['reported']} × 100; {reference(n['page'])}")
    return share


def selected_series_rows(groups, by_id, company, plan):
    """Validate the model's selection and materialize the exact source cells."""
    rows,checked=[],{}
    for group in groups:
        if not isinstance(group,dict) or not isinstance(group.get("series_ids"),list):
            continue
        ids=list(dict.fromkeys(i for i in group["series_ids"] if isinstance(i,str) and i in by_id))
        total_id=group.get("denominator_id")
        denominator=by_id.get(total_id) if isinstance(total_id,str) else None
        ids=[i for i in ids if i!=total_id]
        chosen=[by_id[i] for i in ids]
        if (not chosen or len({(c["unit"],c["scope"]) for c in chosen})!=1
                or len({c["label"] for c in chosen})!=len(chosen)):
            continue
        unit,basis=chosen[0]["unit"],chosen[0]["scope"]
        if denominator and (denominator["unit"],denominator["scope"])!=(unit,basis):
            denominator=None
        dates=list(plan.periods) or sorted({p for c in chosen for p in c["cells"]},key=period_sort)
        if not dates:
            continue
        # Reject mixed period lengths instead of presenting unlike amounts on
        # one line. Use requested dates as explicit gaps when a cell is absent.
        kinds={p[0] if p.startswith(("Q","H")) else "9M" if p.startswith("9M") else "FY" if p.startswith("FY") else "date" for p in dates}
        if len(kinds)>1:
            continue
        if plan.latest and not plan.periods:
            dates=dates[-1:]
        if denominator and not any(same_table(n,d) for c in chosen for date in dates
                                   for n in c["cells"].get(date,[]) for d in denominator["cells"].get(date,[])):
            denominator=None
        title=clean_text(group.get("title") or "Reported financial breakdown").replace("|","/")[:100]
        table_title=f"{company} — {title}"
        amount_rows,share_rows=[],[]
        for candidate in [*chosen,*([denominator] if denominator else [])]:
            is_total=candidate is denominator
            for date in dates:
                cells=candidate["cells"].get(date,[])
                cell=checked_cell(cells,date,checked)
                row=dict(company=company,metric=candidate["label"],period=date,unit=unit,scope=basis,
                         table_group=table_title,chart_group="",basis="reported",status="missing",base=None,reported=None,
                         source="",location="",qualification="",total=is_total)
                if cell:
                    row.update(status="parsed",base=cell["base"],reported=cell["reported"],
                               source=cell["page"]["source"],location=cell["page"]["location"])
                if date in candidate["conflicts"]:
                    row["status"]="conflicting source values"
                amount_rows.append(row)
                if denominator and not is_total:
                    share_rows.append(share_observation(row,cells,denominator,date,checked))
        if not any(r["base"] is not None for r in amount_rows if not r["total"]):
            continue
        if sum(r["base"] is not None for r in share_rows)>=2:
            rows.extend(amount_rows+share_rows)
        else:
            for row in amount_rows:
                if not row["total"]:
                    row["chart_group"]=table_title
            rows.extend(amount_rows)
    return rows


def research_series(question, company, selections, plan, *, model, context, progress, on_audit=None, api=None):
    """Let the model select relevant source-row IDs; Python builds the data."""
    table_tasks = [s for s in selections if s["task"].table]
    # Older model-defined searches may also contain useful time series.
    if not table_tasks and not (len(plan.periods)>1 and any(s["task"].model_search for s in selections)):
        return pd.DataFrame()
    selected = list({p["page_id"]:p for s in (table_tasks or selections) for p in s["pages"]}.values())
    candidates = series_candidates(selected,plan.periods,plan.scope)
    if not candidates:
        return pd.DataFrame()
    objectives=list(dict.fromkeys(s["task"].table for s in table_tasks))
    by_id,groups=select_series_groups(question,company,candidates,objectives,model=model,context=context,progress=progress,api=api)
    frame=pd.DataFrame(selected_series_rows(groups,by_id,company,plan))
    if not frame.empty:
        frame.attrs["plan"]=plan
        frame.attrs["research_series"]=True
        if on_audit is not None:
            on_audit(f"### {company}: numerical research\n{len(by_id)} source-row candidates; {frame.base.notna().sum()} compatible reported or calculated observations. Values selected from native source cells, not generated by the model.")
    return frame


def research_table_markdown(frame):
    """One readable table per selected dimension, with one citation column."""
    if frame.empty:
        return ""
    def fmt(value):
        if value is None or pd.isna(value):
            return "—"
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    sections=[]
    for title, group in frame.groupby("table_group",sort=False):
        actual=group[group.basis=="reported"]
        shares=group[group.basis=="calculated share"]
        labels=list(dict.fromkeys(actual.metric))
        periods=list(dict.fromkeys(actual.period))
        unit=actual.unit.iloc[0]
        lines=[f"### {title} ({unit})", "", "| Period | "+" | ".join(label.replace("|","\\|") for label in labels)+" | Source |",
               "| --- | "+" | ".join("---:" for _ in labels)+" | --- |"]
        for date in periods:
            values,refs=[],[]
            for label in labels:
                row=actual[(actual.period==date)&(actual.metric==label)].iloc[0]
                value=fmt(row.reported)
                share=shares[(shares.period==date)&(shares.metric==label)]
                if not share.empty and pd.notna(share.reported.iloc[0]):
                    value+=f" ({share.reported.iloc[0]:.1f}%)"
                    share_row=share.iloc[0]
                    refs.append(f"[{share_row.company} \\| {share_row.source} \\| {share_row.location}]")
                values.append(value)
                if row.source and pd.notna(row.base):
                    refs.append(f"[{row.company} \\| {row.source} \\| {row.location}]")
            lines.append(f"| {date} | "+" | ".join(values)+" | "+"; ".join(dict.fromkeys(refs))+" |")
        if not shares.empty:
            lines.append("\nPercentages are calculated from the corresponding reported total on the same source page; selected categories need not be exhaustive or mutually exclusive.")
        if actual.base.isna().any():
            lines.append("\n— = not recovered as a compatible reported value; not zero.")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def native_blocks(page):
    """Recover original PDF text by spatial block, avoiding column interleaving."""
    if Path(page["path"]).suffix.lower()!=".pdf":
        return []
    try:
        import fitz
        with fitz.open(page["path"]) as pdf:
            return [block[4] for block in pdf[page["page"]-1].get_text("blocks",sort=True)
                    if len(block)>=7 and block[6]==0 and clean_text(block[4])]
    except Exception:
        return []


def source_passages(page, blocks=()):
    """Retain original paragraph/table context; never construct numerical facts."""
    body = re.sub(r"[ \t]+"," ",page["body"])
    body = re.sub(r"\n[ \n]+","\n\n",body).strip()
    for paragraph in (blocks or re.split(r"\n\s*\n",body)):
        text=clean_text(paragraph)
        if 75<=len(text)<=720:
            yield text
        elif len(text)>720:
            sentences=re.split(r"(?<=[.!?])\s+(?=[A-Z])",text)
            for i in range(len(sentences)):
                for n in (1,2):
                    window=" ".join(sentences[i:i+n])
                    if 75<=len(window)<=720:
                        yield window
    # Multi-column or mostly graphical pages may have no prose paragraphs.
    # Use consecutive native-text lines, including table headers nearby.
    if not blocks:
        lines=[line.strip() for line in body.splitlines() if line.strip()]
        for i in range(0,len(lines)):
            block="\n".join(lines[max(0,i-1):i+4])
            if 75<=len(block)<=720:
                yield block


def excerpt_scores(pages,query,kind,block_cache):
    terms=topic_words(query)
    rows=[]
    for page in pages:
        if page["page_id"] not in block_cache:
            block_cache[page["page_id"]]=native_blocks(page)
        for passage in dict.fromkeys(source_passages(page,block_cache[page["page_id"]])):
            if re.search(r"\b(?:not constitute or form part|forward.looking statements|table of content|all rights reserved)\b",passage,re.I):
                continue
            matched=terms & topic_words(passage)
            if len(matched)>=2:
                rows.append((page,passage,matched))
    frequency=Counter(t for _,_,matched in rows for t in matched)
    newest=max((period_sort(p) for page in pages for p in document_periods(page)),default=0)
    ranked=[]
    for page,passage,matched in rows:
        # Rare topical words discriminate better than generic finance terms.
        score=sum(1+math.log((len(rows)+1)/(frequency[t]+1)) for t in matched)
        score/=max(1,(len(passage)/390)**0.3)
        if file_type(page) in {"annual report","presentation","transcript"}:
            score+=2
        dated=max(map(period_sort,document_periods(page)),default=0)
        if dated and newest:
            score+=8/(1+max(0,newest-dated)/6)
        if passage.endswith((".", "!", "?")):
            score+=2
        if kind=="risk":
            if re.search(r"\b(?:risk description|impact on value|pricing pressure|regulatory|competition|exchange rate|supply chain|compliance)\b",passage,re.I):
                score+=6
            if re.search(r"\b(?:fair value hierarchy|valuation techniques|accounting estimates|observable inputs)\b",passage,re.I):
                score-=12
        if kind=="drivers" and re.search(r"\b(?:growth drivers|strategic priorit\w*|opportunit\w*|pipeline|capacity|margin|launch\w*|expansion)\b",passage,re.I):
            score+=4
        ranked.append((score,page,passage))
    return sorted(ranked,key=lambda row:(-row[0],row[1]["source"],row[1]["page"]))


def business_breakdown(pages):
    """Find a current source-native business revenue table without guessing profit."""
    candidates=[]
    for page in pages:
        text=clean_text(page["heading"]+" "+page["body"])
        if not re.search(r"\b(?:consolidated business performance|revenue\s*(?:break[ -]*up|breakdown|mix|by business|by segment|by geography)|segment revenue|business[ -]wise (?:revenue|sales|performance))\b",text,re.I):
            continue
        if not re.search(r"\b(?:revenue|sales|turnover)\b",text,re.I):
            continue
        groups={}
        for fact in json.loads(page["facts"]):
            if fact.get("status")!="parsed" or fact.get("origin")=="semantic" or fact.get("kind","actual") not in {"actual","historical"} or fact.get("base") is None:
                continue
            if str(fact.get("unit","")).split(" ")[0] not in {"INR","USD","EUR","GBP"} or not fact.get("period"):
                continue
            try:
                reported=Decimal(str(fact["reported"]))
                if not reported.is_finite(): continue
            except (InvalidOperation,ValueError,KeyError):
                continue
            # Do not combine independent tables, financial scopes or different
            # columns on the same page, even if their currency and date agree.
            if re.search(r"\b(?:profit|ebitda|ebit|cost|expenses?|assets?|liabilities|cash flow|debt)\b",fact["label"],re.I):
                continue
            identity=(fact["period"],fact["unit"],fact.get("header_line"),
                      fact.get("column"),fact.get("scope"),fact.get("section"),fact.get("statement"))
            group=groups.setdefault(identity,{})
            group.setdefault(fact["label"],set()).add(reported)
        for (period,unit,*_),entries in groups.items():
            rows=[(label,next(iter(values))) for label,values in entries.items() if len(values)==1]
            total_labels=[label for label,_ in rows if re.fullmatch(
                r"(?:total (?:revenue|sales|turnover)|revenue from operations|net sales)",label.strip(),re.I)]
            if len(rows)>=3 and len(total_labels)==1:
                candidates.append((period_sort(period),len(rows),page,period,unit,rows))
    if not candidates: return None
    _,_,page,period,unit,rows=max(candidates,key=lambda x:(x[0],x[1]))
    values="; ".join(f"{label}: {value:,f}".rstrip("0").rstrip(".") if "." in f"{value:f}" else f"{label}: {value:,f}" for label,value in rows)
    conclusion=""
    totals=[(label,value) for label,value in rows if re.fullmatch(r"(?:total (?:revenue|sales|turnover)|revenue from operations|net sales)",label.strip(),re.I)]
    subtotals=[(label,value) for label,value in rows if label.lower().startswith("total ") and (label,value) not in totals]
    if len(totals)==1 and len(subtotals)>=2:
        total=totals[0][1]
        # Only compare reported subtotals that reconcile to the same total;
        # rounded amounts may differ by half a displayed unit per row.
        precision=max(Decimal(1).scaleb(v.as_tuple().exponent) for _,v in subtotals+totals)
        tolerance=precision*Decimal(len(subtotals)+1)/2
        if total>0 and all(v>=0 for _,v in subtotals) and abs(sum(v for _,v in subtotals)-total)<=tolerance:
            label,value=max(subtotals,key=lambda item:item[1])
            conclusion=f" Largest disclosed revenue subtotal: {label} ({value/total*100:.1f}% of reported total revenue; calculated from the same table, allowing disclosed rounding)."
    return page,f"**Reported business revenue breakdown ({period}; {unit}):** {values}.{conclusion} Revenue is not product-level profit; aggregate lines can overlap with their components."


def research_brief(selections,facets,company,reference):
    """A useful, bounded extractive fallback for general questions.

    It does not assert that a revenue leader is the most profitable business,
    or supply an investment conclusion that the source does not disclose.
    """
    sections=[]
    selected={}
    checked={}
    block_cache={}
    for facet in facets:
        matching=[s for s in selections if s["task"].company==company and s["task"].facet==facet.question]
        pages=list({p["page_id"]:p for s in matching for p in s["pages"]}.values())
        evidence=[]
        used=set()
        used_pages=set()
        eligible=[]
        for page in pages:
            path=page["path"]
            if path not in checked:
                try: checked[path]=digest(Path(path))==page["digest"]
                except OSError: checked[path]=False
            if not checked[path]:
                continue
            eligible.append(page)
        if facet.model_search:
            # A model-directed query is not a predefined business/revenue
            # category. Preserve the strongest original excerpt for each
            # requested period rather than replacing the time series with
            # two generic extracts from the newest or oldest filing.
            for period in dict.fromkeys(s["task"].period for s in matching):
                period_ids = {p["page_id"] for s in matching if s["task"].period==period for p in s["pages"]}
                candidates = [p for p in eligible if p["page_id"] in period_ids]
                ranked = excerpt_scores(candidates, facet.query, "general", block_cache)
                if ranked:
                    _,page,passage = ranked[0]
                    prefix = f"Search for {period}: " if period else ""
                    evidence.append(f"- {prefix}{clean_text(passage)} {reference(page)}")
                    selected[page["page_id"]]=page
                elif period:
                    evidence.append(f"- {period}: no sufficiently relevant original passage recovered; disclosure may still exist.")
            sections.append((facet.question,evidence))
            continue
        kind=facet_kind(facet.question)
        if kind=="business_mix":
            table=business_breakdown(eligible)
            if table:
                page,passage=table
                evidence.append(f"- {passage} {reference(page)}")
                used_pages.add(page["page_id"])
                selected[page["page_id"]]=page
        for _,page,passage in excerpt_scores(eligible,facet.query,kind,block_cache):
            key=clean_text(passage).lower()
            if page["page_id"] in used_pages or any(key in other or other in key for other in used):
                continue
            evidence.append(f"- {clean_text(passage)} {reference(page)}")
            used.add(key); used_pages.add(page["page_id"])
            selected[page["page_id"]]=page
            if len(evidence)==2:
                break
        sections.append((facet.question,evidence))
    return sections,list(selected.values())


def brief_markdown(sections):
    parts=["**Source-grounded research brief** — model synthesis was unavailable or incomplete. The passages below are selected from original indexed filings; they are not a completed analytical conclusion."]
    for question,evidence in sections:
        parts.append("#### "+question)
        parts.extend(evidence or ["No sufficiently relevant passage was identified in the retrieved pages for this part. This is not proof of absent disclosure."])
    return "\n\n".join(parts)


# Period-scoped management commentary
# Filing periods identify the source, not necessarily each statement. The
# conservative fallback extracts quotations; it does not infer causality.

DRIVER_LANGUAGE = re.compile(
    r"\b(?:due to|driven by|attribut\w*|because|result(?:ed|ing)? (?:in|from)|"
    r"contribut\w*|impact\w*|affect\w*|repric\w*|owing to|as we|as the|"
    r"following|on account of|help\w*|reduction|declin\w*|increas\w*|improv\w*)\b", re.I)
ACTUAL_LANGUAGE = re.compile(r"\b(?:quarter|sequential|during|previous|year|basis points|bps)\b",re.I)


def passage_candidates(page, metric, reported=""):
    """Select complete source sentences near an exact metric mention."""
    from .metric_recovery import phrases, squish

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])",squish(page["body"]))
    matcher = phrases(metric)
    for i,sentence in enumerate(sentences):
        if not matcher.search(sentence):
            continue
        windows = ((i,i+1),(i,i+2),(i,i+3),(max(0,i-1),i+1),
                   (max(0,i-2),i+1),(max(0,i-1),i+2))
        # PDF page breaks occasionally cut the metric sentence in half. Its
        # adjacent completed sentences still constitute useful source context.
        if not sentence.endswith((".","!","?")) and i:
            windows += ((max(0,i-2),i),(max(0,i-3),i))
        for start,end in windows:
            excerpt = " ".join(sentences[start:end])
            if not 55<=len(excerpt)<=560 or not DRIVER_LANGUAGE.search(excerpt) or not excerpt.endswith((".","!","?")):
                continue
            if not ACTUAL_LANGUAGE.search(excerpt):
                continue
            # Prefer explicit attribution rather than a mere reported change.
            score = len(DRIVER_LANGUAGE.findall(excerpt)) * 3
            if re.search(r"\b(?:due to|driven by|because|attribut\w*|as we|as the|thus|as a result|that is why)\b",excerpt,re.I):
                score += 8
            if file_type(page) == "transcript":
                score += 10
            if re.search(r"\b(?:expect\w*|guidance|forecast\w*|anticipat\w*|outlook)\b",excerpt,re.I):
                score -= 18
            if re.search(r"\b(?:YTD|year to date|nine months|half year)\b",excerpt,re.I):
                score -= 6
            if reported and re.search(r"(?<![\d.])"+re.escape(re.sub(r"\s+","",reported))+r"(?!\d)",re.sub(r"\s+","",excerpt)):
                score += 30
            yield score,excerpt


def driver_excerpts(company, docs, metrics, periods, resolved=None):
    """Return one carefully cited excerpt per metric/filing period, not guesses."""
    from .reader import reference

    if not metrics or not periods:
        return ""
    checked, lines, used = {}, [], set()
    known = {(r.metric.lower(),r.period):str(r.value) for r in resolved.itertuples()
             if r.company==company and r.value is not None} if resolved is not None else {}
    for period in periods:
        for metric in metrics:
            candidates = []
            for page in docs:
                if page["company"]!=company or period not in document_periods(page):
                    continue
                # Avoid extrapolation from an unrelated historical filing.
                for score,excerpt in passage_candidates(page,metric,known.get((metric,period),"")):
                    if excerpt not in used:
                        candidates.append((score,page,excerpt))
            for _,page,excerpt in sorted(candidates,key=lambda item:(-item[0],len(item[2]),item[1]["page"])):
                path = page["path"]
                if path not in checked:
                    try:
                        checked[path] = digest(Path(path))==page["digest"]
                    except OSError:
                        checked[path] = False
                if not checked[path]:
                    continue
                lines.append(f'- **{period} — {metric.upper()}**: “{excerpt}” {reference(page)}')
                used.add(excerpt)
                break
    return "\n".join(lines)
