"""Prepare source-preserving research evidence and extract verbatim driver commentary."""
import json
import math
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .query_plan import document_periods, facet_kind, file_type, period_sort, query_periods, topic_words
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
