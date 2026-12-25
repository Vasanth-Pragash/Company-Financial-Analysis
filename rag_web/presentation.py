"""Convert exact Query V3 outputs into safe Markdown, charts and source references."""
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import pandas as pd
from markdown_it import MarkdownIt

from rag_v3.lookup import metric_name
from rag_v3.query_plan import period_sort
from rag_v3.store import digest

# Reject model-generated HTML and external image loads. Original page previews
# are served separately, only from matched indexed citations.
MARKDOWN = MarkdownIt("commonmark", {"html":False, "breaks":True}).enable("table").disable("image")
CITATION = re.compile(r"\[([^\[\]\n]+?)\s+\|\s+([^\[\]\n]+?)\s+\|\s+([^\[\]\n]+?)\]")


def markdown_html(content, sources=()):
    # Preserve exact original citations in stored Markdown and exports, but
    # render the client-facing table with shorter, numbered source references.
    if sources:
        mapping = {(source["company"],source["file"],source["location"]):i+1 for i,source in enumerate(sources)}
        pattern = re.compile(r"\[([^\[\]\n]+?)\s+\\?\|\s+([^\[\]\n]+?)\s+\\?\|\s+([^\[\]\n]+?)\]")
        def shorten(match):
            key = tuple(text.strip() for text in match.groups())
            return f"Source {mapping[key]} ({key[2]})" if key in mapping else match[0]
        content = pattern.sub(shorten,content)
    return MARKDOWN.render(content)


def cell(value):
    if value is None or pd.isna(value):
        return "—"
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("<", "&lt;")


def dataframe_markdown(frame):
    if frame.empty:
        return "No structured values were recovered."
    fields = ["company","label","metric","period","raw","value","unit","rank","scope","basis","qualification","status","source","location"]
    fields = [field for field in fields if field in frame]
    if "source" in fields and "location" in fields:
        frame = frame.copy()
        frame["source"] = [f"[{row.company} | {row.source} | {row.location}]" for row in frame.itertuples()]
        fields.remove("location")
    lines = ["### Reported financial data",
             "Check units, period, scope and source-status flags before using these figures.",
             "", "| " + " | ".join(field.title() for field in fields) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |"
                 for row in frame[fields].itertuples(index=False, name=None))
    return "\n".join(lines)


def chart_unit(unit, metric):
    """Base values in V3 are fractional ratios or currencies in unscaled units."""
    if unit in {"%", "bps"}:
        return "%", 100
    if unit == "count":
        return "count", 1
    if unit in {"multiple","days"}:
        return "x" if unit=="multiple" else "days",1
    currency = unit.split(" ")[0]
    if currency in {"INR", "USD", "EUR", "GBP"}:
        if "per share" in unit or "per share" in metric.lower() or metric.lower() in {"eps","dps"}:
            return currency + " / share", 1
        return currency, 1
    return None, None


def build_charts(frame):
    """Use only compatible source-backed cells; never interpolate missing points."""
    if frame.empty or not {"base","period","company","unit","status"} <= set(frame):
        return []
    if frame.attrs.get("research_series"):
        return research_charts(frame)
    groups = defaultdict(list)
    missing = defaultdict(set)
    qualifications = defaultdict(set)
    for row in frame.to_dict("records"):
        metric = str(row.get("metric") or metric_name(row.get("label",""))).upper()
        period = str(row["period"])
        if not period_sort(period):
            continue
        missing[metric].add((str(row["company"]),period))
        status = str(row["status"]).lower()
        if pd.isna(row["base"]) or any(term in status for term in
                ("conflict","review only","forecast","incompatible","not ranked")):
            continue
        unit, factor = chart_unit(str(row["unit"]), metric)
        if not unit:
            continue
        value = float(row["base"] * factor)
        if math.isfinite(value):
            groups[metric].append((str(row["company"]),period,unit,
                                   str(row.get("scope") or "unspecified"),value))
            notes = [str(row[k]) for k in ("basis","qualification") if k in row and
                     pd.notna(row[k]) and row[k] and row[k]!="unspecified"]
            if notes:
                qualifications[metric,str(row["company"]),period].add("; ".join(notes))
    charts = []
    for metric, observations in groups.items():
        units = {r[2] for r in observations}
        scopes = {r[3] if r[3] != "nan" else "unspecified" for r in observations}
        known_scopes = scopes-{"unspecified",""}
        if len(units) != 1 or len(known_scopes)>1:
            continue
        values = defaultdict(set)
        for company, period, _, _, value in observations:
            values[company,period].add(value)
        # A conflicting duplicate is not chartable even if other periods are valid.
        actual = {key: next(iter(v)) for key,v in values.items() if len(v)==1}
        if len(actual) < 2:
            continue
        periods = sorted({p for _,p in missing[metric]},key=period_sort)
        companies = sorted({c for c,_ in missing[metric]})
        # Annual and quarterly values are not one continuous series.
        granularity = {p.split()[0] if p.startswith(("Q","H","9M")) else "date" if "-" in p else "FY" for p in periods}
        kinds = {g[0] if g.startswith(("Q","H")) else g for g in granularity}
        if len(kinds) > 1:
            continue
        unit = next(iter(units))
        maximum = max(abs(v) for v in actual.values())
        divisor = 1
        if unit in {"INR","USD","EUR","GBP"}:
            for threshold,label in [(1e9,"billion"),(1e6,"million"),(1e3,"thousand")]:
                if maximum >= threshold:
                    divisor,unit = threshold,unit+" "+label
                    break
        charts.append({"title":metric,"unit":unit,"periods":periods,
                       "series":[{"name":company,"values":[actual[company,p]/divisor if (company,p) in actual else None for p in periods],
                                  "notes":["; ".join(sorted(qualifications[metric,company,p])) for p in periods]}
                                 for company in companies],
                       "scope":next(iter(known_scopes)) if len(scopes)==1 and known_scopes else "unspecified" if not known_scopes else "partly unspecified", "type":"line" if len(periods)>1 else "bar"})
    return charts


def research_charts(frame):
    """Compare model-selected source categories using the native display unit."""
    charts=[]
    chartable=frame[frame.chart_group.fillna("")!=""]
    for title,group in chartable.groupby("chart_group",sort=False):
        if len(set(group.unit))!=1 or len(set(group.scope))!=1:
            continue
        dates=sorted(set(group.period),key=period_sort)
        series=[]
        for metric,rows in group.groupby("metric",sort=False):
            points,notes=[],[]
            for date in dates:
                candidates=rows[(rows.period==date)&(rows.status=="parsed")&rows.reported.notna()]
                values={float(v) for v in candidates.reported if math.isfinite(float(v))}
                if len(values)==1:
                    row=candidates.iloc[0]
                    points.append(next(iter(values)))
                    source=f"{row.source}, {row.location}"
                    notes.append("; ".join(filter(None,[str(row.qualification or ""),source])))
                else:
                    points.append(None)
                    notes.append("")
            if any(point is not None for point in points):
                series.append(dict(name=metric,values=points,notes=notes))
        if sum(v is not None for s in series for v in s["values"])<2:
            continue
        charts.append(dict(title=title,unit=group.unit.iloc[0],scope=group.scope.iloc[0],periods=dates,
                           series=series,type="line" if len(dates)>1 else "bar"))
    return charts


def references(text, db):
    """Resolve citations by exact indexed company/file/location; no arbitrary paths."""
    found = list(dict.fromkeys(tuple(part.strip() for part in match.groups())
                               for match in CITATION.finditer(text.replace("\\|","|"))))
    if not found:
        return []
    from rag_v3.store import connect
    con = connect(db)
    con.row_factory = sqlite3.Row
    try:
        result = []
        for company, source, location in found:
            row = con.execute("""SELECT p.id,p.page,f.path,f.digest FROM pages p JOIN active_files f
                ON p.file_id=f.id WHERE f.company=? AND f.source=? AND p.location=?""",
                (company,source,location)).fetchone()
            if row:
                result.append({"company":company,"file":source,"location":location,"page_id":row["id"],
                               "digest":row["digest"],
                               "preview":Path(row["path"]).suffix.lower() in {".pdf",".pptx",".ppt"}})
        return result
    finally:
        con.close()


def source_image(db, source):
    """Only render an indexed page from the same report edition."""
    from rag_v3.reader import page_image
    from rag_v3.store import connect
    con = connect(db)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("""SELECT f.path,f.digest,p.page FROM pages p JOIN active_files f ON f.id=p.file_id
            WHERE p.id=? AND f.company=? AND f.source=? AND p.location=?""",
            (source["page_id"],source["company"],source["file"],source["location"])).fetchone()
    finally:
        con.close()
    if not row or not Path(row["path"]).is_file():
        raise LookupError("The original report is no longer available.")
    if row["digest"] != source.get("digest") or digest(Path(row["path"])) != row["digest"]:
        raise LookupError("The original report changed. Re-ingest it before previewing.")
    return page_image(dict(row))


def stale_sources(message, db):
    """Historical answers/exports are not silently rewritten after source maintenance."""
    sources=message.get('payload',{}).get('sources',[])
    if not sources and not message.get('payload',{}).get('download'):
        return []
    if not Path(db).is_file():
        return ['Financial index unavailable; verify saved citations.']
    from rag_v3.store import connect
    con=connect(db)
    try:
        stale=[]
        if not sources and message.get('payload',{}).get('download'):
            if con.execute("SELECT 1 FROM document_events WHERE action IN ('delete','exclude','approve','audit','missing') AND julianday(created)>julianday(?) LIMIT 1",(message.get('created',''),)).fetchone():
                stale.append('The index changed after this workbook was generated; verify its inputs.')
        for source in sources:
            row=con.execute('''SELECT f.digest,r.status,r.updated FROM active_files f
              LEFT JOIN document_reviews r ON f.path=r.path WHERE f.company=? AND f.source=?''',(source['company'],source['file'])).fetchone()
            if not row or row['digest']!=source.get('digest') or (row['status'] in {'approved','correctable'} and con.execute('SELECT julianday(?)>julianday(?)',(row['updated'],message.get('created',''))).fetchone()[0]):
                stale.append(f"{source['company']} / {source['file']}")
        return list(dict.fromkeys(stale))
    finally:
        con.close()
