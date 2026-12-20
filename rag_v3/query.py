# Copyright (c) 2026 Vasanth Pragash
"""Orchestrate question planning, structured evidence, multi-shot reading and synthesis."""
import re
from collections import defaultdict
from dataclasses import replace
from datetime import datetime

import pandas as pd

from .comparison import compare, comparison_markdown, actual_period, recover_split_date_ratios, rule_for, wants_rank
from .calculated_metrics import formula_inputs, calculated_rows
from .metrics import defined_ratio
from .excel import export_excel
from .lookup import lookup, metric_name
from .metric_recovery import recover_missing_metrics
from .query_plan import plan_question, file_type, period_sort, query_periods
from .reader import read_evidence, reference, batches, SYSTEM
from .retrieval import Retriever, tasks_for, local_reranker
from .store import DATABASE, pages as read_pages
from .statement_query import recover_statement_spreads


def collect_documents(plan, db):
    if not plan.companies:
        raise LookupError("No requested company is available in the index. " + " ".join(plan.notes))
    docs = list(read_pages(plan.companies, files=plan.files, pages=plan.page_numbers, db=db))
    if plan.document_types and not plan.files:
        docs = [p for p in docs if file_type(p["source"]) in plan.document_types]
    if not docs:
        raise LookupError("No indexed pages match the requested source type/location.")
    return recover_statement_spreads(docs,plan.statements) if plan.statements else docs


def structured(plan, docs, db, include_nonactual=False):
    if not (plan.metrics or plan.statements):
        return pd.DataFrame()
    try:
        frame = lookup(plan.companies, statements=plan.statements, metrics=plan.metrics if not plan.statements else None,
                       scope=plan.scope, db=db, documents=docs, include_nonactual=include_nonactual)
    except LookupError:
        frame = pd.DataFrame()
    if not plan.statements and not plan.scope:
        frame = recover_split_date_ratios(docs,frame,plan.metrics)
    if frame.empty:
        return frame
    fiscal = {p["company"]:p["fiscal_end"] for p in docs}
    if plan.periods and not plan.comparison:
        frame = frame[frame.apply(lambda row: any(actual_period(row,p,fiscal[row.company]) for p in plan.periods),axis=1)]
    if plan.latest and not plan.comparison and not frame.empty:
        # Latest actual observation per company, never date from current system time.
        # Preserve all rows in the latest statement table including comparative columns.
        recent = []
        for company, group in frame.groupby("company",sort=False):
            order = lambda p: period_sort(p, fiscal[company])
            dated = group[group.period.map(order)>0]
            if dated.empty:
                recent.append(group)
                continue
            latest = dated.period.map(order).max()
            if plan.statements:
                annual_files = {doc["source"] for doc in docs if doc["company"]==company
                                and file_type(doc["source"])=="annual report"}
                newest_annual = max((order(p) for source in annual_files for p in query_periods(source)),default=0)
                if newest_annual>latest:
                    plan.notes.append(f"{company}: newer annual report exists, but no dated structured statement was recovered from it. Older cells are not presented as latest.")
                    continue
                keys = set(zip(dated.loc[dated.period.map(order)==latest,"source"],
                               dated.loc[dated.period.map(order)==latest,"page"]))
                recent.append(group[[ (s,p) in keys for s,p in zip(group.source,group.page)]])
            else:
                recent.append(dated[dated.period.map(order)==latest])
        frame = pd.concat(recent,ignore_index=True) if recent else frame.iloc[:0]
    return frame


def retrieval_run(plan, docs, *, db, mode, top_files, top_k, embed_model, vector_backend,
                  progress, rerank_model, tasks=None):
    ranker = None
    if rerank_model:
        try:
            ranker = local_reranker(rerank_model)
        except Exception as error:
            progress(f"Local cross-encoder unavailable ({type(error).__name__}); using rank fusion.")
    with Retriever(docs,plan,db=db,mode=mode,top_files=top_files,top_k=top_k,
                   embed_model=embed_model,vector_backend=vector_backend,progress=progress,
                   reranker=ranker) as retriever:
        jobs = tasks if tasks is not None else tasks_for(plan)
        for i, task in enumerate(jobs,1):
            selected = retriever.select(task)
            progress(f"Retrieval {i}/{len(jobs)} | {task.company} | {task.metric or 'research'} {task.period} | {len(selected)} pages")
        return dict(plan=plan, selections=retriever.selections, retrieval_mode=retriever.vector_status)


def inspect_retrieval(question, company=None, *, files=None, db=DATABASE, mode="auto", top_files=10,
                      top_k=8, embed_model="nomic-embed-text", vector_backend="chroma", model="qwen3:14b",
                      llm=True, progress=print, rerank_model=None, **filters):
    """Inspect the same independent retrieval shots used for research, without answering."""
    plan = plan_question(question,company=company,files=files,db=db,llm=llm,model=model,**filters)
    docs = collect_documents(plan,db)
    result = retrieval_run(plan,docs,db=db,mode=mode,top_files=top_files,top_k=top_k,embed_model=embed_model,
                           vector_backend=vector_backend,progress=progress,rerank_model=rerank_model)
    progress(f"Companies: {', '.join(plan.companies)} | {result['retrieval_mode']}")
    for selection in result["selections"]:
        progress(f"{selection['task']} | files: {selection['files']} | full-file fallback: {selection['fallback']}")
        for page in selection["pages"]:
            progress(reference(page))
    return result


def unique_pages(selections):
    return list({p["page_id"]:p for selection in selections for p in selection["pages"]}.values())


def source_list(docs):
    return "\n".join(f"- {reference(p)}" for p in docs)


def supported_citations(answer, docs):
    """Unknown file/page references cannot masquerade as verification."""
    allowed = {reference(p) for p in docs}
    citations = set(re.findall(r"\[[^\[\]\n]+\s\|\s[^\[\]\n]+\s\|\s[^\[\]\n]+\]",answer))
    return bool(citations) and citations <= allowed


def research(question, retrieved, *, model, context, overflow, progress, vision=False, llm=True, resolved=None, audit=False, on_audit=None):
    """Map independent focused retrieval results, then synthesize cited subanswers."""
    selections = retrieved["selections"]
    docs = unique_pages(selections)
    if not docs:
        return "No indexed evidence was located for the requested scope."
    if on_audit is not None:
        on_audit("### Retrieved source pages\n"+source_list(docs))
    if not llm:
        return "Source analysis requires the local language model." + ("\n\n### Retrieved source pages\n"+source_list(docs) if audit else "")
    # Group by company to reduce local-model round trips on wide comparisons.
    # Every atomic task retains its own evidence, even when read in the same call.
    grouped = defaultdict(list)
    for selection in selections:
        if selection["pages"]:
            grouped[selection["task"].company].append(selection)
    notes = []
    # Keep the focused question list itself within context, as well as the
    # source pages. Wide multi-year research may need several map calls per
    # company. No subquestion is discarded to meet a model context limit.
    work = []
    for company, group in grouped.items():
        batch, used = [], 0
        for item in group:
            length = len(item["task"].question.encode())+8
            if batch and used+length > max(512,context//5):
                work.append((company,batch))
                batch,used=[],0
            batch.append(item)
            used += length
        if batch:
            work.append((company,batch))
    for company, group in work:
        selected = unique_pages(group)
        subquestions = list(dict.fromkeys(s["task"].question for s in group))
        focused = f"For {company}, answer the original question: {question}\nUse the following evidence requests to guide the analysis, not as a list of questions to repeat:\n" + "\n".join(f"- {q}" for q in subquestions)
        guard = ("Answer the user's actual question concisely. Give the most relevant findings first, with exact source references. "
                 "Do not list retrieval steps, unrelated metrics, raw source passages, repeated tables or candidate lists. "
                 "Distinguish management's stated drivers from analytical hypotheses and explicitly identify missing evidence. Never fill gaps from memory.")
        if resolved is not None:
            known = resolved[(resolved.company==company)&resolved.base.notna()]
            facts = "; ".join(f"{r.metric} {r.period}: {r.value} ({r.basis})" for r in known.itertuples())
            if facts and len(facts)<1800:
                guard += " The verified structured results are " + facts + ". Do not replace these or confuse durations."
            guard += " Do not repeat the numerical table. Explain causes only where supported; label possible drivers as hypotheses. Any gaps in the structured table remain review-only."
        progress(f"Reading {company}: {len(subquestions)} subquestions, {len(selected)} pages")
        try:
            answer = read_evidence(focused,selected,mode="vision" if vision else "search",model=model,
                                   context=context,overflow=overflow,progress=progress,
                                   task_suffix=guard)
            if not supported_citations(answer,selected):
                progress(f"{company}: retrying reading with strict citation requirements.")
                answer = read_evidence(focused,selected,mode="vision" if vision else "search",model=model,
                                       context=context,overflow=overflow,progress=progress,
                                       task_suffix=guard+" Use ONLY exact [company | file | location] labels supplied in Sources. Quote the reported evidence. If none, explicitly state missing evidence.")
                if not supported_citations(answer,selected):
                    answer = "The generated reading did not contain verifiable source citations. No unsupported answer returned; inspect the pages below."
        except Exception as error:
            if overflow == "raise" and isinstance(error, ValueError):
                raise
            progress(f"Local source reading failed ({type(error).__name__}: {error})")
            answer = "The source analysis could not be completed. The original reports remain available for review."
        notes.append((company,answer))
    if len(notes) == 1:
        final = notes[0][1]
    else:
        # Synthesize only the subanswers; keep their citations and limitations.
        # If they exceed context, retain all company answers instead of truncating.
        from .reader import client
        combined = list(batches(notes, max(1024,context-4096-len(question.encode()))))
        final = "\n\n".join(f"### {name}\n{note}" for name,note in notes)
        if len(combined)==1 and all(supported_citations(note,docs) and not note.startswith("Unverified") for _,note in notes):
            try:
                api = client()
                response = api.chat(model=model or "qwen3:14b",messages=[{"role":"system","content":SYSTEM},
                    {"role":"user","content":f"Synthesize these source-grounded subanswers concisely; retain citations, conflicts, gaps and all requested companies/periods. Separate documented drivers from hypotheses. Avoid repeated tables, raw evidence dumps and unrelated details. Do not recompute ranks or invent figures.\nQuestion: {question}\n{combined[0]}"}],
                    options={"num_ctx":context,"num_predict":3072,"temperature":0},think=False if (model or "qwen3:14b").startswith("qwen3:") else None)
                candidate = response["message"]["content"].strip()
                if response.get("done_reason")!="length" and supported_citations(candidate,docs):
                    if on_audit is not None: on_audit("### Detailed subanswers\n"+final)
                    final = candidate + ("\n\n### Detailed subanswers\n" + final if audit else "")
            except Exception as error:
                progress(f"Synthesis unavailable ({type(error).__name__}); preserving all subanswers.")
    return final + ("\n\n### Retrieved source pages (PDF positions / slide / sheet)\n" + source_list(docs) if audit else "")


def answer_question(question, company=None, *, files=None, mode="auto", excel=None,
                    db=DATABASE, model=None, context=16384, top_k=8, top_files=10,
                    overflow="batch", embed_model="nomic-embed-text", vector_backend="chroma",
                    progress=print, llm=True, rerank_model=None, show_retrieval=True,
                    metrics=None, statements=None, periods=None, scope=None, pages=None,
                    annual_only=False, include_nonactual=False, on_data=None,
                    fallback_full_files=1, fallback_full_scan=False, fallback_vision_model="auto",
                    fallback_vision_pages=3,
                    metric_overrides=None, audit=False, on_audit=None):
    """Ask naturally. Explicit filters/modes remain optional backward-compatible overrides."""
    if mode not in {"auto","data","search","hybrid","full","vision"}:
        raise ValueError("Choose auto/data/search/hybrid/full/vision.")
    if overflow not in {"batch","raise"}:
        raise ValueError("Choose overflow=batch or raise.")
    if not isinstance(fallback_full_files,int) or fallback_full_files<0:
        raise ValueError("fallback_full_files must be a non-negative integer.")
    if not isinstance(fallback_vision_pages,int) or fallback_vision_pages<0:
        raise ValueError("fallback_vision_pages must be a non-negative integer.")
    if not show_retrieval:
        progress = lambda *args: None
    question, explicit_formulas = defined_ratio(question)
    plan = plan_question(question,company=company,files=files,db=db,metrics=metrics,periods=periods,
                         statements=statements,scope=scope,pages=pages,annual_only=annual_only,
                         llm=llm and mode!="data",model=model or "qwen3:14b")
    plan.metric_overrides = {**explicit_formulas,**{metric_name(name):fields for name,fields in (metric_overrides or {}).items()}}
    if wants_rank(question) and not plan.metrics and not plan.statements:
        return "Which metric should I rank the companies by, and for which reporting period?"
    for metric in plan.metrics: rule_for(plan,metric)
    final_plan = None
    inputs, formulas = formula_inputs(plan)
    if formulas:
        if excel or re.search(r"\b(?:excel|xlsx)\b",question,re.I):
            raise ValueError("Custom ratio calculations currently support chat and structured data output, not direct workbook export.")
        if mode not in {"auto","data"}:
            raise ValueError("Use auto or data mode for custom ratio calculations.")
        final_plan = plan
        plan = replace(plan,metrics=inputs,comparison=True)
    progress(f"Companies: {', '.join(plan.companies)} | metrics: {plan.metrics} | periods: {plan.periods or ['auto']} | {len(plan.sub_questions)} planned research questions")
    for note in plan.notes: progress(note)
    docs = collect_documents(plan,db)
    relative = bool(re.search(r"\b(?:last|past|most recent)\s+\d+\s+(?:quarters?|(?:fiscal )?years?)\b",question,re.I))
    comparison = plan.metrics and not plan.statements and (plan.comparison or len(plan.companies)>1 or
        bool(plan.periods) or relative or plan.latest or len(plan.metrics)>1 or mode=="auto" or bool(metric_overrides))
    if comparison:
        plan.comparison = True
    if excel or re.search(r"\b(?:excel|xlsx)\b",question,re.I):
        output = excel or datetime.now().strftime("Financials_%Y%m%d_%H%M%S.xlsx")
        if plan.latest:
            latest = structured(plan,docs,db,include_nonactual)
            if latest.empty:
                raise LookupError("No structured latest report data recovered; inspect the original source before exporting.")
            keys = set(zip(latest.company,latest.source,latest.page))
            docs = [p for p in docs if (p["company"],p["source"],p["page"]) in keys]
        return export_excel(output,company=plan.companies,files=plan.files,db=db,documents=docs,
                            statements=plan.statements,metrics=None if plan.statements else plan.metrics,
                            periods=plan.periods,scope=plan.scope,include_nonactual=include_nonactual)
    data = structured(plan,docs,db,include_nonactual) if mode in {"auto","data"} else pd.DataFrame()
    # A single-period metric query with only withheld/absent values also uses
    # the reconciliation route. Preserve the direct data API for resolved rows.
    if mode in {"auto","data"} and plan.metrics and not plan.statements and (data.empty or not data.base.notna().any()):
        comparison = plan.comparison = True
    options = dict(db=db,mode="auto" if mode in {"auto","data"} else mode,top_files=top_files,top_k=top_k,
                   embed_model=embed_model,vector_backend=vector_backend,progress=progress,rerank_model=rerank_model)
    if comparison and mode in {"auto","data"}:
        fiscal = {p["company"]:p["fiscal_end"] for p in docs}
        # A requested company with no matching source type still receives a missing row.
        fiscal.update({c:3 for c in plan.companies if c not in fiscal})
        result = compare(plan,data,fiscal)
        if result.attrs["periods"]==["Unresolved period"] and plan.latest:
            # A filing date is a search target, never proof of a reported value.
            candidates = {p for doc in docs for p in query_periods(doc["source"])}
            if re.search(r"\b(?:quarterly|quarter|quarters|qoq)\b",question,re.I):
                candidates = {p for p in candidates if p.startswith("Q")}
            elif re.search(r"\b(?:annual|yearly|year|years)\b",question,re.I):
                candidates = {p for p in candidates if p.startswith("FY")}
            if candidates:
                latest = max(candidates,key=lambda p:(period_sort(p),p.startswith("Q"),p))
                result = compare(plan,data,fiscal,requested_periods=[latest])
                plan.notes.append(f"Searching {latest}, inferred from filing names; exact source evidence is required.")
        missing = result[result.base.isna()]
        gap_retrieval = None
        if not missing.empty:
            gap_options = dict(options)
            if mode=="data" or not llm:
                gap_options["mode"] = "search"
            gap_retrieval = retrieval_run(plan,docs,tasks=tasks_for(plan,missing),**gap_options)
            recovered = recover_missing_metrics(gap_retrieval,docs,model=model,context=context,
                            llm=llm and mode!="data",progress=progress,full_files=fallback_full_files,
                            full_scan=fallback_full_scan,vision_model=fallback_vision_model,
                            vision_pages=fallback_vision_pages)
            if not recovered.empty:
                data = pd.concat([data,recovered],ignore_index=True)
                result = compare(plan,data,fiscal,requested_periods=result.attrs["periods"])
                progress(f"Reconciled source evidence: {len(missing)-int(result.base.isna().sum())} additional metric cells.")
        if final_plan is not None:
            derived = calculated_rows(final_plan,result,formulas)
            data = pd.concat([data,derived],ignore_index=True)
            plan = final_plan
            result = compare(plan,data,fiscal,requested_periods=result.attrs["periods"])
        result.attrs["plan"] = plan
        # Tables, numerical ranks and UI charts must all see the final frame.
        if on_data is not None:
            on_data(result)
        if mode=="data": return result
        answer = comparison_markdown(result,plan,audit=audit)
        missing = result[result.base.isna()]
        if plan.narrative:
            jobs = list(dict.fromkeys(tasks_for(plan,missing)+tasks_for(plan)))
            retrieved = retrieval_run(plan,docs,tasks=jobs,**options)
            answer += "\n\n### Analysis of the drivers\n" + research(
                question,retrieved,model=model,context=context,overflow=overflow,progress=progress,llm=llm,resolved=result,audit=audit,on_audit=on_audit)
        elif not missing.empty and gap_retrieval:
            # Don't ask a second, unconstrained model to fill a failed numeric
            # gap in prose. That can contradict the verified table and chart.
            unresolved = {(r.company,r.metric.lower(),r.period) for r in missing.itertuples()}
            selections = [s for s in gap_retrieval["selections"]
                          if final_plan is not None or (s["task"].company,s["task"].metric,s["task"].period) in unresolved]
            detail = "### Retrieved source pages for unresolved values\n" + source_list(unique_pages(selections))
            if on_audit is not None: on_audit(detail)
            if audit: answer += "\n\n"+detail
        return "\n".join((plan.notes if audit else [n for n in plan.notes if n.startswith("Not in the index:") or "No unambiguous company" in n])+[answer])
    if mode=="data" or (mode=="auto" and not plan.narrative and not data.empty and not plan.page_numbers):
        if data.empty:
            raise LookupError("No structured cells found. Use auto for source research, including chart/text evidence.")
        # Don't silently call an incomplete structured lookup a complete answer.
        fields = ["company","label","period","raw","reported","unit","base","source","location","scope","status",
                  "basis","qualification","source_quote"]
        fields = [field for field in fields if field in data]
        found_statements = set(data.get("statement",pd.Series(dtype=str)).dropna())
        missing = (set(plan.metrics)-set(data.label.map(metric_name))) | (set(plan.statements)-found_statements) | (set(plan.companies)-set(data.company))
        if missing: progress("Missing structured evidence: " + ", ".join(sorted(missing)))
        data.attrs["plan"] = plan
        data.attrs["missing_metrics"] = sorted(missing)
        if mode=="data" or (not missing and data.base.notna().any()):
            result = data[fields]
            if on_data is not None:
                on_data(result)
            return result
        # All evidence is review-only or some metrics are absent: keep the rows,
        # and continue to focused source research rather than throwing them away.
    retrieved = retrieval_run(plan,docs,**options)
    answer = research(question,retrieved,model=model,context=context,overflow=overflow,progress=progress,
                      vision=mode=="vision",llm=llm,audit=audit,on_audit=on_audit)
    if not data.empty and audit:
        answer = "### Structured candidates\n" + data[["company","label","period","raw","unit","status","source","location"]].to_string(index=False) + "\n\n" + answer
    return "\n".join((plan.notes if audit else [n for n in plan.notes if n.startswith("Not in the index:") or "No unambiguous company" in n])+[answer])
