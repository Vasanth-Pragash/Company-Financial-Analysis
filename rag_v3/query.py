# Copyright (c) 2026 Vasanth Pragash
"""Orchestrate question planning, structured evidence, multi-shot reading and synthesis."""
import re
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from time import perf_counter

import pandas as pd

from .comparison import (
    actual_period,
    calculated_rows,
    compare,
    comparison_markdown,
    formula_inputs,
    recover_split_date_ratios,
    rule_for,
)
from .calculation import calculation_result
from .excel import export_excel
from .statement_export import validated_export
from .layout_recovery import recover_statement_spreads
from .lookup import lookup, metric_name
from .metric_recovery import choose_vision_model, recover_missing_metrics
from .metrics import defined_ratio, matching_metric
from .query_plan import (
    contains,
    document_periods,
    file_type,
    missing_facets,
    period_sort,
    plan_question,
    require_model,
    query_periods,
    question_parts,
)
from .reader import citations_in, read_evidence, reference, SYSTEM
from .research_evidence import (brief_markdown, driver_excerpts, research_brief, estimate_tokens, token_batches,
                               research_series, research_table_markdown)
from .retrieval import local_reranker, Retriever, tasks_for
from .store import DATABASE, pages as read_pages


def collect_documents(plan, db):
    if not plan.companies:
        raise LookupError("No requested company is available in the index. " + " ".join(plan.notes))
    docs = list(read_pages(plan.companies, files=plan.files, pages=plan.page_numbers, db=db))
    if plan.document_types and not plan.files and not (plan.statements and plan.export_requested):
        docs = [p for p in docs if file_type(p) in plan.document_types]
    if not docs:
        raise LookupError("No indexed pages match the requested source type/location.")
    return recover_statement_spreads(docs,plan.statements) if plan.statements and not plan.export_requested else docs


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
                annual_files = [doc for doc in docs if doc["company"]==company and file_type(doc)=="annual report"]
                newest_annual = max((order(p) for doc in annual_files for p in document_periods(doc)),default=0)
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


def retrieval_run(plan, docs, *, db, llm, top_files, top_k, embed_model, vector_backend,
                  progress, rerank_model, tasks=None, on_audit=None):
    started = perf_counter()
    ranker = None
    if rerank_model:
        try:
            ranker = local_reranker(rerank_model)
        except Exception as error:
            progress(f"Local cross-encoder unavailable ({type(error).__name__}); using rank fusion.")
    jobs = tasks if tasks is not None else tasks_for(plan)
    use_embeddings = llm and not (plan.read_all and all(task.purpose=="narrative" for task in jobs))
    with Retriever(docs,plan,db=db,llm=use_embeddings,top_files=top_files,top_k=top_k,
                   embed_model=embed_model,vector_backend=vector_backend,progress=progress,
                   reranker=ranker) as retriever:
        retriever.prepare_queries(jobs)
        for i, task in enumerate(jobs,1):
            selected = retriever.select(task)
            progress(f"Retrieval {i}/{len(jobs)} | {task.company} | {task.metric or 'research'} {task.period} | {len(selected)} pages")
        if on_audit is not None:
            on_audit(f"### Retrieval\n{retriever.vector_status}; {len(jobs)} tasks; {perf_counter()-started:.1f}s.")
        return dict(plan=plan, selections=retriever.selections, retrieval_mode=retriever.vector_status,
                    elapsed_seconds=perf_counter()-started)


def inspect_retrieval(question, company=None, *, files=None, db=DATABASE, top_files=10,
                      top_k=8, embed_model="nomic-embed-text", vector_backend="chroma", model="qwen3:14b",
                      llm=True, progress=print, rerank_model=None, **filters):
    """Inspect the same independent retrieval shots used for research, without answering."""
    require_model(llm)
    plan = plan_question(question,company=company,files=files,db=db,model=model,**filters)
    if plan.clarification:
        raise LookupError(plan.clarification)
    docs = collect_documents(plan,db)
    result = retrieval_run(plan,docs,db=db,llm=llm,top_files=top_files,top_k=top_k,embed_model=embed_model,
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


def supported_citations(answer, docs, verified_refs=()):
    """Unknown file/page references cannot masquerade as verification."""
    allowed = {reference(p) for p in docs}
    citations = citations_in(answer)
    # The reconciled table may cite a different filing from the commentary
    # retrieval. Those verified references are allowed, but a driver answer
    # still needs at least one source from the independent reading.
    return bool(citations & allowed) and citations <= allowed.union(verified_refs)


def company_answer_supported(answer, docs, company, plan, verified_refs=()):
    """Validate company-scoped references, not incidental mentions of peers.

    A source may legitimately mention a competitor. The reader is given only
    the current issuer's questions and evidence, not other issuers' context.
    """
    if not supported_citations(answer, [p for p in docs if p["company"]==company], verified_refs):
        return False
    prose = re.sub(r"\[[^\[\]\n]+\s\|\s[^\[\]\n]+\s\|\s[^\[\]\n]+\]", "", answer)
    for sentence in re.split(r"[.!?\n]+",prose):
        if not re.search(r"\b(?:no (?:direct |relevant |supporting )?(?:evidence|information|data)|not (?:available|provided|disclosed)|missing|unavailable)\b",sentence,re.I):
            continue
        if any(contains(sentence,name) for peer in plan.companies if peer!=company
               for name in plan.company_aliases.get(peer,[peer]) if len(name)>=3):
            # One company's source cannot establish another company's absence.
            return False
    return True


def local_objective(text, plan):
    """Remove peer names from independent reading prompts without changing topics."""
    aliases = {alias for c in plan.companies for alias in plan.company_aliases.get(c, [c]) if len(alias)>=3}
    if not aliases:
        return text
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")(?!\w)"
    return re.sub(pattern, "the company", text, flags=re.I)


def structured_context(resolved, company):
    if resolved is None:
        return ""
    known = resolved[(resolved.company==company)&resolved.base.notna()]
    return "; ".join(f"{r.metric} {r.period}: {r.value} ({r.basis}{'; '+r.qualification if r.qualification else ''}) {r.source}"
                     for r in known.itertuples())


def reported_rows_remaining(reported, calculated_frames):
    """One result per company, metric, period and compatible accounting scope.

    Calculation attempts own their output (including unresolved inputs). Keep
    distinct verified reported values and unrelated requests; remove only the
    corresponding failed lookup from the table and UI data.
    """
    if reported is None or reported.empty or not calculated_frames:
        return reported
    names = reported.metric.tolist()
    covered = [(row.company, matching_metric(row.metric, names), row.period, row.scope)
               for frame in calculated_frames for row in frame.itertuples()]
    keep = []
    for row in reported.itertuples():
        replaced = pd.isna(row.base) and any(
            row.company == company and metric_name(row.metric) == metric
            and row.period in {period, "Unresolved period"}
            and (not row.scope or row.scope == "unspecified" or row.scope == scope)
            for company, metric, period, scope in covered)
        keep.append(not replaced)
    return reported.loc[keep].copy()


def comparison_notes(notes, *, api, model, context, budget, progress):
    """Fit independent readings into a comparison prompt without dropping firms.

    Most peer comparisons fit in one call. For wider research, ask the model
    to compress each group of notes, retaining citations and material gaps.
    The original company answers remain visible even if compression fails.
    """
    groups = list(token_batches(notes,budget))
    while len(groups)>1:
        compressed = []
        for group in groups:
            response = api.chat(model=model,messages=[{"role":"system","content":SYSTEM},
                {"role":"user","content":"Condense these company readings for a later comparative analysis. "
                 "Preserve each issuer, reporting period, material figures, definitions, original citations and disclosure gaps. "
                 "Do not rank companies or invent information.\n"+group}],
                options={"num_ctx":context,"num_predict":1536,"temperature":0},
                think=False if model.startswith("qwen3:") else None)
            value = response["message"]["content"].strip()
            original_refs, refs = citations_in(group), citations_in(value)
            if not value or response.get("done_reason")=="length" or not refs<=original_refs:
                raise RuntimeError("Comparison-note compression was incomplete or changed citations.")
            compressed.append(("Company research notes",value))
        smaller = list(token_batches(compressed,budget))
        if len(smaller)>=len(groups):
            raise RuntimeError("Comparison notes still exceed context.")
        groups=smaller
        progress(f"Condensed comparison evidence to {len(groups)} input batch(es).")
    return groups[0] if groups else ""


def research(question, retrieved, *, model, context, overflow, progress, vision_model="auto", resolved=None, audit=False, on_audit=None, on_data=None):
    """Map independent focused retrieval results, then synthesize cited subanswers."""
    selections = retrieved["selections"]
    docs = unique_pages(selections)
    plan = retrieved["plan"]
    broad_research=bool(plan.research_facets)
    research_started=perf_counter()
    company_context = {c:structured_context(resolved,c) for c in plan.companies}
    verified_refs = {c:citations_in(facts) for c,facts in company_context.items()}
    if not docs:
        return "No indexed evidence was located for the requested scope: " + ", ".join(plan.companies) + "."
    # Original-image inspection uses a local visual model only when requested.
    # Numeric gap recovery separately verifies candidate cells against sources.
    reader_model = model
    vision = False
    image_note = ""
    if plan.inspect_images:
        if vision_model and vision_model != "off":
            try:
                from .reader import client
                selected_model = choose_vision_model(client(),vision_model)
                if selected_model:
                    reader_model, vision = selected_model, True
            except Exception as error:
                progress(f"Original image reader unavailable ({type(error).__name__}: {error}).")
        image_note = ("Original-page visual readings require verification against the source."
                      if vision else "A local visual model was unavailable or disabled; this answer uses stored evidence instead of fresh image inspection.")
        if on_audit is not None:
            on_audit(image_note)
    if on_audit is not None:
        elapsed=retrieved.get("elapsed_seconds",0)
        on_audit(f"### Research execution\n{len(selections)} retrieval tasks; {len(docs)} distinct pages; retrieval {elapsed:.1f}s.")
        on_audit("### Retrieved source pages\n"+source_list(docs))
    # Group by company to reduce local-model round trips on wide comparisons.
    # Every atomic task retains its own evidence, even when read in the same call.
    grouped = defaultdict(list)
    for selection in selections:
        if selection["pages"]:
            grouped[selection["task"].company].append(selection)
    # The model chooses relevant native row IDs; Python supplies the numbers,
    # calculations, citations and chart data shared by web and notebook users.
    tables={}
    for company,group in grouped.items():
        try:
            frame=research_series(question,company,group,plan,model=model or "qwen3:14b",context=context,
                                  progress=progress,on_audit=on_audit)
        except Exception as error:
            progress(f"Numerical research unavailable ({type(error).__name__}); continuing with original source reading.")
            if on_audit is not None:
                on_audit(f"### {company}: numerical research\n{type(error).__name__}: {str(error)[:200]}")
            continue
        if not frame.empty:
            tables[company]=research_table_markdown(frame)
            verified_refs[company].update(citations_in(tables[company]))
            if on_data is not None:
                on_data(frame)
    notes = []
    # Keep the focused question list itself within context, as well as the
    # source pages. Wide multi-year research may need several map calls per
    # company. No subquestion is discarded to meet a model context limit.
    work = []
    for company, group in grouped.items():
        batch, used, seen = [], 0, set()
        for item in group:
            objective = item["task"].facet or item["task"].question.split(". Research objective:",1)[0]
            length = len(objective.encode())+8 if objective not in seen else 0
            if batch and used+length > max(512,context//5):
                work.append((company,batch))
                batch,used=[],0
                seen=set()
                length=len(objective.encode())+8
            batch.append(item)
            used += length
            seen.add(objective)
        if batch:
            work.append((company,batch))
    for company, group in work:
        selected = unique_pages(group)
        if company in tables:
            # Skip the pages already represented by the verified table only
            # when they were not also retrieved for commentary. Keep other
            # table-search results: they may disclose product details or
            # explanatory footnotes that are not in the selected series.
            table_refs=citations_in(tables[company])
            narrative_ids={p["page_id"] for p in unique_pages([s for s in group if not s["task"].table])}
            remaining=[p for p in selected if p["page_id"] in narrative_ids or reference(p) not in table_refs]
            if remaining:
                selected=remaining
        subquestions = list(dict.fromkeys(s["task"].facet or s["task"].question.split(". Research objective:",1)[0] for s in group))
        local_questions = [local_objective(q,plan) for q in subquestions]
        targets = list(dict.fromkeys(s["task"].period for s in group if s["task"].period))
        time_scope = ", ".join(targets) or "the requested or latest available periods"
        focused = (f"Analyze ONLY {company}, using only its evidence. This is an independent company reading; "
                   "peer comparison takes place later. Do not assess whether other companies have evidence.\n"
                   f"Research objective: {local_objective(question,plan)}\nReporting periods to investigate: {time_scope}\n"
                   "Use these evidence requests to guide the company-specific analysis, not as questions to repeat:\n" +
                   "\n".join(f"- {q}" for q in local_questions))
        guard = ("Answer the user's actual question concisely. Give the most relevant findings first, with exact source references. "
                 "Do not list retrieval steps, unrelated metrics, raw source passages, repeated tables or candidate lists. "
                 "Distinguish management's stated drivers from analytical hypotheses and explicitly identify missing evidence. Never fill gaps from memory.")
        if broad_research:
            numbered="\n".join(f"{i}. {part}" for i,part in enumerate(local_questions,1))
            instruction = "Address all material parts of the user's question in one concise analytical brief. "
            focused = (f"Research {company} independently. {instruction}"
                       f"Research objective: {local_objective(question,plan)}\n"
                       f"Reporting periods to investigate: {time_scope}\nRequested evidence objectives:\n{numbered}")
            guard += (" Give an analyst's evidence-grounded interpretation, not just an extractive summary. "
                      "Lead with the conclusion, then one compact table or a few short bullets for material changes and drivers. Do not use the evidence objectives as repetitive output headings. "
                      "Respect the requested economic dimension. Product/service mix is not geographic segmentation; geography can explain a change but must not replace the requested categories. "
                      "For changes over time, present a concise period-by-period table when comparable values exist. Keep the actual source labels and units; "
                      "explicitly address each requested period, including gaps; do not replace the requested series with only the latest observation. "
                      "distinguish amounts, shares, changes, overlapping categories and their denominators. Do not equate a portfolio share with profitability. "
                      "Use reported shares where available; simple derived shares or growth rates require explicit compatible inputs, formula and citations, and must be labelled calculated. "
                      "Use appropriate industry economics and observable return proxies when the requested return measure is not disclosed or not comparable. Explain the proxy, not a fictitious ROIC. "
                      "Assess organic growth by distinguishing internal expansion/volume/mix from acquisitions, FX and transient effects. Assess profitability using reported profit or margins, not sales growth. "
                      "Assess sustainability using actual recurring drivers, capacity utilisation, pricing, competition and relevant risks; clearly separate management expectations from actual outcomes. "
                      "Discuss future prospects only as conditional analysis grounded in reported performance, capital needs, risks and management commentary. "
                      "Identify the specific missing company-period or metric, and continue with all available evidence. Never treat unrelated or earlier data as the requested quarter.")
        if company in tables:
            guard += ("\nA source-backed numerical table will be displayed separately. Use it as the authoritative reported series and do NOT reproduce it or re-list every figure. "
                      "Explain the meaningful changes and their implications, citing underlying reports; never infer a missing product profit or sales value. "
                      "If separate figures for another requested category are not recovered, say so rather than claiming the category does not exist or treating a geographic segment as a product.\n"+tables[company].replace("\\|","|"))
        if resolved is not None:
            facts = company_context[company]
            if facts and len(facts.encode())<context//4:
                guard += " The verified structured results are " + facts + ". Do not replace these or confuse durations."
            guard += (" Do not recalculate or repeat the supplied structured results, or claim a supplied verified result is missing. "
                      "Other requested evidence, including numerical business breakdowns not covered by those results, still needs to be read and cited. "
                      "Explain causes only where requested and supported; label hypotheses. Unresolved values remain review-only.")
        guard += f" Discuss only {company}; never claim that another company's figures or reports are missing. Separate actual results from guidance and forecast."
        progress(f"Reading {company}: {len(subquestions)} subquestions, {len(selected)} pages")
        answer = ""
        reason = "Model did not identify sufficient cited commentary."
        try:
            answer = read_evidence(focused,selected,vision=vision,model=reader_model,
                                   context=context,overflow=overflow,progress=progress,
                                   task_suffix=guard,research_mode=broad_research,on_audit=on_audit)
            if not company_answer_supported(answer,selected,company,plan,verified_refs[company]):
                reason = "Model response lacked valid company-scoped citations."
                answer = ""
        except Exception as error:
            if overflow == "raise" and isinstance(error, ValueError):
                raise
            progress(f"Local source reading failed ({type(error).__name__}: {error})")
            reason = f"Local source reading failed ({type(error).__name__}): {str(error)[:400]}"
            answer = ""
        # A cited, partial answer is still useful. A disclosure gap in one
        # period or metric must never erase the remaining evidence.
        denied_evidence = not citations_in(answer) and bool(re.search(r"\bno (?:direct |supporting |relevant )?evidence\b",answer,re.I))
        if not answer or denied_evidence:
            # A failed model call is not a finding of absent evidence. A
            # deterministic excerpt from a contemporary verified source remains
            # useful even when generation is unavailable or length-limited.
            if broad_research:
                # Never duplicate a verified numeric table or surface the raw
                # map-stage model notes in the client-facing fallback.
                facets=[f for f in plan.research_facets if not (company in tables and f.table)]
                sections,_=research_brief(group,facets,company,reference)
                excerpts=brief_markdown(sections) if any(evidence for _,evidence in sections) else ""
                if resolved is not None:
                    drivers=driver_excerpts(company,selected,plan.metrics,plan.periods,resolved)
                    if drivers:
                        excerpts += "\n\n**Period-specific source commentary:**\n\n"+drivers
            else:
                excerpts = driver_excerpts(company,selected,plan.metrics,plan.periods,resolved)
            if excerpts:
                if denied_evidence:
                    reason = "Model claimed evidence was absent despite relevant source commentary."
                    answer = ""
                answer = (answer+"\n\n" if answer else
                          "**Model analysis incomplete.** These retrieved source excerpts are provided for verification, not as a completed model interpretation.\n\n") + (excerpts if broad_research else
                    "**Relevant source commentary** (direct excerpts; the filing period is shown, not an inferred causal attribution):\n\n"+excerpts)
            elif not answer:
                answer = "The model analysis could not be completed; this does not establish that the retrieved reports lack evidence. Inspect the cited pages for further analysis."
            if on_audit is not None:
                detail = "Some source batches failed; successful readings were preserved." if "Partial model reading:" in answer else reason
                on_audit(f"### {company}: source-reading status\n{detail}")
        elif broad_research:
            # An otherwise grounded answer is retained. Only genuinely omitted
            # explicit facets get a focused second reading, not a full rerun.
            explicit_parts=set(question_parts(question))
            # Model-directed evidence searches are not mandatory answer
            # headings. Avoid another expensive read merely because the
            # synthesized brief uses different wording or structure.
            expected=[f for f in plan.research_facets if f.question in subquestions and not f.model_search and f.question in explicit_parts]
            outstanding=missing_facets(answer,expected)
            if outstanding:
                gaps=[s for s in group if s["task"].facet in {f.question for f in outstanding}]
                gap_docs=unique_pages(gaps)
                extra=""
                if gap_docs:
                    try:
                        extra=read_evidence("Answer only these unanswered parts for "+company+":\n"+
                            "\n".join(local_objective(f.question,plan) for f in outstanding),gap_docs,vision=vision,
                            model=reader_model,context=context,overflow=overflow,progress=progress,task_suffix=guard,
                            research_mode=True,on_audit=on_audit)
                        if not company_answer_supported(extra,gap_docs,company,plan,verified_refs[company]):
                            extra=""
                    except Exception as error:
                        progress(f"Focused coverage repair failed ({type(error).__name__}).")
                        extra=""
                if not extra:
                    sections,_=research_brief(gaps,outstanding,company,reference)
                    extra=brief_markdown(sections)
                answer += "\n\n### Additional requested research\n"+extra
        if company in tables and not answer:
            answer="The reported figures are available, but a reliable analytical conclusion could not be generated."
        notes.append((company,answer))
    for company in plan.companies:
        if company not in grouped:
            notes.append((company,"No source pages were retrieved for this company under the requested scope. No conclusion can be drawn for it."))
    if len(notes) == 1:
        final = notes[0][1]
    else:
        # The comparison is an additional step after the independent reads.
        # Never replace a successful company analysis with a lossy synthesis.
        from .reader import client
        facts = "\n".join(f"{c}: {company_context[c]}" for c in plan.companies) if resolved is not None else ""
        if tables:
            facts += "\n"+"\n".join(tables.values()).replace("\\|","|")
        final = "\n\n".join(f"### {name}\n{note}" for name,note in notes)
        note_refs = set().union(*(citations_in(note) for _,note in notes)) | citations_in(facts)
        evidenced = {p["company"] for p in docs if reference(p) in note_refs}
        budget = context-4096-estimate_tokens(question+facts+SYSTEM)
        if budget>=1200 and evidenced:
            try:
                api = client()
                chosen_model = model or "qwen3:14b"
                combined = comparison_notes(notes,api=api,model=chosen_model,context=context,budget=budget,progress=progress)
                response = api.chat(model=chosen_model,messages=[{"role":"system","content":SYSTEM},
                    {"role":"user","content":f"Answer the comparative question directly using the company readings. Cover every requested company: {', '.join(plan.companies)}. Retain citations from each company with usable evidence, conflicts, gaps and material qualifications. Separate documented facts from hypotheses. Compare like-for-like categories and periods, explain meaningful differences in definitions, and do not turn a proxy into the requested measure. If the user asks which is best, explain the criteria, give the strongest supported conditional conclusion, and identify companies or periods that cannot be assessed; do not invent scores or forecast values. Do not repeat the company summaries or claim verified figures are missing.\nQuestion: {question}\nVerified structured context:\n{facts}\nCompany readings:\n{combined}"}],
                    options={"num_ctx":context,"num_predict":3072,"temperature":0},think=False if (model or "qwen3:14b").startswith("qwen3:") else None)
                candidate = response["message"]["content"].strip()
                refs = citations_in(candidate)
                cited_companies = {p["company"] for p in docs if reference(p) in refs}
                if (response.get("done_reason")!="length" and refs and refs<=note_refs
                        and evidenced<=cited_companies):
                    if any(f.model_search for f in plan.research_facets):
                        if on_audit is not None:
                            on_audit("### Individual company readings\n"+final)
                        final="### Comparative assessment\n"+candidate
                    else:
                        final += "\n\n### Commonalities and differences\n"+candidate
            except Exception as error:
                progress(f"Synthesis unavailable ({type(error).__name__}); preserving all subanswers.")
        if "### Commonalities and differences" not in final and "### Comparative assessment" not in final and len(plan.companies)>1:
            final += "\n\nA fully grounded cross-company synthesis was not completed; the individual evidence above remains available."
    if tables:
        final="\n\n".join([*tables.values(),final])
    if on_audit is not None:
        on_audit(f"### Research reading time\n{perf_counter()-research_started:.1f}s (including fallback and synthesis).")
    return (final + ("\n\n"+image_note if image_note else "")
            + ("\n\n### Retrieved source pages (PDF positions / slide / sheet)\n" + source_list(docs) if audit else ""))


def answer_question(question, company=None, *, files=None, excel=None,
                    db=DATABASE, model=None, context=16384, top_k=8, top_files=10,
                    overflow="batch", embed_model="nomic-embed-text", vector_backend="chroma",
                    progress=print, llm=True, rerank_model=None, show_retrieval=True,
                    metrics=None, statements=None, periods=None, scope=None, pages=None,
                    annual_only=False, include_nonactual=False, on_data=None,
                    fallback_full_files=1, fallback_full_scan=False, fallback_vision_model="auto",
                    fallback_vision_pages=3,
                    metric_overrides=None, audit=False, on_audit=None, export_destination=None, existing_workbook=None):
    """Answer naturally; on_data receives the same verified tables used in the answer."""
    require_model(llm)
    if overflow not in {"batch","raise"}:
        raise ValueError("Choose overflow=batch or raise.")
    if not isinstance(fallback_full_files,int) or fallback_full_files<0:
        raise ValueError("fallback_full_files must be a non-negative integer.")
    if not isinstance(fallback_vision_pages,int) or fallback_vision_pages<0:
        raise ValueError("fallback_vision_pages must be a non-negative integer.")
    if not show_retrieval:
        progress = lambda *args: None
    start=perf_counter()
    progress("Interpreting question with the local language model")
    attached_kinds = None
    if existing_workbook:
        from .excel import workbook_statement_kinds
        attached_kinds = workbook_statement_kinds(existing_workbook)
    plan = plan_question(question,company=company,files=files,db=db,metrics=metrics,periods=periods,
                         statements=statements,scope=scope,pages=pages,annual_only=annual_only,
                         model=model or "qwen3:14b",context=context,workbook_kinds=attached_kinds)
    _, explicit_formulas = defined_ratio(question)
    plan.metric_overrides.update({**explicit_formulas,**{metric_name(name):fields for name,fields in (metric_overrides or {}).items()}})
    if plan.clarification:
        return plan.clarification
    # Preserve the explicit quoted-ratio API even when the model's plan uses
    # a different description or calls it a derived metric.
    if explicit_formulas:
        plan.metrics = list(dict.fromkeys([*plan.metrics,*explicit_formulas]))
    explicit_calculation = bool(plan.calculation_request) and not explicit_formulas
    export_requested = bool(excel or plan.export_requested or existing_workbook)
    if existing_workbook and not plan.statements:
        plan.statements = attached_kinds
        if not plan.statements:
            raise LookupError("No identifiable financial statement tabs. Specify the requested statement and company.")
    if export_requested and plan.statements:
        # Full-statement exports must not use the permissive metric/evidence exporter.
        plan.export_requested = True
        docs = collect_documents(plan, db)
        output = excel or export_destination or datetime.now().strftime("Financials_%Y%m%d_%H%M%S.xlsx")
        return validated_export(plan, docs, output, model=model or "qwen3:14b", context=context,
                                progress=progress, on_audit=on_audit, vision_model=fallback_vision_model,
                                existing_workbook=existing_workbook)
    for metric in plan.metrics: rule_for(plan,metric)
    final_plan = None
    inputs, formulas = formula_inputs(plan)
    if formulas:
        if export_requested:
            raise ValueError("Custom ratio calculations currently support chat and structured data output, not direct workbook export.")
        final_plan = plan
        plan = replace(plan,metrics=inputs,comparison=True)
    progress(f"Companies: {', '.join(plan.companies)} | metrics: {plan.metrics} | periods: {plan.periods or ['auto']} | {len(plan.sub_questions)} planned research questions")
    for note in plan.notes: progress(note)
    docs = collect_documents(plan,db)
    if on_audit is not None:
        on_audit(f"### Query planning\n{perf_counter()-start:.1f}s to resolve the research scope and load indexed source metadata. "
                 f"Companies: {', '.join(plan.companies)}; metrics: {', '.join(plan.metrics) or 'none'}; "
                 f"periods: {', '.join(plan.periods) or 'inferred'}; {len(docs)} eligible pages. "
                 "Model-directed plan: yes."
                 + (f" Calculation objective: {plan.calculation_request}." if plan.calculation_request else "")
                 + (" Research: "+"; ".join(f.question for f in plan.research_facets)+"." if plan.research_facets else "")
                 + " " + " ".join(plan.notes))
    # A formula or decomposition is a different task from a reported KPI
    # lookup, even when the words in its denominator match indexed metrics.
    calculated_frames = []
    calculated_answer = ""
    calculation_options = dict(db=db,model=model,context=context,progress=progress,
                               on_data=calculated_frames.append,on_audit=on_audit)

    def combined_data(reported=None):
        reported = reported_rows_remaining(reported, calculated_frames)
        frames = ([reported] if reported is not None and not reported.empty else []) + calculated_frames
        return pd.concat(frames,ignore_index=True) if len(frames)>1 else frames[0] if frames else None

    def publish_data(reported=None):
        frame = combined_data(reported)
        if frame is not None and on_data is not None:
            on_data(frame)
        return frame

    if explicit_calculation and final_plan is None:
        if export_requested:
            return "Derived financial calculations currently support chat and data output, not direct Excel export."
        calculated = calculation_result(plan,docs,**calculation_options)
        if calculated is not None:
            # The planner may have requested a lookup and a calculation for
            # the same metric. Treat the calculation as one attempt, including
            # failures, rather than starting a second formula with new inputs.
            # The model supplies the output names even if recipe planning fails.
            attempted = [*plan.calculation_metrics,
                         *(name for frame in calculated_frames for name in frame.metric)]
            if not re.search(r"\b(?:reported|as.disclosed|published)\b", question, re.I):
                plan.metrics = [name for name in plan.metrics if not matching_metric(name, attempted)]
            # A model-planned calculation and ordinary evidence research may
            # both be needed. Preserve the numerical results for the reader
            # rather than returning early and discarding the other requests.
            if not (plan.metrics or plan.statements or plan.narrative):
                publish_data()
                return calculated
            calculated_answer = calculated
    comparison = bool(plan.metrics and not plan.statements)
    if comparison:
        plan.comparison = True
    if export_requested:
        output = excel or export_destination or datetime.now().strftime("Financials_%Y%m%d_%H%M%S.xlsx")
        if plan.latest:
            latest = structured(plan,docs,db,include_nonactual)
            if latest.empty:
                raise LookupError("No structured latest report data recovered; inspect the original source before exporting.")
            keys = set(zip(latest.company,latest.source,latest.page))
            docs = [p for p in docs if (p["company"],p["source"],p["page"]) in keys]
        return export_excel(output,company=plan.companies,files=plan.files,db=db,documents=docs,
                            statements=plan.statements,metrics=None if plan.statements else plan.metrics,
                            periods=plan.periods,scope=plan.scope,include_nonactual=include_nonactual)
    data = structured(plan,docs,db,include_nonactual)
    options = dict(db=db,llm=True,top_files=top_files,top_k=top_k,
                   embed_model=embed_model,vector_backend=vector_backend,progress=progress,rerank_model=rerank_model,on_audit=on_audit)
    if comparison:
        fiscal = {p["company"]:p["fiscal_end"] for p in docs}
        # A requested company with no matching source type still receives a missing row.
        fiscal.update({c:3 for c in plan.companies if c not in fiscal})
        result = compare(plan,data,fiscal)
        if result.attrs["periods"]==["Unresolved period"] and plan.latest:
            # A filing date is a search target, never proof of a reported value.
            candidates = {p for doc in docs for p in document_periods(doc)}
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
            gap_retrieval = retrieval_run(plan,docs,tasks=tasks_for(plan,missing),**options)
            recovered = recover_missing_metrics(gap_retrieval,docs,model=model,context=context,
                            llm=True,progress=progress,full_files=fallback_full_files,
                            full_scan=fallback_full_scan,vision_model=fallback_vision_model,
                            vision_pages=fallback_vision_pages)
            if not recovered.empty:
                data = pd.concat([data,recovered],ignore_index=True)
                result = compare(plan,data,fiscal,requested_periods=result.attrs["periods"])
                progress(f"Reconciled source evidence: {len(missing)-int(result.base.isna().sum())} additional metric cells.")
        # Let the model decide whether unseen/missing metrics are derivable.
        # This is independent of metric aliases, units, or the number of
        # requested measures. Keep reported and calculated values distinct.
        remaining = reported_rows_remaining(result, calculated_frames)
        unresolved = remaining[remaining.base.isna()]
        unresolved_metrics = list(dict.fromkeys(unresolved.metric))
        if (final_plan is None and unresolved_metrics
                and not re.search(r"\b(?:reported|as.disclosed|published)\b",question,re.I)):
            # Restrict fallback to unresolved reported metrics, not all the
            # user's questions or already computed formula outputs. Do not
            # quietly switch an explicitly quarterly request to annual data.
            observed_periods = [p for p in result.attrs["periods"] if p!="Unresolved period"]
            fallback_periods = plan.periods or observed_periods
            if not fallback_periods or all(re.fullmatch(r"FY\d{4}",p) for p in fallback_periods):
                if gap_retrieval and on_audit is not None:
                    on_audit("### Pages checked for directly reported metrics before attempting calculation\n"
                             + source_list(unique_pages(gap_retrieval["selections"])))
                objective = ("Consider deriving only these unresolved requested metrics: "
                             + ", ".join(unresolved_metrics)
                             + ". Use a consistent definition for all requested companies and periods; "
                               "return reported if they cannot usefully be derived from financial statements.")
                fallback_plan = replace(plan,calculation_request=objective,periods=fallback_periods,
                                        calculation_metrics=unresolved_metrics)
                targets = [(row.company, metric_name(row.metric), row.period) for row in unresolved.itertuples()]
                calculated = calculation_result(fallback_plan,docs,**calculation_options,fallback=True,targets=targets)
                if calculated is not None:
                    calculated_answer = "\n\n".join(filter(None,[calculated_answer,calculated]))
        if final_plan is not None:
            derived = calculated_rows(final_plan,result,formulas)
            data = pd.concat([data,derived],ignore_index=True)
            plan = final_plan
            result = compare(plan,data,fiscal,requested_periods=result.attrs["periods"])
        result.attrs["plan"] = plan
        # Tables, numerical ranks and UI charts must all see the final frame.
        resolved = publish_data(result)
        reported = reported_rows_remaining(result, calculated_frames)
        answer = comparison_markdown(reported,plan,audit=audit) if not reported.empty else ""
        if calculated_answer:
            answer = "\n\n".join(filter(None, [answer, calculated_answer]))
        missing = reported[reported.base.isna()]
        if plan.narrative:
            # The verified table has already answered the value lookups. Read
            # commentary by company and actual analysis period, not another
            # broad collection of unrelated numeric tables.
            analysis_plan = replace(plan,periods=result.attrs["periods"])
            jobs = [task for task in tasks_for(analysis_plan) if task.purpose=="narrative"]
            if not jobs:
                jobs = tasks_for(analysis_plan)
            retrieved = retrieval_run(analysis_plan,docs,tasks=jobs,**options)
            answer += "\n\n### Supporting analysis\n" + research(
                question,retrieved,model=model,context=context,overflow=overflow,progress=progress,resolved=resolved,vision_model=fallback_vision_model,audit=audit,on_audit=on_audit,on_data=on_data)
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
    if not plan.narrative and not data.empty and not plan.page_numbers:
        # Don't silently call an incomplete structured lookup a complete answer.
        fields = ["company","label","period","raw","reported","unit","base","source","location","scope","status",
                  "basis","qualification","source_quote"]
        fields = [field for field in fields if field in data]
        found_statements = set(data.get("statement",pd.Series(dtype=str)).dropna())
        missing = (set(plan.metrics)-set(data.label.map(metric_name))) | (set(plan.statements)-found_statements) | (set(plan.companies)-set(data.company))
        if missing: progress("Missing structured evidence: " + ", ".join(sorted(missing)))
        data.attrs["plan"] = plan
        data.attrs["missing_metrics"] = sorted(missing)
        if not missing and data.base.notna().any():
            result = data[fields]
            if calculated_answer:
                publish_data()
                return calculated_answer+"\n\n### Reported statements\n"+result.to_string(index=False)
            publish_data(result)
            return result
        # All evidence is review-only or some metrics are absent: keep the rows,
        # and continue to focused source research rather than throwing them away.
    resolved = publish_data()
    if calculated_answer and not plan.narrative and not plan.statements:
        return calculated_answer
    research_plan = plan
    if resolved is not None and not plan.periods and "period" in resolved:
        # Interpret derived facts alongside commentary from their actual
        # reporting years instead of unrelated old reports.
        inferred_periods = sorted({p for p in resolved.period if period_sort(p)},key=period_sort)
        if inferred_periods:
            research_plan = replace(plan,periods=inferred_periods)
    retrieved = retrieval_run(research_plan,docs,**options)
    answer = research(question,retrieved,model=model,context=context,overflow=overflow,progress=progress,
                      vision_model=fallback_vision_model,resolved=resolved,audit=audit,on_audit=on_audit,on_data=on_data)
    if calculated_answer:
        answer = calculated_answer+"\n\n### Supporting research\n"+answer
    if not data.empty and audit:
        answer = "### Structured candidates\n" + data[["company","label","period","raw","unit","status","source","location"]].to_string(index=False) + "\n\n" + answer
    return "\n".join((plan.notes if audit else [n for n in plan.notes if n.startswith("Not in the index:") or "No unambiguous company" in n])+[answer])
