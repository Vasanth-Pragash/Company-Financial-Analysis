# Copyright (c) 2026 Vasanth Pragash
"""Multi-shot, metadata-aware retrieval from the existing SQLite/Chroma stores."""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

import numpy as np

from .comparison import actual_period, rule_for
from .lookup import ALIASES, metric_name
from .layout import statement_title
from .query_plan import file_type, query_periods, period_sort, document_periods, search_periods
from .query_plan import facet_kind
from .search import chunk_groups, search_text, tokens, client, vectors, model_revision
from .vector_index import open_index


@dataclass(frozen=True)
class RetrievalTask:
    company: str
    question: str
    metric: str = ""
    period: str = ""
    unit_kind: str = "auto"
    purpose: str = "value"
    facet: str = ""
    model_search: bool = False
    table: str = ""


def tasks_for(plan, missing=None):
    """Every company/metric/period gets its own retrieval budget, not one global top-k."""
    if missing is not None:
        return [RetrievalTask(r.company, f"Find reported {r.metric} for {r.period}; verify exact metric, scope and period.",
                              r.metric.lower(), r.period,rule_for(plan,r.metric).unit_kind) for r in missing.itertuples()]
    tasks = []
    for company in plan.companies:
        for metric in plan.metrics or [""]:
            for p in plan.periods or [""]:
                if metric:
                    terms = " ".join((metric, *ALIASES.get(metric, ())))
                    tasks.append(RetrievalTask(company, f"Reported {terms} {p} {plan.scope or ''}", metric, p,rule_for(plan,metric).unit_kind))
                elif plan.statements:
                    for s in plan.statements:
                        tasks.append(RetrievalTask(company, s.replace("_", " ") + " " + p, "", p))
        if plan.narrative and plan.metrics and not (plan.model_planned and plan.research_facets):
            # Numeric retrieval favours tables. Driver research instead needs
            # contemporary commentary for each company, metric and period.
            # A single broad peer question can otherwise surface old reports.
            for metric in plan.metrics:
                terms = " ".join((metric, *ALIASES.get(metric, ())))
                for p in plan.periods or [""]:
                    question = (f"{terms} {p}: management commentary explaining changes, "
                                "business drivers, reasons, operating factors, costs, pricing, mix, volume and one-off items. "
                                f"Research objective: {plan.question}. Additional research angles: {'; '.join(plan.sub_questions)}")
                    tasks.append(RetrievalTask(company,question,period=p,purpose="narrative"))
        if plan.research_facets:
            # One independent search per user question, with planner synonyms
            # folded into that search instead of duplicating every model angle.
            for facet in plan.research_facets:
                # A model paraphrase may mention only the fiscal year while
                # the user asked for every quarter. Keep the explicit scope.
                dates = query_periods(facet.question)
                specific = [p for p in dates if p in plan.periods]
                for p in specific or plan.periods or dates or [""]:
                    tasks.append(RetrievalTask(company,facet.query,period=p,purpose="narrative",
                                               facet=facet.question,model_search=facet.model_search,table=facet.table))
        elif not plan.metrics and (plan.narrative or not plan.statements):
            # Preserve the original analysis question even if model-generated
            # subquestions focus too narrowly on retrieving metric values.
            tasks.extend(RetrievalTask(company, q,purpose="narrative") for q in dict.fromkeys([plan.question,*plan.sub_questions]))
    return list(dict.fromkeys(tasks))


class Retriever:
    def __init__(self, docs, plan, *, db, llm=True, top_files=10, top_k=8,
                 embed_model="nomic-embed-text", vector_backend="chroma", progress=print,
                 reranker=None):
        if top_k < 1 or top_files < 1:
            raise ValueError("top_k and top_files must be positive.")
        self.docs, self.plan, self.db = docs, plan, db
        self.llm, self.top_files, self.top_k = llm, top_files, top_k
        self.embed_model, self.backend, self.progress = embed_model, vector_backend, progress
        self.reranker = reranker
        self.by_company = defaultdict(list)
        self.counters, self.lengths, self.facts, self.file_periods, self.records = {}, {}, {}, {}, {}
        self.file_search_periods = {}
        self.query_vectors, self.vector_presence = {}, {}
        self._index = self._api = None
        self.vector_status = "keyword/direct evidence"
        self.selections = []
        import json
        for page in docs:
            self.by_company[page["company"]].append(page)
            pid = page["page_id"]
            counts = Counter(tokens(search_text(page)))
            self.counters[pid], self.lengths[pid] = counts, sum(counts.values())
            self.facts[pid] = json.loads(page["facts"])
            key = (page["company"], page["source"])
            self.file_periods.setdefault(key, document_periods(page))
            self.file_search_periods.setdefault(key, search_periods(page))
        self.latest_by_company = defaultdict(int)
        for (company,_),periods in self.file_search_periods.items():
            self.latest_by_company[company] = max(self.latest_by_company[company],max(map(period_sort,periods),default=0))

    def lexical(self, task, docs):
        words = set(tokens(task.question)) - set("the a are is in for of and to what how from give me reported find verify exact metric scope period".split())
        if task.facet:
            # Company names in every indexed filename do not distinguish pages.
            words -= set(tokens(" ".join(alias for names in self.plan.company_aliases.values() for alias in names)))
            words -= set("company business research which any their they makes most money see".split())
        ids = [p["page_id"] for p in docs]
        lengths = np.array([self.lengths[i] for i in ids])
        avg = max(1, lengths.mean())
        scores = np.zeros(len(docs))
        for word in words:
            freq = np.array([self.counters[i][word] for i in ids])
            weight = log((len(ids)+1)/(np.count_nonzero(freq)+.5))
            scores += weight*freq*2.2/(freq + 1.2*(.25+.75*lengths/avg))
        return scores

    def direct(self, task, page):
        if task.model_search:
            # Model-selected terminology is the evidence target. Favor direct
            # headings and table labels without a sector-specific routing list.
            terms = set(tokens(task.question))
            headings = set(tokens(page["heading"]))
            facts = self.facts[page["page_id"]]
            labels = set(tokens(" ".join(f["label"] for f in facts)))
            score = min(12, 2*len(terms & headings) + len(terms & labels))
            if task.table:
                # A quantitative request needs aligned period-specific rows,
                # not just a discussion containing the same keywords.
                actual = [f for f in facts if f.get("status")=="parsed" and f.get("base") is not None
                          and f.get("origin")!="semantic" and (not task.period or f.get("period")==task.period)]
                matched = set(tokens(" ".join(f["label"] for f in actual))) & terms
                if matched:
                    score += 12 + min(12, 3*len(matched))
            return score
        if task.facet:
            # Rank source *types of evidence* rather than counting ubiquitous
            # words like revenue or valuation in unrelated accounting notes.
            kind=facet_kind(task.facet)
            head=re.sub(r"\s+"," ",page["heading"]+" "+page["body"][:4500]).lower()
            if kind=="business_mix":
                table=bool(re.search(r"\b(?:consolidated business performance|revenue\s*(?:break[ -]*up|breakdown|mix|by business|by segment|by geography)|segment (?:revenue|results|information)|business[ -]wise (?:revenue|sales|performance))\b",head))
                if table:
                    actual={f["label"] for f in self.facts[page["page_id"]] if f.get("status")=="parsed" and f.get("base") is not None}
                    return 30+min(15,len(actual)*2)
            elif kind=="risk":
                if re.search(r"\b(?:key risks|risk factors|risk management|principal risks|material risks|risk description|risk mitigation|risk and mitigation)\b",head):
                    return 30
                if re.search(r"\b(?:fair value hierarchy|valuation techniques|accounting policies|estimation uncertainties)\b",head):
                    return -8
            elif kind=="drivers" and re.search(r"\b(?:business highlights|strategic priorit\w*|growth drivers|key business developments|performance highlights|growth strategy|business outlook)\b",head):
                return 22
        if not task.metric:
            # Statement retrieval must prefer a real primary statement, not
            # a mention of 'balance sheet' in management commentary.
            statement = next((s for s in self.plan.statements if s.replace("_"," ") in task.question),None)
            if not statement:
                return 0
            if any(f.get("statement")==statement for f in self.facts[page["page_id"]]):
                return 50
            return 25 if statement_title(page.get("heading",""))==statement else 0
        best = 0
        for fact in self.facts[page["page_id"]]:
            if metric_name(fact["label"]) != task.metric:
                continue
            points = 8
            if task.period and actual_period(fact, task.period, page["fiscal_end"],rule_for(self.plan,task.metric)):
                points += 30
            if fact.get("status") == "parsed" and fact.get("base") is not None:
                points += 8
            best = max(best, points)
        return best

    def metadata(self, task, page):
        periods = self.file_periods[(page["company"], page["source"])]
        hints = self.file_search_periods[(page["company"], page["source"])]
        score = 0
        if task.period:
            if task.period in periods: score += 18
            elif task.period in hints: score += 14  # discovery only; dates still need source evidence
            elif any(p[-4:] == task.period[-4:] for p in periods): score += 3
        if task.purpose=="narrative":
            kind = file_type(page)
            if task.facet:
                # Prefer contemporary disclosures but don't exclude older
                # evidence or documents without recognisable period filenames.
                if not task.period and not re.search(r"\b(?:historical|history|since|over time|long term)\b",task.question,re.I) and hints:
                    age = max(0,self.latest_by_company[task.company]-max(map(period_sort,hints)))
                    score += 24/(1+age/6)
                score += 5 if kind in {"annual report","presentation","transcript"} else 0
            elif kind=="transcript":
                score += 12
        if self.plan.document_types and file_type(page) in self.plan.document_types:
            score += 10
        elif task.period.startswith("Q") and file_type(page) in {"presentation", "results"}:
            score += 5
        if self.plan.latest and periods:
            score += max(period_sort(p) for p in periods)/1000
        return score

    def select(self, task):
        docs = self.by_company[task.company]
        if not docs:
            self.selections.append(dict(task=task, files=[], pages=[], fallback=False))
            return []
        lexical = self.lexical(task, docs)
        direct = np.array([self.direct(task, p) for p in docs])
        metadata = np.array([self.metadata(task,p) for p in docs])
        signal = lexical + direct
        # Select files per atomic task. Strong candidates can come from other
        # editions via comparative columns: filename period is a boost, not a filter.
        file_scores = defaultdict(float)
        for page, score in zip(docs, signal+metadata):
            file_scores[page["source"]] = max(file_scores[page["source"]], float(score))
        names = sorted(file_scores, key=lambda name: (-file_scores[name], name))[:self.top_files]
        if task.purpose=="narrative" and task.period and not self.plan.files and not self.plan.page_numbers:
            # Prefer filings from the requested period for explanations of
            # changes. Comparative numeric lookup keeps its broader search.
            contemporary = [name for name in file_scores if task.period in self.file_search_periods[(task.company,name)]]
            if contemporary:
                names = sorted(contemporary,key=lambda name:(-file_scores[name],name))[:self.top_files]
            else:
                # Comparative columns may still supply the missing quarter.
                # Prefer the same fiscal year rather than unrelated history.
                same_year = [name for name in file_scores if any(
                    p[-4:] == task.period[-4:] for p in self.file_search_periods[(task.company,name)])]
                if same_year:
                    names = sorted(same_year,key=lambda name:(-file_scores[name],name))[:self.top_files]
        if self.plan.files:
            names = list(file_scores)
        if self.plan.latest:
            # For a latest request, prefer the most recent actual indexed file
            # of the requested type, even if an older report says 'latest' more often.
            credible = {p["source"] for p,d in zip(docs,direct) if d>=25} if self.plan.statements else set()
            dated = {name: max(map(period_sort,self.file_search_periods[(task.company,name)] if task.purpose=="narrative" else self.file_periods[(task.company,name)]),default=0)
                     for name in file_scores if not credible or name in credible}
            if max(dated.values(),default=0):
                latest = max(dated.values())
                names = [name for name in names if dated.get(name) == latest] or [name for name in dated if dated[name] == latest]
        indexes = [i for i,p in enumerate(docs) if p["source"] in names]
        pool = [docs[i] for i in indexes]
        if (self.plan.read_all and task.purpose=="narrative") or self.plan.page_numbers:
            chosen = pool
            fallback = False
        else:
            semantic = self.semantic(task, pool)
            scores = np.array([signal[i]+metadata[i]*(.5 if task.facet else .25) for i in indexes])
            # Rank fusion uses independent sources of evidence, not a comparison
            # between cosine similarities and unscaled BM25 numbers.
            fused = np.zeros(len(pool))
            for vals in (scores, np.array([semantic.get(p["page_id"], -np.inf) for p in pool])):
                order = np.argsort(-vals, kind="stable")
                valid = order[np.isfinite(vals[order]) & (vals[order] > 0)]
                fused[valid] += 1/(30+np.arange(len(valid)))
            ranked = [pool[i] for i in np.argsort(-fused, kind="stable") if fused[i] > 0]
            if self.reranker and ranked:
                ranked = self.reranker(task.question, ranked[:max(self.top_k*4,self.top_k)])
            chosen = ranked[:self.top_k]
            if task.table:
                # Keep the strongest direct numeric-table match within the
                # existing retrieval budget, even if semantic search prefers
                # a commentary page with similar terminology.
                table_indexes=[i for i in indexes if direct[i]>12]
                if table_indexes:
                    strongest=docs[max(table_indexes,key=lambda i:signal[i]+metadata[i])]
                    if not any(p["page_id"]==strongest["page_id"] for p in chosen):
                        chosen=[strongest,*chosen[:self.top_k-1]]
            # Weak text/semantic matches must not return unrelated pages merely
            # because their filename contains a year. Full-file fallback reads
            # the highest ranked files via stored page artifacts, not fresh ingestion.
            fallback = not chosen or (not any(signal[i] > 0 for i in indexes) and not semantic)
            if fallback:
                best = names[:1]
                chosen = (ranked[:self.top_k] or pool[:self.top_k]) if task.facet else [p for p in pool if p["source"] in best]
        self.selections.append(dict(task=task, files=[(n,round(file_scores[n],2)) for n in names],
                                    pages=chosen, fallback=fallback))
        return chosen

    def __enter__(self):
        if not self.llm or self.plan.page_numbers:
            return self
        try:
            self._api = client()
            revision = model_revision(self._api, self.embed_model)
            self._manager = open_index(self.db,self.embed_model,self.backend,model_digest=revision)
            self._index = self._manager.__enter__()
        except Exception as error:
            self.vector_status = f"keyword/direct; vector index unavailable ({type(error).__name__}: {error})"
            self.progress(self.vector_status)
        return self

    def __exit__(self, *args):
        if self._index is not None:
            self._manager.__exit__(*args)

    def semantic(self, task, pool):
        if self._index is None or not pool:
            return {}
        try:
            missing = [dict(p,facts=p.get("query_original_facts",p["facts"]))
                       for p in pool if p["page_id"] not in self.records]
            for group in chunk_groups(missing):
                self.records[group[0].page_id] = group
            records = [r for p in pool for r in self.records.get(p["page_id"], [])]
            unchecked = [r for r in records if r.id not in self.vector_presence]
            if unchecked:
                present = self._index.present(unchecked)
                self.vector_presence.update({r.id:r.id in present for r in unchecked})
            present = {r.id for r in records if self.vector_presence[r.id]}
            valid = [r for r in records if r.id in present]
            if not valid:
                self.vector_status = "keyword/direct; no current vectors for selected files"
                return {}
            if task.question not in self.query_vectors:
                self.query_vectors[task.question] = vectors(["search_query: " + task.question], self.embed_model, self._api)[0]
            query = self.query_vectors[task.question]
            self.vector_status = "hybrid" if len(valid)==len(records) else "partial hybrid (remaining pages keyword/direct)"
            return self._index.scores(valid,query,self.top_k)
        except Exception as error:
            self.vector_status = f"keyword/direct; vector search failed ({type(error).__name__}: {error})"
            self.progress(self.vector_status)
            return {}

    def prepare_queries(self,tasks):
        """Embed independent queries in bounded batches once per research job."""
        if self._index is None:
            return
        questions = list(dict.fromkeys(task.question for task in tasks if task.question not in self.query_vectors))
        for start in range(0,len(questions),16):
            group = questions[start:start+16]
            try:
                values = vectors(["search_query: "+q for q in group],self.embed_model,self._api)
                self.query_vectors.update(zip(group,values))
            except Exception as error:
                # A malformed/oversized query must not prevent the remaining
                # individually retrieved tasks from using their own embeddings.
                self.progress(f"Batched query embeddings unavailable ({type(error).__name__}); deferring to per-task retrieval.")


def local_reranker(model_name):
    """Optional V2-style cross-encoder, local weights only; no surprise downloads."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(model_name, local_files_only=True)
    def rank(question, pages):
        values = model.predict([(question, search_text(p)) for p in pages])
        return [pages[i] for i in np.argsort(-np.asarray(values), kind="stable")]
    return rank
