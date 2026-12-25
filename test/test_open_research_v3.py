"""Regression tests for multi-part, non-KPI investment research."""
import json
import re
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

from rag_v3 import answer_question, ingest, inspect_retrieval, plan_question
from rag_v3.query import retrieval_run, research
from rag_v3.reader import (compact_evidence, reference, read_evidence, ResearchSynthesisError,
                          ResearchEvidenceUnavailable, render_research_reply)
from rag_v3.research_evidence import (estimate_tokens, token_batches,
                                      research_series, research_table_markdown, series_candidates, share_observation)
from rag_v3.retrieval import tasks_for
from rag_v3.store import DATABASE, ROOT, digest
from rag_v3.query_plan import PlanningError, document_periods, search_periods
from rag_v3.statement_export import statement_source_periods
from test import model_response, planned_call
from rag_web.presentation import build_charts


QUESTION = ("What are the alpha drivers for the Aurobindo pharma company?\n"
            "Which productline, process or forumulation makes the most money for the company?\n"
            "Any risks you see for their valuation?")


class OpenResearchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.db = root / "index.sqlite"
        folder = root / "OMEGA"
        folder.mkdir()
        (folder / "OMEGA Earnings Call Q2 FY26.txt").write_text(
            "Our growth drivers include investment in a new automated production line. "
            "Improving factory utilisation and lowering scrap should strengthen competitive margins. "
            "Management identified higher input costs and customer concentration as material risks. "
            "The machinery portfolio generated the largest revenue contribution but product profits were not disclosed.")
        ingest("OMEGA", folder=folder, db=self.db, validate_identity=False)
        self.question = QUESTION.replace("Aurobindo pharma company", "OMEGA")

    def test_planner_topics_cannot_become_required_metrics(self):
        api = Mock()
        api.chat.return_value = {"message": {"content": json.dumps({
            "companies": ["OMEGA"],
            "reported_metrics": [],
            "research_questions": ["factory growth strategy", "segment sales breakdown", "valuation risk"],
        })}}
        plan = plan_question(self.question, db=self.db, llm=True, api=api)
        self.assertEqual(plan.metrics, [])
        self.assertTrue(plan.narrative)
        self.assertEqual(len(plan.research_facets), 3)
        self.assertEqual(len(tasks_for(plan)), 3)
        self.assertIn("segment sales breakdown", " ".join(f.query for f in plan.research_facets))

    def test_reader_failure_preserves_evidence_after_model_planning(self):
        with self.assertRaises(PlanningError):
            answer_question(self.question, db=self.db, llm=False, show_retrieval=False)
        audit = []
        text = planned_call(answer_question,self.question,model_response(["OMEGA"],research=self.question.splitlines()),
                            db=self.db,show_retrieval=False,on_audit=audit.append)
        self.assertIn("Analysis incomplete", text)
        self.assertIn("does not mean the company did not disclose it", text)
        self.assertNotIn("production line", text)
        self.assertNotIn("Reported metric comparison", text)
        self.assertIn("OMEGA Earnings Call Q2 FY26.txt", "\n".join(audit))
        self.assertLess(len(text), 500)

    @patch("rag_v3.query.read_evidence", side_effect=ResearchEvidenceUnavailable("No relevant passages"))
    def test_insufficient_disclosure_has_one_clear_limitation(self, reader):
        answer = planned_call(answer_question,self.question,model_response(["OMEGA"],research=self.question.splitlines()),
                              db=self.db,show_retrieval=False)
        self.assertIn("The retrieved material did not establish the requested information",answer)
        self.assertNotIn("Search for",answer)
        self.assertNotIn("production line",answer)
        self.assertEqual(reader.call_count,1)

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.search.client")
    def test_grounded_model_interpretation_preserved(self, planner, reader):
        planner.return_value.chat.return_value = model_response(["OMEGA"],research=self.question.splitlines())
        def response(question, docs, **kwargs):
            self.assertTrue(kwargs["research_mode"])
            citation = reference(docs[0])
            return (f"### 1. Alpha drivers\nAutomation is a reported investment. {citation}\n"
                    f"**Inference:** Better utilisation could lift margins.\n"
                    f"### 2. Business mix\nMachinery leads revenue; no evidence of product-level profit. {citation}\n"
                    f"### 3. Valuation risks\nInput costs and customer concentration are material risks. {citation}")
        reader.side_effect = response
        with patch("rag_v3.query.retrieval_run", side_effect=lambda *a, **kw: retrieval_run(*a, **dict(kw, llm=False))):
            text = answer_question(self.question, db=self.db, show_retrieval=False)
        self.assertIn("Better utilisation could lift margins", text)
        self.assertIn("no evidence of product-level profit", text)
        self.assertEqual(reader.call_count, 1)

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.search.client")
    def test_partial_answer_keeps_model_limitations_without_heading_repairs(self, planner, reader):
        planner.return_value.chat.return_value = model_response(["OMEGA"],research=self.question.splitlines())
        def response(question, docs, **kwargs):
            return (f"Automation may increase efficiency. {reference(docs[0])}\n\n"
                    "**Limitations:** Product-level profit and valuation impact were not established.")
        reader.side_effect = response
        with patch("rag_v3.query.retrieval_run", side_effect=lambda *a, **kw: retrieval_run(*a, **dict(kw, llm=False))):
            text = answer_question(self.question, db=self.db, show_retrieval=False)
        self.assertEqual(reader.call_count, 1)
        self.assertIn("Product-level profit and valuation impact were not established", text)
        self.assertNotIn("Additional requested research", text)

    def test_completed_model_reply_expands_only_valid_source_ids(self):
        aliases = {"[S1]":"[OMEGA | report.pdf | p. 3]", "[S2]":"[OMEGA | report.pdf | p. 4]"}
        raw=json.dumps({"answer":"Revenue increased. [S1, S2]","limitations":"Product profit was not recovered."})
        text=render_research_reply(raw,aliases)
        self.assertIn(aliases["[S1]"],text)
        self.assertIn(aliases["[S2]"],text)
        self.assertIn("Product profit was not recovered",text)
        with self.assertRaises(ResearchSynthesisError):
            render_research_reply(json.dumps({"answer":"Unsupported. [S1] [S99]"}),aliases)

    def test_context_packing_preserves_every_text_chunk(self):
        label = "[OMEGA | report.pdf | p. 3]"
        original = " ".join(f"unique_{i:04d}" for i in range(1500))
        packets = list(token_batches([(label,original)], 500))
        self.assertGreater(len(packets), 1)
        self.assertTrue(all(estimate_tokens(part)<=500 for part in packets))
        self.assertEqual("".join(part.replace(f"\n{label}\n","") for part in packets), original)
        page = dict(company="OMEGA",source="report.pdf",location="p. 3",
                    body="Source       text.",facts="[]",markdown="Source text.",
                    semantic_summary="Source text.\n\nUnique visual evidence.")
        _, compact = compact_evidence(page)
        self.assertEqual(compact.count("Source text."), 1)
        self.assertIn("Unique visual evidence.",compact)

    def test_industry_specific_research_is_model_directed(self):
        question = "How has OMEGA's product portfolio evolved and which lines have the best growth potential?"
        response = model_response(["OMEGA"], research_requested=True, research_searches=[
            {"question":"How has the manufactured product mix changed?",
             "query":"product line production volumes machinery sales segment revenue"},
            {"question":"What supports future product growth?",
             "query":"factory utilisation order backlog capacity expansion margins investment"},
        ])
        plan = planned_call(plan_question,question,response,db=self.db)
        self.assertTrue(plan.narrative)
        self.assertEqual(plan.metrics,[])
        self.assertEqual([task.question for task in tasks_for(plan)], [
            "product line production volumes machinery sales segment revenue",
            "factory utilisation order backlog capacity expansion margins investment",
        ])
        self.assertTrue(all(task.model_search for task in tasks_for(plan)))

    def test_unconfirmed_filing_period_is_only_a_search_hint(self):
        page = {"source":"OMEGA Investor Presentation Q1 FY26.pdf", "verified_document_type":"presentation",
                "reporting_period":""}
        self.assertEqual(document_periods(page), [])
        self.assertEqual(search_periods(page), ["Q1 FY2026"])
        self.assertEqual(statement_source_periods(page), ["Q1 FY2026"])
        page["reporting_period"] = "Q2 FY2026"
        self.assertEqual(search_periods(page), ["Q2 FY2026"])
        self.assertEqual(statement_source_periods(page), ["Q2 FY2026"])

    def test_series_candidates_reject_unverified_and_conflicting_values(self):
        def fact(label, value, **extra):
            return dict(dict(label=label,period="Q1 FY2026",scope="consolidated",unit="INR crore",status="parsed",
                             raw=str(value),reported=str(value),base=str(value*10_000_000),multiplier="10000000"),**extra)
        page={"source":"report.pdf","heading":"Manufactured products","page_id":1,
              "facts":json.dumps([fact("Machinery",10),fact("Machinery",11),fact("Services",20),
                                  fact("Review only",5,origin="semantic"),fact("Bad cell",7,raw="9")])}
        candidates=series_candidates([page],["Q1 FY2026"])
        self.assertEqual([c["label"] for c in candidates],["Services"])

    def test_share_requires_matching_source_column(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"source.txt"
            path.write_text("Original table")
            page=dict(company="OMEGA",source="source.txt",location="p. 1",page_id=1,page=1,
                      path=str(path),digest=digest(path),reporting_period="Q1 FY2026")
            date="Q1 FY2026"
            fact=dict(header_line=1,column=2,period=date,unit="INR crore",scope="consolidated")
            numerator=dict(page=page,fact=fact,base=Decimal(30),reported=Decimal(30))
            total=dict(page=page,fact=dict(fact,column=3),base=Decimal(100),reported=Decimal(100))
            row=dict(source="source.txt",location="p. 1",table_group="Products")
            denominator=dict(label="Total revenue",cells={date:[total]})
            self.assertIsNone(share_observation(row,[numerator],denominator,date,{})["reported"])
            total["fact"]["column"]=2
            self.assertEqual(share_observation(row,[numerator],denominator,date,{})["reported"],Decimal(30))

    @patch("rag_v3.reader.client")
    def test_failed_research_synthesis_does_not_return_intermediate_drafts(self, factory):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"source.txt"
            path.write_text("Original text")
            docs=[dict(company="OMEGA",source="source.txt",location=f"p. {i}",page=i,path=str(path),
                       digest=digest(path),body="Discussion of machinery production and operating margins. "*120,
                       facts="[]",markdown="",semantic_summary="",warning="",semantic_status="native") for i in (1,2)]
            api=factory.return_value
            api.show.return_value={}
            def respond(**kwargs):
                prompt=kwargs["messages"][1]["content"]
                if "This is evidence extraction" in prompt:
                    return {"message":{"content":json.dumps({"selected":["E1","invented-id"]})}}
                raise RuntimeError("Simulated synthesis failure")
            api.chat.side_effect=respond
            audit=[]
            with self.assertRaises(ResearchSynthesisError):
                read_evidence("How did production evolve?",docs,context=8192,research_mode=True,
                              progress=lambda *_:None,on_audit=audit.append)
            self.assertTrue(any("Intermediate source notes" in detail and "Discussion of machinery production" in detail for detail in audit))
            self.assertTrue(any("Synthesis failure" in detail for detail in audit))

    @patch("rag_v3.reader.client")
    @patch("rag_v3.query.read_evidence")
    def test_partial_comparison_keeps_unavailable_company_and_synthesizes(self, reader, client):
        plan = planned_call(plan_question,"Compare OMEGA's growth potential with another company",model_response(
            ["OMEGA"], research=["Growth prospects"]),db=self.db)
        # Simulate a requested peer with no permitted or available source pages.
        from rag_v3.query import collect_documents
        docs = collect_documents(plan,self.db)
        plan.companies.append("PEER")
        r = retrieval_run(plan,docs,db=self.db,llm=False,top_files=2,top_k=2,embed_model="unused",
            vector_backend="chroma",progress=lambda *_:None,rerank_model=None)
        citation = reference(docs[0])
        reader.return_value = f"Reported investment in production; additional return data is not disclosed. {citation}"
        client.return_value.chat.return_value = {"message":{"content":f"OMEGA has a documented investment initiative. {citation} PEER cannot be assessed."}}
        result = research(plan.question,r,model="test",context=16384,overflow="batch",progress=lambda *_:None)
        self.assertIn("Coverage limitations",result)
        self.assertIn("No source pages were retrieved",result)
        self.assertIn("Comparative assessment",result)
        self.assertIn("PEER cannot be assessed",result)


BANK_QUESTION = ("How has the product portfolio for ICICI, CUB and KVB evolved over Q1-Q4 2026? "
                 "Which has the most potential for organic growth and a good ROIC?")
BANK_SEARCHES = [
    {"question":"How did the loan book mix evolve by quarter?",
     "query":"loan book composition advances portfolio sectoral deployment retail corporate commercial mortgages credit cards gold loans gross advances mix"},
    {"question":"What supports organic growth and capital returns?",
     "query":"advances growth loan growth ROA ROE return on assets return on equity net interest margin credit cost capital adequacy management outlook"},
]


@unittest.skipUnless(DATABASE.exists() and (ROOT/"ICICIBANK_documents").exists(),"Local bank index required")
class ActualBankPortfolioResearch(unittest.TestCase):
    def test_exact_question_preserves_all_banks_and_retrieves_quarterly_mix(self):
        response = model_response(["ICICIBANK","CUB","KVB"], research_requested=True,
                                  research_searches=BANK_SEARCHES)
        result = planned_call(inspect_retrieval,BANK_QUESTION,response,db=DATABASE,top_k=5,
                              progress=lambda *_:None)
        plan = result["plan"]
        self.assertEqual(set(plan.companies), {"ICICIBANK","CUB","KVB"})
        self.assertEqual(plan.periods, [f"Q{i} FY2026" for i in range(1,5)])
        mixes = [s for s in result["selections"] if s["task"].facet==BANK_SEARCHES[0]["question"]]
        self.assertEqual(len(mixes),12)
        for selection in mixes:
            task = selection["task"]
            self.assertTrue(selection["pages"])
            self.assertTrue(all(p["company"]==task.company for p in selection["pages"]))
            self.assertTrue(any(task.period in search_periods(p) for p in selection["pages"]))
            self.assertTrue(any(any(word in p["heading"].lower() for word in ("portfolio","loan book","advances"))
                                for p in selection["pages"]))
        self.assertNotIn("ICICI_Lombard",plan.companies)

    def test_omitted_ambiguous_company_gets_model_resolution(self):
        api = Mock()
        api.chat.side_effect = [model_response(["CUB","KVB"],research=["Loan mix"]),
                               model_response(["ICICI Bank","CUB","KVB"],research=["Loan mix"])]
        plan = plan_question(BANK_QUESTION,db=DATABASE,api=api)
        self.assertEqual(set(plan.companies), {"ICICIBANK","CUB","KVB"})
        self.assertEqual(api.chat.call_count,2)

    def test_unresolved_abbreviation_is_not_silently_omitted(self):
        api = Mock()
        api.chat.return_value = model_response(["CUB","KVB"],research=["Loan mix"])
        plan = plan_question(BANK_QUESTION,db=DATABASE,api=api)
        self.assertEqual(set(plan.companies), {"CUB","KVB"})
        self.assertTrue(any("No unambiguous company match for ICICI" in note for note in plan.notes))


@unittest.skipUnless(DATABASE.exists() and (ROOT/"AUROPHARMA_documents").exists(),"Local Aurobindo index required")
class ActualAurobindoResearch(unittest.TestCase):
    def test_actual_product_portfolio_uses_source_rows_and_chart_not_geography(self):
        question=("How has the product portfolio evolved for Auropharma from Q1 - Q4 2026? "
                  "Are these changes organic, sustainable and profitable? Or is it due to one off occurrences happening throughout the year?")
        response=model_response(["AUROPHARMA"],research_requested=True,research_searches=[
            {"question":"How did product revenue mix change in FY2026?",
             "query":"consolidated business performance product revenue formulations generic API biosimilar CDMO total revenue",
             "table":"Product and service revenue by business type, not geography"},
            {"question":"What explains recurring growth and profitability in FY2026?",
             "query":"organic volume growth product launch acquisition foreign exchange transient sales profitability EBITDA margin guidance"},
        ])
        result=planned_call(inspect_retrieval,question,response,db=DATABASE,top_k=5,progress=lambda *_:None)
        plan=result["plan"]
        self.assertEqual(len(result["selections"]),8)
        self.assertEqual(set(s["task"].period for s in result["selections"]),set(plan.periods))
        # Simulate the model selecting IDs, not financial values or new labels.
        api=Mock()
        def choose(**kwargs):
            payload=kwargs["messages"][1]["content"].split("Candidate rows:\n")[1]
            candidates=[json.loads(line) for line in payload.splitlines()]
            ids={c["label"]:c["id"] for c in candidates}
            return {"message":{"content":json.dumps({"groups":[{"title":"Product revenue",
                     "series_ids":[ids["Total Formulations"],ids["Total API"],"invented-id"],
                     "denominator_id":ids["Revenue from operations"]}]})}}
        api.chat.side_effect=choose
        frame=research_series(question,"AUROPHARMA",result["selections"],plan,model="test",context=16384,
                              progress=lambda *_:None,api=api)
        actual=frame[frame.basis=="reported"]
        self.assertEqual(actual[actual.metric=="Total Formulations"].reported.tolist(),list(map(Decimal,[6953,7325,7683,7646])))
        self.assertEqual(actual[actual.metric=="Total API"].reported.tolist(),list(map(Decimal,[916,961,963,1208])))
        self.assertEqual(actual[actual.metric=="Revenue from operations"].reported.tolist(),list(map(Decimal,[7868,8286,8646,8853])))
        table=research_table_markdown(frame)
        self.assertIn("7,646",table)
        self.assertIn("Aurobindo Pharma Investor Presentation Q4 FY26.pdf",table)
        self.assertNotIn("Europe",table)
        self.assertNotIn("USA",table)
        chart=build_charts(frame)[0]
        self.assertEqual(chart["unit"],"%")
        self.assertEqual([s["name"] for s in chart["series"]],["Total Formulations","Total API"])
        self.assertAlmostEqual(chart["series"][0]["values"][0],6953/7868*100)
        self.assertAlmostEqual(chart["series"][1]["values"][-1],1208/8853*100)

    def test_actual_question_offline(self):
        result = planned_call(inspect_retrieval,QUESTION,model_response(["AUROPHARMA"],research=QUESTION.splitlines()),db=DATABASE,
                                   top_k=8, progress=lambda *_:None)
        self.assertEqual(result["plan"].metrics, [])
        self.assertEqual(len(result["selections"]), 3)
        pages = {p["page_id"] for s in result["selections"] for p in s["pages"]}
        self.assertLessEqual(len(pages), 24)
        audit=[]
        answer = planned_call(answer_question,QUESTION,model_response(["AUROPHARMA"],research=QUESTION.splitlines()),
                              db=DATABASE,top_k=8,show_retrieval=False,on_audit=audit.append)
        self.assertIn("Analysis incomplete", answer)
        self.assertIn("Retrieved source pages", "\n".join(audit))
        self.assertNotIn("Search for", answer)
        self.assertNotIn("Reported metric comparison", answer)


@unittest.skipUnless(DATABASE.exists() and (ROOT/"SUNPHARMA_documents").exists(), "Local Sun Pharma index required")
class ActualSunResearch(unittest.TestCase):
    @patch("rag_v3.reader.client")
    def test_quarterly_prose_evidence_reaches_final_synthesis(self, factory):
        question = ("How has the product portfolio evolved for Sunpharma from Q1 - Q4 2026? "
                    "Are these changes organic, sustainable and profitable? Or due to one off occurrences?")
        response = model_response(["SUNPHARMA"], research_requested=True, research_searches=[
            {"question":"How did product and service revenues change?",
             "query":"global innovative medicines sales generic branded generics portfolio product revenue",
             "table":"Reported product and service revenue by business type"},
            {"question":"What drives recurring versus exceptional growth and profitability?",
             "query":"milestone income generic competition growth EBITDA gross margin foreign exchange acquisition R&D product mix"},
        ])
        result = planned_call(inspect_retrieval, question, response, db=DATABASE, top_k=5, progress=lambda *_:None)
        pages = {(p["source"],p["page"]):p for s in result["selections"] for p in s["pages"]}
        # These values are disclosed in the earnings-call narrative, not
        # native table cells. Verify the relevant actual pages were retrieved.
        expected = [(1,4,"$311 million"),(2,3,"USD313 million"),(3,4,"US$423 million"),(4,3,"US$ 354 million")]
        docs, facts = [], {}
        for quarter,location,amount in expected:
            page = pages[(f"Sun Pharma Earnings Call Q{quarter} FY26.pdf",location)]
            self.assertIn(amount," ".join(page["body"].split()))
            docs.append(page)
            facts[reference(page)] = f"Q{quarter} FY26 innovative medicine sales: {amount}."
        page = pages[("Sun Pharma Earnings Call Q3 FY26.pdf",3)]
        self.assertIn("US$55 million"," ".join(page["body"].split()))
        docs.append(page)
        facts[reference(page)] = "Q3 FY26 included milestone income of US$55 million."
        api = factory.return_value
        api.show.return_value = {}
        def respond(**kwargs):
            prompt = kwargs["messages"][1]["content"]
            if "This is evidence extraction" in prompt:
                passages = re.split(r"(?m)^\[(E\d+)\]\n",prompt)
                selected = [key for key,body in zip(passages[1::2],passages[2::2])
                            if any(amount in " ".join(body.split()) for _,_,amount in expected)
                            or "US$55 million" in " ".join(body.split())]
                return {"message":{"content":json.dumps({"selected":selected})}}
            # Verify all material quarters and exceptional income survived the
            # map stage, then simulate the final model's citation-ID response.
            prompt = " ".join(prompt.split())
            for _,_,amount in expected:
                self.assertIn(amount,prompt)
            self.assertIn("US$55 million",prompt)
            ids={ref:f"[S{i}]" for i,ref in enumerate(sorted(facts),1)}
            summary = (f"Innovative medicine sales rose from $311 million in Q1 {ids[reference(docs[0])]} "
                       f"to $354 million in Q4 {ids[reference(docs[3])]}. Q3's $423 million {ids[reference(docs[2])]} "
                       f"must be assessed alongside $55 million milestone income {ids[reference(page)]}.")
            return {"message":{"content":json.dumps({"answer":summary,"limitations":"Product-level profit was not established."})}}
        api.chat.side_effect = respond
        answer = read_evidence(question,docs,context=16384,research_mode=True,progress=lambda *_:None)
        self.assertIn("milestone income",answer)
        self.assertIn("Product-level profit was not established",answer)
        self.assertIn(reference(docs[0]),answer)
        self.assertNotIn("[S1]",answer)
        self.assertNotIn("Search for",answer)


if __name__ == "__main__":
    unittest.main()
