"""Regression tests for multi-part, non-KPI investment research."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag_v3 import answer_question, ingest, inspect_retrieval, plan_question
from rag_v3.query import retrieval_run, research
from rag_v3.reader import compact_evidence, reference
from rag_v3.research_evidence import business_breakdown, estimate_tokens, token_batches
from rag_v3.retrieval import tasks_for
from rag_v3.store import DATABASE, ROOT
from rag_v3.query_plan import PlanningError, document_periods, search_periods
from test import model_response, planned_call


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
        text = planned_call(answer_question,self.question,model_response(["OMEGA"],research=self.question.splitlines()),db=self.db,show_retrieval=False)
        self.assertIn("Source-grounded research brief", text)
        self.assertIn("OMEGA Earnings Call Q2 FY26.txt", text)
        self.assertIn("production line", text)
        self.assertNotIn("Reported metric comparison", text)
        for part in self.question.splitlines():
            self.assertIn(part, text)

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

    def test_revenue_subtotals_require_reconciliation(self):
        def fact(label, value):
            return {"label":label,"period":"Q2 FY2026","unit":"INR crore",
                    "status":"parsed","origin":"native","reported":str(value),"base":value}
        page = {"body":"Consolidated business performance: revenue by segment",
                "heading":"Revenue breakdown",
                "facts":json.dumps([fact("Total Machinery",70),fact("Total Services",30),fact("Total Revenue",100)])}
        _, text = business_breakdown([page])
        self.assertIn("70.0%", text)
        self.assertIn("Revenue is not product-level profit", text)
        page["facts"] = json.dumps([fact("Total Machinery",70),fact("Total Services",40),fact("Total Revenue",100)])
        _, text = business_breakdown([page])
        self.assertNotIn("Largest disclosed revenue subtotal", text)
        page["facts"] = json.dumps([dict(fact("Total Machinery",70),header_line=3),
                                    dict(fact("Total Services",30),header_line=3),
                                    dict(fact("Total Revenue",100),header_line=9)])
        self.assertIsNone(business_breakdown([page]))

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.search.client")
    def test_missing_question_repairs_only_that_facet(self, planner, reader):
        planner.return_value.chat.return_value = model_response(["OMEGA"],research=self.question.splitlines())
        def response(question, docs, **kwargs):
            citation = reference(docs[0])
            if "Answer only these unanswered parts" in question:
                self.assertIn("risks you see", question)
                self.assertNotIn("alpha drivers", question)
                return f"Input costs and customer concentration are downside risks. {citation}"
            return (f"### 1. Alpha drivers\nAutomation may increase efficiency. {citation}\n"
                    f"### 2. Revenue mix\nMachinery leads disclosed sales. {citation}")
        reader.side_effect = response
        with patch("rag_v3.query.retrieval_run", side_effect=lambda *a, **kw: retrieval_run(*a, **dict(kw, llm=False))):
            text = answer_question(self.question, db=self.db, show_retrieval=False)
        self.assertEqual(reader.call_count, 2)
        self.assertIn("Automation may increase efficiency", text)
        self.assertIn("customer concentration are downside risks", text)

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
        page["reporting_period"] = "Q2 FY2026"
        self.assertEqual(search_periods(page), ["Q2 FY2026"])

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
        self.assertIn("### PEER",result)
        self.assertIn("No source pages were retrieved",result)
        self.assertIn("Commonalities and differences",result)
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
    def test_actual_question_offline(self):
        result = planned_call(inspect_retrieval,QUESTION,model_response(["AUROPHARMA"],research=QUESTION.splitlines()),db=DATABASE,
                                   top_k=8, progress=lambda *_:None)
        self.assertEqual(result["plan"].metrics, [])
        self.assertEqual(len(result["selections"]), 3)
        pages = {p["page_id"] for s in result["selections"] for p in s["pages"]}
        self.assertLessEqual(len(pages), 24)
        answer = planned_call(answer_question,QUESTION,model_response(["AUROPHARMA"],research=QUESTION.splitlines()),db=DATABASE,top_k=8,show_retrieval=False)
        self.assertIn("Total Formulations: 9,102", answer)
        self.assertIn("88.7%", answer)
        self.assertIn("Revenue is not product-level profit", answer)
        self.assertIn("Q2 FY27", answer)
        self.assertNotIn("Reported metric comparison", answer)


if __name__ == "__main__":
    unittest.main()
