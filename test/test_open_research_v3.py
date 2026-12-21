"""Regression tests for multi-part, non-KPI investment research."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag_v3 import answer_question, ingest, inspect_retrieval, plan_question
from rag_v3.query import retrieval_run
from rag_v3.reader import compact_evidence, reference
from rag_v3.research_evidence import business_breakdown, estimate_tokens, token_batches
from rag_v3.retrieval import tasks_for
from rag_v3.store import DATABASE, ROOT
from rag_v3.query_plan import PlanningError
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
