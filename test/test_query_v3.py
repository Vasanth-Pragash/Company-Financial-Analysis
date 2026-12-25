# Copyright (c) 2026 Vasanth Pragash
"""Regression tests for natural-language routing and independent retrieval coverage."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from decimal import Decimal

import pandas as pd
from rag_v3 import answer_question, inspect_retrieval, plan_question, ingest, embed
from rag_v3.comparison import compare
from rag_v3.query_plan import query_periods, period_sort
from rag_v3.store import DATABASE, ROOT
from rag_v3.reader import reference
from rag_v3.query_plan import PlanningError
from rag_web.context import resolve_question
from test import model_response, planned_call


def query_frame(question, response, **options):
    frames = []
    planned_call(answer_question, question, response, show_retrieval=False, on_data=frames.append, **options)
    return frames[-1]


class QueryRegression(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.db = self.folder / "test.sqlite"
        inputs = {"ALPHA": ("Alpha Bank", "4,3", "0.8,1.2"),
                  "BETA": ("Beta Bank", "3,5", "1.5,0.9"),
                  "GAMMA": ("Gamma Pharma", "9,9", "1,1")}
        for company, (name,nim,npa) in inputs.items():
            folder = self.folder/company
            folder.mkdir()
            (folder/f"{name} Investor Presentation Q2 FY26.csv").write_text(
                f"Metric,Q1 FY26,Q2 FY26\nNIM (%),{nim}\nGross NPA (%),{npa}\nROE (%),12,13\nROA (%),1,2")
            (folder/f"{name} Earnings Call Q2 FY26.txt").write_text(
                f"{name} management explained growth in digital deposits and operating costs.")
            ingest(company,folder=folder,db=self.db, validate_identity=False)

    def test_full_name_and_file_selection(self):
        plan = planned_call(plan_question, "What is the NIM for Alpha Bank in Q1 FY26?", model_response(["ALPHA"],["nim"]),db=self.db)
        self.assertEqual(plan.companies,["ALPHA"])
        self.assertEqual(plan.periods,["Q1 FY2026"])
        result = query_frame(plan.question,model_response(["ALPHA"],["nim"]),db=self.db)
        self.assertEqual(result.base.iloc[0],Decimal(".04"))
        self.assertIn("Alpha Bank Investor Presentation",result.source.iloc[0])

    def test_ranges_and_quarter_precision(self):
        self.assertEqual(query_periods("Q1-Q4 2020"),[f"Q{i} FY2020" for i in range(1,5)])
        self.assertEqual(len(query_periods("quarterly NIM across FY24-FY25")),8)
        self.assertEqual(query_periods("FY24 and FY26"),["FY2024","FY2026"])
        self.assertEqual(query_periods("Q1 FY24 to Q2 FY25"),["Q1 FY2024","Q2 FY2024","Q3 FY2024","Q4 FY2024","Q1 FY2025","Q2 FY2025"])
        self.assertEqual(period_sort("Q1 FY2026"),period_sort("2025-06-30"))

    def test_prompt_distinguishes_original_visuals_from_generated_charts(self):
        plan = planned_call(plan_question,"Plot a chart of Alpha Bank NIM for the full fiscal year FY26",model_response(["ALPHA"],["nim"]),db=self.db)
        self.assertFalse(plan.inspect_images)
        self.assertFalse(plan.read_all)
        self.assertTrue(planned_call(plan_question,"Read the original chart on page 2 of Alpha Bank's presentation",model_response(["ALPHA"],research=["Original chart"]),db=self.db).inspect_images)
        self.assertTrue(planned_call(plan_question,"Summarize the entire latest earnings call for Alpha Bank",model_response(["ALPHA"],research=["Summarize earnings call"]),db=self.db).read_all)

    def test_cross_company_per_period_rank_and_sources(self):
        q="Compare NIM, ROE, ROA and Gross NPA across all banks Q1-Q2 FY26 and rank them"
        frame=query_frame(q,model_response(["ALPHA","BETA"],["nim","roe","roa","gnpa"]),db=self.db)
        self.assertEqual(set(frame.company),{"ALPHA","BETA"})
        self.assertEqual(len(frame),16)
        self.assertEqual(frame.base.notna().sum(),16)
        ranks=frame.set_index(["company","metric","period"])["rank"]
        self.assertEqual(ranks["ALPHA","NIM","Q1 FY2026"],1)
        self.assertEqual(ranks["BETA","NIM","Q2 FY2026"],1)
        self.assertEqual(ranks["ALPHA","GNPA","Q1 FY2026"],1)
        self.assertTrue(all(frame.source.str.contains("Investor Presentation")))
        text=planned_call(answer_question,q,model_response(["ALPHA","BETA"],["nim","roe","roa","gnpa"]),db=self.db,show_retrieval=False)
        self.assertIn("Reported metric comparison",text)
        self.assertIn("provisional rank",text)

    def test_missing_combinations_and_latest_common(self):
        q="Compare NIM for Alpha Bank and Beta Bank Q1-Q3 FY26"
        frame=query_frame(q,model_response(["ALPHA","BETA"],["nim"]),db=self.db)
        self.assertEqual(len(frame),6)
        self.assertEqual(frame[frame.period=="Q3 FY2026"].base.notna().sum(),0)
        self.assertTrue(frame[frame.period=="Q3 FY2026"]["rank"].isna().all())
        latest=query_frame("Compare latest NIM across all banks",model_response(["ALPHA","BETA"],["nim"]),db=self.db)
        self.assertEqual(set(latest.period),{"Q2 FY2026"})
        last=query_frame("Compare NIM over the last 3 quarters across all banks",model_response(["ALPHA","BETA"],["nim"]),db=self.db)
        self.assertEqual(set(last.period),{"Q4 FY2025","Q1 FY2026","Q2 FY2026"})

    def test_distinct_retrieval_shots_and_document_type(self):
        result=planned_call(inspect_retrieval,"Compare NIM and ROE for Alpha Bank and Beta Bank Q1-Q2 FY26",model_response(["ALPHA","BETA"],["nim","roe"]),db=self.db,top_files=1,top_k=1,progress=lambda *_:None)
        self.assertEqual(len(result["selections"]),8)
        for item in result["selections"]:
            self.assertEqual(len(item["pages"]),1)
            self.assertEqual(item["pages"][0]["company"],item["task"].company)
        result=planned_call(inspect_retrieval,"Summarize the latest earnings call for Beta Bank",model_response(["BETA"],research=["Summarize earnings call"]),db=self.db,progress=lambda *_:None)
        self.assertTrue(all("Earnings Call" in p["source"] for item in result["selections"] for p in item["pages"]))

    @patch("rag_v3.search.client")
    @patch("rag_v3.retrieval.client")
    def test_auto_search_uses_available_vectors_without_dropping_unembedded_pages(self,retrieval,search):
        api=search.return_value
        retrieval.return_value=api
        api.list.return_value={"models":[{"model":"nomic-embed-text","digest":"test"}]}
        api.show.return_value={"modelinfo":{"test.context_length":32768}}
        api.chat.return_value = model_response(["ALPHA"],research=["digital deposits"])
        api.embed.side_effect=lambda **kw:{"embeddings":[[1.,0.] for _ in kw["input"]]}
        embed("ALPHA",files="Alpha Bank Investor Presentation Q2 FY26.csv",db=self.db)
        result=inspect_retrieval("Explain digital deposits for Alpha Bank",db=self.db,llm=True,
                                 top_files=2,top_k=2,progress=lambda *_:None)
        self.assertIn("partial hybrid",result["retrieval_mode"])
        sources={p["source"] for shot in result["selections"] for p in shot["pages"]}
        self.assertIn("Alpha Bank Earnings Call Q2 FY26.txt",sources)
        self.assertIn("Alpha Bank Investor Presentation Q2 FY26.csv",sources)
        api.embed.reset_mock()
        with self.assertRaises(PlanningError):
            inspect_retrieval("Explain digital deposits for Alpha Bank",db=self.db,llm=False)
        api.embed.assert_not_called()

    def test_unverified_values_not_ranked(self):
        plan=planned_call(plan_question,"Compare Gross NPA across all banks Q1 FY26",model_response(["ALPHA","BETA"],["gnpa"]),db=self.db)
        base=dict(label="Gross NPA (%)",period="Q1 FY2026",heading="Q1 FY26",unit="%",scope="standalone",
                  page=1,location="p. 1",source="report.pdf",kind="actual",reported=Decimal(1),raw="1",status="parsed")
        rows=[dict(base,company="ALPHA",base=Decimal(".01")),dict(base,company="BETA",base=None,status="vision review")]
        result=compare(plan,pd.DataFrame(rows),{"ALPHA":3,"BETA":3})
        self.assertTrue(result["rank"].isna().all())
        self.assertIn("review only",result.loc[result.company=="BETA","status"].iloc[0])
        # Reported balances must not substitute for an asset-quality percentage.
        rows[1].update(base=Decimal("100"),unit="INR crore",status="parsed")
        result=compare(plan,pd.DataFrame(rows),{"ALPHA":3,"BETA":3})
        self.assertTrue(pd.isna(result.loc[result.company=="BETA","value"].iloc[0]))

    def test_model_called_for_known_and_new_metrics(self):
        api = Mock()
        api.chat.return_value = {"message": {"content": json.dumps({
            "companies": ["ALPHA"],
            "reported_metrics": [{"name": "NIM", "unit_kind": "percent"},
                                 {"name": "Novel efficiency measure", "unit_kind": "multiple",
                                  "period_kind": "duration", "direction": "higher"}],
            "calculation": "", "research_questions": [], "statements": [],
        })}}
        plan = plan_question("Compare NIM and novel efficiency measure for Alpha Bank in Q1 FY26",
                             db=self.db, llm=True, api=api)
        api.chat.assert_called_once()
        self.assertTrue(plan.model_planned)
        self.assertEqual(plan.companies, ["ALPHA"])
        self.assertEqual(plan.periods, ["Q1 FY2026"])
        self.assertEqual(plan.metrics, ["nim", "novel efficiency measure"])
        self.assertEqual(plan.metric_overrides["novel efficiency measure"]["unit_kind"], "multiple")

    def test_unknown_statement_tool_does_not_block_open_research(self):
        question = "Why is Alpha Bank's profitability better and are the reasons sustainable?"
        response = model_response(["ALPHA"], statements=["profitability_analysis", "sustainability"],
                                  research_requested=True, research=["Explain recurring profitability drivers and risks"])
        plan = planned_call(plan_question, question, response, db=self.db)
        self.assertEqual(plan.statements, [])
        self.assertTrue(plan.narrative)
        self.assertIn("unsupported statement tool", " ".join(plan.notes))
        with patch("rag_v3.query.read_evidence", side_effect=lambda q, docs, **kw:
                   "Management discusses operating costs. " + reference(docs[0])) as reader:
            answer = planned_call(answer_question, question, response, db=self.db, show_retrieval=False)
        reader.assert_called()
        self.assertIn("operating costs", answer)

    def test_statement_aliases_and_research_without_focused_questions(self):
        plan = planned_call(plan_question, "Show Alpha Bank's balance sheet",
                            model_response(["ALPHA"], statements=["Balance sheet"]), db=self.db)
        self.assertEqual(plan.statements, ["balance_sheet"])
        question = "Explain Alpha Bank's sustainable profitability"
        plan = planned_call(plan_question, question,
                            model_response(["ALPHA"], statements=["financial analysis"], research_requested=True), db=self.db)
        self.assertEqual(plan.sub_questions, [question])
        self.assertTrue(plan.narrative)
        self.assertEqual(plan.research_facets[0].query, question)
        self.assertTrue(plan.research_facets[0].model_search)

    def test_comparative_followup_preserves_omitted_peer(self):
        history = [
            {"role":"assistant", "status":"complete", "standalone":"Calculate ROTA and ROIC for BETA in FY2026", "content":"Earlier values"},
            {"role":"assistant", "status":"complete", "standalone":"Calculate ROTA and ROIC for ALPHA in FY2026", "content":"Earlier values"},
        ]
        api = Mock()
        api.chat.return_value = {"message":{"content":json.dumps({"question":"Why are ROTA and ROIC better for ALPHA in FY2026 and are the reasons sustainable?", "clarification":""})}}
        question, clarification = resolve_question("Why are ROTA and ROIC better for ALPHA and are the reasons sustainable?", history,
                                                 db=self.db, model="test", api=api)
        self.assertFalse(clarification)
        self.assertIn("BETA", question)
        self.assertIn("consistent definitions", question)
        self.assertNotIn("Earlier values", question)
        api.chat.assert_called_once()
        # A direct temporal comparison is not an omitted peer reference.
        api.chat.return_value = {"message":{"content":json.dumps({"question":"Why was ROIC higher this year for ALPHA?", "clarification":""})}}
        question, _ = resolve_question("Why was ROIC higher this year for ALPHA?", history,
                                       db=self.db, model="test", api=api)
        self.assertNotIn("BETA", question)

    def test_related_followup_carries_forward_user_defined_dimension(self):
        history = [{"role":"user", "status":"complete", "content":
                    "By product portfolio I mean what the company manufactures, not geographic revenue."},
                   {"role":"assistant", "status":"complete", "standalone":"Analyze ALPHA's product portfolio.",
                    "content":"Misleading prior transcript fragments.",
                    "payload":{"audit":"### Intermediate source notes (not a completed answer)\nRaw evidence"}}]
        api = Mock()
        api.chat.return_value = {"message":{"content":json.dumps({
            "question":"Analyze BETA's manufactured product portfolio, excluding geographic revenues, in Q1 FY2026.",
            "clarification":""})}}
        question, clarification = resolve_question("How did BETA's product portfolio evolve in Q1 FY2026?",history,
                                                   db=self.db,model="test",api=api)
        self.assertFalse(clarification)
        self.assertIn("excluding geographic revenues", question)
        self.assertIn("user-defined meanings",api.chat.call_args.kwargs["messages"][0]["content"])
        self.assertIn("what the company manufactures",api.chat.call_args.kwargs["messages"][1]["content"])
        self.assertNotIn("Misleading prior transcript fragments",api.chat.call_args.kwargs["messages"][1]["content"])

    def test_model_selects_workbook_tool_without_excel_keyword(self):
        path = self.folder / "requested.xlsx"
        result = planned_call(answer_question,"Create a workbook with Alpha Bank NIM in Q1 FY26",
                              model_response(["ALPHA"],["nim"],export=True),
                              db=self.db,export_destination=path,show_retrieval=False)
        self.assertEqual(result,path)
        self.assertTrue(path.is_file())

    def test_model_clarification_stops_before_retrieval(self):
        question = "What is their return?"
        with patch("rag_v3.query.collect_documents") as collect:
            result = planned_call(answer_question,question,model_response(clarification="Which company and definition of return?"),
                                  db=self.db,show_retrieval=False)
            collect.assert_not_called()
        self.assertEqual(result,"Which company and definition of return?")

    def test_malformed_unavailable_or_disabled_model_cannot_route_query(self):
        api=Mock()
        api.chat.return_value={"message":{"content":"invalid json"}}
        with self.assertRaises(PlanningError):
            plan_question("Explain NIM for Alpha Bank Q1 FY26",db=self.db,api=api)
        api.chat.return_value={"message":{"content":"{}"}}
        with self.assertRaises(PlanningError):
            plan_question("Explain NIM for Alpha Bank Q1 FY26",db=self.db,api=api)
        with patch("rag_v3.search.client",side_effect=ConnectionError), patch("rag_v3.query.collect_documents") as collect:
            with self.assertRaises(PlanningError):
                answer_question("NIM for Alpha Bank Q1 FY26",db=self.db)
            collect.assert_not_called()
        with patch("rag_v3.search.client") as factory:
            with self.assertRaises(PlanningError):
                answer_question("NIM for Alpha Bank Q1 FY26",db=self.db,llm=False)
            factory.assert_not_called()

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.reader.client")
    @patch("rag_v3.search.client")
    def test_multi_company_research_synthesizes_and_retains_subanswers(self,planner,client,reader):
        # No live LLM or vector model is required for this routing regression.
        reader.side_effect=lambda q,docs,**opts: "Reported evidence " + reference(docs[0])
        planner.return_value.chat.return_value=model_response(["ALPHA","BETA"],research=["management commentary"])
        client.return_value.chat.return_value={"message":{"content":"synthesis without valid citation"}}
        result=answer_question("Explain the latest earnings call for Alpha Bank and Beta Bank",db=self.db,
                               llm=True,show_retrieval=False,model="qwen3:14b",audit=True)
        self.assertEqual(reader.call_count,2)
        self.assertIn("### ALPHA",result)
        self.assertIn("### BETA",result)
        self.assertIn("Retrieved source pages",result)


@unittest.skipUnless(DATABASE.exists() and (ROOT/'ICICIBANK_documents'/'ICICI Bank Investor Presentation Q1 FY26.pdf').exists(),"Local bank reports required")
class RealBankComparison(unittest.TestCase):
    def test_real_peer_matrix(self):
        frame=query_frame("Compare NIM, ROE, ROA and Gross NPA across KVB, CUB and ICICI Bank Q1-Q2 FY26 and rank them",model_response(["KVB","CUB","ICICIBANK"],["nim","roe","roa","gnpa"]))
        self.assertEqual(len(frame),24)
        self.assertEqual(frame.base.notna().sum(),24)
        target=frame[(frame.company=="ICICIBANK")&(frame.metric=="GNPA")&(frame.period=="Q1 FY2026")].iloc[0]
        self.assertEqual(target.base,Decimal(".0167"))
        self.assertIn("p. 17",target.source)

    @unittest.skipUnless((ROOT/'AUROPHARMA_documents'/'Aurobindo Pharma Annual Report 2025-2026.pdf').exists(),"Local Aurobindo report required")
    def test_latest_statement_spreads(self):
        frame=query_frame("What is the latest balance sheet for Aurobindo Pharma?",model_response(["AUROPHARMA"],statements=["balance_sheet"]))
        self.assertEqual(set(frame.source),{"Aurobindo Pharma Annual Report 2025-2026.pdf"})
        self.assertEqual(set(frame.location),{"p. 155","p. 201"})
        self.assertIn("2026-03-31",set(frame.period))
        self.assertEqual(set(frame.scope),{"standalone","consolidated"})


if __name__ == "__main__":
    unittest.main()

