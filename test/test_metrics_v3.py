"""Company-independent metric discovery, calculation, ranking and clean output."""
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

from rag_v3 import answer_question, ingest, plan_question
from rag_v3.layout import Cell, extract
from rag_v3.query import retrieval_run as actual_retrieval
from rag_v3.reader import reference
from rag_v3.store import DATABASE, ROOT
from rag_web.presentation import build_charts, markdown_html
from rag_web.context import resolve_question
from test import model_response, planned_call
import json


class MetricRegression(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.db = root / "index.sqlite"
        for company, profit, scrap, multiple, days in [("ALPHA",20,3,1.2,60),("BETA",25,2,1.8,45)]:
            folder = root/company
            folder.mkdir()
            (folder/f"{company} Manufacturing Investor Presentation Q2 FY26.csv").write_text(
                "Metric,Q2 FY26\nRevenue (INR million),100\n"
                f"Operating profit (INR million),{profit}\nScrap rate (%),{scrap}\n"
                f"Current ratio (x),{multiple}\nInventory days,{days}\n")
            ingest(company,folder=folder,db=self.db, validate_identity=False)

    def query(self, question, metrics, **kwargs):
        frames = []
        planned_call(answer_question,question,model_response(["ALPHA","BETA"],metrics),db=self.db,show_retrieval=False,on_data=frames.append,**kwargs)
        return frames[-1]

    def test_discover_custom_metric_no_implicit_preference(self):
        frame = self.query("Rank ALPHA and BETA by scrap rate Q2 FY26",["scrap rate"])
        self.assertEqual(set(frame.metric),{"SCRAP RATE"})
        self.assertEqual(set(frame.base),{Decimal(".03"),Decimal(".02")})
        self.assertTrue(frame["rank"].isna().all())
        self.assertTrue(frame.rank_note.str.contains("direction unspecified").all())
        frame = self.query("Rank ALPHA and BETA by scrap rate Q2 FY26, lower is better",["scrap rate"])
        self.assertEqual(frame.set_index("company").loc["BETA","rank"],1)
        frame = self.query("Rank ALPHA and BETA by scrap rate Q2 FY26",["scrap rate"],metric_overrides={"scrap rate":"higher"})
        self.assertEqual(frame.set_index("company").loc["ALPHA","rank"],1)
        frame = self.query("Rank ALPHA and BETA by highest scrap rate Q2 FY26",["scrap rate"])
        self.assertEqual(frame.set_index("company").loc["ALPHA","rank"],1)

    def test_multiple_days_and_monetary_units(self):
        frame = self.query("Rank ALPHA and BETA by current ratio and inventory days Q2 FY26",["current ratio","inventory days"])
        multiple = frame[frame.metric=="CURRENT RATIO"]
        self.assertEqual(set(multiple.unit),{"multiple"})
        self.assertTrue(multiple["rank"].isna().all())
        days = frame[frame.metric=="INVENTORY DAYS"]
        self.assertEqual(set(days.unit),{"days"})
        self.assertEqual(days.set_index("company").loc["BETA","rank"],1)
        self.assertEqual({chart["unit"] for chart in build_charts(frame)},{"x","days"})

    def test_custom_formula_verified_inputs(self):
        frame = self.query('Rank "operating efficiency" defined as "operating profit" divided by "revenue" for ALPHA and BETA Q2 FY26, higher is better',['operating efficiency'])
        self.assertEqual(set(frame.metric),{"OPERATING EFFICIENCY"})
        self.assertEqual(frame.set_index("company").loc["BETA","base"],Decimal(".25"))
        self.assertEqual(frame.set_index("company").loc["BETA","rank"],1)
        self.assertTrue(frame.status.str.contains("calculated").all())
        self.assertTrue(frame.source.str.contains("Investor Presentation").all())
        invalid = self.query('Rank "invalid custom" defined as "operating profit" divided by "current ratio" for ALPHA and BETA Q2 FY26',['invalid custom'])
        self.assertTrue(invalid.base.isna().all())

    def test_clean_answer_and_driver_followup(self):
        text = planned_call(answer_question,"Compare scrap rate for ALPHA and BETA Q2 FY26",
                            model_response(["ALPHA","BETA"],["scrap rate"]),db=self.db,show_retrieval=False)
        self.assertNotIn("Candidates requiring",text)
        self.assertNotIn("Higher NIM",text)
        self.assertNotIn("| Rank |",text)
        history = [{"role":"assistant","status":"complete","standalone":"Compare scrap rate for ALPHA Q2 FY26","content":"Scrap rate 3%."}]
        api = Mock()
        api.chat.return_value = {"message":{"content":json.dumps({"question":"Explain the scrap rate changes for ALPHA Q2 FY2026","clarification":""})}}
        standalone,question = resolve_question("What could be affecting the changes?",history,db=self.db,model="test",api=api)
        self.assertEqual(question,"")
        self.assertIn("scrap rate",standalone)
        self.assertIn("Q2 FY2026",standalone)
        self.assertTrue(planned_call(plan_question,standalone,model_response(["ALPHA"],["scrap rate"],research=["drivers"]),db=self.db).narrative)
        source = {"company":"ALPHA","file":"Report.pdf","location":"p. 2"}
        rendered = markdown_html("| Value | Source |\n|---|---|\n| 3% | [ALPHA \\| Report.pdf \\| p. 2] |",[source])
        self.assertIn("Source 1 (p. 2)",rendered)
        self.assertNotIn("Report.pdf",rendered)

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.query.retrieval_run")
    @patch("rag_v3.search.client")
    def test_driver_uses_resolved_values_and_separates_audit(self, planner, retrieve, reader):
        planner.return_value.chat.return_value = model_response(["ALPHA"],["scrap rate"],research=["manufacturing process commentary"])
        def local_retrieval(*args, **kwargs):
            kwargs["llm"] = False
            return actual_retrieval(*args, **kwargs)
        retrieve.side_effect = local_retrieval
        reader.side_effect = lambda q,docs,**opts: "No specific cause was reported. " + reference(docs[0])
        details = []
        text = answer_question("What could be affecting ALPHA scrap rate Q2 FY26?", db=self.db,
                               show_retrieval=False, on_audit=details.append)
        self.assertIn("3.00%",text)
        self.assertIn("No specific cause was reported",text)
        self.assertNotIn("Retrieved source pages",text)
        self.assertTrue(any("Retrieved source pages" in detail for detail in details))
        self.assertIn("verified structured results",reader.call_args.kwargs["task_suffix"])
        self.assertIn("hypotheses",reader.call_args.kwargs["task_suffix"])

    def test_merged_header_requires_repeated_geometry(self):
        rows = [[Cell(0,60,"Metric"),Cell(100,180,"FY2025"),Cell(210,480,"Q4-2025 Q3-2026 Q4-2026"),Cell(500,580,"FY2026")],
                [Cell(0,80,"Scrap rate (%)"),*[Cell(x-15,x+15,v) for x,v in zip([150,250,350,450,550],["4","3","2","1","2.5"])]],
                [Cell(0,80,"Yield (%)"),*[Cell(x-15,x+15,v) for x,v in zip([150,250,350,450,550],["96","97","98","99","97.5"])]]]
        data = {(r["label"],r["period"]):r["base"] for r in extract(rows)}
        self.assertEqual(data["Scrap rate (%)","Q4 FY2026"],"0.01")
        self.assertEqual(data["Scrap rate (%)","FY2026"],"0.025")
        self.assertNotIn(("Scrap rate (%)","Q4 FY2026"),{(r["label"],r["period"]) for r in extract(rows[:2])})


@unittest.skipUnless(DATABASE.exists() and (ROOT/"ICICIBANK_documents"/"ICICI Bank Investor Presentation Q4 FY26.pdf").exists(),"Local ICICI reports required")
class RealICICI(unittest.TestCase):
    def test_actual_nim_all_quarters_without_generation(self):
        frames=[]
        text=planned_call(answer_question,"How has the NIM profile for ICICI Bank evolved over Q1-Q4 2026?",model_response(["ICICIBANK"],["nim"]),show_retrieval=False,on_data=frames.append)
        self.assertEqual(frames[0].base.tolist(),[Decimal(".0434"),Decimal(".0430"),Decimal(".0430"),Decimal(".0432")])
        self.assertEqual(build_charts(frames[0])[0]["series"][0]["values"],[4.34,4.30,4.30,4.32])
        self.assertIn("decreased by 2 bps",text)
        self.assertNotIn("Candidates requiring",text)


if __name__=="__main__":
    unittest.main()
