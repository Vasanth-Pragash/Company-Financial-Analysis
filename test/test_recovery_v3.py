"""Offline regressions for query-time reconciliation across issuers and sectors."""
import json
import sqlite3
import tempfile
import unittest
from test import model_response, planned_call
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from rag_v3 import answer_question, ingest
from rag_v3.layout import extract, grid_rows
from rag_v3.metric_recovery import recover_missing_metrics, verify_passage, verify_model_claim
from rag_v3.periods import period
from rag_v3.query_plan import plan_question, query_periods
from rag_v3.retrieval import RetrievalTask
from rag_v3.store import pages, _LAYOUT_COMPATIBILITY
from rag_web.presentation import build_charts


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.db = self.root / "test.sqlite"

    def test_stacked_headers_and_qualifications(self):
        table = [
            ["", "Quarter ended", "", "Nine months ended", ""],
            ["Metric", "31.12.2025", "31.12.2024", "31.12.2025", "31.12.2024"],
            ["", "%", "%", "%", "%"],
            ["NIM", "3.99", "4.10", "3.88", "4.01"],
        ]
        rows = list(extract(grid_rows(table)))
        self.assertEqual([(r["period"],r["base"]) for r in rows],
                         [("Q3 FY2026","0.0399"),("Q3 FY2025","0.0410"),
                          ("9M FY2026","0.0388"),("9M FY2025","0.0401")])
        table = [["", "Quarter ended", "Year ended"],
                 ["Metric", "31.03.2026", "31.03.2026"], ["", "%", "%"],
                 ["NIM", "4.25*", "3.97**#"], ["* Excluding exceptional charge"],
                 ["** Excluding restructuring costs"], ["# Restated previous disclosure"]]
        rows = list(extract(grid_rows(table)))
        self.assertEqual([(r["period"],r["base"],r["basis"]) for r in rows],
                         [("Q4 FY2026","0.0425","adjusted"),("FY2026","0.0397","adjusted")])
        self.assertNotIn("restructuring",rows[0]["qualification"])
        self.assertIn("Restated",rows[1]["qualification"])
        self.assertEqual(period("2026-09-30","nine months ended",12),"9M FY2026")
        self.assertEqual(period("2026-09-30","quarter ended",12),"Q3 FY2026")
        self.assertEqual(period("30.06.2026","year ended",6),"FY2026")
        self.assertEqual(query_periods("9M FY26"),["9M FY2026"])

    def test_legacy_layout_repaired_without_writing_index(self):
        folder = self.root / "ALPHA"
        folder.mkdir()
        (folder / "Alpha Bank Investor Presentation Q3 FY26.csv").write_text(
            ",Quarter ended,Nine months ended\nMetric,31.12.2025,31.12.2025\n,% ,%\nNIM,3.99,3.88\n")
        ingest("ALPHA",folder=folder,db=self.db, validate_identity=False)
        # Simulate old parser records while retaining the original layout blob.
        with closing(sqlite3.connect(self.db)) as con, con:
            page_id,raw = con.execute("SELECT id,facts FROM pages").fetchone()
            version = con.execute("SELECT version FROM files").fetchone()[0]
            legacy_version = "".join(sorted(revisions)[0] for _,_,revisions in _LAYOUT_COMPATIBILITY)+version[192:]
            con.execute("UPDATE files SET version=?",(legacy_version,))
            legacy = json.loads(raw)
            self.assertEqual(len(legacy),2)
            for item in legacy:
                item.pop("basis",None)
                item.update(period="Q3 FY2026",unit="unknown",base=None,multiplier=None,status="unknown unit")
            saved = json.dumps(legacy)
            con.execute("UPDATE pages SET facts=? WHERE id=?",(saved,page_id))
        frames = []
        planned_call(answer_question,"NIM for ALPHA Q3 FY26 and 9M FY26",model_response(["ALPHA"],["nim"]),db=self.db,show_retrieval=False,on_data=frames.append)
        frame = frames[-1]
        self.assertEqual(dict(zip(frame.period,frame.base)),{"Q3 FY2026":Decimal(".0399"),"9M FY2026":Decimal(".0388")})
        self.assertTrue(frame.status.str.contains("layout recovered").all())
        self.assertEqual(build_charts(frame),[]) # Not one quarterly trend.
        with closing(sqlite3.connect(self.db)) as con:
            self.assertEqual(con.execute("SELECT facts FROM pages WHERE id=?",(page_id,)).fetchone()[0],saved)
        # Incremental ingestion must not discard existing evidence simply
        # because the query-time parser gained new capabilities.
        self.assertEqual(ingest("ALPHA",folder=folder,db=self.db, validate_identity=False)[0][1],"cached")
        with closing(sqlite3.connect(self.db)) as con:
            self.assertEqual(con.execute("SELECT version FROM files").fetchone()[0],legacy_version)
            self.assertEqual(con.execute("SELECT facts FROM pages WHERE id=?",(page_id,)).fetchone()[0],saved)

    def test_quote_verification_rejects_wrong_period_units_and_hallucination(self):
        task = RetrievalTask("ALPHA","","nim","Q3 FY2026")
        page = dict(company="ALPHA",source="Alpha Bank Report Q3 FY26.txt",page=1,
                    location="p. 1",digest="x",fiscal_end=3)
        for body in ("NIM for nine months of FY26 was 3.88%.",
                     "YTD NIM for Q3 FY26 was 3.88%.",
                     "NIM for 9M FY26 was 3.88%.",
                     "NIM for Q3 FY26 is expected to be 3.99%.",
                     "NIM for Q3 FY26 rose by 7 basis points.",
                     "NIM for Q3 FY26 was 3.99 to 4.25%.",
                     "NIM for Q3 FY26 was INR 30 million."):
            with self.subTest(body=body):
                self.assertIsNone(verify_model_claim(dict(page,body=body),body,task))
        body = "For Q3 FY26, net interest margin equalled 3.99%."
        self.assertIsNone(verify_model_claim(dict(page,body=body),body.replace("3.99","4.99"),task))
        self.assertEqual(verify_model_claim(dict(page,body=body),body,task)["base"],Decimal(".0399"))
        task = RetrievalTask("ALPHA","","revenue","FY2026")
        body = "For FY2026, revenue was INR 12.50 million."
        self.assertEqual(verify_passage(body,page,task)["base"],Decimal("12500000"))
        self.assertIsNone(verify_passage("For FY2026, revenue was 10% higher.",page,task))
        task = RetrievalTask("ALPHA","","nim","Q4 FY2026")
        body = "NIM for Q4 FY26 was 4.25%, excluding 7 basis points of exceptional charges."
        self.assertEqual(verify_passage(body,page,task)["base"],Decimal(".0425"))

    def test_model_reconciliation_updates_final_table_and_chart(self):
        folder = self.root / "ALPHA"
        folder.mkdir()
        (folder / "Alpha Bank Presentation Q2 FY26.csv").write_text("Metric,Q2 FY26\nNIM (%),3.77\n")
        quote = "For Q3 FY26, net interest margin equalled 3.99%."
        (folder / "Alpha Bank Transcript Q3 FY26.txt").write_text(quote)
        ingest("ALPHA",folder=folder,db=self.db, validate_identity=False)
        question = "Compare NIM for ALPHA Q2-Q3 FY26"
        docs = list(pages("ALPHA",db=self.db))
        target = next(p for p in docs if quote in p["body"])
        frames = []
        with patch("rag_v3.search.client") as planner, patch("rag_v3.retrieval.client",side_effect=ConnectionError), patch("rag_v3.metric_recovery.client") as api:
            planner.return_value.chat.return_value = model_response(["ALPHA"],["nim"])
            api.return_value.chat.side_effect = [
                {"done_reason":"length","message":{"content":"{"}},
                {"message":{"content":json.dumps({"claims":[{"page_id":target["page_id"],"quote":quote}]})}},
            ]
            result = answer_question(question,db=self.db,llm=True,show_retrieval=False,on_data=frames.append,audit=True)
        self.assertEqual(len(frames),1)
        self.assertIn("3.99%",result)
        self.assertIn(quote,result)
        frame = frames[0]
        self.assertEqual(frame.loc[frame.period=="Q3 FY2026","base"].iloc[0],Decimal(".0399"))
        self.assertEqual(build_charts(frame)[0]["series"][0]["values"],[3.77,3.99])

    def test_whole_file_search_beyond_initial_pages(self):
        folder = self.root / "BETA"
        folder.mkdir()
        path = folder / "Beta Industries Report FY26.txt"
        path.write_text("Original source document for a mocked two-page selection.")
        ingest("BETA",folder=folder,db=self.db, validate_identity=False)
        plan = planned_call(plan_question,"Revenue for BETA FY26",model_response(["BETA"],["revenue"]),db=self.db)
        first = next(pages("BETA",db=self.db))
        first["body"] = "Revenue highlights are on the next page."
        second = dict(first,page_id=first["page_id"]+1000,page=2,location="p. 2",
                      body="For FY2026, revenue was INR 12.50 million.")
        task = RetrievalTask("BETA","","revenue","FY2026")
        retrieved = dict(plan=plan,selections=[dict(task=task,pages=[first],files=[(first["source"],1.0)])])
        kwargs = dict(model=None,context=16384,llm=False,progress=lambda *_:None)
        self.assertTrue(recover_missing_metrics(retrieved,[first,second],full_files=0,**kwargs).empty)
        recovered = recover_missing_metrics(retrieved,[first,second],full_files=1,**kwargs)
        self.assertEqual(recovered.base.iloc[0],Decimal("12500000"))
        self.assertEqual(recovered.page.iloc[0],2)


if __name__ == "__main__":
    unittest.main()
