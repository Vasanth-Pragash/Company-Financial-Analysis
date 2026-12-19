# Copyright (c) 2026 Vasanth Pragash
"""Run from the project folder with python -m unittest -v test_rag_v3."""
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook

from rag_v3 import answer_question, ask, embed, export_excel, ingest, lookup
from rag_v3.amounts import number, units
from rag_v3.checks import checks
from rag_v3.layout import extract, grid_rows
from rag_v3.lookup import STATEMENTS
from rag_v3.reader import batches
from rag_v3.store import ROOT, pages

REPORT = "KYB 2024-2025 Annual Report.pdf"
DECK = "KVB Investor Presentation Q2 FY 26.pdf"


class Parsing(unittest.TestCase):
    def test_table_captions(self):
        # Test the entire caption-to-cell path, including the caption filter.
        for caption, unit, base in [
            ("Rupee million", "INR million", "10000000"),
            ("INR Mn", "INR million", "10000000"),
            ("Rs.Crore", "INR crore", "100000000"),
            ("in crores", "crore", "100000000"),
            ("USD million", "USD million", "10000000"),
            ("USD million / INR crore", "unknown", None),
        ]:
            grid = grid_rows([[caption], ["Metric", "FY25"], ["Revenue", "10"]])
            row = next(extract(grid))
            self.assertEqual((row["unit"], row["base"]), (unit, base))

    def test_quarterly(self):
        grid = grid_rows([["Quarterly"], ["Metric", "Jun-25", "Jun-24"], ["NIM (%)", 4, 3]])
        self.assertEqual(next(extract(grid))["period"], "Q1 FY2026")

    def test_model_cannot_create_units(self):
        from rag_v3.unit_review import review_table_units
        from unittest.mock import Mock
        api = Mock()
        api.chat.return_value = {"message": {"content": '{"choice": 99}'}}
        grid = grid_rows([["INR million"]] + [[]]*6 + [["Metric", "FY25"], ["Revenue", "10"]])
        cells = list(extract(grid))
        self.assertEqual(review_table_units(api, "demo", grid, cells), (1, 0))
        self.assertIsNone(cells[0]["base"])

    def test_transcript(self):
        from rag_v3.narrative import transcript_facts
        text = "Our NIM stood at 3.77%, down 9 bps.\nOur target NIM is 4%."
        rows = list(transcript_facts("Earnings Call Q2 FY26.pdf", text, 3))
        self.assertEqual([r["base"] for r in rows], ["0.0377"])
        self.assertEqual(rows[0]["status"], "transcript review")

    def test_grouping(self):
        for s in ["1,234,567.89", "12,34,567.89", "1 234 567.89", "12 34 567.89"]:
            self.assertEqual(number(s), Decimal("1234567.89"))
        self.assertEqual(number("(161 02 49)", pairs=True), -1610249)
        self.assertEqual(number("21 90", pairs=True), 2190)
        self.assertEqual(number("3.77*"), Decimal("3.77"))
        for s in ["161 02 49", "1 2 3", "1.20 4.00", "15 16", "9 bps YoY", "-", "1,2,3"]:
            self.assertIsNone(number(s))

    def test_scaling(self):
        for label, scale in [("Rs. lakh", 100000), ("in crores", 10**7),
                             ("USD millions", 10**6), ("₹ 000’s omitted", 1000),
                             ("$ in billions", 10**9)]:
            self.assertEqual(units(label, "Revenue", "10")[1], scale)
        self.assertEqual(units("INR lakh", "Basic EPS", "10")[1], 1)
        self.assertEqual(units("USD million", "Margin (%)", "10")[1], Decimal(".01"))
        self.assertIsNone(units("", "Revenue", "10")[1])

    def test_columns_and_missing_values(self):
        table = [["USD millions"], ["Metric", "FY2025", "FY2024", "YoY"],
                 ["Revenue", "12", "34", "22%"], ["Expense", "", "(10)", "2%"]]
        rows = list(extract(grid_rows(table)))
        self.assertEqual([r["base"] for r in rows], ["12000000", "34000000", None, "-10000000"])

    def test_ambiguous_period(self):
        rows = list(extract(grid_rows([["Metric", "Sep-25", "Sep-25"], ["NIM (%)", 3, 4]])))
        self.assertTrue(rows and all(r["base"] is None and "duplicate" in r["status"] for r in rows))

    def test_unicode_budget(self):
        text = "₹ a\n" * 300
        chunks = list(batches([("REF", text)], 200))
        self.assertTrue(all(len(s.encode()) <= 200 for s in chunks))
        self.assertEqual("".join(s.removeprefix("\nREF\n") for s in chunks), text)


class LocalIndex(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.db = self.folder / "test.sqlite"
        self.path = self.folder / "sample.csv"
        self.path.write_text("Metric,FY25,FY24\nMargin (%),4.6,4.2\n=SUM(A1),2,3")
        ingest("TEST", folder=self.folder, db=self.db)

    def test_cache_and_changes(self):
        self.assertEqual(ingest("TEST", folder=self.folder, db=self.db)[0][1], "cached")
        self.path.write_text("Metric,FY25,FY24\nMargin (%),7.2,4.2")
        with self.assertRaises(ValueError):
            lookup("TEST", metrics="Margin", db=self.db)
        ingest("TEST", folder=self.folder, db=self.db)
        self.assertEqual(lookup("TEST", metrics="Margin", db=self.db).base.iloc[0], Decimal(".072"))
        with self.assertRaises(LookupError):
            list(pages("TEST", files="bad.csv", db=self.db))

    def test_export_literal(self):
        path = self.folder / "test.xlsx"
        export_excel(path, company="TEST", metrics=["=SUM(A1)"], db=self.db)
        self.assertEqual(load_workbook(path)["Metrics"]["B4"].data_type, "s")
        with self.assertRaises(FileExistsError):
            export_excel(path, company="TEST", metrics=["Margin"], db=self.db)

    @patch("rag_v3.reader.client")
    @patch("rag_v3.search.client")
    def test_full_and_hybrid(self, search_api, reader_api):
        api = reader_api.return_value
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.chat.return_value = {"message": {"content": "Test response"}}
        search_api.return_value.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        self.assertEqual(embed("TEST", db=self.db), 1)
        self.assertEqual(embed("TEST", db=self.db), 0)
        self.assertEqual(ask("Margin", "TEST", mode="hybrid", db=self.db), "Test response")
        (self.folder / "extra.txt").write_text("a b " * 8000 + "FINAL_MARKER")
        ingest("TEST", folder=self.folder, db=self.db)
        selection = dict(company="TEST", files=["sample.csv", "extra.txt"], mode="full", db=self.db)
        with self.assertRaises(ValueError):
            ask("Margin", overflow="raise", **selection)
        api.reset_mock()
        ask("Margin", **selection)
        calls = "\n".join(c.kwargs["messages"][1]["content"] for c in api.chat.call_args_list)
        self.assertIn("FINAL_MARKER", calls)
        self.assertIn("sample.csv", calls)


@unittest.skipUnless((ROOT / "KVB_documents" / REPORT).exists(), "Local report required")
class ReportTests(unittest.TestCase):
    @patch("rag_v3.search.client")
    @patch("rag_v3.reader.client")
    @patch("rag_v3.pipeline.client")
    def test_isolated_pipeline(self, pipeline, reader, search):
        # Use the real document, parsers, database and Excel writer. Only the
        # model responses are simulated in this offline regression test.
        from check_ollama_v3 import test_query, test_units, test_vision
        api = pipeline.return_value
        reader.return_value = search.return_value = api
        names = ["qwen3:14b", "nomic-embed-text:latest", "qwen3-vl:8b", "gemma4:12b"]
        api.list.return_value = {"models": [{"model": m} for m in names]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        api.chat.side_effect = [
            {"message": {"content": '{"choice": 1}'}},
            {"message": {"content": "Revenue was 78 million"}},
            RuntimeError("Test the vision fallback"),
            {"message": {"content": "Balance Sheet 31.03.2025 Capital 161 02 49 Schedule 1"}},
        ]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            db = folder / "new.sqlite"
            test_units(folder, db)
            test_query(folder, db)
            self.assertIn("qwen3-vl", test_vision(folder, db))

    def test_statements(self):
        data = lookup(files=REPORT, statements=list(STATEMENTS))
        self.assertEqual(set(data.page), {199, 200, 274, 275})
        capital = data[data.label == "Capital"]
        self.assertEqual(capital.raw.tolist(), ["161 02 49", "160 87 54"])
        self.assertEqual(capital.base.tolist(), [1610249000, 1608754000])
        self.assertEqual(data[data.label.str.startswith("Basic Earnings")].base.iloc[0], Decimal("24.13"))
        self.assertEqual([r[5] for r in checks(data) if r[5]], [-1000])

    def test_period_hierarchy(self):
        data = lookup(files=DECK, metrics="NIM", periods=["Q2 FY26", "H1 FY26"])
        self.assertEqual(data.raw.tolist(), ["3.77*", "3.82*"])
        self.assertEqual(data.base.tolist(), [Decimal(".0377"), Decimal(".0382")])

    def test_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            path = answer_question("Write all three statements to Excel", files=REPORT,
                                   excel=Path(folder) / "test.xlsx")
            book = load_workbook(path)
            self.assertEqual(book["Balance Sheet"]["E4"].value, 1610249)
            self.assertEqual(book["Inputs"]["D4"].value, 1610249000)
            self.assertEqual(book["Checks"]["G13"].value, "Review")

    @patch("rag_v3.reader.client")
    def test_vision(self, factory):
        api = factory.return_value
        api.show.return_value = {}
        api.chat.return_value = {"message": {"content": "Test response"}}
        ask("Capital", mode="vision", files=REPORT, pages=199)
        payload = api.chat.call_args.kwargs["messages"][1]
        self.assertTrue(payload["images"][0].startswith(b"\x89PNG"))
        self.assertIn("p. 199", payload["content"])


if __name__ == "__main__":
    unittest.main()
