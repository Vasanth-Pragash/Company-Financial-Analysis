# Copyright (c) 2026 Vasanth Pragash
"""Regression checks for all-page model ingestion, with a simulated Ollama API."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import fitz

from rag_v3 import run_ingest, lookup, export_excel
from rag_v3.store import pages, ROOT
from rag_v3.semantic import validate_payload, extract_facts
from openpyxl import load_workbook


def observation(label, value, unit, period, kind, quote):
    return dict(label=label, value=value, unit=unit, period=period,
                kind=kind, scope="", quote=quote)


class SemanticTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "test.sqlite"
        self.source = "CUB Earnings Call Q1 FY23.pdf"
        self.passage = ("Net profit improved from Rs.173 crores to Rs.225 crores. "
                        "Next year net profit guidance is Rs.250 crores.")
        self.data = dict(summary="Management reported profit growth.", tables=[],
                         observations=[
                             observation("Net profit", "225", "INR crore", "Q1 FY2023",
                                         "actual", "Net profit improved from Rs.173 crores to Rs.225 crores."),
                             observation("Net profit", "173", "INR crore", "Q1 FY2022",
                                         "historical", "Net profit improved from Rs.173 crores to Rs.225 crores."),
                             observation("Net profit", "250", "INR crore", "FY2024",
                                         "guidance", "Next year net profit guidance is Rs.250 crores."),
                         ])
        with fitz.open() as doc:
            for text in (self.passage, "No financial data on this page."):
                p = doc.new_page()
                p.insert_textbox(fitz.Rect(40, 40, 550, 300), text, fontsize=11)
            doc.save(self.folder / self.source)

    def run_pipeline(self):
        return run_ingest("CUB", strategy="exhaustive", folder=self.folder, files=self.source, db=self.db,
                          vision="off", embed_model=None, workers=2, retries=0, strict=True)

    def fake_api(self):
        api = Mock()
        api.list.return_value = {"models": [{"model": "qwen3:14b"}, {"model": "gemma4:12b"}, {"model": "nomic-embed-text:latest", "digest": "test-digest"}]}
        api.show.return_value = {"modelinfo": {"model.context_length": 32768}}
        def answer(**kwargs):
            prompt = kwargs["messages"][1]["content"]
            # Neighbor page context is present on both calls; select target only.
            body = prompt.split("TARGET text and layout:")[1].split("Next page beginning")[0]
            data = self.data if "Net profit improved" in body else dict(summary="Nonfinancial page", tables=[], observations=[])
            return {"message": {"content": json.dumps(data)}, "done_reason": "stop"}
        api.chat.side_effect = answer
        return api

    @patch("rag_v3.enrich.client")
    @patch("rag_v3.pipeline.client")
    def test_every_page_checkpoint_and_excel(self, pipeline, enrich):
        api = self.fake_api()
        pipeline.return_value = enrich.return_value = api
        first = self.run_pipeline()
        self.assertEqual(first["semantic_pages"], 2)
        self.assertEqual(first["model_calls"], 2)
        self.assertEqual(api.chat.call_count, 2)
        self.assertTrue(all(p["semantic_status"] == "complete" for p in pages("CUB", db=self.db)))
        profit = lookup("CUB", metrics="Net profit", periods="Q1 FY23", db=self.db)
        self.assertIsNone(profit.base.iloc[0])
        self.assertEqual(profit.raw.iloc[0], "225")
        self.assertEqual(profit.kind.iloc[0], "actual")
        facts = lookup("CUB", metrics="Net profit", db=self.db)
        self.assertEqual(len(facts), 2)
        all_facts = lookup("CUB", metrics="Net profit", include_nonactual=True, db=self.db)
        self.assertEqual(len(all_facts), 3)
        target = export_excel(self.folder / "metrics.xlsx", company="CUB", metrics="Net profit", db=self.db)
        book = load_workbook(target)
        self.assertIsNone(book["Inputs"]["D4"].value)
        self.assertEqual(book["Inputs"]["I4"].value, "225")
        self.assertEqual(book["Coverage"]["D4"].value, 2)
        self.assertEqual(book["Inputs"]["V4"].value, self.data["observations"][0]["quote"])
        calls = api.chat.call_count
        second = self.run_pipeline()
        self.assertEqual(second["semantic_cached"], 2)
        self.assertEqual(api.chat.call_count, calls)

    @patch("rag_v3.search.client")
    @patch("rag_v3.enrich.client")
    @patch("rag_v3.pipeline.client")
    def test_visual_page_and_batched_embeddings(self, pipeline, enrich, search):
        from rag_v3 import embed
        api = self.fake_api()
        pipeline.return_value = enrich.return_value = search.return_value = api
        api.chat.return_value = {"message": {"content": json.dumps(self.data)}}
        api.chat.side_effect = None
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 2.] for _ in kw["input"]]}
        report = run_ingest("CUB", strategy="exhaustive", folder=self.folder, files=self.source, db=self.db,
                            vision="all", embed_model=None, strict=True)
        self.assertEqual(report["semantic_pages"], 2)
        for call in api.chat.call_args_list:
            self.assertTrue(call.kwargs["messages"][1]["images"][0].startswith(b"\x89PNG"))
        self.assertEqual(embed("CUB", db=self.db), 2)
        self.assertEqual(api.embed.call_count, 1)
        self.assertEqual(embed("CUB", db=self.db), 0)

    def test_unverified_quote_and_units(self):
        page = dict(body=self.passage, fiscal_end=3)
        data = dict(summary="", tables=[], observations=[
            observation("Net profit", "999", "USD billion", "Q1 FY2023",
                        "actual", "Net profit is 999 billion")])
        fact = next(extract_facts(page, data, "test"))
        self.assertIsNone(fact["base"])
        self.assertIn("unverified quote", fact["status"])

    def test_mismatched_table_width_is_rejected(self):
        data = dict(summary="", observations=[], tables=[
            dict(statement="balance_sheet", scope="", caption="INR thousand",
                 columns=[dict(heading="31.03.2025", period="2025-03-31", kind="actual")],
                 rows=[dict(label="Capital", section="", unit="", values=["1", "2"])])])
        with self.assertRaises(ValueError):
            validate_payload(data)

    @patch("rag_v3.enrich.client")
    @patch("rag_v3.pipeline.client")
    def test_failed_pages_resume(self, pipeline, enrich):
        api = self.fake_api()
        answer = api.chat.side_effect
        pipeline.return_value = enrich.return_value = api
        def failing(**kwargs):
            if "part 1/1" in kwargs["messages"][1]["content"] and "p. 2;" in kwargs["messages"][1]["content"]:
                raise RuntimeError("Simulated invalid output")
            return answer(**kwargs)
        api.chat.side_effect = failing
        with self.assertRaises(RuntimeError):
            self.run_pipeline()
        states = [p["semantic_status"] for p in pages("CUB", db=self.db)]
        self.assertEqual(states, ["complete", "failed"])
        api.chat.side_effect = answer
        result = self.run_pipeline()
        self.assertEqual((result["semantic_cached"], result["semantic_pages"]), (1, 1))

    @patch("rag_v3.enrich.client")
    @patch("rag_v3.pipeline.client")
    def test_visual_recovery_crops_and_rejects_invalid_table(self, pipeline, enrich):
        from io import BytesIO
        from PIL import Image

        api = self.fake_api()
        api.list.return_value = {"models": [{"model": name} for name in
                                 ("gemma4:12b", "qwen3:14b", "qwen3-vl:8b")]}
        pipeline.return_value = enrich.return_value = api
        invalid = dict(summary="", observations=[], tables=[dict(
            statement="", scope="", caption="INR crore",
            columns=[dict(heading="FY25", period="FY2025", kind="actual")],
            rows=[dict(label="Profit", section="", unit="", values=["1", "2"])])])
        heights = []

        def answer(**kwargs):
            image = kwargs["messages"][1]["images"][0]
            with Image.open(BytesIO(image)) as pic:
                heights.append(pic.height)
            if heights[-1] > 1200:
                if kwargs["model"] == "gemma4:12b":
                    return {"message": {"content": json.dumps(invalid)}}
                return {"done_reason": "length"}
            return {"message": {"content": json.dumps(self.data)}}

        api.chat.side_effect = answer
        report = run_ingest("CUB", strategy="exhaustive", folder=self.folder, files=self.source, db=self.db,
                            vision="all", embed_model=None, retries=0, workers=1,
                            page_numbers=[1], strict=True)
        self.assertEqual(report["semantic_pages"], 1)
        self.assertEqual(report["model_calls"], 4)
        self.assertGreater(heights[0], heights[2])
        self.assertEqual([p["semantic_status"] for p in pages("CUB", db=self.db)],
                         ["complete", None])
        self.assertIsNone(lookup("CUB", metrics="Net profit", db=self.db).base.iloc[0])

    @patch("rag_v3.enrich.client")
    @patch("rag_v3.pipeline.client")
    def test_content_failures_do_not_stop_later_pages(self, pipeline, enrich):
        with fitz.open() as pdf:
            for index in range(4):
                pdf.new_page().insert_text((40, 40), f"page {index+1}")
            pdf.save(self.folder / "four.pdf")
        api = self.fake_api()
        pipeline.return_value = enrich.return_value = api
        empty = {"message": {"content": json.dumps(dict(summary="ok", tables=[], observations=[]))}}
        api.chat.side_effect = lambda **kw: (empty if "p. 4;" in kw["messages"][1]["content"]
                                             else {"done_reason": "length"})
        report = run_ingest("CUB", strategy="exhaustive", folder=self.folder, files="four.pdf", db=self.db,
                            vision="off", embed_model=None, retries=0, workers=1)
        self.assertEqual((report["semantic_pages"], report["semantic_failures"]), (1, 3))
        self.assertEqual([p["semantic_status"] for p in pages("CUB", files="four.pdf", db=self.db)],
                         ["failed", "failed", "failed", "complete"])

    @patch("rag_v3.enrich.client")
    @patch("rag_v3.pipeline.client")
    def test_reuse_completed_after_settings_change(self, pipeline, enrich):
        api = self.fake_api()
        pipeline.return_value = enrich.return_value = api
        self.run_pipeline()
        calls = api.chat.call_count
        result = run_ingest("CUB", strategy="exhaustive", folder=self.folder, files=self.source, db=self.db,
                            vision="off", embed_model=None, context=16000,
                            reuse_completed=True)
        self.assertEqual(result["semantic_cached"], 2)
        self.assertEqual(api.chat.call_count, calls)

    def test_previous_unverified_cached_values_are_withheld(self):
        from rag_v3.lookup import withhold_review_values, review_conflicts
        candidate = dict(label="Revenue", period="FY2025", unit="INR million", scope="",
                         section="", raw="12.5", reported="12.5", multiplier="1000000",
                         base="12500000", status="vision review", origin="semantic", kind="actual")
        native = dict(candidate, reported="10", raw="10", base="10000000",
                      status="parsed", origin="native")
        review_conflicts([candidate, native])
        self.assertIn("conflicting", native["status"])
        self.assertIsNone(withhold_review_values(native)["base"])
        masked = withhold_review_values(candidate)
        self.assertIsNone(masked["base"])
        self.assertIsNone(masked["reported"])
        self.assertEqual(masked["raw"], "12.5")

    @unittest.skipUnless((ROOT / "KVB_documents" / "KYB 2024-2025 Annual Report.pdf").exists(), "KVB report missing")
    def test_kvb_spaced_amount(self):
        with fitz.open(ROOT / "KVB_documents" / "KYB 2024-2025 Annual Report.pdf") as pdf:
            page = dict(body=pdf[198].get_text(), fiscal_end=3)
        data = dict(summary="", observations=[], tables=[
            dict(statement="balance_sheet", scope="", caption="000\u2019s omitted",
                 columns=[dict(heading="31.03.2025", period="2025-03-31", kind="actual")],
                 rows=[dict(label="Capital", section="", unit="", values=["161 02 49"])])])
        fact = next(extract_facts(page, data, "test", visual=True))
        self.assertIsNone(fact["base"])
        self.assertEqual(fact["raw"], "161 02 49")
