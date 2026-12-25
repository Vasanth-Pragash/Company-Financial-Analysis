# Copyright (c) 2026 Vasanth Pragash
"""Run from the project folder with python -m unittest -v test.test_rag_v3."""
import hashlib
import json
import re
import tempfile
import unittest
from test import model_response, planned_call
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook

from rag_v3 import answer_question, ask, embed, export_excel, ingest, inspect_retrieval, lookup
from rag_v3.amounts import number, units
from rag_v3.checks import checks
from rag_v3.layout import extract, grid_rows
from rag_v3.lookup import STATEMENTS
from rag_v3.reader import batches
from rag_v3.store import ROOT, pages

REPORT = "KYB 2024-2025 Annual Report.pdf"
DECK = "KVB Investor Presentation Q2 FY 26.pdf"


class ModuleConsolidation(unittest.TestCase):
    def test_previous_module_imports_resolve_to_the_owning_module(self):
        owners = {
            "cached_layout": "layout_recovery",
            "statement_query": "layout_recovery",
            "calculated_metrics": "comparison",
            "checks": "excel",
            "template": "excel",
            "sources": "documents",
            "narrative": "documents",
            "research_intent": "query_plan",
            "driver_evidence": "research_evidence",
            "query_visual_recovery": "metric_recovery",
            "table_validation": "static_recovery",
            "unit_review": "vision",
        }
        for previous, owner in owners.items():
            with self.subTest(previous=previous):
                self.assertIs(import_module(f"rag_v3.{previous}"),
                              import_module(f"rag_v3.{owner}"))

    def test_relocated_cache_components_preserve_previous_fingerprints(self):
        from rag_v3.store import source_revision

        # The old native and selective keys must be identical after pure
        # relocation, otherwise every unchanged report would be reprocessed.
        previous = {
            "documents": "ee963516b220f520ffb671674fa4429122f7d31933a9b650bb896ae817045d34",
            "sources": "8595a46f5fa4652df2f0ce2ec0c12e0f63cffa9f741887a6c51e87635b5f896a",
            "narrative": "310beec96ca14546042eb39e881221b30560e88099303c4c3a631dab8fdd511f",
            "unit_review": "14ab1c47ac5153307ff8d8220e328d98d90722e4ab1297cd2b3e99654ea3f25a",
            "static_recovery": "559e94924dbc3b40c377edb696679c63c045a1c196bb584418376f29ca4a5de8",
            "table_validation": "445af4925e4527593c196696e03cda19ff9c70d5a593c4284769e01bd239d12c",
            "selective": "9c5f1eb6521e0aa3e300b48c826a9cb08185017d6cac6c6a4e46fe4908179d28",
        }
        for component, fingerprint in previous.items():
            with self.subTest(component=component):
                self.assertEqual(source_revision(component), fingerprint)

    def test_future_implementation_change_invalidates_relocation_compatibility(self):
        from rag_v3.selective import document_routing_compatible
        from rag_v3.store import source_revision

        changed = b"changed implementation"
        with patch("rag_v3.store.Path.read_bytes", return_value=changed):
            self.assertEqual(source_revision("table_validation"),
                             hashlib.sha256(changed).hexdigest())
            self.assertFalse(document_routing_compatible())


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
        ingest("TEST", folder=self.folder, db=self.db, validate_identity=False)

    def test_cache_and_changes(self):
        self.assertEqual(ingest("TEST", folder=self.folder, db=self.db, validate_identity=False)[0][1], "cached")
        self.path.write_text("Metric,FY25,FY24\nMargin (%),7.2,4.2")
        with self.assertRaises(ValueError):
            lookup("TEST", metrics="Margin", db=self.db)
        ingest("TEST", folder=self.folder, db=self.db, validate_identity=False)
        self.assertEqual(lookup("TEST", metrics="Margin", db=self.db).base.iloc[0], Decimal(".072"))
        with self.assertRaises(LookupError):
            list(pages("TEST", files="bad.csv", db=self.db))

    @patch("rag_v3.search.client")
    def test_inspect_embedding_inputs(self, factory):
        from rag_v3 import inspect_embedding_chunks

        before = inspect_embedding_chunks("TEST", files=self.path.name, page_numbers=[1], db=self.db)
        self.assertEqual(set(before.vector_status), {"not embedded"})
        factory.assert_not_called()  # Inspection requires no model or network.

        api = factory.return_value
        api.list.return_value = {"models": [{"model": "nomic-embed-text:latest", "digest": "test-digest"}]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        embed("TEST", files=self.path.name, db=self.db)
        after = inspect_embedding_chunks("TEST", files=self.path.name, page_numbers=[1], db=self.db)
        self.assertEqual(set(after.vector_status), {"stored"})
        self.assertEqual(after.chunk_text.tolist(), api.embed.call_args.kwargs["input"])
        self.assertEqual(after.chunk_text.tolist(), before.chunk_text.tolist())
        self.assertEqual(set(after.text_origin), {"stored document"})

    @patch("rag_v3.retrieval.client")
    @patch("rag_v3.search.client")
    def test_chroma_revision_and_company_scope(self, factory, retrieval):
        from rag_v3 import inspect_embedding_chunks
        from rag_v3.search import indexed
        from rag_v3.vector_index import chroma_path

        api = factory.return_value
        retrieval.return_value = api
        api.chat.return_value = model_response(["TEST"],["margin"])
        api.list.return_value = {"models": [{"model": "nomic-embed-text", "digest": "revision-a"}]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        peer = self.folder / "peer"
        peer.mkdir()
        (peer / "sample.csv").write_text("Metric,FY25\nOther company revenue,91")
        ingest("PEER", folder=peer, db=self.db, validate_identity=False)
        self.assertEqual(embed(["TEST", "PEER"], db=self.db), 2)
        self.assertTrue(chroma_path(self.db).is_dir())
        docs = list(pages("TEST", db=self.db))
        self.assertTrue(indexed(docs, self.db, "nomic-embed-text"))
        shot = inspect_retrieval("margin", "TEST", db=self.db)
        self.assertEqual({p["company"] for s in shot["selections"] for p in s["pages"]}, {"TEST"})
        self.assertEqual(shot["retrieval_mode"],"hybrid")
        old = inspect_embedding_chunks("TEST", db=self.db)

        # A replaced source must never retrieve the old Chroma revision, even
        # if SQLite reuses its numerical page ID or the old chunks still exist.
        self.path.write_text("Metric,FY25,FY24\nMargin (%),7.2,4.6")
        ingest("TEST", files=self.path.name, folder=self.folder, db=self.db, validate_identity=False)
        docs = list(pages("TEST", db=self.db))
        self.assertFalse(indexed(docs, self.db, "nomic-embed-text"))
        shot = inspect_retrieval("margin", "TEST", db=self.db)
        self.assertIn("no current vectors",shot["retrieval_mode"])
        self.assertIn("7.2",shot["selections"][0]["pages"][0]["body"])
        self.assertEqual(embed("TEST", db=self.db), 1)
        current = inspect_embedding_chunks("TEST", db=self.db)
        self.assertTrue(set(current.chunk_id).isdisjoint(old.chunk_id))
        self.assertEqual(set(current.vector_status), {"stored"})
        self.assertIn("7.2", " ".join(current.chunk_text))
        self.assertEqual(embed("PEER", db=self.db), 0)

        # A model tag updated to different weights cannot silently mix vectors.
        api.list.return_value = {"models": [{"model": "nomic-embed-text", "digest": "revision-b"}]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        with self.assertRaisesRegex(ValueError, "model revision differs"):
            embed("TEST", db=self.db)

    @patch("rag_v3.retrieval.client")
    @patch("rag_v3.search.client")
    def test_sqlite_exact_backend_and_legacy_cache(self, factory, retrieval):
        from rag_v3 import inspect_embedding_chunks
        from rag_v3.search import indexed
        from rag_v3.store import connect
        api = factory.return_value
        retrieval.return_value = api
        api.chat.return_value = model_response(["TEST"],["margin"])
        api.list.return_value = {"models": [{"model": "nomic-embed-text", "digest": "test-digest"}]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        docs = list(pages("TEST", db=self.db))
        con = connect(self.db)
        try:
            with con:
                con.execute("INSERT INTO vectors VALUES(?,?,?)", (docs[0]["page_id"], "nomic-embed-text", b"old"))
        finally:
            con.close()
        self.assertFalse(indexed(docs, self.db, "nomic-embed-text", "sqlite"))
        self.assertEqual(embed("TEST", db=self.db, backend="sqlite"), 1)
        self.assertEqual(embed("TEST", db=self.db, backend="sqlite"), 0)
        self.assertEqual(set(inspect_embedding_chunks("TEST", db=self.db, backend="sqlite").vector_status), {"stored"})
        shot = inspect_retrieval("margin", "TEST", db=self.db,vector_backend="sqlite")
        self.assertEqual(len(shot["selections"][0]["pages"]),1)
        self.assertEqual(shot["retrieval_mode"],"hybrid")
        # The default Chroma index is separate; exact vectors do not count as Chroma coverage.
        self.assertFalse(indexed(docs, self.db, "nomic-embed-text", "chroma"))

    @patch("rag_v3.search.client")
    def test_chroma_partial_resume_and_semantic_refresh(self, factory):
        from rag_v3 import inspect_embedding_chunks
        from rag_v3.search import indexed
        from rag_v3.store import connect
        from rag_v3.vector_index import open_index

        api = factory.return_value
        api.list.return_value = {"models": [{"model": "nomic-embed-text", "digest": "test-digest"}]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        sample = self.folder / "long.txt"
        sample.write_text("\n".join(f"Financial observation number {i}." for i in range(150)))
        ingest("TEST", folder=self.folder, files=sample.name, db=self.db, validate_identity=False)
        embed("TEST", files=sample.name, db=self.db)
        initial = inspect_embedding_chunks("TEST", files=sample.name, db=self.db)
        self.assertGreater(len(initial), 1)
        # Simulate a partially written derived index, only in this temporary test.
        with open_index(self.db, "nomic-embed-text") as index:
            index.collection.delete(ids=[initial.chunk_id.iloc[0]])
        self.assertEqual(embed("TEST", files=sample.name, db=self.db), 1)
        self.assertEqual(len(api.embed.call_args.kwargs["input"]), 1)

        # A new semantic reading changes the revision even if the PDF is unchanged.
        page = next(pages("TEST", files=sample.name, db=self.db))
        con = connect(self.db)
        try:
            with con:
                con.execute("INSERT INTO semantic_pages VALUES(?,?,?,?,?,?,?,?,?)",
                            (page["page_id"], "test-config", "complete", "New reviewed narrative", "[]", "[]", "", 1, 0))
        finally:
            con.close()
        self.assertFalse(indexed(list(pages("TEST", files=sample.name, db=self.db)), self.db, "nomic-embed-text"))
        self.assertEqual(embed("TEST", files=sample.name, db=self.db), 1)
        refreshed = inspect_embedding_chunks("TEST", files=sample.name, db=self.db)
        self.assertTrue(set(initial.chunk_id).isdisjoint(refreshed.chunk_id))
        self.assertIn("New reviewed narrative", " ".join(refreshed.chunk_text))

    def test_export_literal(self):
        path = self.folder / "test.xlsx"
        export_excel(path, company="TEST", metrics=["=SUM(A1)"], db=self.db)
        self.assertEqual(load_workbook(path)["Metrics"]["B4"].data_type, "s")
        with self.assertRaises(FileExistsError):
            export_excel(path, company="TEST", metrics=["Margin"], db=self.db)

    @patch("rag_v3.retrieval.client")
    @patch("rag_v3.reader.client")
    @patch("rag_v3.search.client")
    def test_full_and_hybrid(self, search_api, reader_api, retrieval_api):
        api = reader_api.return_value
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        # The research reader uses distinct structured evidence-selection and
        # final-answer protocols. Simulate each instead of returning raw prose.
        def respond(**kwargs):
            prompt = kwargs["messages"][1]["content"]
            if "Select IDs of the passages" in prompt:
                ids = re.findall(r"(?m)^\[(E\d+)\]$", prompt)
                selected = list(dict.fromkeys(ids[:1] + ids[-1:]))
                return {"message": {"content": json.dumps({"selected": selected})}}
            if "Source ID key (filing context only):" in prompt:
                ids = re.findall(r"(?m)^(\[S\d+\]): filing ", prompt)
                return {"message": {"content": json.dumps({
                    "answer": "Test response " + " ".join(ids), "limitations": ""
                })}}
            self.fail("Unexpected model reading stage")

        api.chat.side_effect = respond
        retrieval_api.return_value = search_api.return_value
        search_api.return_value.chat.return_value = model_response(["TEST"],research=["Summarize the financial report"])
        search_api.return_value.list.return_value = {"models": [{"model": "nomic-embed-text:latest", "digest": "test-digest"}]}
        search_api.return_value.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        search_api.return_value.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        self.assertEqual(embed("TEST", db=self.db), 1)
        self.assertEqual(embed("TEST", db=self.db), 0)
        shot = inspect_retrieval("Summarize financial performance", "TEST", db=self.db)
        self.assertEqual(shot["retrieval_mode"],"hybrid")
        self.assertIs(ask,answer_question)
        (self.folder / "extra.txt").write_text("a b " * 8000 + "FINAL_MARKER")
        ingest("TEST", folder=self.folder, db=self.db, validate_identity=False)
        selection = dict(company="TEST", files=["sample.csv", "extra.txt"], db=self.db,top_k=1)
        question = "Summarize both entire files from start to finish."
        with self.assertRaises(ValueError):
            ask(question, overflow="raise", **selection)
        api.reset_mock()
        answer = ask(question, **selection)
        self.assertIn("Test response",answer)
        self.assertIn("[TEST | sample.csv | CSV]",answer)
        self.assertIn("[TEST | extra.txt | text]",answer)
        calls = "\n".join(c.kwargs["messages"][1]["content"] for c in api.chat.call_args_list)
        self.assertIn("FINAL_MARKER", calls)
        self.assertIn("sample.csv", calls)


@unittest.skipUnless((ROOT / "KVB_documents" / REPORT).exists(), "Local report required")
class ReportTests(unittest.TestCase):
    @patch("rag_v3.search.client")
    @patch("rag_v3.retrieval.client")
    @patch("rag_v3.reader.client")
    @patch("rag_v3.pipeline.client")
    def test_isolated_pipeline(self, pipeline, reader, retrieval, search):
        # Use the real document, parsers, database and Excel writer. Only the
        # model responses are simulated in this offline regression test.
        from check_ollama_v3 import test_query, test_units, test_vision
        api = pipeline.return_value
        reader.return_value = retrieval.return_value = search.return_value = api
        names = ["qwen3:14b", "nomic-embed-text:latest", "qwen3-vl:8b", "gemma4:12b"]
        api.list.return_value = {"models": [{"model": m} for m in names]}
        api.show.return_value = {"modelinfo": {"test.context_length": 32768}}
        api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        api.chat.side_effect = [
            {"message": {"content": '{"choice": 1}'}},
            model_response(["DEMO"],research=["Summarize financial performance"]),
            {"message": {"content": json.dumps({"answer": "Revenue was 78 million [S1]", "limitations": ""})}},
            RuntimeError("Test the vision fallback"),
            {"message": {"content": "Balance Sheet 31.03.2025 Capital 161 02 49 Schedule 1"}},
        ]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            db = folder / "new.sqlite"
            test_units(folder, db)
            test_query(folder, db)
            self.assertIn("gemma4", test_vision(folder, db))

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
        # The former exporter wrote even unreconciled statements. Full statement
        # requests now require source recovery and must not publish a workbook
        # if that mandatory model/validation step fails.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.xlsx"
            from rag_v3.statement_export import StatementValidationError
            with patch("rag_v3.query.validated_export", side_effect=StatementValidationError("Unresolved source reconciliation")) as exporter:
                with self.assertRaises(StatementValidationError):
                    planned_call(answer_question,"Write all three statements to Excel",
                                 model_response(["KVB"],statements=list(STATEMENTS),export=True),
                                 files=REPORT,excel=path)
                self.assertEqual(exporter.call_args.args[0].statements,list(STATEMENTS))
            self.assertFalse(path.exists())

    @patch("rag_v3.search.client")
    @patch("rag_v3.reader.client")
    def test_vision(self, factory, planner):
        api = factory.return_value
        api.show.return_value = {}
        api.list.return_value = {"models":[{"model":"qwen3-vl:8b"}]}
        api.chat.return_value = {"message": {"content": f"Test response [KVB | {REPORT} | p. 199]"}}
        planner.return_value.chat.return_value = model_response(["KVB"],research=["Inspect original image"])
        ask("Inspect the original image on page 199", files=REPORT, pages=199)
        payload = api.chat.call_args.kwargs["messages"][1]
        self.assertTrue(payload["images"][0].startswith(b"\x89PNG"))
        self.assertIn("p. 199", payload["content"])


if __name__ == "__main__":
    unittest.main()
