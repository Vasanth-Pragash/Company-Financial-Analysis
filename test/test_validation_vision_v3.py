"""Offline regressions for validation-led visual routing and bounded recovery."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import fitz

from rag_v3.layout import extract, pdf_rows
from rag_v3.metric_recovery import grouped_vision_recovery
from rag_v3.query_visual_recovery import read_original_tables, verified_table_rows, verify_visual_cell
from rag_v3.retrieval import RetrievalTask
from rag_v3.selective import config_key, enrich_batch, plan_page
from rag_v3.store import digest, ingest
from rag_v3.table_validation import table_issue


def table_pdf(path, duplicate=False):
    """Example of a custom manufacturing KPI, not a registered bank ratio."""
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=500)
        page.insert_text((40, 55), "Operating KPIs (Percent)")
        page.insert_text((40, 85), "Metric")
        page.insert_text((300, 85), "Q3 FY2026")
        page.insert_text((450, 85), "Q3 FY2026" if duplicate else "9M FY2026")
        for index, (label, quarter, cumulative) in enumerate([
            ("Custom production efficiency", 81.5, 79.2), ("Yield", 92.1, 90.1),
            ("Scrap", 2.2, 2.7), ("Availability", 99.0, 98.1),
            ("Uptime", 95.2, 94.0), ("Output rate", 50.0, 48.0),
        ]):
            y = 115 + 30 * index
            page.insert_text((40, y), label + " (%)")
            page.insert_text((314, y), str(quarter))
            page.insert_text((464, y), str(cumulative))
        pdf.save(path)


class ValidationVisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def page_dict(self, path, page, facts=None):
        return dict(company="TEST", source=path.name, path=str(path), digest=digest(path),
                    page=1, page_id=1, location="p. 1", fiscal_end=3,
                    body=page.get_text(sort=True), warning="",
                    native_facts=json.dumps(list(extract(pdf_rows(page))) if facts is None else facts))

    def test_valid_dated_table_does_not_use_vision(self):
        path = self.root / "Report.pdf"
        table_pdf(path)
        with fitz.open(path) as report:
            page = report[0]
            data = self.page_dict(path, page)
            facts = json.loads(data["native_facts"])
            self.assertTrue(any(f["base"] is not None for f in facts))
            self.assertEqual(table_issue(data, page, facts), "")
            self.assertEqual(plan_page(data, page, "auto")[0], [])

    def test_duplicate_native_period_triggers_vision_despite_many_numbers(self):
        path = self.root / "Report.pdf"
        table_pdf(path, duplicate=True)
        with fitz.open(path) as report:
            page = report[0]
            data = self.page_dict(path, page)
            facts = json.loads(data["native_facts"])
            self.assertGreaterEqual(len(facts), 10)
            self.assertTrue(all(f["base"] is None for f in facts))
            self.assertIn("ambiguous period", table_issue(data, page, facts))
            regions = plan_page(data, page, "auto")[0]
            self.assertTrue(any(region["kind"] == "table" for region in regions))

    def test_original_pdf_coordinates_recover_custom_metric_without_model(self):
        path = self.root / "Report.pdf"
        table_pdf(path)
        with fitz.open(path) as report:
            page = self.page_dict(path, report[0], facts=[])
        task = RetrievalTask("TEST", "", "custom production efficiency", "Q3 FY2026")
        result = list(verified_table_rows(page, read_original_tables(page), task, None, ""))
        self.assertEqual({row["base"] for row in result}, {Decimal(".815")})
        self.assertFalse(list(verified_table_rows(page, read_original_tables(page),
                           RetrievalTask("TEST", "", task.metric, "FY2026"), None, "")))

    def test_grouped_image_call_keeps_unverified_values_out_of_arithmetic(self):
        path = self.root / "Report.pdf"
        table_pdf(path)
        with fitz.open(path) as report:
            page = self.page_dict(path, report[0], facts=[])
        page["body"] = "For Q3 FY2026, net interest margin equalled 4.2%."
        tasks = [RetrievalTask("TEST", "", "nim", "Q3 FY2026"),
                 RetrievalTask("TEST", "", "custom production efficiency", "Q3 FY2026")]
        claims = [{"id": 0, "quote": page["body"]},
                  {"id": 1, "quote": "Custom production efficiency Q3 FY2026 was 100%."}]
        with patch("rag_v3.metric_recovery.client") as client, patch("rag_v3.metric_recovery.page_image", return_value=b"image"):
            api = client.return_value
            api.list.return_value = {"models": [{"model": "gemma4:12b"}]}
            api.chat.return_value = {"message": {"content": json.dumps({"claims": claims})}}
            result = grouped_vision_recovery([(task, [page]) for task in tasks], model="auto", context=8192,
                progress=lambda *_: None, checked=set(), scope=None, question="", max_pages=1)
        api.chat.assert_called_once()
        self.assertEqual(result[0][0]["base"], Decimal(".042"))
        self.assertIsNone(result[1][0]["base"])
        self.assertIn("review only", result[1][0]["status"])

    def test_image_located_isolated_table_cell_is_independently_verified(self):
        path = self.root / "Isolated KPI.pdf"
        with fitz.open() as pdf:
            source = pdf.new_page(width=600, height=400)
            source.insert_text((300, 80), "Q3 FY2026")
            source.insert_text((40, 110), "Custom production efficiency (%)")
            source.insert_text((320, 110), "81.5")
            pdf.save(path)
        with fitz.open(path) as pdf:
            page = self.page_dict(path, pdf[0], facts=[])
        task = RetrievalTask("TEST", "", "custom production efficiency", "Q3 FY2026")
        claim = dict(label="Custom production efficiency (%)", header="Q3 FY2026", value="81.5", unit="%")
        self.assertEqual(verify_visual_cell(page, claim, task, None, "")["base"], Decimal(".815"))
        for change in ({"value": "85.1"}, {"header": "9M FY2026"}, {"unit": "days"}):
            self.assertIsNone(verify_visual_cell(page, {**claim, **change}, task, None, ""))

    def test_prior_native_checkpoint_is_reused_until_explicit_refresh(self):
        path = self.root / "Report.pdf"
        db = self.root / "cache.sqlite"
        table_pdf(path, duplicate=True)
        ingest("TEST", folder=self.root, db=db, files=path.name, validate_identity=False)
        previous = config_key(["primary"], "auto", 8192, 2048, 4096, 1600, None, None, legacy_routing=True)
        with closing(sqlite3.connect(db)) as connection, connection:
            page_id = connection.execute("SELECT id FROM pages").fetchone()[0]
            connection.execute("INSERT INTO selective_pages VALUES(?,?,?,?,?)", (page_id, previous, "native", "native", "{}"))
            connection.execute("INSERT INTO semantic_pages VALUES(?,?,?,?,?,?,?,?,?)",
                               (page_id, previous, "native", "", "[]", "[]", "", 0, 0))
        api = Mock()
        summary = enrich_batch([("TEST", path.name)], db, api, ["primary"], vision="auto")
        self.assertEqual(summary["semantic_cached"], 1)
        api.chat.assert_not_called()
        api.chat.return_value = {"message": {"content": "Custom production efficiency | 81.5 | % | Q3 FY2026 | actual"}, "done_reason": "stop"}
        summary = enrich_batch([("TEST", path.name)], db, api, ["primary"], vision="auto", refresh=True)
        self.assertGreater(summary["model_calls"], 0)


if __name__ == "__main__":
    unittest.main()
