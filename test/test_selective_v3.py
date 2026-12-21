# Copyright (c) 2026 Vasanth Pragash
"""Selective V3 regression checks; no local model or production index needed."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import fitz

from rag_v3 import run_ingest, inspect_enrichment
from rag_v3.regions import analyze, region_text, recurring_decorations, chunk_regions, Region
from rag_v3.selective import enrich_batch, quality, plan_page, parse_transcription, retry_allowance, quarantine, needs_retry
from rag_v3.search import search_text, embed, inspect_embedding_chunks
from rag_v3.store import ingest, pages, ROOT
from rag_v3.static_recovery import windows_ocr


def observation(label, value, unit="%", quote=""):
    return dict(label=label, value=value, unit=unit, period="FY2022",
                kind="actual", scope="", quote=quote)


def visual_pdf(path):
    """A synthetic multi-content page plus a text-only page."""
    with fitz.open() as pdf:
        p = pdf.new_page(width=600, height=800)
        p.insert_text((40, 90), "Revenue share (%)", fontsize=14)
        for i, (label, value) in enumerate((("Alpha", 60), ("Beta", 25), ("Gamma", 15))):
            x = 75 + 80 * i
            p.draw_rect(fitz.Rect(x, 350 - value * 3, x + 36, 350),
                        fill=(.12, .4, .6), color=None)
            p.insert_text((x, 360), label, fontsize=10)
            p.insert_text((x, 340-value*3), str(value), fontsize=10)
        p.insert_text((40, 420), "Product categories and strategy", fontsize=12)
        p.insert_text((40, 450), "Additional operational disclosures.", fontsize=11)
        p = pdf.new_page(width=600, height=800)
        p.insert_textbox(fitz.Rect(40, 100, 500, 300),
                         "Management expects stable demand. The company researches new products.",
                         fontsize=12)
        pdf.save(path)


def payload(correct=True):
    observations = [observation("Alpha", "60" if correct else "15"),
                    observation("Beta", "25"), observation("Gamma", "15" if correct else "60")]
    if correct:
        observations += [observation("Product categories", "Research and development", "")]
    return dict(transcription="Alpha 60; Beta 25; Gamma 15" if correct else "Alpha 15 only",
                observations=observations if correct else observations[:1])


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "index.sqlite"
        self.files = ["Report A.pdf", "Report B.pdf"]
        for name in self.files:
            visual_pdf(self.folder / name)
        self.api = Mock()
        self.api.list.return_value = {"models": [{"model": m} for m in ["primary", "secondary"]]}
        self.api.show.return_value = {"modelinfo": {"test.context_length": 32768}}

    def test_batch_single_model_retry_resume_and_evidence(self):
        ingest("TEST", folder=self.folder, db=self.db, validate_identity=False)
        responses = [
            {"message": {"content": "Alpha | 60 | % | FY2022 | actual\nUnique partial evidence\nunfinished"},
             "done_reason": "length", "eval_count": 2048, "prompt_eval_count": 1800},
            {"message": {"content": "Beta | 25 | % | FY2022 | actual\nGamma | 15 | % | FY2022 | actual\nResearch and development"},
             "done_reason": "stop"},
        ]
        self.api.chat.side_effect = responses * 2
        settings = dict(vision="auto", context=8192, output_tokens=2048, retry_output_tokens=4096)
        result = enrich_batch([("TEST", name) for name in self.files],
                              self.db, self.api, ["primary", "secondary"], **settings)
        self.assertEqual(result["native_pages"], 2)
        self.assertEqual(result["visual_pages"], 2)
        self.assertEqual(result["model_calls"], 4)
        self.assertEqual(result["visual_retries"], 2)
        self.assertEqual(result["static_fallback_pages"], 0)
        self.assertEqual([call.kwargs["model"] for call in self.api.chat.call_args_list], ["primary"]*4)
        self.assertEqual([c.kwargs["model"] for c in self.api.generate.call_args_list], ["primary"])
        self.assertEqual([c.kwargs["options"]["num_predict"] for c in self.api.chat.call_args_list],
                         [2048, 4096, 2048, 4096])
        self.assertTrue(all(c.kwargs["messages"][1]["images"][0].startswith(b"\x89PNG")
                            for c in self.api.chat.call_args_list))
        doc = next(pages("TEST", files=self.files[0], pages=[1], db=self.db))
        self.assertIn("Research and development", search_text(doc))
        self.assertIn("Unique partial evidence", search_text(doc))
        self.assertTrue(all(f["base"] is None for f in json.loads(doc["semantic_facts"])))
        audit = inspect_enrichment("TEST", files=self.files[0], page_numbers=[1], db=self.db)
        self.assertEqual(audit.model.iloc[0], "primary")
        self.assertGreater(audit.stored_observations.iloc[0], 0)
        self.api.list.return_value = {"models": [{"model": "nomic-embed-text", "digest": "test"}]}
        self.api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        with patch("rag_v3.search.client", return_value=self.api):
            embed("TEST", db=self.db, files=self.files[0])
        chunks = inspect_embedding_chunks("TEST", files=self.files[0], page_numbers=[1], db=self.db)
        self.assertEqual(set(chunks.vector_status), {"stored"})
        self.assertIn("Research and development", " ".join(chunks.chunk_text))
        count = self.api.chat.call_count
        second = enrich_batch([("TEST", name) for name in self.files],
                               self.db, self.api, ["primary", "secondary"], **settings)
        self.assertEqual(second["semantic_cached"], 4)
        self.assertEqual(self.api.chat.call_count, count)

    @patch("rag_v3.pipeline.client")
    def test_offline_native_only_and_targeted_refresh(self, client):
        v = run_ingest("TEST", folder=self.folder, db=self.db, files=self.files[0],
                       semantic=False, vision="off", embed_model=None, validate_identity=False)
        self.assertEqual(v["model_calls"], 0)
        client.assert_not_called()
        self.assertEqual(v["native_pages"], 2)
        client.return_value = self.api
        self.api.chat.return_value = {"message": {"content": json.dumps(payload())}}
        v = run_ingest("TEST", folder=self.folder, db=self.db, files=self.files[0],
                       page_numbers=[1], vision_models=["primary"], embed_model=None,
                       refresh_enrichment=True, validate_identity=False)
        self.assertEqual(v["model_calls"], 1)
        self.assertEqual(v["updated"], 0)
        self.assertEqual(len(list(pages("TEST", db=self.db))), 2)

    def test_all_visual_pages_are_processed(self):
        many = self.folder / "Many charts.pdf"
        with fitz.open(self.folder / self.files[0]) as sample, fitz.open() as report:
            for _ in range(20):
                report.insert_pdf(sample, from_page=0, to_page=0)
            report.save(many)
        ingest("TEST", folder=self.folder, db=self.db, files=many.name, validate_identity=False)
        self.api.chat.return_value = {"message": {"content": json.dumps(payload())}, "done_reason": "stop"}
        result = enrich_batch([("TEST", many.name)], self.db, self.api, ["primary"], vision="auto")
        self.assertEqual(result["planned_visual_regions"], 20)
        self.assertEqual(result["visual_pages"], 20)
        self.assertEqual(result["model_calls"], 20)
        self.assertEqual(result["deferred_visual_pages"], 0)
        self.assertEqual(self.api.generate.call_count, 1)

    def test_four_independent_charts_on_one_page_are_all_retained(self):
        with fitz.open() as pdf:
            p = pdf.new_page(width=1300, height=700)
            for j in range(4):
                x0, baseline = 40+j*310, 360+j*35
                p.insert_text((x0, 80+j*12), f"Business share {j+1} (%)", fontsize=14)
                for i, (label, value) in enumerate([("A",60),("B",25),("C",15)]):
                    x = x0+i*65
                    p.draw_rect(fitz.Rect(x, baseline-value*2, x+30, baseline),
                                fill=(.3,.4,.5), color=None)
                    p.insert_text((x, baseline+15), label, fontsize=10)
                    p.insert_text((x, baseline-value*2-5), str(value), fontsize=10)
            regions, _, deferred = analyze(p)
            chunks = chunk_regions(p, regions, 2048)
            self.assertEqual(len(chunks), 4)
            self.assertEqual(deferred, 0)
            text = " ".join(region_text(p, c["box"]) for c in chunks)
            self.assertTrue(all(f"Business share {j}" in text for j in range(1,5)))

    def test_image_only_panels_split_at_empty_gutter(self):
        with fitz.open() as picture, fitz.open() as pdf:
            p = picture.new_page(width=650, height=500)
            for x in (40, 380):
                p.draw_rect(fitz.Rect(x,100,x+220,350), fill=(.2,.4,.7), color=None)
                p.insert_text((x, 80), "Chart 98765", fontsize=18)
            raster = p.get_pixmap(matrix=fitz.Matrix(2,2)).tobytes("png")
            p = pdf.new_page(width=650, height=500)
            p.insert_image(p.rect, stream=raster)
            regions, _, _ = analyze(p)
            chunks = chunk_regions(p, regions, 2048)
            self.assertGreaterEqual(len(chunks), 2)
            self.assertEqual(chunks[0]["box"][0], p.rect.x0)
            self.assertEqual(chunks[-1]["box"][2], p.rect.x1)

    def test_dense_table_is_split_without_discarding_data(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=600, height=1100)
            page.insert_text((40, 25), "Financial table 2022 2021")
            for i in range(40):
                y = 50 + 24 * i
                page.insert_text((40, y), f"Metric {i+1}:")
                page.insert_text((300, y), str(1000+i))
                page.insert_text((400, y), str(2000+i))
            region = Region(tuple(page.rect), "table", "numeric grid", 2)
            chunks = chunk_regions(page, [region], 600)
            self.assertGreater(len(chunks), 2)
            combined = " ".join(region_text(page, c["box"]) for c in chunks)
            self.assertTrue(all(str(1000+i) in combined and str(2000+i) in combined for i in range(40)))
            self.assertTrue(all(c.get("header_context") for c in chunks))
            self.assertEqual(chunks[0]["box"][1], page.rect.y0)
            self.assertEqual(chunks[-1]["box"][3], page.rect.y1)

    @patch("rag_v3.static_recovery.windows_ocr", return_value="Revenue 98765 million\nBusiness segment Alpha 60%")
    def test_two_failures_recover_raster_and_continue_other_pages(self, ocr):
        # Image-only PDF, with no selectable text and no native financial rows.
        raster = self.folder / "00 raster.pdf"
        with fitz.open() as picture, fitz.open() as report:
            page = picture.new_page(width=500, height=300)
            page.insert_text((40, 80), "Revenue 98765 million", fontsize=20)
            image = page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
            report.new_page(width=500, height=300).insert_image(fitz.Rect(0, 0, 500, 300), stream=image)
            report.save(raster)
        names = [raster.name, self.files[0]]
        ingest("TEST", folder=self.folder, db=self.db, files=names, validate_identity=False)
        first = {"message": {"content": "Alpha | 60 | % | FY2022 | actual\nunfinished"},
                 "done_reason": "length", "eval_count": 2048, "prompt_eval_count": 1700}
        self.api.chat.side_effect = [first, first, {"message": {"content": json.dumps(payload())}, "done_reason": "stop"}]
        result = enrich_batch([("TEST", name) for name in names], self.db,
                              self.api, ["primary", "secondary"], vision="auto")
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(result["technical_failures"], 2)
        self.assertEqual(result["static_fallback_pages"], 1)
        self.assertEqual(result["static_ocr_pages"], 1)
        self.assertEqual(result["partial_pages"], 1)
        self.assertFalse(result["visual_pause_reason"])
        self.assertEqual(self.api.generate.call_count, 1)
        ocr.assert_called_once()
        doc = next(pages("TEST", files=raster.name, pages=[1], db=self.db))
        self.assertFalse(doc["body"].strip())
        self.assertIn("98765", search_text(doc))
        self.assertIn("Alpha | 60", search_text(doc))
        audit = inspect_enrichment("TEST", files=raster.name, page_numbers=[1], db=self.db)
        self.assertEqual(audit.static_method.iloc[0], "existing CPU OCR")
        # Exercise real Chroma writes, with only the embeddings simulated.
        self.api.list.return_value = {"models": [{"model": "nomic-embed-text", "digest": "test"}]}
        self.api.embed.side_effect = lambda **kw: {"embeddings": [[1., 0.] for _ in kw["input"]]}
        with patch("rag_v3.search.client", return_value=self.api):
            embed("TEST", db=self.db, files=raster.name)
        chunks = inspect_embedding_chunks("TEST", files=raster.name, page_numbers=[1], db=self.db)
        self.assertEqual(set(chunks.vector_status), {"stored"})
        self.assertIn("98765", " ".join(chunks.chunk_text))
        self.assertEqual(len(parse_transcription("Alpha | 60 | % | FY2022 | actual\nBeta | 25", True)["observations"]), 1)

    @patch("rag_v3.static_recovery.windows_ocr", return_value="Offline recovery 12345")
    def test_confirmed_service_outage_recovers_remaining_pages(self, ocr):
        ingest("TEST", folder=self.folder, db=self.db, validate_identity=False)
        self.api.chat.side_effect = ConnectionError("Ollama offline")
        self.api.list.side_effect = ConnectionError("Ollama offline")
        result = enrich_batch([("TEST", name) for name in self.files], self.db, self.api,
                              ["primary"], vision="auto")
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(result["static_fallback_pages"], 2)
        self.assertIn("unavailable", result["visual_pause_reason"])
        ocr.assert_not_called()  # Native PDF labels are already readable.
        docs = list(pages("TEST", db=self.db))
        self.assertEqual(sum("Static positional PDF rows" in search_text(p) for p in docs), 2)

    def test_retry_respects_context(self):
        tokens, side = retry_allowance({"metrics": {"prompt_eval_count": 6500}}, 8192, 4096, 1600)
        self.assertLess(tokens, 4096)
        self.assertLess(side, 1600)

    @unittest.skipUnless(os.name == "nt", "Windows OCR only")
    def test_windows_ocr_real_image(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=400, height=200)
            page.insert_text((30, 75), "Revenue 98765 million", fontsize=20)
            try:
                text = windows_ocr(page)
            except (RuntimeError, OSError) as exc:
                self.skipTest(f"Windows OCR not available: {exc}")
            self.assertIn("98765", text)

    def test_dense_financial_table_stays_native(self):
        with fitz.open() as pdf:
            p = pdf.new_page()
            p.insert_text((50, 60), "Statement of financial position 2022 2021")
            for i in range(10):
                y = 100 + 24*i
                p.insert_text((50, y), f"Account {i+1}")
                p.insert_text((300, y), str(100+i))
                p.insert_text((400, y), str(80+i))
                p.draw_line((40,y+7),(480,y+7))
            regions, candidates, _ = analyze(p, native_facts=10)
            self.assertFalse(regions)
            self.assertTrue(candidates)

    def test_repeated_template_stroke_is_not_a_chart(self):
        with fitz.open() as pdf:
            for i in range(8):
                p = pdf.new_page(width=600,height=800)
                p.draw_bezier((520,70),(100,80),(120,600),(520,620), color=(.3,.4,.5))
                p.insert_text((60,100), "Revenue 100")
                p.insert_text((70,150), "Expenses 50")
                p.insert_text((80,200), "Profit 50")
            signatures = recurring_decorations(pdf)
            self.assertTrue(signatures)
            self.assertFalse(analyze(pdf[0], decorations=signatures)[0])

    def test_composition_and_coverage(self):
        values = [observation("A", "25"), observation("B", "60"), observation("C", "15"),
                  observation("A", "60", "INR million"), observation("B", "25", "INR million"),
                  observation("C", "15", "INR million")]
        result = quality("A 60 25 B C 15 INR million 100 999",
                         dict(transcription="A 25 B 60 C 15", observations=values))
        self.assertIn("composition percentages disagree with amounts", result["issues"])
        self.assertIn("999", result["missing_numbers"])
        self.assertLess(result["numeric_coverage"], 1)

    def test_four_column_transcription_and_composition_quarantine(self):
        raw = ("US | 27.6 | % | \nEurope | 6.4 | % | \nGrowth Markets | 3.6 | % | \n"
               "Antiretroviral drugs | 15 | % | \nAPI | 47.4 | % | \n"
               "Formulations | 85 | % | \nAPIs | 15 | % | \n"
               "US | INR 111,221 | million | \nEurope | INR 64,803 | million | \n"
               "Growth Markets | INR 15,039 | million | \nAntiretroviral drugs | INR 8,330 | million | \n"
               "API | INR 35,156 | million | \nAdditional relevant visual evidence")
        data = parse_transcription(raw)
        self.assertEqual(len(data["observations"]), 12)
        q = quality(raw, data)
        self.assertEqual(len(q["composition_conflicts"]), 5)
        self.assertTrue(needs_retry(dict(data=data, quality=q)))
        cleaned, excluded = quarantine(data, q["composition_conflicts"])
        self.assertEqual(excluded, 5)
        self.assertNotIn("US | 27.6", cleaned["transcription"])
        self.assertIn("111,221", cleaned["transcription"])
        self.assertIn("Additional relevant visual evidence", cleaned["transcription"])
        self.assertIn("US | 27.6", raw)  # The exact raw response is still available.

    def test_bad_associations_remain_in_raw_sql_but_not_search(self):
        import sqlite3
        from contextlib import closing
        ingest("TEST",folder=self.folder,db=self.db,files=self.files[0], validate_identity=False)
        bad=("Alpha | 25 | % | \nBeta | 60 | % | \nGamma | 15 | % | \n"
             "Alpha | INR 60 | million | \nBeta | INR 25 | million | \nGamma | INR 15 | million | ")
        self.api.chat.return_value={"message":{"content":bad},"done_reason":"stop"}
        result=enrich_batch([("TEST",self.files[0])],self.db,self.api,["primary"],vision="auto")
        self.assertEqual(result["model_calls"],2)
        doc=next(pages("TEST",files=self.files[0],pages=[1],db=self.db))
        self.assertNotIn("Alpha | 25",search_text(doc))
        self.assertNotIn("Beta | 60",search_text(doc))
        self.assertIn("INR 60",search_text(doc))
        with closing(sqlite3.connect(self.db)) as con:
            raw=con.execute("select response from semantic_pages where page_id=?",(doc["page_id"],)).fetchone()[0]
        self.assertIn("Alpha | 25",raw)
        self.assertIn("Beta | 60",raw)

    def test_native_single_series_bar_dates(self):
        with fitz.open() as d:
            page=d.new_page(width=500,height=500)
            page.insert_text((170,80),"Operating margin (%)",fontsize=12)
            for i,(date,value) in enumerate([("FY2021",15),("FY2022",25),("FY2023",40)]):
                x=140+i*80
                page.draw_rect(fitz.Rect(x,350-value*4,x+35,350),fill=(.1,.5,.7),color=None)
                for y,label in [(350-value*4-5,str(value)+"%"),(365,date)]:
                    page.insert_text((x+17.5-fitz.get_text_length(label,fontsize=10)/2,y),
                                     label,fontsize=10)
            doc=dict(body=page.get_text(),path="chart.pdf",warning="",native_facts="[]")
            regions,_,_,_,_,charts,_=plan_page(doc,page,"auto")
            self.assertFalse(regions)
            self.assertEqual(charts[0]["method"],"native PDF bar/date alignment")
            self.assertEqual({r["period"]:r["value"] for r in charts[0]["observations"]},
                             {"FY2021":"15%","FY2022":"25%","FY2023":"40%"})

    def test_native_grid_shaded_cells_not_bar_plot(self):
        with fitz.open() as d:
            page = d.new_page(width=600, height=650)
            page.insert_text((30, 45), "Financial performance")
            for k in range(10):
                y=80+k*35
                page.draw_rect(fitz.Rect(200,y,400 if not k else 300,y+35),
                               fill=(.8,.8,.9),color=None)
                page.insert_text((40,y+20),f"Metric {k}")
                page.insert_text((210,y+20),str(100+k))
                page.insert_text((330,y+20),str(200+k))
            visual,candidates,_ = analyze(page)
            self.assertFalse(visual)
            self.assertTrue(candidates)

    def test_native_coverage_alone_does_not_retry(self):
        data = parse_transcription("Alpha | 60 | %")
        q = quality("Alpha 60 25 15 13 17 19 99",data)
        self.assertLess(q["numeric_coverage"],.6)
        self.assertFalse(needs_retry(dict(data=data,quality=q)))

    @unittest.skipUnless((ROOT / "AUROPHARMA_documents" /
                          "Aurobindo Pharma Annual Report 2021-2022.pdf").exists(), "Local annual report unavailable")
    def test_real_native_color_chart_persists_without_vision(self):
        source = ROOT / "AUROPHARMA_documents" / "Aurobindo Pharma Annual Report 2021-2022.pdf"
        sample = self.folder / "Chart sample.pdf"
        with fitz.open(source) as original, fitz.open() as selected:
            selected.insert_pdf(original, from_page=3, to_page=3)
            selected.save(sample)
        ingest("TEST",folder=self.folder,db=self.db,files=sample.name, validate_identity=False)
        result = enrich_batch([("TEST",sample.name)],self.db,self.api,["primary"],vision="auto")
        self.assertEqual(result["native_chart_pages"],1)
        self.assertEqual(result["model_calls"],0)
        self.api.chat.assert_not_called()
        expected={"US":"47.4","Europe":"27.6","Growth Markets":"6.4",
                  "Antiretroviral drugs (ARVs)":"3.6","API":"15.0"}
        doc=next(pages("TEST",files=sample.name,db=self.db))
        facts=json.loads(doc["semantic_facts"])
        self.assertEqual({f["label"]: f["raw"] for f in facts if f["unit"]=="%"},expected)
        self.assertTrue(all(f["base"] is None and f["origin"]=="native_chart" for f in facts))
        audit=inspect_enrichment("TEST",files=sample.name,db=self.db)
        self.assertEqual(audit.stored_observations.iloc[0],10)
        self.assertIn("Europe | 27.6 | %",search_text(doc))
        self.api.list.return_value={"models":[{"model":"nomic-embed-text","digest":"test"}]}
        self.api.embed.side_effect=lambda **kw: {"embeddings":[[1.,0.] for _ in kw["input"]]}
        with patch("rag_v3.search.client",return_value=self.api):
            embed("TEST",db=self.db,files=sample.name)
        chunks=inspect_embedding_chunks("TEST",files=sample.name,db=self.db)
        self.assertIn("Europe | 27.6 | %"," ".join(chunks.chunk_text))

    @patch("rag_v3.selective.scan_ocr")
    def test_optional_scan_ocr(self, ocr):
        ocr.return_value = ("A long text-only scanned report.", True)
        with fitz.open() as pdf:
            page = pdf.new_page()
            document = dict(body="", native_facts="[]", path="test.pdf", warning="Little text")
            regions, tables, deferred, note, transcription, charts, positional = plan_page(document, page, "auto", "test-data")
        self.assertFalse(regions)
        self.assertIn("OCR", note)
        self.assertIn("scanned report", transcription)

    @unittest.skipUnless((ROOT / "AUROPHARMA_documents" /
                          "Aurobindo Pharma Annual Report 2021-2022.pdf").exists(),
                         "Local annual report not available")
    def test_actual_multimedia_layout(self):
        path = ROOT / "AUROPHARMA_documents" / "Aurobindo Pharma Annual Report 2021-2022.pdf"
        with fitz.open(path) as pdf:
            page = pdf[3]
            regions, _, _ = analyze(page)
            matching = [r for r in regions if "Contribution of total revenue" in region_text(page, r.box)]
            self.assertTrue(matching)
            chart = region_text(page, matching[0].box)
            self.assertIn("US", chart)
            self.assertIn("47.4", chart)
            self.assertIn("111,221", chart)
            self.assertLess(matching[0].box[2] - matching[0].box[0], page.rect.width / 2)

    @unittest.skipUnless((ROOT / "AUROPHARMA_documents" /
                          "Aurobindo Pharma Annual Report 2025-2026.pdf").exists(),
                         "Local annual report not available")
    def test_actual_repeated_template(self):
        path = ROOT / "AUROPHARMA_documents" / "Aurobindo Pharma Annual Report 2025-2026.pdf"
        with fitz.open(path) as pdf:
            decorations = recurring_decorations(pdf)
            page = pdf[99]
            self.assertFalse(analyze(page, decorations=decorations)[0])
            doc = dict(body=page.get_text(), native_facts="[]", path=str(path), warning="")
            self.assertFalse(plan_page(doc, page, "auto", decorations=decorations)[0])


if __name__ == "__main__":
    unittest.main()
