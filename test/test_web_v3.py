"""Offline web regression checks. All source values are fictional and temporary."""
import asyncio
import io
import json
import os
import tempfile
import unittest
import zipfile
from decimal import Decimal
from pathlib import Path
from test import model_response
from rag_v3.query_plan import PlanningError
from unittest.mock import Mock, patch

import pandas as pd
from aiohttp.test_utils import TestClient, TestServer

from rag_v3.store import ingest
from rag_web.app import make_app
from rag_web.backup import BackupError, make_backup, read_backup, restore_backup
from rag_web.context import resolve_question
from rag_web.presentation import build_charts, markdown_html, references, source_image
from rag_web.storage import ChatStore
from rag_web.worker import run_job


class WebStorageTests(unittest.TestCase):
    def test_old_queued_mode_does_not_override_automatic_research(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            store = ChatStore(folder/"chat.sqlite")
            chat = store.create()
            question = "Explain the drivers of ALPHA's profitability."
            message_id = store.enqueue(chat["id"],question,{"mode":"vision"})
            answer = Mock(return_value="Research answer")
            run_job(store,store.claim(),folder/"financial.sqlite",folder,
                    defaults={"vision_model":"local-vision","model":"local-text"},answer=answer)
            self.assertEqual(answer.call_args.args,(question,))
            options = answer.call_args.kwargs
            self.assertNotIn("mode",options)
            self.assertEqual(options["model"],"local-text")
            self.assertEqual(options["fallback_vision_model"],"local-vision")
            self.assertEqual(store.message(message_id)["status"],"complete")

    def test_presentation_failure_keeps_completed_answer(self):
        """Charts and source previews are optional, not prerequisites for an answer."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            store = ChatStore(folder / "chat.sqlite")
            chat = store.create()
            message_id = store.enqueue(chat["id"], "Show the change in production.", {})

            def answer(question, **options):
                options["on_data"](pd.DataFrame({"period": ["Q1", "Q2"], "production": [10, 12]}))
                options["on_audit"]("Verified production observations.")
                return "Production increased."

            with patch("rag_web.worker.build_charts", side_effect=ValueError("chart failed")), \
                    patch("rag_web.worker.references", side_effect=ValueError("preview failed")), \
                    self.assertLogs("rag_web.worker", level="ERROR"):
                run_job(store, store.claim(), folder / "financial.sqlite", folder, answer=answer)

            message = store.message(message_id)
            self.assertEqual(message["status"], "complete")
            self.assertEqual(message["content"], "Production increased.")
            self.assertEqual(message["payload"]["charts"], [])
            self.assertEqual(message["payload"]["sources"], [])
            self.assertIn("Verified production observations.", message["payload"]["audit"])

    def test_chat_isolation_queue_recovery_and_cascade(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"chat.sqlite"
            store = ChatStore(path)
            one, two = store.create(), store.create()
            first = store.enqueue(one["id"],"ALPHA research",{})
            second = store.enqueue(two["id"],"BETA research",{})
            with self.assertRaises(ValueError):
                store.enqueue(one["id"],"Concurrent turn",{})
            job = store.claim()
            self.assertEqual(job["id"],first)
            self.assertEqual(store.previous_user(job)["content"],"ALPHA research")
            store.progress(first,"Reading source")
            self.assertEqual(store.message(first)["progress"],"Reading source")
            restarted = ChatStore(path)
            restarted.recover_interrupted()
            self.assertEqual(restarted.message(first)["status"],"error")
            self.assertEqual(restarted.claim()["id"],second)
            restarted.finish(second,"Answer",{"charts":[]},"BETA research")
            self.assertEqual(len(restarted.messages(two["id"])),2)
            self.assertTrue(restarted.rename(two["id"],"BETA % results"))
            self.assertEqual(len(restarted.list_chats("%")),1)
            restarted.delete(one["id"])
            self.assertIsNone(restarted.message(first))
            self.assertIsNotNone(restarted.message(second))

    def test_charts_are_exact_and_do_not_mix_scopes(self):
        frame = pd.DataFrame([
            dict(company="ALPHA",metric="NIM",period="Q1 FY2026",base=Decimal(".04"),unit="%",scope="standalone",status="parsed"),
            dict(company="ALPHA",metric="NIM",period="Q2 FY2026",base=None,unit="%",scope="standalone",status="missing"),
            dict(company="BETA",metric="NIM",period="Q1 FY2026",base=Decimal(".03"),unit="%",scope="standalone",status="parsed"),
        ])
        chart = build_charts(frame)[0]
        self.assertEqual(chart["series"][0]["values"],[4.0,None])
        self.assertEqual(chart["series"][1]["values"],[3.0,None])
        self.assertEqual(chart["unit"],"%")
        frame.loc[2,"scope"]="consolidated"
        self.assertEqual(build_charts(frame),[])
        frame.loc[2,"scope"]="standalone"
        frame.loc[2,"status"]="conflicting parsed values; not ranked"
        self.assertEqual(build_charts(frame),[])

    def test_markdown_does_not_execute_html(self):
        result = markdown_html("<script>alert(1)</script>\n\n![tracking](https://example.com/x)\n\n| A | B |\n|---|---|\n|1|2|")
        self.assertNotIn("<script>",result)
        self.assertNotIn("<img",result)
        self.assertIn("<table>",result)


class WebQueryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.db = self.folder/"financial.sqlite"
        for company,values in [("ALPHA","4,3"),("BETA","3,5")]:
            folder = self.folder/company
            folder.mkdir()
            (folder/f"{company} Investor Presentation Q2 FY26.csv").write_text(
                f"Metric,Q1 FY26,Q2 FY26\nNIM (%),{values}",encoding="utf-8")
            ingest(company,folder=folder,db=self.db, validate_identity=False)
        # Simulate model-selected plans for this fixed web-test corpus.
        self.planner = Mock()
        def plan(**kwargs):
            question = json.loads(kwargs["messages"][-1]["content"])["question"]
            return model_response(["ALPHA","BETA"] if "BETA" in question else ["ALPHA"],
                                  ["nim"],export="Excel" in question)
        self.planner.chat.side_effect = plan
        self.context_model = Mock()
        def rewrite(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            question = payload["latest_question"]
            if question == "What about Q2 FY26?":
                previous = next((m["content"] for m in reversed(payload["history"]) if m["role"]=="assistant"),"")
                question = "NIM for ALPHA" + (" and BETA" if "BETA" in previous else "") + " Q2 FY26"
            return {"message":{"content":json.dumps({"question":question,"clarification":""})}}
        self.context_model.chat.side_effect = rewrite
        for target, model in [("rag_v3.search.client",self.planner),("rag_web.context.client",self.context_model)]:
            mock = patch(target,return_value=model)
            mock.start()
            self.addCleanup(mock.stop)
        mock = patch("rag_v3.retrieval.client",side_effect=ConnectionError)
        mock.start()
        self.addCleanup(mock.stop)
        self.app = make_app(db=self.db,data_dir=self.folder/"chat")
        self.client = TestClient(TestServer(self.app),headers={"X-Query-Client":"local"})
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        self.temp.cleanup()

    async def send(self,chat,question,**legacy_settings):
        response = await self.client.post(f"/api/chats/{chat}/messages",json={"question":question,**legacy_settings})
        self.assertEqual(response.status,202)
        message_id = (await response.json())["id"]
        for _ in range(120):
            response = await self.client.get(f"/api/messages/{message_id}")
            message = await response.json()
            if message["status"] not in {"queued","running"}:
                self.assertEqual(message["status"],"complete",message)
                return message
            await asyncio.sleep(.1)
        self.fail("Query did not finish")

    async def test_end_to_end_chats_and_followups(self):
        response = await self.client.get("/")
        self.assertEqual(response.status,200)
        page = await response.text()
        self.assertIn("<title>Company Financial Analysis</title>",page)
        self.assertIn("Vasanth Pragash",page)
        self.assertIn("https://github.com/Vasanth-Pragash/Company-Financial-Analysis",page)
        self.assertIn("Chat and data storage is not guaranteed",page)
        self.assertNotIn('id="mode"',page)
        script = await (await self.client.get("/static/app.js")).text()
        self.assertNotIn('$("mode")',script)
        # Only file-level controls are exposed; the old maintenance toolbar
        # and guidance panel must not return to the simplified workspace.
        for control in ('documents-scan','documents-audit','documents-apply','documents-cleanup','documents-model','documents-guide'):
            self.assertNotIn(f'id="{control}"',page)
        self.assertIn('Changes detected',page)
        self.assertIn('Re-ingest file',script)
        self.assertIn('Delete data & embeddings',script)
        self.assertIn('Exclude from all queries',script)
        self.assertIn('Include in all queries',script)
        self.assertIn('<option value="excluded">Excluded</option>',page)
        self.assertIn('document-row-change',script)
        chat = await (await self.client.post("/api/chats")).json()
        first = await self.send(chat["id"],"Compare NIM for ALPHA and BETA Q1-Q2 FY26")
        self.assertIn("<table>",first["html"])
        self.assertEqual(first["charts"][0]["series"][0]["values"],[4.0,3.0])
        self.assertEqual(len(first["sources"]),2)
        followup = await self.send(chat["id"],"What about Q2 FY26?")
        self.assertIn("ALPHA",followup["standalone"])
        self.assertIn("BETA",followup["standalone"])
        self.assertEqual(followup["charts"][0]["periods"],["Q2 FY2026"])
        history = await (await self.client.get(f"/api/chats/{chat['id']}/messages")).json()
        self.assertEqual(len(history["messages"]),4)
        other = await (await self.client.post("/api/chats")).json()
        self.assertEqual((await (await self.client.get(f"/api/chats/{other['id']}/messages")).json())["messages"],[])
        renamed = await self.client.patch(f"/api/chats/{chat['id']}",json={"title":"Bank comparison"})
        self.assertEqual((await renamed.json())["title"],"Bank comparison")
        deleted = await self.client.delete(f"/api/chats/{chat['id']}")
        self.assertEqual(deleted.status,200)
        self.assertEqual((await self.client.get(f"/api/messages/{first['id']}")).status,404)
        self.assertTrue(self.db.is_file())

    async def test_legacy_research_selection_is_ignored(self):
        chat = await (await self.client.post("/api/chats")).json()
        # Even a stale client's vision selection must not prevent a direct
        # structured lookup when no vision model is configured.
        answer = await self.send(chat["id"],"Compare NIM for ALPHA and BETA Q1-Q2 FY26",mode="vision",llm=False)
        self.assertEqual(answer["charts"][0]["series"][0]["values"],[4.0,3.0])
        self.assertEqual(len(answer["sources"]),2)

    async def test_context_model_rewrite_and_safety(self):
        history = [{"role":"user","content":"What drove ALPHA's margins?","status":"complete","standalone":""},
                   {"role":"assistant","content":"Previous answer","status":"complete","standalone":"What drove ALPHA's margins?"}]
        api = Mock()
        api.chat.return_value={"message":{"content":'{"question":"Explain the change in NIM for ALPHA in Q2 FY26", "clarification":""}'}}
        question, clarification = resolve_question("Why did NIM change in Q2 FY26?",history,db=self.db,model="test",api=api)
        self.assertIn("ALPHA",question)
        self.assertEqual(clarification,"")
        api.chat.return_value={"message":{"content":'{"question":"NIM for BETA in FY2025","clarification":""}'}}
        with self.assertRaises(PlanningError):
            resolve_question("Why did ALPHA NIM change in Q2 FY26?",history,db=self.db,model="test",api=api)

    async def test_unavailable_model_stops_query_without_sources(self):
        self.planner.chat.side_effect = ConnectionError("Ollama unavailable")
        chat = await (await self.client.post("/api/chats")).json()
        response = await self.client.post(f"/api/chats/{chat['id']}/messages",json={"question":"NIM for ALPHA Q2 FY26"})
        message_id = (await response.json())["id"]
        for _ in range(120):
            message = await (await self.client.get(f"/api/messages/{message_id}")).json()
            if message["status"] not in {"queued","running"}:
                self.assertEqual(message["status"],"error")
                self.assertIn("No query was executed",message["content"])
                self.assertFalse(message.get("sources"))
                return
            await asyncio.sleep(.1)
        self.fail("Query did not finish")

    async def test_cross_origin_rejected(self):
        response = await self.client.post("/api/chats",headers={"Origin":"https://untrusted.example"})
        self.assertEqual(response.status,403)

    async def test_workbook_download_and_chat_deletion(self):
        chat = await (await self.client.post("/api/chats")).json()
        message = await self.send(chat["id"],"Export NIM for ALPHA Q1 FY26 to Excel")
        self.assertTrue(message["download"])
        response = await self.client.get(f"/api/messages/{message['id']}/download")
        self.assertEqual(response.status,200)
        self.assertTrue((await response.read()).startswith(b"PK"))
        path = self.folder/"chat"/"exports"/(message["id"]+".xlsx")
        self.assertTrue(path.is_file())
        await self.client.delete(f"/api/chats/{chat['id']}")
        self.assertFalse(path.exists())

    async def test_excel_attachment_is_local_and_removed_after_job(self):
        from aiohttp import FormData
        from io import BytesIO
        from openpyxl import Workbook
        from rag_web.worker import run_job
        from pathlib import Path
        original=Workbook();original.active.title='Income Statement'
        original.active.append(['Line item','Q1 FY2026']);original.active.append(['Revenue',100])
        buffer=BytesIO();original.save(buffer);original.close()
        def answer(question, **options):
            self.assertIn('Q2 FY2026',question)
            upload=Path(options['existing_workbook'])
            self.assertEqual(upload.read_bytes(),buffer.getvalue())
            target=Path(options['export_destination']);target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(upload.read_bytes())
            return target
        def worker(store,job,db,data_dir,defaults):
            return run_job(store,job,db,data_dir,defaults,answer=answer)
        chat=await (await self.client.post('/api/chats')).json()
        form=FormData();form.add_field('question','Append ALPHA Q2 FY2026');form.add_field('workbook',buffer.getvalue(),filename='quarterly.xlsx',content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        with patch('rag_web.app.run_job',side_effect=worker):
            response=await self.client.post(f"/api/chats/{chat['id']}/messages",data=form)
            self.assertEqual(response.status,202,await response.text())
            message_id=(await response.json())['id']
            for _ in range(120):
                message=await (await self.client.get(f'/api/messages/{message_id}')).json()
                if message['status'] not in {'queued','running'}:
                    self.assertEqual(message['status'],'complete',message)
                    self.assertTrue(message['download'])
                    break
                await asyncio.sleep(.1)
            else:self.fail('Workbook update did not finish')
        self.assertFalse(list((self.folder/'chat'/'uploads').glob('*.xlsx')))

    async def test_backup_round_trip_with_chart_workbook_context_and_existing_chats(self):
        chat = await (await self.client.post("/api/chats")).json()
        chart = await self.send(chat["id"],"Compare NIM for ALPHA and BETA Q1-Q2 FY26")
        workbook = await self.send(chat["id"],"Export NIM for ALPHA Q1 FY26 to Excel")
        original_file = await (await self.client.get(f"/api/messages/{workbook['id']}/download")).read()
        unrelated = await (await self.client.post("/api/chats")).json()
        response = await self.client.get(f"/api/chats/{chat['id']}/export")
        self.assertEqual(response.status,200)
        self.assertIn(".zip",response.headers["Content-Disposition"])
        backup = await response.read()
        manifest, attachments = read_backup(backup)
        self.assertEqual(len(manifest["chats"]),1)
        self.assertEqual(len(attachments),1)
        # Archive import adds copies, never overwrites the existing conversation.
        response = await self.client.post("/api/backups/import",data=backup,headers={"Content-Type":"application/zip"})
        self.assertEqual(response.status,201,await response.text())
        result = await response.json()
        self.assertEqual((result["chats"],result["messages"],result["workbooks"]),(1,4,1))
        restored = result["chat_ids"][0]
        self.assertNotEqual(restored,chat["id"])
        history = await (await self.client.get(f"/api/chats/{restored}/messages")).json()
        self.assertEqual(history["messages"][1]["charts"],chart["charts"])
        self.assertEqual(history["messages"][1]["sources"],chart["sources"])
        self.assertEqual(history["messages"][1]["standalone"],chart["standalone"])
        self.assertEqual(history["chat"]["created"],chat["created"])
        imported_workbook = history["messages"][3]
        self.assertTrue(imported_workbook["download"])
        self.assertEqual(await (await self.client.get(f"/api/messages/{imported_workbook['id']}/download")).read(),original_file)
        self.assertEqual((await self.client.get(f"/api/chats/{unrelated['id']}/messages")).status,200)
        self.assertEqual((await self.client.get(f"/api/messages/{chart['id']}")).status,200)
        followup = await self.send(restored,"What about Q2 FY26?")
        self.assertIn("ALPHA",followup["standalone"])
        # The most recent question before export was about ALPHA alone.
        self.assertNotIn("BETA",followup["standalone"])
        all_backup = await (await self.client.get("/api/backups/export")).read()
        self.assertEqual(len(read_backup(all_backup)[0]["chats"]),3)

    async def test_import_rejects_invalid_zip_and_cross_origin(self):
        response = await self.client.post("/api/backups/import",data=b"not a zip",headers={"Content-Type":"application/zip"})
        self.assertEqual(response.status,400)
        response = await self.client.post("/api/backups/import",data=b"not a zip",headers={"Content-Type":"application/zip","Origin":"https://untrusted.example"})
        self.assertEqual(response.status,403)
        self.assertEqual((await (await self.client.get("/api/chats")).json())["chats"],[])

    async def test_backup_upload_has_own_size_limit(self):
        source = ChatStore(self.folder/"large_chat.sqlite")
        chat = source.create()
        message = source.enqueue(chat["id"],"Long answer",{})
        source.claim()
        large_text = os.urandom(120000).hex()
        source.finish(message,large_text,{})
        backup = make_backup(source,self.folder)
        self.assertGreater(len(backup),64*1024)
        response = await self.client.post("/api/backups/import",data=backup,headers={"Content-Type":"application/zip"})
        self.assertEqual(response.status,201,await response.text())
        restored = (await response.json())["chat_ids"][0]
        history = await (await self.client.get(f"/api/chats/{restored}/messages")).json()
        self.assertEqual(history["messages"][1]["content"],large_text)


class BackupTests(unittest.TestCase):
    def test_unfinished_jobs_restore_as_history_and_unsafe_members_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = ChatStore(root/"original.sqlite")
            dest = ChatStore(root/"restored.sqlite")
            chat = source.create()
            queued = source.enqueue(chat["id"],"Pending question",{"mode":"auto"})
            backup = make_backup(source,root)
            restored = restore_backup(dest,root,root/"missing.sqlite",backup)
            messages = dest.messages(restored["chat_ids"][0])
            self.assertEqual(messages[-1]["status"],"error")
            self.assertIn("unfinished",messages[-1]["content"])
            self.assertIsNone(dest.claim())
            self.assertEqual(source.message(queued)["status"],"queued")
            # Reject unknown members and traversal without extracting anything.
            bad = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(backup)) as original, zipfile.ZipFile(bad,"w") as archive:
                archive.writestr("manifest.json",original.read("manifest.json"))
                archive.writestr("../escape.txt","should never be written")
            with self.assertRaises(BackupError):
                restore_backup(dest,root,root/"missing.sqlite",bad.getvalue())
            self.assertEqual(len(dest.list_chats()),1)
            self.assertFalse((root.parent/"escape.txt").exists())

    def test_invalid_manifest_has_no_partial_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = ChatStore(root/"original.sqlite")
            dest = ChatStore(root/"restored.sqlite")
            source.create()
            last=source.create()
            source.enqueue(last["id"],"Test",{})
            manifest,_ = read_backup(make_backup(source,root))
            next(chat for chat in manifest["chats"] if chat["messages"])["messages"][0]["role"]="assistant"
            invalid = io.BytesIO()
            with zipfile.ZipFile(invalid,"w") as archive:
                archive.writestr("manifest.json",json.dumps(manifest))
            with self.assertRaises(BackupError):
                restore_backup(dest,root,root/"missing.sqlite",invalid.getvalue())
            self.assertEqual(dest.list_chats(),[])


class SourcePreviewTests(unittest.TestCase):
    def test_original_pdf_preview_and_digest_guard(self):
        import fitz
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            source=root/"ALPHA Annual Report.pdf"
            with fitz.open() as pdf:
                page=pdf.new_page()
                page.insert_text((72,72),"Annual report - sample values, not real financial data")
                pdf.save(source)
            db=root/"financial.sqlite"
            ingest("ALPHA",folder=root,db=db, validate_identity=False)
            from rag_v3.store import pages
            from rag_v3.reader import reference
            page=next(pages("ALPHA",db=db))
            matches=references(reference(page),db)
            self.assertEqual(len(matches),1)
            self.assertTrue(source_image(db,matches[0]).startswith(b"\x89PNG"))
            # Restored citations are anchored to the original source digest, not
            # a page identifier that may have changed in a different index.
            store = ChatStore(root/"chat.sqlite")
            chat = store.create()
            message = store.enqueue(chat["id"],"Read report",{})
            store.claim()
            store.finish(message,reference(page),{"sources":matches,"visual_request":True})
            backup = make_backup(store,root)
            dest = ChatStore(root/"restored.sqlite")
            second_db = root/"second.sqlite"
            other = root/"other"
            other.mkdir()
            (other/"Dummy.txt").write_text("An unrelated report")
            ingest("OTHER",folder=other,db=second_db, validate_identity=False)
            ingest("ALPHA",folder=root,db=second_db,files=[source.name], validate_identity=False)
            restored = restore_backup(dest,root,second_db,backup)
            citation = dest.messages(restored["chat_ids"][0])[-1]["payload"]["sources"][0]
            self.assertNotEqual(citation["page_id"],matches[0]["page_id"])
            self.assertTrue(source_image(second_db,citation).startswith(b"\x89PNG"))
            missing = restore_backup(dest,root,root/"missing.sqlite",backup)
            self.assertEqual(missing["unavailable_previews"],1)
            self.assertFalse(dest.messages(missing["chat_ids"][0])[-1]["payload"]["sources"][0]["preview"])
            with source.open("ab") as file:
                file.write(b"changed")
            with self.assertRaises(LookupError):
                source_image(db,matches[0])


if __name__ == "__main__":
    unittest.main()
