"""Offline web regression checks. All source values are fictional and temporary."""
import asyncio
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
from aiohttp.test_utils import TestClient, TestServer

from rag_v3.store import ingest
from rag_web.app import make_app
from rag_web.context import resolve_question
from rag_web.presentation import build_charts, markdown_html, references, source_image
from rag_web.storage import ChatStore


class WebStorageTests(unittest.TestCase):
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
            ingest(company,folder=folder,db=self.db)
        self.app = make_app(db=self.db,data_dir=self.folder/"chat",defaults={"llm":False})
        self.client = TestClient(TestServer(self.app),headers={"X-Query-Client":"local"})
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        self.temp.cleanup()

    async def send(self,chat,question):
        response = await self.client.post(f"/api/chats/{chat}/messages",json={"question":question,"mode":"data"})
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
        self.assertIn("Query V3",await response.text())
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

    async def test_context_model_rewrite_and_safety(self):
        history = [{"role":"user","content":"What drove ALPHA's margins?","status":"complete","standalone":""},
                   {"role":"assistant","content":"Previous answer","status":"complete","standalone":"What drove ALPHA's margins?"}]
        api = Mock()
        api.chat.return_value={"message":{"content":'{"question":"Explain the change in NIM for ALPHA in Q2 FY26", "clarification":""}'}}
        question, clarification = resolve_question("Why did NIM change in Q2 FY26?",history,db=self.db,model="test",api=api)
        self.assertIn("ALPHA",question)
        self.assertEqual(clarification,"")
        api.chat.return_value={"message":{"content":'{"question":"NIM for BETA in FY2025","clarification":""}'}}
        question, clarification = resolve_question("Why did ALPHA NIM change in Q2 FY26?",history,db=self.db,model="test",api=api)
        self.assertEqual(question,"Why did ALPHA NIM change in Q2 FY26?")
        self.assertEqual(clarification,"")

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
            ingest("ALPHA",folder=root,db=db)
            from rag_v3.store import pages
            from rag_v3.reader import reference
            page=next(pages("ALPHA",db=db))
            matches=references(reference(page),db)
            self.assertEqual(len(matches),1)
            self.assertTrue(source_image(db,matches[0]).startswith(b"\x89PNG"))
            with source.open("ab") as file:
                file.write(b"changed")
            with self.assertRaises(LookupError):
                source_image(db,matches[0])


if __name__ == "__main__":
    unittest.main()
