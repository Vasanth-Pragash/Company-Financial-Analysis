"""Regression coverage for independent company reads and partial failures."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_v3 import answer_question, ingest
from rag_v3.query import retrieval_run as actual_retrieval
from rag_v3.reader import read_evidence, reference
from rag_v3.store import DATABASE, ROOT, digest
from test import model_response, planned_call


def keyword_retrieval(*args, **kwargs):
    kwargs["llm"] = False
    return actual_retrieval(*args, **kwargs)


class DriverResearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.db = root / "index.sqlite"
        for company,rate in [("ALPHA",3),("BETA",2)]:
            folder = root / company
            folder.mkdir()
            (folder / f"{company} Investor Presentation Q2 FY26.csv").write_text(
                f"Metric,Q2 FY26\nScrap rate (%),{rate}\n")
            (folder / f"{company} Earnings Call Q2 FY26.txt").write_text(
                f"During the quarter the scrap rate was {rate}%, primarily driven by improved machinery maintenance.")
            (folder / f"{company} Earnings Call Q2 FY24.txt").write_text(
                "The scrap rate increased during the quarter due to an obsolete production line.")
            ingest(company,folder=folder,db=self.db, validate_identity=False)

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.query.retrieval_run",side_effect=keyword_retrieval)
    @patch("rag_v3.reader.client")
    @patch("rag_v3.search.client")
    def test_wrong_peer_claim_and_failed_reader_use_source_fallback(self,planner,synthesizer,retrieve,reader):
        planner.return_value.chat.return_value = model_response(["ALPHA","BETA"],["scrap rate"],research=["production efficiency"])
        synthesizer.return_value.chat.return_value = {"message":{"content":"No evidence for BETA."}}
        def read(question,docs,**kwargs):
            companies = {page["company"] for page in docs}
            self.assertEqual(len(companies),1)
            company = next(iter(companies))
            self.assertIn(f"Research {company} independently",question)
            if company=="BETA":
                raise RuntimeError("Simulated length limit")
            return f"No evidence for BETA. {reference(docs[0])}"
        reader.side_effect = read
        details = []
        answer = answer_question("Compare the factors affecting ALPHA and BETA scrap rate in Q2 FY26",db=self.db,
                                 show_retrieval=False,on_audit=details.append)
        self.assertIn("3.00%",answer)
        self.assertIn("2.00%",answer)
        self.assertNotIn("No evidence for BETA",answer)
        self.assertIn("Analysis incomplete",answer)
        self.assertIn("ALPHA Earnings Call Q2 FY26.txt","\n".join(details))
        self.assertIn("BETA Earnings Call Q2 FY26.txt","\n".join(details))
        self.assertNotIn("obsolete production line",answer)
        self.assertTrue(any("Simulated length limit" in detail for detail in details))

    @patch("rag_v3.reader.client")
    def test_length_retry_and_failed_synthesis_preserve_successful_batch(self,factory):
        # Real source identity, but controlled model output and long page bodies.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"report.txt"
            path.write_text("source")
            docs = [dict(company="ALPHA",source="report.txt",location=f"p. {n}",page=n,path=str(path),
                         digest=digest(path),body="A financial discussion. "*140,facts="[]",markdown="",
                         semantic_summary="",warning="",semantic_status="native") for n in (1,2)]
            api = factory.return_value
            api.show.return_value = {}
            api.chat.side_effect = [
                {"message":{"content":"truncated"},"done_reason":"length"},
                {"message":{"content":"still truncated"},"done_reason":"length"},
                {"message":{"content":"Verified discussion. "+reference(docs[1])}},
                RuntimeError("Synthesis failure"),
            ]
            text = read_evidence("Explain the change",docs,context=8192,progress=lambda *_:None)
            self.assertIn("Verified discussion",text)
            self.assertIn("Partial model reading",text)
            self.assertNotIn("still truncated",text)
            self.assertEqual([call.kwargs["options"]["num_predict"] for call in api.chat.call_args_list][:2],[1536,3072])

    @patch("rag_v3.query.read_evidence")
    @patch("rag_v3.query.retrieval_run",side_effect=keyword_retrieval)
    @patch("rag_v3.reader.client")
    @patch("rag_v3.search.client")
    def test_synthesis_requires_citations_from_both_companies(self,planner,synthesizer,retrieve,reader):
        planner.return_value.chat.return_value = model_response(["ALPHA","BETA"],["scrap rate"],research=["production efficiency"])
        refs = {}
        def read(question,docs,**kwargs):
            company = docs[0]["company"]
            refs[company] = reference(docs[0])
            return f"{company} maintained its machinery. {refs[company]}"
        reader.side_effect = read
        q = "Compare the factors affecting ALPHA and BETA scrap rate in Q2 FY26"
        def only_one(**kwargs):
            return {"message":{"content":"Comparison omitting BETA. "+refs["ALPHA"]}}
        synthesizer.return_value.chat.side_effect = only_one
        text = answer_question(q,db=self.db,show_retrieval=False)
        self.assertNotIn("Comparison omitting BETA",text)
        self.assertIn("ALPHA maintained",text)
        self.assertIn("BETA maintained",text)
        synthesizer.return_value.chat.side_effect = lambda **kwargs:{"message":{"content":"Both discuss maintenance. " + refs["ALPHA"] + " " + refs["BETA"]}}
        text = answer_question(q,db=self.db,show_retrieval=False)
        self.assertIn("Comparative assessment",text)
        self.assertIn("Both discuss maintenance",text)
        self.assertNotIn("ALPHA maintained",text)
        self.assertNotIn("BETA maintained",text)


@unittest.skipUnless(DATABASE.exists() and (ROOT/"KVB_documents"/"KYB Earnings Call Q1 FY26.pdf").exists(),"Local bank reports required")
class RealDriverEvidence(unittest.TestCase):
    def test_actual_saved_cross_company_question_without_generation(self):
        frames = []
        audit = []
        answer = planned_call(answer_question,"What are the key factors that influenced the NIM figures for KVB on a quarter-to-quarter basis during Q1-Q4 2026? Are these factors the same as those that affected CUB during the same period, and what are the commonalities or differences?",
                                 model_response(["KVB","CUB"],["nim"],research=["NIM drivers, management commentary on cost of funds and lag in reduction of deposit rates"]),
                                 show_retrieval=False,on_data=frames.append,on_audit=audit.append)
        self.assertEqual(frames[0].base.notna().sum(),8)
        self.assertIn("Analysis incomplete",answer)
        for quarter in range(1,5):
            self.assertIn(f"KYB Earnings Call Q{quarter} FY26.pdf","\n".join(audit))
        self.assertNotIn("Annual Report 2022",answer)


if __name__ == "__main__":
    unittest.main()
