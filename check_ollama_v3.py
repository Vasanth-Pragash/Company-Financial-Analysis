# Copyright (c) 2026 Vasanth Pragash
"""Run the real Ollama checks with an isolated, temporary index."""
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import fitz
from openpyxl import load_workbook

from rag_v3 import ask, export_excel, lookup, run_ingest
from rag_v3.pipeline import EMBED, TEXT
from rag_v3.search import client
from rag_v3.store import ROOT, pages

REPORT = ROOT / "KVB_documents" / "KYB 2024-2025 Annual Report.pdf"


def test_units(folder, db):
    # The six blank rows deliberately separate the caption from the table.
    # This forces the model-assisted path even for a very simple example.
    sample = folder / "units.csv"
    sample.write_text("INR million,,\n" + ",,\n" * 6 +
                      "Metric,FY25,FY24\nRevenue,12.5,10\n", encoding="utf8")
    run_ingest("DEMO", folder=folder, files=sample.name, db=db,
               vision="off", embed_model=None, unit_model=TEXT, semantic=False, validate_identity=False)
    row = lookup("DEMO", metrics="Revenue", periods="FY25", db=db).iloc[0]
    if row.raw != "12.5" or row.unit != "INR million" or row.status != "model review" or row.base is not None:
        raise ValueError("The model did not link the printed million caption.")
    result = export_excel(folder / "sample.xlsx", company="DEMO", metrics="Revenue", db=db)
    if load_workbook(result)["Inputs"]["D4"].value is not None:
        raise ValueError("Unreviewed model value leaked into the Excel base column.")
    return "Model-selected unit recorded; unreviewed numeric input withheld"


def test_vision(folder, db):
    # Image-only synthetic table with known digits. This tests the current
    # selective visual route, not superseded legacy markdown artifacts.
    with fitz.open() as original, fitz.open() as one:
        page = original.new_page(width=500, height=300)
        page.insert_text((30, 60), "Balance Sheet", fontsize=18)
        page.insert_text((30, 110), "INR thousand", fontsize=14)
        page.insert_text((30, 160), "Capital 161 02 49", fontsize=20)
        image = page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
        result = one.new_page(width=500, height=300)
        result.insert_image(result.rect, stream=image)
        one.save(folder / "balance.pdf")
    run_ingest("DEMO", folder=folder, files="balance.pdf", db=db, vision="all",
               unit_model=None, embed_model=None, strict=True, semantic=True, validate_identity=False)
    page = next(pages("DEMO", files="balance.pdf", db=db))
    audit = json.loads(page["selective_details"] or "{}")
    model = next((r["selected_model"] for r in audit.get("regions", [])
                  if r.get("resolved") and r.get("selected_model")), "")
    if not model or not re.search(r"161[ ,]*02[ ,]*49", page["semantic_summary"] or ""):
        raise ValueError("Vision response needs review. Capital digits were not reproduced.")
    return f"{model} transcribed the image-only capital digits"


def test_query(folder, db):
    # Exercise the actual embedding, retrieval and generation calls.
    sample = folder / "test.txt"
    sample.write_text("The sample company reported revenue of INR 78 million.", encoding="utf8")
    run_ingest("DEMO", folder=folder, files=sample.name, db=db, vision="off",
               unit_model=None, embed_model=EMBED, semantic=False, validate_identity=False)
    result = ask("Summarize the reported financial performance. Quote the source with digits.", "DEMO",
                 files=sample.name, model=TEXT, db=db)
    if not re.search(r"\b78\b", result):
        raise ValueError("Generated answer did not contain the sample revenue.")
    return "Embedded, retrieved and answered the test question"


def test_semantic(folder, db):
    # Real transcript page that the earlier parser almost entirely missed.
    source = ROOT / "CUB_documents" / "CUB Earnings Call Q1 FY23.pdf"
    sample = folder / "CUB Earnings Call Q1 FY23.pdf"
    with fitz.open() as one:
        if source.exists():
            with fitz.open(source) as original:
                one.insert_pdf(original, from_page=2, to_page=2)
        else:
            page = one.new_page()
            page.insert_text((50, 100), "Q1 FY23 net profit was Rs.225 crores.", fontsize=12)
        one.save(sample)
    summary = run_ingest("DEMO", folder=folder, files=sample.name, db=db,
                         vision="off", embed_model=None, workers=1, strict=True, validate_identity=False)
    assert summary["semantic_pages"] == 1
    facts = lookup("DEMO", files=sample.name, metrics="Net profit", db=db)
    if not any(re.fullmatch(r"225(?:\.0+)?", str(v).strip()) for v in facts.raw) or facts.base.notna().any():
        raise ValueError("Model did not retain the Rs.225 crore source candidate safely.")
    return f"Page read and {summary['model_facts']} model facts saved"


def check_ollama():
    """Save only test outcomes and installed model names, never source text."""
    output = ROOT / "index_v3" / "ollama_check.json"
    output.parent.mkdir(exist_ok=True)
    report = {"checked_at": datetime.now().astimezone().isoformat()}
    try:
        report["installed"] = [m["model"] for m in client().list()["models"]]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name, check in [("semantic", test_semantic), ("units", test_units),
                                ("hybrid", test_query), ("vision", test_vision)]:
                try:
                    report[name] = "PASS | " + check(folder, folder / "test.sqlite")
                except Exception as error:
                    report[name] = f"FAIL | {type(error).__name__}: {str(error)[:200]}"
                print(name, report[name])
    except Exception as error:
        report["connection"] = f"FAIL | {type(error).__name__}: {str(error)[:200]}"
        print(report["connection"])
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Results saved to", output)
    return report


if __name__ == "__main__":
    check_ollama()
