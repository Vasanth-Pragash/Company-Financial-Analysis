# Copyright (c) 2026 Vasanth Pragash
"""Run an offline example with invented data; no Ollama server is required."""
from datetime import datetime
from pathlib import Path

from rag_v3 import export_excel, lookup, run_ingest


def main():
    # Keep sample data and generated files out of Git alongside real documents.
    folder = Path(__file__).resolve().parent / "DEMO_documents"
    folder.mkdir(exist_ok=True)
    sample = folder / "Demo annual report.csv"

    # Values are fictional and reported in INR million, not base rupees.
    if not sample.exists():
        sample.write_text(
            "INR million,,\nMetric,FY25,FY24\nRevenue,12.5,10\nNet profit,2.5,2\n",
            encoding="utf-8",
        )

    run_ingest("DEMO", files=sample.name, semantic=False, vision="off", embed_model=None)
    rows = lookup("DEMO", files=sample.name, metrics=["Revenue", "Net profit"])
    print(rows[["label", "period", "raw", "unit", "base", "status"]].to_string(index=False))

    # New timestamped workbook on each run; preserve the original printed values.
    name = datetime.now().strftime("Demo_metrics_%Y%m%d_%H%M%S_%f.xlsx")
    output = export_excel(name, company="DEMO", files=sample.name, metrics=["Revenue", "Net profit"])
    print("Excel:", output)


if __name__ == "__main__":
    main()
