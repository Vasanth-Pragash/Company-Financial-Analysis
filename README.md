# Company Financial Analysis

A local AI research assistant for company filings, investor presentations and earnings calls. Ask questions, compare companies, calculate financial ratios and export financial data to Excel, with references to the original documents.

## Setup

Install Python and [Ollama](https://ollama.com/). From the project folder in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v3.txt

ollama pull qwen3:14b
ollama pull gemma4:12b
ollama pull nomic-embed-text
```

Qwen interprets and answers questions, Gemma reads difficult visual content, and Nomic creates embeddings. You can change the models in the notebook settings. Downloads require internet; with the models and dependencies installed, normal processing runs locally.

## 1. Add documents

Create a folder for each company inside the project:

```text
ACME_documents/
    ACME Annual Report FY2025.pdf
    ACME Investor Presentation Q1 FY26.pdf
PEER_documents/
    PEER Annual Report FY2025.pdf
```

Supported formats include PDF, PPTX, XLSX, XLS, CSV, DOCX, TXT and Markdown. Use descriptive file names and place reports in the correct company folder.

## 2. Index the documents

Open [injest_v3.ipynb](injest_v3.ipynb) with the project's Python environment (`.venv\Scripts\python.exe`). Review the selected companies, fiscal year-end (March by default) and model settings, then run the notebook.

The notebook extracts financial data and text, reads difficult pages using OCR or a visual model, and builds the search index. Subsequent runs reuse unchanged documents. Review the document status and extraction warnings after ingestion.

## 3. Ask questions

Start the chat from the project folder:

```powershell
.\.venv\Scripts\python.exe query_web.py
```

Open http://127.0.0.1:8765 in your browser. Keep Ollama and the terminal running.

Example questions:

- Compare KVB and CUB's NIM over Q1-Q4 FY2026.
- Calculate ROIC for Aurobindo and Sun Pharma using their latest annual reports.
- What drives Aurobindo's earnings, and what are its valuation risks?
- Export the latest consolidated balance sheet to Excel.
- Export Sun Pharma’s consolidated balance sheet, income statement and cash flow statement for FY2026 to Excel.

The chat supports conversation history, chat import/export, source references and document management. You can re-ingest individual files, include or exclude them from queries, or remove their indexed data.

Alternatively, use [query_v3.ipynb](query_v3.ipynb) or the Python API:

```python
from rag_v3 import answer_question

print(answer_question("What drove ACME's revenue growth last year?"))
```

All natural-language questions require the local language model. Review the original sources and any calculation assumptions before relying on an answer.

### Financial statement workbooks

Full-statement requests produce one Excel file with a separate tab for each statement. Line items run down the left, periods run across the top in chronological order, and one source column names the original filing and page. Units are stated once above the statement. Detailed original figures and reconciliations remain in `Source Cells` and `Checks`.

- Annual: "Export KVB's financial statements for FY2025."
- Historical: "Export Aurobindo Pharma's financial statements from FY2025 to FY2026."
- Latest: "Export ICICI Bank's financial statements from its latest annual report." Latest means the most recent indexed eligible filing.
- Quarterly: "Export KVB's balance sheet and income statement for Q1-Q3 FY2026."
- Annual starting point: "Start from the FY2025 annual report and add Q1-Q3 FY2026 to the balance sheet and income statement."
- Extend: click **Attach Excel**, select a financial statement .xlsx, and ask "Append KVB's Q3 FY2026 balance sheet and income statement."

Use the matching annual report for annual periods and quarterly presentations or financial results for quarters. A quarterly presentation may contain condensed statements or omit cash flow entirely. Cumulative and annual flows are never silently substituted for standalone quarters. A missing requested statement blocks the export unless the request explicitly allows partial results (for example, "all three or what is possible"). In that case the workbook contains only validated statements, and the Export Coverage tab lists omitted statements and periods. A condensed income statement is labelled as published; no quarterly amounts are invented. A compatible workbook has recognizable statement tabs, line items and explicit fiscal-period headers, with a currency and scale above each header. An update writes a new workbook, preserves earlier figures and formulas, and refuses duplicate or earlier periods. Unmatched reported line items get separate rows rather than guessed matches.

Python reads clearly structured tables directly from the original filing, including multi-page and two-page spreads, nested subtotals and separately printed detail/total columns. The model helps locate and interpret more difficult layouts and accounting reconciliations. The same extraction and validation rules apply to banks, industrial companies and insurers; the document's printed structure determines which checks are used. Every figure has a source file, page and row reference. Dates, scope, units, row coverage, signs and totals are checked before writing and reopening the workbook. Comparative columns are preserved when asking for a latest report without a specific period. An explicitly requested period is not replaced with a different period or YTD figure. Unresolved source evidence or failed checks block the affected statement. A strict request blocks the entire export; an explicitly partial request returns only independently validated statements. Image-only PDF recovery requires local Tesseract language data and an installed visual model. No re-ingestion is needed for sources already indexed and unchanged.

Python API: `answer_question("Append KVB Q3 FY2026 to Excel", existing_workbook="quarterly.xlsx")`.

## Local data

| Location | Contents |
| --- | --- |
| `*_documents/` | Original documents |
| `index_v3/financial_v3.sqlite` | Extracted evidence and indexing records |
| `index_v3/financial_v3.chroma/` | Rebuildable vector index |
| `web_data/` | Chat history and web downloads |
| `exports_v3/` | Notebook and Python Excel exports |

Back up the original documents, SQLite database and any important chats. Do not commit private documents, databases, chat history or notebook outputs to GitHub.

The web application is designed for local use. Public hosting requires authentication, access controls and additional security work.

## Development

Run these commands from the project folder using the project Python environment:

```powershell
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest discover -s test -t . -v
.\.venv\Scripts\python.exe check_ollama_v3.py
```

The demo uses fictional data to test extraction and Excel export without Ollama. The regression tests cover the application, and the optional Ollama diagnostic checks local model availability and behavior.

For implementation details, maintenance and known limitations, see [ARCHITECTURE.md](ARCHITECTURE.md). For contributions, see [CONTRIBUTING.md](CONTRIBUTING.md).

Created and maintained by **Vasanth Pragash**. Licensed under [AGPL-3.0](LICENSE). See [CITATION.cff](CITATION.cff) for attribution.
