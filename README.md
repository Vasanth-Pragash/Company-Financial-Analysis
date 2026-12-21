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

The chat supports conversation history, chat import/export, source references and document management. You can re-ingest individual files, include or exclude them from queries, or remove their indexed data.

Alternatively, use [query_v3.ipynb](query_v3.ipynb) or the Python API:

```python
from rag_v3 import answer_question

print(answer_question("What drove ACME's revenue growth last year?"))
```

All natural-language questions require the local language model. Review the original sources and any calculation assumptions before relying on an answer.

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
