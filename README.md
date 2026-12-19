# Company Financial Analysis

Local LLM-powered financial document research, structured financial extraction and Excel exports. Designed for analysts working with annual reports, investor presentations and earnings-call transcripts.

**Original author and maintainer: Vasanth Pragash**

## Features

- Native PDF layout and table extraction, plus local Ollama-assisted reading of each page.
- Incremental SQLite source and financial evidence storage, with a separate rebuildable ChromaDB HNSW vector index.
- Financial units and period normalization, including Indian lakhs/crores, millions, thousands, percentages and per-share amounts.
- Hybrid retrieval, keyword search, full-document text reading and original-page vision queries.
- Excel exports of metrics and financial statements, including raw and normalized figures, evidence and reconciliation checks.
- No remote model API or API key required by the supplied code.

## Architecture

```mermaid
flowchart TD
    A[Company documents] --> B[Native text and layout]
    A --> C[Ollama page reading]
    B --> D[SQLite source evidence]
    C --> D
    D --> E[Chroma vector index]
    D --> F[Structured lookup and keyword search]
    E --> G[Hybrid retrieval]
    F --> G
    G --> H[Research answers]
    F --> I[Financial exports]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for source revisions, index recovery, local deployment boundaries and the earnings-event roadmap. The native and model-assisted results remain separate. Malformed or token-limited responses are retried using smaller overlapping page regions. Unresolved pages remain flagged and retryable. An LLM reading is a candidate for review, not an assurance of correctness. Unverified and conflicting readings retain raw evidence but have blank numeric fields in lookups and Excel. Never treat native parsed figures as independently audited; reconcile them against the original source before valuation. Full-document mode batches long files to respect the model context limit, and may lose information during synthesis.

## Quick start without an LLM

Use Python 3.11 or newer. From the project folder, create an environment and install the dependencies. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v3.txt
.\.venv\Scripts\python.exe demo.py
```

The demo creates a fictional company CSV, runs native ingestion, retrieves revenue and profit, and writes an example Excel workbook. FY25 revenue is INR 12.5 million (12,500,000 rupees). No real annual reports or existing databases are included.

## Run with Ollama and your own documents

1. Install and start [Ollama](https://ollama.com/). Check installed models with `ollama list`. The included configuration supports `qwen3:14b`, `qwen3-vl:8b` and `nomic-embed-text`, among other configurable models. Download any selected models separately using `ollama pull MODEL`.
2. Run `python check_ollama_v3.py` in your environment. It uses synthetic examples if local report fixtures are absent and records connection/extraction test outcomes in `index_v3/`.
3. Add your own files in `TICKER_documents/` folders, such as `ACME_documents/`. Supported native formats include PDF, PPTX, Excel, CSV, DOCX and text. Rendering slides requires LibreOffice or a PDF export.
4. Open `injest_v3.ipynb` in Jupyter or VS Code, select the Python environment, adjust models, company selection and fiscal year-end, and run the cells. The notebook reads all companies first, then builds the Chroma vector index as a separate stage. Use `vision="auto"` for selective page images or `vision="all"` for every PDF page. Set `workers=1` if GPU memory is constrained. Use `reuse_completed=True` to preserve completed reads during a recovery run, or `False` to refresh with changed settings.
5. Open `query_v3.ipynb`. Change the company, metric and filename to your own sources. Use the export examples to create a new workbook.

If Jupyter is not already installed, install it with `python -m pip install notebook` in the same environment. Run `python -m notebook` from the project folder.

## Python API example

After running `python demo.py`:

```python
from rag_v3 import lookup, export_excel

# Read the normalized and printed amounts for the fictional company.
rows = lookup("DEMO", metrics="Revenue", periods="FY25")
print(rows[["label", "raw", "unit", "base", "status"]])

# Writes a new file under exports_v3. Existing files are not overwritten.
export_excel("Demo_revenue.xlsx", company="DEMO", metrics="Revenue")
```

More examples are in the notebooks. To retry one page, pass its exact filename and `page_numbers=[50]` to `run_ingest()`; disable embeddings temporarily with `embed_model=None`. `ask()` supports `mode="full"` for selected document text without embeddings, and `mode="vision"` for original PDF images. These modes require a configured local language model.

## Project structure

| File or folder | Purpose |
| --- | --- |
| `injest_v3.ipynb` | Configure and run the ingestion pipeline |
| `query_v3.ipynb` | Query, inspect evidence and export financials |
| `rag_v3/` | Reusable Python modules |
| `demo.py` | Fictional, offline end-to-end example |
| `check_ollama_v3.py` | Real local Ollama diagnostics |
| `test_rag_v3.py`, `test_semantic_v3.py` | Regression tests, including simulated model responses |
| `requirements-v3.txt` | Python dependencies |

Generated data stays local under `*_documents/`, `index_v3/` and `exports_v3/`. `index_v3/financial_v3.sqlite` stores source evidence and `index_v3/financial_v3.chroma/` stores the vector index. These folders are ignored by Git. Never commit proprietary source documents, generated financial data, notebook outputs, credentials or personal file paths.

## Testing and limitations

```powershell
python -m unittest -v test_rag_v3 test_semantic_v3
```

Tests requiring specific real annual reports are skipped if those reports are absent. The offline suite does not establish real-model accuracy; run the Ollama diagnostic with your chosen models and inspect outputs. Results may vary with document layout, OCR, selected model and financial terminology. This is research software and is not investment advice. Automatically extracted figures require independent verification before use in valuation models.

## Credit and contributions

Created and maintained by **Vasanth Pragash**. If you use this project in research, software or a publication, please credit the original project and link to its repository. See `CITATION.cff` for citation details. Contributions and bug reports are welcome via issues and pull requests. The maintainer reviews and decides which changes to merge into the official repository.

Copyright (c) 2026 Vasanth Pragash. See the repository's `LICENSE` for the software license. Third-party dependencies remain under their respective licenses, including PyMuPDF (AGPL or commercial licensing). This project does not grant rights to third-party source documents or model weights.

Excel exports include a `Coverage` sheet with completed, failed and pending model page counts for selected sources. Completion and reconciliation checks do not establish source accuracy.

### Optional embedding inspection

Use `inspect_embedding_chunks(company, files=filename, page_numbers=[1])` in the query notebook to view the exact stored Chroma documents or reconstructed pending inputs without calling Ollama. Compare inputs with original pages and extracted facts. Stored vectors do not establish source accuracy. Do not commit private notebook outputs.

### Upgrade or rebuild the vector index

Install the updated requirements, then use the vector-index cell or `embed(company, backend="chroma")` against the existing SQLite database. No generative rereading or deletion of the old database is required. The Chroma index is built at a new location. Old unversioned SQLite vectors are not trusted as current input and remain untouched by the default Chroma build. Use the optional SQLite exact backend only if explicitly selected for both embedding and query.
