# Company Financial Analysis — V3

**Local, source-grounded financial research across companies, documents and reporting periods.**

Company Financial Analysis is a Python/Jupyter research application that transforms company filings, investor presentations and earnings-call transcripts into a searchable evidence index. It combines deterministic financial extraction with selective local-model processing and hybrid retrieval, allowing analysts to ask natural-language questions without manually choosing a ticker or filename.

**Original author and maintainer:** Vasanth Pragash

## What V3 does

- Automatically discovers indexed companies, resolves ticker/name aliases and selects relevant documents from the question.
- Answers financial metric and statement requests, including multi-period peer comparisons and deterministic rankings using source-backed values.
- Decomposes research questions into independent company/metric/period retrieval tasks, then synthesizes cited subanswers when local generation is needed.
- Extracts native text, tables and selected chart evidence; uses offline OCR and a local vision model for unresolved visual material rather than sending every page to a model.
- Combines SQLite financial evidence, BM25 keyword retrieval, document/period scoring and local ChromaDB vector search. Keyword and structured retrieval remain available without vectors.
- Retains source filenames, page/slide/sheet locations, printed amounts, units, fiscal periods, scope and review status for verification.
- Exports structured financials to Excel and supports read-only DCF-template inspection and evidence staging in a new workbook copy.

This is a local research tool, not a fully automated DCF engine or an independently audited financial-data provider. Verify extracted values and interpretations against original filings before using them in an investment or valuation model.

## Architecture at a glance

```mermaid
flowchart TD
    A[Company source documents] --> B[Native text and financial layout extraction]
    B --> C[Selective layout routing]
    C -->|Native and OCR evidence| D[(SQLite evidence store)]
    C -->|Unresolved visual regions| E[Local Ollama vision]
    E --> D
    D --> F[Text chunks and local embeddings]
    F --> G[(ChromaDB vector index)]
    Q[Natural-language question] --> P[Company, metric, period and task planning]
    P --> S[Structured lookup and financial comparison]
    D --> S
    P --> R[Multi-shot hybrid retrieval]
    D --> R
    G --> R
    R --> H[Local reading and cited synthesis]
    S --> O[Financial tables, rankings and Excel]
    H --> U[Research answer and source pages]
```

[ARCHITECTURE.md](ARCHITECTURE.md) describes the implemented modules, data model, ingestion and query workflows, failure recovery, verification safeguards and deployment limitations. SQLite is the source-evidence store; ChromaDB is a rebuildable vector index. No external model API key is required when using the configured local Ollama models.

## Quick start (Windows PowerShell)

From the repository root, use Python 3.11 or newer and the project's own virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v3.txt
.\.venv\Scripts\python.exe demo.py
```

The offline demo creates fictional `DEMO_documents/` data, builds its local evidence index, retrieves revenue and profit, and exports an Excel workbook. FY25 fictional revenue is INR 12.5 million (12,500,000 rupees). No Ollama connection is necessary for this example. Real source documents and generated databases are not bundled with the repository.

For Jupyter, optionally install the notebook application into the same environment:

```powershell
.\.venv\Scripts\python.exe -m pip install notebook
.\.venv\Scripts\python.exe -m notebook
```

Alternatively, open the notebooks in PyCharm or VS Code and select `.venv\Scripts\python.exe` as their interpreter/kernel. On macOS or Linux use `.venv/bin/python` in place of the Windows executable.

## Company Financial Analysis web workspace (Query V3)

Run the browser-based chat interface from the repository root (the existing
financial index is reused; no re-ingestion is necessary):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-v3.txt
.\.venv\Scripts\python.exe query_web.py
```

Open **http://127.0.0.1:8765** in your PC's browser. Keep the terminal running;
press Ctrl+C to stop the service. In PyCharm, running `query_web.py` with the
project `.venv` interpreter is equivalent. Ask naturally: the chat automatically
uses structured data, calculations, targeted source research or evidence recovery
according to the question. Start Ollama for model-assisted planning, narrative
research and semantic retrieval. Verified structured lookups may need no model
generation. The Python API retains explicit modes for diagnostics and testing.

- Start, reopen, search, rename or delete conversations. Complete messages are
  recorded in `web_data/conversations.sqlite`, separate from the financial index.
- Use **Export chats** to save all conversations and their associated charts,
  citations and generated Excel workbooks in a portable ZIP backup. The
  conversation menu also offers **Export this conversation**. Chat storage is
  not guaranteed: keep periodic backups in a safe location.
- **Import chats** restores a versioned ZIP backup as new conversations with
  original messages, timestamps and context. Existing conversations are never
  overwritten; repeatedly importing a backup creates additional copies. Pending
  or running answers are saved as interrupted history, not automatically rerun.
  Backups contain private chat data, not original financial documents, SQLite
  financial evidence or embeddings. Previews require the same indexed source
  edition on the destination system. Only import trusted backups. Each archive
  may be up to 128 MiB (256 MiB expanded); larger histories can be exported one
  conversation at a time.
- Follow-up questions use recent conversation turns and relevant older turns;
  the resolved standalone question is visible under the answer when changed.
  The numeric answer is retrieved independently from source evidence, not copied
  from old generated responses. Ambiguity may require clarification.
- Answers support Markdown, scrollable financial tables, source citations,
  percentage/currency-labelled charts and original PDF/slide previews. Charts
  come from structured Query V3 data, never model-invented series. Missing,
  conflicting and incompatible observations are not interpolated. PowerPoint
  page rendering requires LibreOffice.
- Request Excel exports in plain English to download a generated workbook from
  the conversation. Deleting a conversation also removes its associated web
  exports; it does not delete source files or financial evidence.
- Questions run in a durable FIFO background queue. Switch to another chat or
  close the browser while the server works. Progress updates are live; the
  final response appears when the existing Query V3 pipeline finishes. Pending
  jobs resume after restart; an interrupted in-flight answer is marked for retry.

Defaults match the notebook (`qwen3:14b`, `nomic-embed-text`, Chroma, 16,384
context, 10 files and 8 pages per retrieval shot). Customize with, for example:

```powershell
.\.venv\Scripts\python.exe query_web.py --context 16384 --top-files 10 --top-k 8
# Optional: choose an installed vision model instead of automatic gap recovery.
.\.venv\Scripts\python.exe query_web.py --vision-model qwen2.5-vl:7b
# Disable interactive image recovery, or raise its default three-page budget.
.\.venv\Scripts\python.exe query_web.py --fallback-vision-pages 0
# Optional: exhaustive text-model fallback across the top two full documents per missing cell.
.\.venv\Scripts\python.exe query_web.py --fallback-full-files 2 --fallback-full-scan
# Alternative port, or deterministic-only session for inspection:
.\.venv\Scripts\python.exe query_web.py --port 8766 --no-llm
```

Run `query_web.py --help` for server, model, index and private chat-storage
options. The browser service binds only to loopback by design. It is a
single-user local workspace, not an authenticated public hosting solution. Do
not port-forward it or expose its databases/Ollama endpoint to the Internet.
The local GPU workload is serialized to avoid competing model requests;
institutional multi-user deployment would require authentication, user/tenant
isolation, a shared job service and appropriate secured storage.

Run the offline web regression tests using:

```powershell
.\.venv\Scripts\python.exe -m unittest test.test_web_v3 -v
```

**After changing the source code or pulling an update, restart the notebook kernel and rerun the setup cell.** Python modules already loaded in a long-lived kernel do not automatically expose newly added functions. The query notebook prints its interpreter and `rag_v3` package path to make this easy to diagnose.

## Use your own financial documents

### 1. Prepare documents

Create one folder per company in the repository root. The directory name before `_documents` becomes the company identifier. Nested document folders are supported.

```text
Company-Financial-Analysis/
├── ACME_documents/
│   ├── ACME Annual Report 2025-2026.pdf
│   ├── ACME Investor Presentation Q1 FY26.pdf
│   └── ACME Earnings Call Q1 FY26.pdf
├── PEER_documents/
│   └── PEER Annual Report 2025-2026.pdf
├── injest_v3.ipynb
├── query_v3.ipynb
└── rag_v3/
```

Supported formats: PDF, PPTX, XLSX, XLS, CSV, DOCX, TXT and Markdown. Older PPT files require LibreOffice conversion; PDF or PowerPoint vision reading needs an original PDF or a working slide-to-PDF converter. Meaningful company names, document types and dates in filenames improve automatic routing. Set each company's fiscal year-end when it differs from the default March (month `3`).

### 2. Install local models (optional)

Install and start [Ollama](https://ollama.com/). The current notebook configuration uses these model tags:

| Model | Purpose |
| --- | --- |
| `gemma4:12b` | Default selective-ingestion visual model |
| `qwen3:14b` | Query planning and narrative research |
| `nomic-embed-text` | Text embeddings, used consistently at index and query time |
| `qwen3-vl:8b` | Optional original-page vision reading |

Install the models needed for your intended workflow using `ollama pull MODEL`, and check them with `ollama list`. Model downloads and dependency installation may require internet access. The supplied Python client uses `127.0.0.1:11434`; configured local models and document processing run locally. Choose models appropriate for your hardware, not necessarily the defaults.

Optional live-model diagnostic:

```powershell
.\.venv\Scripts\python.exe check_ollama_v3.py
```

This uses an isolated temporary index and reports extraction, unit-review, hybrid retrieval and vision test results in `index_v3/ollama_check.json`. It is not necessary on every ingestion run. Inspect any reported failures rather than assuming the chosen model can read every layout.

### 3. Ingest once, then update incrementally

Open [`injest_v3.ipynb`](injest_v3.ipynb) (the original filename spelling is intentional). It discovers all `*_documents/` directories. Review `companies`, `fiscal_end` and the settings before running.

The notebook runs native extraction and selective enrichment for the selected corpus first, then builds missing/changed text embeddings in a separate phase. The default is one visual model and one active GPU request, to reduce model switching on a single GPU. Native extraction, OCR and selective recovery are reusable when a run stops.

| Setting | Notebook default | Meaning |
| --- | --- | --- |
| `strategy` | `"selective"` | Native-first processing; `"exhaustive"` retains the older all-page reader |
| `semantic` / `vision` | `True` / `"auto"` | Process unresolved visuals; `vision="all"` is a diagnostic visual pass, `"off"` disables model vision |
| `vision_models` | `["gemma4:12b"]` | First available configured local visual model in selective mode |
| `workers` | `1` | Selective mode runs sequential model requests; worker parallelism applies to exhaustive mode |
| `context` | `8192` | Ingestion model context budget, in tokens |
| `output_tokens` / `retry_output_tokens` | `2048` / `4096` | Normal and larger output allowances for dense regions or one retry |
| `max_side` | `1600` | Maximum rendered crop dimension in pixels |
| `visual_request_timeout` | `180` | HTTP timeout per visual request, in seconds; not a corpus time limit |
| `embed_model` / `vector_backend` | `"nomic-embed-text"` / `"chroma"` | Text embedding model and selected vector backend; `"sqlite"` is optional exact search |
| `force` / `refresh_enrichment` | `False` / `False` | Reuse valid native and selective checkpoints; opt in to reprocessing |

There are no visual-page, region-count, file, corpus-call or elapsed-time content quotas in the selective strategy. Dense regions are split where practical; a chunk gets at most two visual attempts before static page recovery. Usable partial readings and raw response audits are retained. Offline OCR uses installed Tesseract or Windows OCR when available, with no automatic OCR downloads. If static recovery cannot read a visual, the page remains flagged. Runtime depends on corpus size, document complexity, GPU/model speed and embedding workload; there is no guaranteed completion time.

Selective routing also checks dated numeric tables for duplicate periods, unassociated printed units, and incomplete row coverage. Cached coordinates are rechecked with the current parser first; a table whose relationships are already resolved does not need vision. A table flagged by validation is eligible even when its PDF text is selectable. Unchanged pages with compatible prior routing checkpoints are reused so adding reports does not automatically refresh the whole corpus; a targeted `refresh_enrichment=True` revisits selected pages with the new policy.

For entirely offline ingestion, set `use_ollama = False` in the notebook. This disables model vision and embeddings while retaining native extraction and available CPU/OCR recovery. No GPU is needed for deterministic lookup and offline keyword retrieval.

Python equivalents:

```python
from rag_v3 import run_ingest_batch, embed

# Separate extraction from vector building, as in the ingestion notebook.
run_ingest_batch(
    ["ACME", "PEER"],
    fiscal_end={"ACME": 3, "PEER": 12},
    strategy="selective", vision="auto", embed_model=None,
)
embed(["ACME", "PEER"], model="nomic-embed-text", backend="chroma")
```

### 4. Ask questions

Open [`query_v3.ipynb`](query_v3.ipynb), select the project kernel and run the setup cell. Edit the question only. Company/file arguments are optional, not required for everyday use.

```python
from rag_v3 import answer_question, inspect_retrieval

# Examples assume the relevant companies and reports have been ingested.
answer_question("Compare NIM, ROE, ROA and gross NPA across all indexed banks for Q1-Q4 FY26 and rank them")
answer_question("What is the latest balance sheet for Aurobindo Pharma?")
answer_question("Explain the change in KVB's loan growth and margin from FY24 to FY26")

# Explicitly request structured results only; no model planning or generation.
frame = answer_question(
    "Compare NIM and ROE of KVB, CUB and ICICI Bank in Q1-Q2 FY26",
    mode="data", llm=False,
)

# Inspect independent retrieval tasks, selected sources and pages offline.
audit = inspect_retrieval(
    "Compare NIM and ROE of KVB and CUB in Q1-Q2 FY26",
    mode="search", llm=False,
)
```

The planner resolves the indexed company catalog, metric aliases, fiscal ranges, document types and exact-page requests. If no company is identifiable, it can infer the indexed bank universe for banking metrics or search the broader indexed corpus, with scope notes. Unknown or unavailable data is not fabricated.

| Query mode | Behavior |
| --- | --- |
| `auto` (default) | Use structured extraction or deterministic comparison when sufficient; otherwise reconcile missing metric cells with focused retrieval, original source text and optional local generation. Current vectors are used where available, with keyword/direct-evidence fallback. |
| `data` | Structured table or comparison DataFrame only; deterministic source recovery is allowed, missing or unresolved values are exposed. |
| `search` | BM25, metadata and direct source evidence, without query embeddings. |
| `hybrid` | Hybrid keyword/metadata/direct and vector retrieval; requires matching current vectors for the selected pages. |
| `full` | Read selected full indexed document pages, subject to context batching. |
| `vision` | Read original selected PDF/PowerPoint pages with a suitable visual model. |

`llm=False` disables model-based question planning and answer generation for `answer_question()`/`inspect_retrieval()`. Select `mode="search"` as well to avoid embedding-model calls. In `mode="data"`, the engine does not invoke Ollama. `top_files=10` and `top_k=8` are **per retrieval task**, not a limit across the entire question; the structured comparison path is not restricted by these retrieval budgets. The notebook's `context=16384` is the query-model context setting. `show_retrieval=False` suppresses progress messages. Optional `rerank_model` accepts a locally cached sentence-transformers cross-encoder if separately installed; the code falls back to rank fusion if unavailable.

Peer comparisons use `Decimal` values and rank each metric/period independently. NPA percentages are distinct from NPA amounts; flow/quarter/annual figures, currencies and scopes must be comparable. Missing, conflicting and review-only values are not ranked, while incomplete peer groups and unconfirmed scope produce provisional ranks. Source citations use physical PDF page positions (which may differ from printed page numbers), slide or sheet locations. Do not interpret a valid citation label as independent verification of every generated claim.

#### Company-independent metrics and custom ratios

The engine recognizes common definitions from [`rag_v3/metric_definitions.json`](rag_v3/metric_definitions.json) and discovers additional exact multi-word financial/operating labels from the existing indexed native facts. A registry entry is not required to retrieve a reported metric. If the name is ambiguous or not automatically recognized, quote the precise report label or supply `metrics=[...]` in Python. The registry stores aliases, unit dimensions, duration versus snapshot semantics and an optional ranking preference. It is not a whitelist, and registering additional labels does not require re-ingestion.

Unlike numerical sorting, a preference is not universal: a high liquidity ratio, low leverage, or low expenditure may be desirable in one context and undesirable in another. Metrics with no established direction are displayed without an assumed best/worst rank. Explicit user directions supersede the defaults. For example (assuming the names and source figures are indexed):

```python
answer_question("Rank ALPHA and BETA by scrap rate Q2 FY26, lower is better")
answer_question('Rank ALPHA and BETA by "scrap rate" Q2 FY26',
                metric_overrides={"scrap rate": {"direction": "lower", "unit_kind": "percent"}})
answer_question('Rank "operating efficiency" defined as "operating profit" divided by "revenue" '
                'for ALPHA and BETA Q2 FY26, higher is better')
```

Custom division formulas can also be registered in JSON using `"formula": {"numerator": "operating profit", "denominator": "revenue"}` with a percentage, multiple or ratio unit. They use independently reconciled inputs with compatible units, periods, scope and adjustment basis; zero denominators, mismatched and missing inputs are withheld. There is no implicit annualization, unrestricted formula evaluation, nested formula support, or direct custom-ratio workbook export. Restart the app after editing the registry. Configured preferences are analytical conventions rather than investment recommendations.

For driver questions, for example "What could be affecting ICICI Bank's NIM in Q1-Q4 FY26?", the structured table supplies the numerical backbone and separate cited source research explains management-reported drivers versus analytical hypotheses. Follow-up questions can inherit company, metric and dates from the last completed chat. The default answer is concise; source passages, unverified candidates and retrieval diagnostics are available under the web answer's detailed evidence section, or via `audit=True` in Python.

Multi-company driver research uses separate period-specific commentary retrieval for each company. The local reader is confined to that company's evidence, rather than answering the peer comparison in isolation. A comparative synthesis is accepted only when it cites each requested company, and the independent readings are retained even if synthesis fails. Length-limited batches receive a bounded retry; unsuccessful batches do not erase successful ones. If model analysis fails or is disabled, the engine can show verbatim, metric-related excerpts from contemporary source filings, clearly labeled as excerpts rather than verified causal conclusions. Reading failures are distinguished from missing evidence and recorded in the audit section. This query-side change does not require re-ingestion.

Open-ended investment research also supports questions such as “What are the alpha drivers, which product lines earn the most, and what could hurt valuation?” Each explicit question gets an independent evidence search. Planner suggestions enrich search terms rather than create nonexistent numerical metrics. The final reader can interpret business strategy, competitive advantages and conditional valuation implications, while distinguishing reported facts, management statements, analysis and assumptions. A revenue breakdown is not evidence of product profitability: when only revenue is disclosed, report that proxy and its limitations. If the model is unavailable or incomplete, a clearly labelled extractive research brief can retain source passages and directly supported business-revenue breakdowns.

Research queries deduplicate source pages, batch query embeddings, compact duplicate source text and use conservative token-aware context packing, with actual prompt-token checks and bounded retries. Distinct selected evidence is preserved rather than silently truncated. A focused follow-up read repairs missing explicit questions instead of rerunning the entire search. The audit records planning, retrieval, evidence generation and (in the web application) total elapsed time, allowing performance bottlenecks to be diagnosed on the actual hardware. Use `llm=False` for an offline evidence-only check; the extractive brief is not a substitute for a generated analytical thesis. No new ingestion is required for these query-side changes.

### 5. Inspect evidence and export

```python
from rag_v3 import lookup, export_excel, inspect_enrichment, inspect_embedding_chunks

# Works after the offline demo.
rows = lookup("DEMO", metrics="Revenue", periods="FY25")
print(rows[["label", "raw", "unit", "base", "status"]])
export_excel("Demo_revenue.xlsx", company="DEMO", metrics="Revenue")

# Optional page-level audits; replace identifiers with indexed ones.
inspect_enrichment("ACME", page_numbers=[1])
inspect_embedding_chunks("ACME", page_numbers=[1], backend="chroma")
```

`lookup()` preserves review flags and raw readings; normalized numeric fields remain blank for ambiguous, model-only or conflicting candidates. `base` is the reported value times its unit multiplier (e.g., INR million to rupees; a percentage to a fraction). Excel exports include financial sheets, an `Inputs` sheet, source fingerprints and `Coverage`; statement identities are included in `Checks` when comparable rows exist. Existing destination files are protected from overwrite. Use `answer_question()` with an explicit Excel request or `export_excel()` to create structured financial workbooks; the peer ranking DataFrame can also be inspected directly.

DCF bridge helpers: `inspect_dcf_template`, `read_template_range`, `export_evidence_to_workbook` and `ask_about_model_assumption`. The evidence staging helper creates a new copy with `RAG_Selected_Files` and `RAG_Evidence` sheets without intentionally changing the original valuation assumptions or formulas. It does not automatically map approved data to model inputs. Bring your own workbook template; none is included.

## Storage, updates and recovery

| Path | Purpose |
| --- | --- |
| `*_documents/` | Original local source documents |
| `index_v3/financial_v3.sqlite` | Authoritative evidence cache, extraction audit and page checkpoints |
| `index_v3/financial_v3.chroma/` | Derived persistent local ChromaDB HNSW cosine index |
| `exports_v3/` | New structured Excel workbooks |
| `web_data/` | Private conversations, query jobs and web workbook downloads |

Normal reruns skip unchanged files and cached current-policy page reads. Changed source files need re-ingestion. `refresh_enrichment=True` deliberately revisits selected pages; `force=True` rebuilds native extraction for selected files. To inspect/retry a page, select the exact company/filename with `page_numbers=[...]`, optionally disable embeddings during the retry, then re-embed affected files. Keep backup copies of original data. Do not delete SQLite to rebuild Chroma.

After an unchanged source corpus receives query-code updates, restart the notebook kernel; no re-ingestion is normally needed. For missing/stale vectors, run `embed(...)` from cached evidence. If an embedding model revision is incompatible, archive the derived `.chroma` directory before rebuilding or choose a distinct model tag. Old vector revisions can occupy disk even when excluded from retrieval. The optional `sqlite` vector backend requires `backend="sqlite"` on embedding and `vector_backend="sqlite"` on query.

### Missing metric recovery (existing indexes)

Query V3 now reparses relevant cached native table layouts in memory when legacy cells have missing units, ambiguous periods or lack adjustment metadata. No existing index, source document, or embedding is overwritten. This handles stacked date/unit headings, quarterly versus cumulative nine-month/full-year values, and printed footnote qualifiers. Normal incremental ingestion recognizes the immediately previous compatible native-layout revision when the original layouts are complete and other revisions and source identity are unchanged. Unknown revisions, changed source files or `force=True` still trigger native rebuilding.

For each remaining metric gap, the query retrieves pages independently, scans the original indexed text of the highest-ranked full document by default, and checks likely original PDF tables using word coordinates and explicit grid borders. In auto mode it can ask the local text model for source quotations, then group unresolved image requests by original page. The first supported installed vision model is selected automatically. Image-located cells must be independently verified against original PDF text or measured row/column coordinates. Only verified metric, period, unit, scope and value associations enter the reconciled numerical table and chart; unverifiable readings remain audit-only. The model does not impute missing reported data. Full-file text-model reading is an opt-in because it may be substantially slower.

```python
answer_question("Compare NIM for KVB Q1-Q4 FY26", fallback_full_files=2,
                fallback_full_scan=True, fallback_vision_model="qwen2.5-vl:7b")
```

`fallback_full_files=0` disables expansion beyond retrieved pages. `fallback_full_scan=True` sends all text in the selected documents to the model in context-bounded batches only if targeted recovery has not recovered the requested value. `fallback_vision_pages=3` bounds interactive image requests per question (not ingestion); set it to zero to disable or increase it for wider research. Each image request has a 60-second Ollama timeout. Set `fallback_vision_model=None` or `"off"` to disable automatic image fallback, or supply an existing vision model tag. Raster-only or otherwise unverified readings require review. Restart the GUI or notebook kernel to load changes; previous saved chat answers remain unchanged.

## Repository layout

| File or folder | Purpose |
| --- | --- |
| [`injest_v3.ipynb`](injest_v3.ipynb), [`query_v3.ipynb`](query_v3.ipynb) | Main user workflows: build and question the index |
| [`rag_v3/`](rag_v3/) | Application modules, including current selective ingestion and query orchestration |
| [`query_web.py`](query_web.py), [`rag_web/`](rag_web/) | Local browser workspace and persistent chat service |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Implementation and design reference |
| [`demo.py`](demo.py) | Offline fictional-data example |
| [`check_ollama_v3.py`](check_ollama_v3.py) | Optional real local-model diagnostics |
| [`test/`](test/) | Regression tests for ingestion, retrieval, metrics, source recovery, vision and the web interface |
| [`requirements-v3.txt`](requirements-v3.txt) | Python dependencies |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE) | Contribution, attribution and license information |

## Testing

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s test -t . -v
```

Regression checks exercise deterministic extraction, unit and period handling, source provenance, Excel output, selective visual/OCR routing and recovery, index revisions, query planning, partial-vector fallback and peer comparisons. Tests that require specific local real reports or an existing index can be skipped if those fixtures are absent. Simulated model responses test control flow, not actual LLM accuracy. Use the live-model diagnostic and independently check selected source pages on your hardware.

## GitHub publishing checklist

- Include both notebooks, all of `rag_v3/` and `rag_web/` (including newly added modules), `query_web.py`, the tests, requirements, README and architecture documents. Committing notebooks without their imported modules will break a fresh checkout.
- Clear notebook outputs and inspect any notebook source examples before publishing; outputs can contain proprietary financial excerpts, local paths and logs. The `.gitignore` excludes source document libraries, database/vector indexes, exports, virtual environments and common credentials; it does **not** scrub outputs inside tracked notebooks.
- Do not commit experimental scratch notebooks, private source documents, generated indexes/workbooks, credentials or model weights. Review `git status` and `git diff --cached --stat` before committing.
- Test a fresh kernel with your project's environment. A fresh clone needs its own documents and local index built from those documents.

## Deployment and limitations

V3 is a single-machine research application using local persistent storage and an optional loopback-only browser chat service. It is not yet a secured multi-user service, an automated financial-data warehouse, a publicly exposed API, a point-in-time backtesting engine or a production valuation engine. File types, OCR availability, model quality, layouts and terminology affect accuracy. Retrieval can miss relevant evidence, and synthesis can omit or misinterpret details. Source verification remains essential. See [ARCHITECTURE.md](ARCHITECTURE.md#deployment-boundary-and-roadmap) for future deployment and earnings-event research design.

## Credit and license

Created and maintained by **Vasanth Pragash**. If using this project in research, software or a publication, please credit the project and link to its repository; see [`CITATION.cff`](CITATION.cff). Contributions and bug reports are welcome; see [`CONTRIBUTING.md`](CONTRIBUTING.md).

Copyright (c) 2026 Vasanth Pragash. See [`LICENSE`](LICENSE) for the repository license. Third-party dependencies and model weights retain their own licenses, including PyMuPDF's AGPL/commercial licensing options. This repository does not grant rights to third-party source documents or model weights.


## Source validation and document management (V3)

New and existing sources are reviewed by content before native ingestion. There is **no maintained company master or synthesized identity registry**: each decision is tied to the original path, SHA-256 edition, expected company, detected issuer and the observed document metadata. A folder name is only a proposed attribution. Static PDF title/identifier checks read up to eight pages, including first-party issuer statements, auditors' addressees and corroborated registrar/contact details. Unresolved issuer, type or reporting period can use at most two offline cover-page OCR calls; reliable native issuer evidence takes precedence over noisy OCR. An optional local text-model classifier returns a suggested issuer with a literal quote; it cannot approve an ambiguous document automatically. Identity validation is not document authentication.

- `verified`: issuer matches; the reported period/type may still be unconfirmed. No filename period is assumed for reviewed files.
- `correctable`: issuer matches but a recognized reporting period or document type contradicts the filename. Retrieval uses content metadata, and citations retain the original filename.
- `conflict`, `uncertain`, `duplicate`, `possible_duplicate`, `missing`: held out of new queries. Resolve in the document manager. Automatically uncertain/conflicting editions are retried once when the validation policy changes, or on an explicit refresh; approved, excluded and deleted decisions are not silently overridden. Distinct files for the same company/type/period with identical substantial normalized native text are flagged as possible duplicates after native parsing, before model enrichment; they are not assumed to have identical visual data.
- `approved`: analyst explicitly confirms metadata for that exact file edition. A different digest requires a new review.
- `excluded`: retains indexed evidence but makes it unavailable to all supported query routes. `deleted`: removes indexed evidence, queues Chroma deletion across model collections, and retains a tombstone preventing automatic re-import. Original files are never deleted or moved.
- `legacy`: an older index entry without a source decision. It remains accessible until audited or revalidated; preview the legacy audit before applying it. `trusted` is an explicit compatibility mode only for known synthetic/test inputs.

### Review before ingesting, without a model

```python
from rag_v3 import (validate_documents, list_documents, audit_documents,
                    approve_document, reclassify_document, exclude_document,
                    restore_document, delete_document, document_history,
                    cleanup_document_vectors)

# Optional dry-run over EXISTING cached native pages (no LLM, no re-ingestion;
# bounded original-cover OCR may be used when the cached identity is incomplete).
preview = audit_documents(apply=False)
# audit_documents(apply=True)  # Persists decisions; held sources disappear from queries.

# Inspect current source folders; hashes and cached reviews make repeat runs cheap.
review = validate_documents(ocr=True)
# Optional local-model suggestion on uncertain files only:
# review = validate_documents(model="gemma4:12b", refresh=True)

# Convenient Jupyter display
import pandas as pd
frame = pd.DataFrame(list_documents())
if not frame.empty:
    display(frame[["id", "expected_company", "assigned_company", "source", "status", "indexed"]])
```

After inspecting the evidence for a particular ID:

```python
# Examples only: replace 123 with the selected document's actual ID.
# approve_document(123, company="SUNPHARMA", document_type="transcript",
#                  reporting_period="Q1 FY2026", fiscal_end=3)
# reclassify_document(123, "AUROPHARMA")  # Reuses native pages if same digest/year-end.
# exclude_document(123)                 # Reversible block on retrieval.
# restore_document(123)                 # Revalidate the current physical file.
# delete_document(123)                  # Purges derived data; does not remove the PDF.
# document_history(123)
# cleanup_document_vectors()            # Retry any failed physical vector deletions.
```

Run `injest_v3.ipynb` as usual after resolving validation holds. For an unindexed or restored source, approval makes it eligible for the next ingestion run; it does not run the GPU-heavy enrichment in the GUI. Correcting existing metadata reuses native text and table layouts when safe, but clears potentially misattributed semantic/vision results and requires fresh embeddings where the input changes. A fiscal-year-end change requires re-parsing financial facts. The reported period-end date is derived from the confirmed fiscal period and fiscal-year-end month, not a claim about a printed date.

For a shared drop folder, create `Incoming_documents` alongside the company folders. A unique matching existing folder identifier or explicit exchange symbol can determine the indexed company; a source without either is held for approval. Nothing is automatically renamed or physically relocated. Maintain ordinary company folders if you prefer.

### GUI

Restart `python query_web.py` and open **Manage documents** in the sidebar. Search or filter documents and select a file to **Re-ingest file** or **Delete data & embeddings**. Re-ingestion uses the selective ingestion pipeline for that exact file, including identity validation, extraction, enrichment and embedding of changed evidence; the GUI's no-LLM configuration uses native-only processing. The list and selected file highlight content-derived metadata corrections and validation changes. For flagged files only, expand **Correct metadata** to confirm the exact source edition. Saved chat answers citing excluded, deleted, revised or corrected documents show a source-review warning; regenerate research and previously exported workbooks. Historical files outside the app are not rewritten. Source scans, legacy audits and other maintenance operations remain available in Python.

Document operations are serialized with the GUI query worker. Stop a separate notebook ingestion or query process before destructive maintenance. Chroma is a derived store, so a failed physical deletion is recorded for retry from the selected file and does not allow stale vectors back into retrieval. Deleting indexed data keeps the original source and a tombstone, which blocks automatic re-import until an explicit re-ingestion or restoration. Logical deletion is not forensic disk erasure and does not promise immediate SQLite/HNSW disk-space compaction. Retain your own backups before applying a broad audit or deleting indexed evidence.

Only for synthetic examples with explicitly trusted inputs (never for ordinary client data), `run_ingest(..., validate_identity=False)` bypasses classification. It does not override an explicit exclusion or deletion tombstone.
