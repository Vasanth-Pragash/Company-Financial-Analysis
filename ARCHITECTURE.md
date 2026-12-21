# V3 architecture

This document describes the implementation in this repository, not an aspirational redesign. Start with [README.md](README.md) for installation, document ingestion, example questions and publishing guidance.

## Design principles

- Keep the original financial reports as the final source of truth. Preserve file, page and row provenance and the reported measurement basis.
- Extract dependable structured evidence before using a language model; route unresolved visual material selectively rather than requiring inference on every page.
- Separate the evidence database from its rebuildable search indexes. A change in embedding model must not destroy the underlying extraction.
- Resolve the research scope from a natural-language question. Decompose cross-company, multi-period questions so one company or year cannot monopolize the retrieval budget.
- Rank and calculate with comparable structured values, not generated numbers. Expose missing, conflicting and review-only evidence.
- Operate locally by default, with explicit controls for GPU use and offline operation.

## System overview

```mermaid
flowchart TD
    subgraph Ingestion
        A[Company document folders] --> B[File discovery and fingerprint]
        B --> C[Native parsing and layout]
        C --> D{Selective page routing}
        D -->|Readable text, tables, chart labels| E[Native evidence]
        D -->|Scanned or unresolved regions| F[Static OCR and local visual model]
        F -->|Failure or incomplete response| G[Static page recovery and audit]
        E --> H[(SQLite financial evidence)]
        F --> H
        G --> H
        H --> I[Revisioned overlapping text chunks]
        I --> J[Ollama embeddings]
        J --> K[(ChromaDB)]
        J -. optional .-> L[(SQLite exact vectors)]
    end
    subgraph Query
        Q[Natural-language question] --> M[Catalog and question planner]
        H --> M
        M --> N[Structured lookup and comparison]
        M --> P[Focused retrieval tasks]
        H --> N
        H --> P
        K --> P
        L -. optional .-> P
        P --> R[File and page ranking]
        R --> S[Context batches and cited subanswers]
        N --> T[Tables, ranks, Excel and evidence]
        S --> U[Research answer and page citations]
    end
```

The main user entry points are [injest_v3.ipynb](injest_v3.ipynb) (intentional historical spelling) and [query_v3.ipynb](query_v3.ipynb). They call the Python package rather than reimplementing its logic. The notebooks are orchestration and configuration interfaces; the package is also callable from other Python applications.

## Source and storage layers

### Original documents

One company is identified by each root folder named `<company>_documents/`. Relative filenames support nested folders. Document discovery supports PDF, PPTX, XLSX, XLS, CSV, DOCX, TXT and Markdown. Older PPT files require an available LibreOffice conversion. Page numbers denote physical PDF pages, native PowerPoint slides, or sheet/document locations, not necessarily the printed page numbers. Ingestion associates each company with a configurable fiscal year-end (March by default).

### Evidence schema

The default evidence database is `index_v3/financial_v3.sqlite`. Its principal tables are:

| Table | Responsibility |
| --- | --- |
| `files` | Catalog, company and relative source identity, original path, content digest, parser revision and fiscal year-end |
| `pages` | Stable page/section identity, location, native body text, extracted fact records and parsing warnings |
| `artifacts` | Supporting native/legacy artifacts, metadata and compressed per-page layout information |
| `semantic_pages` | Semantic status, extracted observations, verbatim model responses and errors, configuration and call/timing diagnostics |
| `selective_pages` | Current selective routing, quality/audit metadata and processing state |
| `vectors`, `vector_revisions` | Optional SQLite exact-search cache and chunk/revision tracking; not the default vector search backend |

Financial facts retain reported labels, values, raw representations, units/scaling, fiscal period, location, evidence origin and review metadata when available. They are not a normalized global security master or audited time-series warehouse. Tables/observations can remain as page-level evidence when the financial context cannot be resolved safely.

**Freshness:** file identity is scoped by company and relative source. Content digest, parser revision, source path and fiscal year-end participate in cache validity. A changed file is replaced transactionally, cascading its dependent pages. Missing sources are pruned on a successful full company-folder scan, not merely because they were absent from an explicit file selection. Numeric lookup, embedding and original-source reading check source freshness. Re-ingest changed documents; stale extracted quantities should not silently become current financial evidence.

### Vector index

`index_v3/financial_v3.chroma/` is the default persistent local ChromaDB index, using HNSW cosine search and explicit embeddings from Ollama (no Chroma cloud or default embedding function). Each model tag is associated with its own collection identity. Anonymous Chroma telemetry is disabled in the client settings. SQLite exact vector search remains an optional backend.

- `search.py` constructs prefixed page-text chunks of up to approximately 1,400 characters with 180-character overlap, attempting natural line/word boundaries. These are **characters, not model tokens**. A short source/location prefix establishes provenance. Long recovered content continues into further chunks instead of being cut off at a fixed page limit.
- Embeddings are requested in batches (48 chunks), with Ollama truncation disabled, and checked for valid normalized finite vectors. A failed batch must not be interpreted as a successful complete embedding run.
- The chunk ID incorporates source/page revision, enrichment state, metadata and exact chunk text. Only missing or changed chunks need new embeddings.
- Retrieval uses expected current eligible chunk IDs. Old Chroma revisions may remain on disk until a deliberate rebuild; they should not appear as current evidence. A known model-digest mismatch requires the derived index to be rebuilt or a different model tag to be selected.
- `inspect_embedding_chunks()` exposes exact stored Chroma inputs, or reconstructed expected chunks and their pending/current status. It is possible to inspect what was embedded without inspecting an opaque vector.

SQLite holds evidence; Chroma holds a derived index, not a second ingestion authority. Both can occupy more space than compressed source PDFs because extraction expands text, stores layout/audits and builds overlapping vector chunks. Back up original documents and SQLite. Archive the derived vector directory before incompatible model upgrades; regenerate from current evidence. The optional SQLite backend stores vectors in the evidence database and is appropriate for smaller exact-search experiments, not a replacement for scalable ANN search.

## Ingestion workflow

### 1. Discover and parse

`pipeline.run_ingest_batch()` discovers selected companies/files and coordinates the stages. `documents.py`, `layout.py`, `periods.py` and `amounts.py` handle native text, tables, locations, numeric cells, currencies/units and fiscal periods. `store.py` writes per-file extraction checkpoints and artifacts. Hash and parser/fiscal configuration checks permit unchanged files to be reused.

### 2. Route pages and recover evidence

`strategy="selective"` is the current notebook default. `regions.py`, `native_charts.py` and `static_recovery.py` use cached geometry, chart labels, static table reconstruction and offline OCR. This avoids repeatedly rasterizing native text pages or invoking the GPU for simple decorative elements.

```mermaid
flowchart TD
    A[Native page and layout] --> B{Readable evidence?}
    B -->|Yes| C[Retain native facts and ordinary text]
    B -->|Scanned or complex| D[Static layout, chart label and OCR recovery]
    D --> E{Unresolved relevant visuals?}
    E -->|No| F[Persist evidence and quality status]
    E -->|Yes, vision enabled| G[Split dense visual regions into crops]
    E -->|Vision disabled| H[Retain static evidence with review flags]
    G --> I[One local visual-model attempt]
    I -->|Usable| J[Validate associations and store observations]
    I -->|Incomplete or failed| K[One retry with adjusted crop or output budget]
    K -->|Usable| J
    K -->|Unsuccessful| L[Stop visual calls for this page and statically recover it]
    C --> F
    J --> F
    L --> F
    H --> F
```

- Simple charts may yield defensible native evidence when their printed values and label/legend associations are explicit. Ambiguous chart geometry alone is not treated as an exact reported number.
- Scanned pages use available CPU OCR (Tesseract or the Windows OCR helper) where applicable. Nothing is automatically downloaded for OCR.
- Unresolved regions are sent to the first available configured visual model. Dense crops are split at real content boundaries where possible, preserving relevant headers/legends.
- Dated numeric tables are checked by `static_recovery.py` for missing period/row/unit relationships, not merely the presence of extracted numbers. Current rules recheck cached coordinates first. Only unresolved eligible tables join the visual queue; compatible old checkpoints are reused until explicitly refreshed (query-time recovery addresses existing gaps).
- The visual model is asked for concise literal transcription and delimited observations. Large or dense regions receive a larger output allowance rather than requiring an indefinitely long page response. Usable partial lines, unfinished raw responses and diagnostics remain available for review.
- A chunk gets a first attempt and at most one retry. After two unsuccessful calls, the rest of that page uses static recovery, not repeated model calls. A confirmed service outage similarly routes remaining work to static recovery. A model inventory failure can stop the model-enabled run before processing begins.
- Contradicted associations or unsupported visual numeric claims are not promoted to dependable structured facts. Numeric overlap is diagnostic, not independent validation.
- There are **no** fixed maximum visual pages/file, visual-region quotas, corpus-wide visual-call budgets or corpus execution deadlines in selective mode. Context/output/render dimensions and individual HTTP request timeout remain legitimate operational limits.
- Per-file checkpoints and periodic commits preserve completed work during interrupted runs. Page states include native, complete, review, partial and failed. None means that a human verified the page. Valid cached results, including flagged results, are reused; explicitly request `refresh_enrichment=True` to revisit selected pages.

The notebook uses one visual-model phase over the selected corpus, followed by a separate embedding phase; the model is released at the end of the visual phase where supported. This reduces repeated model loading/unloading on a single GPU. It does not guarantee any specific throughput. The optional `strategy="exhaustive"` retains the older semantic/vision enrichment route using `enrich.py`, `semantic.py` and `vision.py` (including optional unit review).

### 3. Build or update embeddings

The notebook calls `run_ingest_batch(..., embed_model=None)` first, then `embed(..., model="nomic-embed-text", backend="chroma")`. The API can also build embeddings after ingestion in one call. Embedding inputs are current page evidence (native text, relevant stored recovered observations and appropriate fact context), not raw page screenshots. This indexes large recovered passages through chunks. It cannot guarantee recovery of content the OCR/model failed to read.

### 4. Review and maintain

Use `inspect_enrichment()` for routing, raw responses, review flags and source details; use `inspect_embedding_chunks()` to inspect vector input coverage. `force=True` invalidates selected native extraction; `refresh_enrichment=True` deliberately rereads selected enrichment under the current configuration. Explicit file/page ingestion can target individual problematic pages without rebuilding unrelated files. Re-embed after changes. Native-only operation is available with model vision and embeddings disabled.

## Query workflow

### 1. Plan from the question

`query_plan.py` builds an indexed catalog from the file table. It combines deterministic knowledge of metric aliases, company/ticker/name aliases, filenames, fiscal years/quarters/ranges, scope, document types, statement requests, explicit page filters and recent/relative periods. The language-model JSON planner is optional and additive where narrative or less-standard requests need help. Malformed or unavailable planning falls back to deterministic behavior.

Neither a company argument nor a filename is mandatory in `answer_question()`. The catalog determines the available universe; banking-specific metrics can select indexed banks using company/document hints. Unclear scope is surfaced instead of treating invented companies as available. Explicit arguments are overrides for precision and troubleshooting.

### 2. Prefer structured numerical answers

`query.py` coordinates the modes: `auto`, `data`, `search`, `hybrid`, `full`, `vision`. In auto/data mode, `lookup.py` first resolves native facts with source provenance. `layout_recovery.py` handles statement selection and carefully bounded recovery of multi-page layouts. `comparison.py` assembles multi-company/metric/period tables.

- Actual/historical evidence is the default; forecasts must not be mistaken for reported figures.
- Financial amounts are normalized with decimal arithmetic and explicit unit multipliers. Model/OCR-only, ambiguous and contradictory values are kept visible as candidates, not silently normalized into trusted data.
- Peer matrices include requested company/period/metric combinations, including missing rows. Ratios and amounts, annual and quarterly flow periods, and differing currencies/scopes are not treated as interchangeable.
- For `latest` comparisons, prefer a latest common period where supported; relative ranges select contiguous periods. Coverage gaps remain explicit.
- Each metric and period is ranked independently with `Decimal`; higher NIM, ROE and ROA generally rank better, while lower gross/net NPA and relevant cost measures rank better. Ties receive competition ranks, not arbitrarily different positions. Unconfirmed scope or incomplete groups may lead to provisional rankings; incompatible, missing or conflicting values do not receive valid ranks. No arbitrary combined rank is inferred.
- Special deterministic recovery can revisit unchanged original source pages for unambiguous dated NPA ratios and multi-page financial statements. Source hashes are checked; this does not modify stored extraction or invalidate existing vector revisions. It is not routine query-time model ingestion.

Pure structured requests can run without Ollama, provided the evidence has been ingested. Ordinary `mode="data", llm=False` requests bypass model planning, query embedding and generation.

### Derived financial analysis

An explicit calculation or decomposition (for example ROIC or DuPont) uses a separate query-time path. When a single requested ratio cannot be recovered as a reported figure, the query can also offer this path or request clarification. There is no derived-formula registry to maintain: the local model proposes a request-specific symbolic recipe, including input accounting meanings, statements, current/prior periods and units. If a definition is ambiguous, the model is instructed to ask the user rather than silently choose a convention.

- Select the requested or latest annual report for each company, and the requested accounting scope (consolidated by default). Use primary statement rows, including comparative columns, and recover native statement spreads where applicable.
- Give the model a catalogue of row IDs, labels, periods, statement names and availability, not financial values to reproduce. Python resolves IDs to native cells, rejects missing/conflicting values, unknown IDs, incompatible scope/period/unit and duplicated inputs. Component sums may not omit identically labelled repeated rows.
- Evaluate bounded arithmetic expressions with `Decimal` and an allowlisted expression tree; never run generated code. Show the formula, accounting conventions, printed input amounts and original source citations. Results are labelled calculated rather than reported, and are not saved as indexed facts.
- Model-assisted accounting row selection and formulas still require analyst review; a structurally valid selection is not a guarantee of semantic correctness. The current path supports full fiscal years and annual primary statements, not arbitrary quarterly or market-data formulas, forecasts, or direct derived workbook exports. Calculated data frames may be returned with `mode="data", llm=True`; existing explicit two-input ratios remain available without a model.

### 3. Retrieve evidence independently for each task

When a question needs explanation, research or missing evidence, `retrieval.py` breaks it into focused company/metric/period or statement tasks. This is the V3 multi-shot query process, with different retrieval scopes rather than repeatedly asking one broad question.

For each task the engine selects a candidate pool using the company, relevant document metadata, periods, requested source filters and direct fact evidence. It ranks the pages using BM25 keyword relevance, direct financial evidence, document/date score and, when available, vector similarity. Rank fusion combines signals rather than adding incomparable raw BM25 and cosine scores. File ranking uses its strongest page signal. Explicit source/page overrides are respected. `top_files` and `top_k` apply to **each retrieval task**, not one global quota across the peers. Structured comparison is not capped by these page/file budgets.

Current partial vector coverage can improve auto-mode matches while lexical retrieval still considers eligible pages. Explicit hybrid mode requires current matching vectors in the selected pool; auto mode falls back to keyword/direct evidence if vector retrieval is unavailable. Optional cross-encoder reranking uses a separately installed, locally cached sentence-transformers model; it is not required and is not downloaded automatically. When evidence is weak, focused full stored-document reading provides a fallback.

`mode="search"` disables query embeddings. `mode="full"` reads the selected indexed document pages. `mode="vision"` explicitly renders original selected PDF/PowerPoint pages in memory for a suitable visual model. Ordinary retrieval uses persisted evidence. It does not regenerate visual embeddings or rerun extraction corpus-wide for every query.

For unresolved structured metric cells, `metric_recovery.py` scan cached whole-file text and revisit a few likely original PDF tables using native word coordinates or real grid borders. If gaps remain, auto mode can group targeted original-page vision requests across metrics, by default up to three requests per question. Model-located cells must independently match original text or an unambiguous source row/header/column association before reconciliation. Incompatible or image-only unverified claims remain review-only. The interactive request budget does not cap ingestion coverage.

### 4. Read, answer and cite

`reader.py` fits evidence into the query context through bounded batches. Default notebook query context is 16,384 tokens; direct/map/combine responses have separate output budgets. `overflow="batch"` retains a multi-batch reading route; the alternate overflow policy raises on excessive context rather than silently clipping it. Research groups targeted subquestions, obtains cited subanswers and optionally synthesizes when there is sufficient context. Detailed subanswers remain available instead of relying only on a short final synthesis.

Model outputs must use available evidence labels such as `[KVB | Annual report FY25.pdf | p. 42]` (illustrative filename/location). Missing or unknown citations trigger retry/withholding rather than accepting an untraceable generated answer. Source filenames and exact indexed locations are made available with the results. Citation validation checks which source labels exist, **not** whether every claim is entailed by them. Models can miss or misinterpret content, even with a valid citation.

`inspect_retrieval()` exposes the plan, independent tasks, selected documents, page scores and vector/fallback status. With `llm=False, mode="search"` the retrieval audit can run without model calls. `ask()` remains as a compatibility wrapper for older explicit-company/file search and document reading APIs.

## Financial checks and outputs

| Control | Implemented behavior | Boundary |
| --- | --- | --- |
| Unit and period parsing | Preserve reported text and normalize only identified units, scales and periods | Missing/ambiguous context is not invented |
| Duplicate/conflict handling | Retain candidate sources and flag incompatible/conflicting values | An analyst may need to reconcile restatements or scope |
| Accounting identities | `excel.py` checks applicable unambiguous balance-sheet totals, cash-flow reconciliation and compatible net-profit relationships | Not every document exposes all compatible components; a passing identity is not a guarantee |
| Source freshness and citations | File digest, page location, original text and review status | Physical PDF numbering may differ from printed numbering |
| Model isolation | Preserve raw responses separately and review uncertain facts; answers are not written back as verified evidence | Models and OCR may still make errors |
| Excel output | `excel.py` writes a new workbook with structured financial sheets, Inputs, Sources, Coverage and applicable Checks | Does not invent missing rows; untrusted text is written literally, high-precision values may be text |
| DCF template bridge | `excel.py` inspects existing workbooks, reads ranges and stages evidence in a new copy with RAG_Selected_Files and RAG_Evidence | No automatic approved input mapping or validated DCF calculation engine; complex workbook features should be checked after copying |

## Active source modules

All Python modules listed below are shipped as part of V3, including optional paths. They should be included with the notebooks when publishing updates.

| Module | Role |
| --- | --- |
| `rag_v3/__init__.py` | Public package interface and exports |
| `rag_v3/pipeline.py`, `store.py` | Orchestration, persistence and cache revision helpers |
| `rag_v3/documents.py`, `layout.py`, `amounts.py`, `periods.py` | Document parsing, rendering, metadata, transcript facts and financial normalization |
| `rag_v3/selective.py`, `regions.py`, `native_charts.py`, `static_recovery.py`, `windows_ocr.ps1` | Default selective routing, native chart recovery, OCR, visual retry/fallback |
| `rag_v3/enrich.py`, `semantic.py`, `vision.py` | Shared/optional exhaustive enrichment, original page vision and unit review |
| `rag_v3/search.py`, `vector_index.py` | Local client, chunk/embedding construction, Chroma persistence and SQLite exact search |
| `rag_v3/query.py`, `query_plan.py`, `retrieval.py`, `reader.py` | Natural-language orchestration, planning, multi-shot retrieval and cited reading |
| `rag_v3/lookup.py`, `comparison.py`, `layout_recovery.py` | Structured financial lookup, peer ranks, source-backed ratios and statement/layout recovery |
| `rag_v3/calculation.py` | Request-local formula planning, source-cell binding, restricted decimal arithmetic and derived-analysis output |
| `rag_v3/excel.py` | Financial export, consistency checks and valuation workbook evidence bridge |
| `rag_v3/research_evidence.py`, `metric_recovery.py` | Cited research passages, targeted metric and visual recovery |
| `rag_v3/document_validation.py`, `document_manager.py` | Registry-free document identity validation, review and lifecycle management |

Small helpers are grouped with their functional owners rather than shipped as individual modules. Existing imports from the consolidated module names are compatibility aliases in `rag_v3/__init__.py`; prefer the owning modules above for new code. Native and selective cache revisions are retained for the verified relocation baseline, and a future implementation edit invalidates those compatibility fingerprints.

The fictional offline example is `demo.py`; optional live model testing is `check_ollama_v3.py`. Automated regression modules are grouped in `test/`; run them from the repository root with `python -m unittest discover -s test -t . -v`. The notebook and package must run from the same checkout/environment; restarting the kernel after source upgrades prevents stale imported functions.

## Operational choices

| Requirement | Recommended configuration for the implemented application |
| --- | --- |
| Low GPU memory / local desktop | Single visual request at a time, one configured visual model, embeddings in a separate phase |
| No Ollama | Disable model ingestion and embeddings; use `mode="data"` or `mode="search", llm=False` for querying |
| Vector search | Default `chroma`; same model and backend at indexing and retrieval time |
| Inspect accuracy | Review extraction and embedding inputs, inspect per-task retrieval, verify original page citations and run regression checks |
| Investigate missing rows | Review period/scope/measurement, try relevant explicit source, targeted reread and re-embedding rather than forcing all files |
| Model upgrades | Restart kernel, check installed model tags and rebuild derived embeddings when incompatible |
| Recovery | Preserve original documents and SQLite; rerun interrupted ingestion; rebuild Chroma from SQLite rather than deleting extracted evidence |

Local source material, model weights, generated evidence indexes and exported workbooks are not versioned project source. Avoid sharing output-bearing notebooks unintentionally. See the [README publishing checklist](README.md#github-publishing-checklist).

## Deployment boundary and roadmap

The current implementation is a single-machine research application with local Ollama and persistent SQLite/Chroma directories. A loopback-only HTTP service supports a browser chat workspace, durable per-conversation history and a background query queue. It has no application-level user authentication, authorization, tenant isolation, scheduler or multi-user service controls. It is suitable for local demonstrations and evidence verification, not a claim of audited production readiness. Do not expose the web service, Ollama endpoint or database directories directly to the Internet.

For future institutional or shared deployments:

1. Keep the evidence schema and indexing interface; benchmark real corpus sizes and concurrent workloads before selecting a server vector back end and relational database. Do not assume a single desktop HNSW index or SQLite is suitable for every production workload.
2. Implement an authenticated application service, background ingestion jobs, per-tenant access controls, secure file storage, encryption/backup, monitoring and audited data/model revisions. Use appropriate deployment and third-party model/library licensing.
3. Extend document metadata with publication/as-of timestamps, fiscal-period alignment and earnings-event identity for pre-/post-earnings research. Preserve revisions and only use data available as of the research timestamp to prevent look-ahead. V3's existing fiscal periods are not a full point-in-time history model.
4. Add validated, versioned mapping from selected financial facts to approved DCF assumptions, explicit currency/unit reconciliation and model calculation/review workflows.
5. Validate extraction, retrieval coverage, ranking, latency and citation quality with representative documents and human-reviewed benchmarks. Synthetic regression tests and local-model diagnostics cannot establish that every real filing is read correctly.

These are future extensions; they are deliberately not documented as functionality already implemented.

## Local web query architecture

The existing notebook and public Python API remain supported. `query_web.py`
starts the application in `rag_web/` without modifying the ingestion flow.

```mermaid
flowchart LR
    B[Browser chat workspace] --> A[Loopback HTTP API]
    A --> C[(Private SQLite conversation store)]
    C --> W[Durable FIFO worker]
    W --> H[Context resolver]
    H --> Q[Query V3 answer_question]
    Q --> E[(Financial SQLite and Chroma)]
    Q --> O[Local Ollama]
    Q --> V[Structured chart data and citations]
    V --> C
    B --> P[Original source preview / Excel download]
    P --> C
```

| Component | Responsibility |
| --- | --- |
| `rag_web/app.py` | Validated HTTP endpoints, loopback and browser-origin safeguards, asynchronous worker lifecycle, source/Excel delivery |
| `rag_web/storage.py` | SQLite WAL chat/message store, indexed pagination, latest and relevant older turns, atomic job claims and cascading chat deletion |
| `rag_web/context.py` | Deterministic simple follow-ups and local-LLM rewrite of complex follow-ups; auditable standalone retrieval question, explicit filter checks |
| `rag_web/worker.py` | Serialized GPU-heavy retrieval, progress, durable completion/error state and generated workbook management |
| `rag_web/presentation.py` | HTML-disabled Markdown rendering, exact indexed source-reference matching, fingerprint-checked page rendering, conservative numeric chart specification |
| `rag_web/static/` | Responsive browser UI, conversation navigation, Markdown/tables, canvas charts, source previews and download links |

Queries use an optional `on_data` callback on `answer_question` to capture the
same structured frame used by the answer or comparison (no duplicated lookup
or LLM-generated chart values). Percentages convert fractional base units to
percentage points; currencies are displayed in labelled base multiples. Missing
observations remain null, and incompatible financial scopes/units or conflicting
values are excluded from charts. Source previews use the cited file, location
and indexed SHA-256 hash; no arbitrary browser-supplied path is opened.

Chat messages and job state live in `web_data/conversations.sqlite`, independently
of source ingestion, and generated web workbooks in `web_data/exports/`.
The browser loads chats/messages in pages and polls only in-flight replies.
The entire chat is kept on disk while per-request model context is bounded to
recent turns and a few earlier matching turns. Context resolution is not a
source of financial evidence; Query V3 retrieves new evidence for each resolved
request. Disk space and hardware throughput, not a fixed chat-count setting,
limit capacity. This design deliberately runs one queue worker in one server
process for local Ollama. For a multi-user service, replace the local queue and
chat store with appropriate shared services, add authenticated authorization and
tenant-scoped evidence, and load test concurrency before deployment.
