# Architecture

Company Financial Analysis is a local Python application that uses Ollama, SQLite and ChromaDB. The notebooks and web chat share the same financial research engine in `rag_v3/`. See [README.md](README.md) for setup and usage.

## How documents are indexed

```mermaid
flowchart TD
    A[Company documents] --> B[Read text, tables and layout]
    B --> C[OCR or visual model for difficult pages]
    C --> D[(SQLite financial evidence)]
    D --> E[Split text and create embeddings]
    E --> F[(ChromaDB search index)]
```

1. Discover files and check their company identity. Flag uncertain or incorrectly assigned documents for review.
2. Extract text, financial numbers, dates, units and source locations using native document readers.
3. Recover difficult tables, charts and scanned pages using layout analysis, OCR and the local visual model. The default selective strategy uses vision only where needed. After two unsuccessful visual calls on a page, continue with static recovery and retain warnings or usable partial evidence.
4. Store the extracted evidence in SQLite. Split searchable text into overlapping chunks and use Ollama to create embeddings for ChromaDB.
5. Reuse unchanged files and completed work. Extraction and embedding run in separate phases by default to reduce model switching.

The original reports remain the source of truth. Page references use physical PDF page numbers or the relevant slide, sheet or document location; they may differ from printed page numbers.

## How questions are answered

```mermaid
flowchart TD
    A[User question] --> B[Local model interprets request]
    B --> C[Retrieve relevant financial data and pages]
    C --> D[Validate inputs and calculate where needed]
    D --> E[Model prepares answer with sources]
```

- **Interpret:** Qwen identifies the requested companies, including abbreviated names, periods, calculations and research tasks. For open-ended questions it uses the issuer's report headings as vocabulary hints and generates relevant evidence searches (for example, loan mix for a bank or product sales for a manufacturer). Every natural-language query requires model interpretation; there is no model-free query fallback.
- **Retrieve:** Python searches financial records in SQLite and uses keyword and vector search to find relevant pages independently for each company and period. When a filing date is unconfirmed, its filename may help locate it, but the financial period still needs source evidence. If vector search is unavailable, the engine can still retrieve stored evidence using keywords and financial records.
- **Research tables and charts:** The model identifies the requested breakdown and selects relevant native source-row IDs. Python checks the original parsed cells, period, units, scope and conflicts, then builds tables and charts from those values. Shares use a compatible total from the same table column. Missing categories remain unquantified; geography is not substituted for product mix.
- **Calculate:** Recover difficult statement layouts before asking the model to propose formulas and select rows. Python checks accounting labels, periods, currencies, units and missing values, then evaluates arithmetic. Retry only unresolved inputs using the same formula; ambiguous definitions should be clarified.
- **Answer:** Return one result per requested metric, company and period. A calculated result replaces its failed reported lookup, while its formula and sources remain visible. For open-ended research, the model selects original passages and synthesizes a concise analysis using short source IDs; Python resolves these to exact page references. Distinguish reported numbers, calculations, analytical assumptions and guidance. If synthesis fails, show a clear limitation, not transcript fragments or intermediate notes. Detailed evidence remains in the query audit. Metric Excel exports use structured financial evidence. Full-statement exports reopen original filings and require source-cell and accounting reconciliation checks before publication.

The web chat resolves follow-up questions using conversation history and sends them to the same query engine. A single background worker processes requests in sequence to limit competition for GPU memory.

## Where to find the code

| File or folder | Responsibility |
| --- | --- |
| `injest_v3.ipynb` | Ingestion and embedding settings |
| `query_v3.ipynb`, `query_web.py` | Notebook and browser entry points |
| `rag_v3/pipeline.py`, `store.py` | Ingestion workflow and SQLite storage |
| `rag_v3/documents.py`, `layout.py`, `amounts.py`, `periods.py` | Document parsing, layout, financial values and periods |
| `rag_v3/selective.py`, `static_recovery.py`, `vision.py` | Difficult-page extraction, OCR and model recovery |
| `rag_v3/search.py`, `vector_index.py` | Embeddings and vector search |
| `rag_v3/query.py`, `query_plan.py` | Question interpretation and overall query flow |
| `rag_v3/retrieval.py`, `reader.py` | Evidence retrieval and model reading |
| `rag_v3/lookup.py`, `comparison.py`, `calculation.py` | Financial lookup, peer comparisons and calculations |
| `rag_v3/metric_recovery.py`, `layout_recovery.py` | Recovery of missing financial evidence |
| `rag_v3/excel.py`, `statement_export.py` | Excel writing, original statement recovery and strict reconciliation |
| `rag_v3/document_manager.py`, `document_validation.py` | Document identity, inclusion, deletion and re-ingestion |
| `rag_web/` | Local web server, chat storage, background worker and browser interface |
| `test/` | Automated regression tests |

Additional helpers live alongside these modules. Public Python entry points are exported in `rag_v3/__init__.py`. Keep reusable logic in the package rather than duplicating it in notebooks or web code.

## Maintenance and troubleshooting

SQLite stores the extracted financial evidence, source references and processing records. ChromaDB holds embeddings derived from that evidence. Keep the embedding model and vector backend consistent between ingestion and querying. SQLite exact vector search is also available as an alternative backend.

| Problem | What to check |
| --- | --- |
| A document is missing | Review its document status, company assignment, and whether it is excluded or held for review. |
| A figure is missing or incorrect | Check the original page, reporting scope, period and units. Use `lookup()` or `inspect_enrichment()` to inspect extracted data. Re-ingest the affected file if needed. |
| Relevant pages did not appear | Check the query audit, `inspect_retrieval()` and `inspect_embedding_chunks()`. Rebuild missing or incompatible embeddings. |
| Ingestion is slow | Start with selective vision and one worker. Check OCR or model errors and avoid forcing unchanged documents to be processed again. |
| A model fails or runs out of memory | Run `check_ollama_v3.py`. Check model availability, context size and GPU memory. |
| Code updates do not appear | Restart the notebook kernel or web server and verify the Python environment. |

Back up the source documents and SQLite database before index maintenance. Close the application before copying live databases or rebuilding the vector index. Rebuild ChromaDB from the retained evidence when necessary; do not delete SQLite just to refresh embeddings. Query-only code changes generally do not require re-ingestion.

The web chat stores its history in `web_data/conversations.sqlite` and workbooks in `web_data/exports/`. Existing chat answers are not automatically recalculated when documents change.

## Current limitations

- OCR, extraction and model interpretation can miss or misread evidence. Validation and financial consistency checks reduce errors but do not guarantee accuracy.
- Citations identify available evidence; they do not prove that every generated claim is correct.
- General derived-metric calculations currently focus on annual primary statements and supported arithmetic. Not all quarterly, market-data or valuation calculations are supported. Review the selected inputs and formula.
- Full-statement exports reject unresolved source, period, unit or accounting checks. They cannot guarantee a report discloses the required statements, and passing automated checks is not a human audit. DCF staging does not produce an automatic valuation.
- The index is not a complete point-in-time financial database. Pre- and post-earnings research requires publication-date controls to avoid look-ahead bias.
- The web application is for local, single-machine use. Do not expose it, Ollama or the database directly to the internet. Shared deployment requires authentication, authorization, tenant isolation, monitoring and capacity testing.
