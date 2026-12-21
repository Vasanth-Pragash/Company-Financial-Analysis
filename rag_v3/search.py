# Copyright (c) 2026 Vasanth Pragash
"""Page search. Keyword search runs offline. Semantic search is opt-in."""
import json
import re
from collections import Counter
from math import log
from pathlib import Path

import numpy as np

from .lookup import ALIASES
from .store import DATABASE, digest, pages
from .vector_index import open_index, records_for_page


def client(timeout=600):
    import httpx
    from ollama import Client
    # Keep local documents off proxies. Fail quickly if the server is down,
    # but allow slow model loads on the first generation.
    return Client(host="http://127.0.0.1:11434", trust_env=False,
                  timeout=httpx.Timeout(timeout, connect=5))


def tokens(text):
    return re.findall(r"\w+", text.lower())


def search_text(page):
    """Keep heading, period, amount and scale together in the retrieval text."""
    rows = evidence_rows(page)
    # Keep unchanged legacy vector inputs byte-identical; regenerate only when
    # verified metadata actually disagrees with the filename or is unconfirmed.
    identity = []
    if "verified_document_type" in page:
        from .document_validation import title_kind,title_period
        kind=title_kind(page["source"]) or "document"
        expected=title_period(page["source"],kind,page["fiscal_end"])
        if kind!=page['verified_document_type'] or expected!=page.get('reporting_period'):
            identity=[f"Content-derived document type: {page['verified_document_type']}; period: {page.get('reporting_period') or 'unconfirmed'}. Filename is not authoritative."]
    return "\n".join([page["source"], *identity, page["heading"], "Original source text:", page["body"],
                      "Extracted candidates (verify source):", *rows,
                      "Additional table/visual readings (review only):", page["semantic_summary"] or "", page["markdown"]]).strip()


def evidence_rows(page):
    """Retain nonnumeric/failed-validation readings as raw review evidence.

    A text embedding never approves a financial input. lookup() continues to
    withhold model-only values, even if they match a printed number.
    """
    rows = []
    for f in json.loads(page["facts"]):
        raw = str(f.get("raw") or "").strip()
        if not raw:
            continue
        rows.append(f"{f['label']} | {f.get('period') or f.get('heading', '')} | {raw} | "
                    f"{f.get('unit', '')} | {f.get('kind', 'actual')} | {f.get('status', '')}")
    return list(dict.fromkeys(rows))


def keyword_scores(question, docs):
    # BM25 rewards rare terms without letting long pages dominate.
    words = set(tokens(question)) - set("the a are is in for of and to what how from give me".split())
    for key, synonyms in ALIASES.items():
        if key in words and synonyms:
            words.update(tokens(synonyms[0]))
    counts = [Counter(tokens(search_text(p))) for p in docs]
    lengths = [sum(c.values()) for c in counts]
    avg = max(1, sum(lengths) / len(docs))
    scores = np.zeros(len(docs))
    for word in words:
        frequencies = np.array([c[word] for c in counts])
        hits = np.count_nonzero(frequencies)
        weight = log((len(docs) + 1) / (hits + .5))
        scores += weight * frequencies * 2.2 / (frequencies + 1.2 * (.25 + .75 * np.array(lengths) / avg))
    return scores


def vectors(texts, model, api):
    data = api.embed(model=model, input=texts, truncate=False)["embeddings"]
    array = np.asarray(data, dtype=np.float32)
    if array.ndim != 2 or len(array) != len(texts) or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError(f"Incomplete or invalid embeddings from {model}")
    norm = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError(f"Zero or invalid embedding norm from {model}")
    return array / norm


def document_chunks(page, size=1400, overlap=180):
    """Bounded, overlapping text chunks; prefer line and word boundaries.

    A source header on every chunk preserves company/period context for tables
    and chart notes, without a separate image index or query-time extraction.
    """
    prefix = f"search_document: {page['source']} | {page['location']} | "
    prefix = prefix[:300]
    text = re.sub(r"[ \t]+", " ", search_text(page))
    text = re.sub(r"\n[ \n]+", "\n", text).strip()
    budget = max(256, size - len(prefix))
    start = 0
    while start < len(text):
        end = min(start + budget, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + budget // 2, end)
            if boundary <= start:
                boundary = text.rfind(" ", start + budget // 2, end)
            if boundary > start:
                end = boundary + 1
        yield prefix + text[start:end].strip()
        if end == len(text):
            break
        next_start = max(start + 1, end - min(overlap, budget // 3))
        boundary = re.search(r"\s", text[next_start:end])
        start = next_start + boundary.end() if boundary else next_start


def embedding_batches(docs, existing, batch_size=48):
    """Group chunks across pages to reduce HTTP round trips."""
    pending = []
    size = 0
    for p in docs:
        if p["page_id"] in existing or not (p["body"] or p["markdown"] or p["semantic_summary"]).strip():
            continue
        chunks = list(dict.fromkeys(document_chunks(p)))
        if pending and size + len(chunks) > batch_size:
            yield pending
            pending, size = [], 0
        pending.append((p["page_id"], chunks))
        size += len(chunks)
    if pending:
        yield pending


def chunk_groups(docs):
    """One shared chunk builder for ingestion, inspection and freshness checks."""
    docs = {page["page_id"]: page for page in docs}
    return [records_for_page(docs[page_id], chunks)
            for batch in embedding_batches(docs.values(), set()) for page_id, chunks in batch]


def flat(groups):
    return [record for group in groups for record in group]


def model_revision(api, model):
    """Ollama lists local model digests; never silently mix known model revisions."""
    if "cloud" in model.casefold():
        raise ValueError("Use a locally installed embedding model, not a cloud model.")
    names = {model, model + ":latest"}
    for item in api.list()["models"]:
        if item["model"] in names:
            details = api.show(model)
            if details.get("remote_host") or not details.get("modelinfo"):
                raise ValueError(f"Select a local embedding model with model metadata: {model}")
            return item.get("digest") or ""
    raise ValueError(f"Embedding model not installed locally: {model}")


def indexed(docs, db, model, backend="chroma"):
    """An incomplete or stale vector index is not ready for explicit hybrid search."""
    records = flat(chunk_groups(docs))
    if not records:
        return False
    with open_index(db, model, backend) as index:
        return index.present(records) == {record.id for record in records}


def inspect_embedding_chunks(company="KVB", *, files=None, page_numbers=None,
                             db=DATABASE, model="nomic-embed-text", backend="chroma"):
    """Inspect the stored Chroma documents or reconstruct pending/exact inputs locally."""
    import pandas as pd

    if not Path(db).is_file():
        raise FileNotFoundError("No existing index. Run ingestion first.")
    records = flat(chunk_groups(pages(company, files=files, pages=page_numbers, db=db)))
    with open_index(db, model, backend) as index:
        present = index.present(records)
        stored = index.documents(records)

    rows = []
    for record in records:
        actual = stored.get(record.id)
        status = "stored" if record.id in present else "not embedded"
        if actual is not None and actual != record.text:
            status = "stored text mismatch; review"
        metadata = record.metadata
        rows.append(dict(company=metadata["company"], source=metadata["source"],
                         page=metadata["page"], chunk=metadata["chunk"], model=model,
                         backend=backend, semantic_status=metadata["semantic_status"],
                         vector_status=status, chunk_id=record.id,
                         text_origin="stored document" if actual is not None else "reconstructed input",
                         chunk_text=actual if actual is not None else record.text))
    columns = ["company", "source", "page", "chunk", "model", "backend", "semantic_status",
               "vector_status", "chunk_id", "text_origin", "chunk_text"]
    return pd.DataFrame(rows, columns=columns)


def pending_batches(groups, existing, size=48):
    """Batch missing records, keeping each page together for atomic exact-index writes."""
    pending, count = [], 0
    for group in groups:
        missing = [record for record in group if record.id not in existing]
        if not missing:
            continue
        if pending and count + len(missing) > size:
            yield flat(pending)
            pending, count = [], 0
        pending.append(missing)
        count += len(missing)
    if pending:
        yield flat(pending)


def embed(company="KVB", *, files=None, db=DATABASE, model="nomic-embed-text", backend="chroma"):
    """Build only missing or changed vector revisions from existing SQLite evidence."""
    docs = list(pages(company, files=files, db=db))
    # Detect changed files before paying for embeddings of outdated cached text.
    for path, checksum in {(p["path"], p["digest"]) for p in docs}:
        if not Path(path).is_file() or digest(Path(path)) != checksum:
            raise ValueError(f"Source changed or is missing. Re-ingest {Path(path).name}.")
    groups = chunk_groups(docs)
    records = flat(groups)
    if not records:
        return 0
    api = client()
    revision = model_revision(api, model)
    count = 0
    with open_index(db, model, backend, create=True, model_digest=revision) as index:
        existing = index.present(records)
        for batch in pending_batches(groups, existing):
            matrix = np.vstack([vectors([r.text for r in batch[i:i+48]], model, api)
                                for i in range(0, len(batch), 48)])
            index.put(batch, matrix)
            count += len({record.page_id for record in batch})
            if count % 100 < len(batch):
                print(f"  {company} | {count} pages embedded ({backend})", flush=True)
    return count


def search(question, docs, *, db=DATABASE, top_k=8, hybrid=False, model="nomic-embed-text",
           backend="chroma"):
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    scores = keyword_scores(question, docs)
    if hybrid:
        records = flat(chunk_groups(docs))
        api = client()
        with open_index(db, model, backend, model_digest=model_revision(api, model)) as index:
            present = index.present(records)
            if len(present) != len(records):
                raise LookupError(f"Missing or stale {backend} vectors. Run embed() for these files.")
            query = vectors(["search_query: " + question], model, api)[0]
            hits = index.scores(records, query, top_k)
        semantic = np.array([hits.get(p["page_id"], -np.inf) for p in docs])
        # Fuse ranks because cosine similarity and BM25 use different scales.
        fused = np.zeros(len(docs))
        for values in (scores, semantic):
            order = np.argsort(-values, kind="stable")
            valid = order[values[order] > 0]
            fused[valid] += 1 / (60 + np.arange(len(valid)))
        scores = fused
    # Selected page objects are always read from the authoritative SQLite store.
    return [docs[i] for i in np.argsort(-scores, kind="stable")[:top_k] if scores[i] > 0]
