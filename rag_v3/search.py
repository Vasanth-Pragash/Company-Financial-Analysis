# Copyright (c) 2026 Vasanth Pragash
"""Page search. Keyword search runs offline. Semantic search is opt-in."""
import json
import re
from collections import Counter
from math import log

import numpy as np

from .lookup import ALIASES
from .store import DATABASE, connect, pages


def client():
    import httpx
    from ollama import Client
    # Keep local documents off proxies. Fail quickly if the server is down,
    # but allow slow model loads on the first generation.
    return Client(host="http://127.0.0.1:11434", trust_env=False,
                  timeout=httpx.Timeout(600, connect=5))


def tokens(text):
    return re.findall(r"\w+", text.lower())


def search_text(page):
    """Keep heading, period, amount and scale together in the retrieval text."""
    rows = [f"{f['label']} | {f['period']} | {f['raw']} | {f['unit']} | {f.get('kind', 'actual')}"
            for f in json.loads(page["facts"]) if f["reported"] is not None]
    return "\n".join([page["source"], page["heading"], page["semantic_summary"] or "", page["markdown"],
                      *rows, page["body"]]).strip()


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
    if array.ndim != 2 or len(array) != len(texts) or not np.isfinite(array).all():
        raise ValueError(f"Incomplete or invalid embeddings from {model}")
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


def indexed(docs, db, model):
    """Partial indexes can still be searched by keyword while a build runs."""
    con = connect(db)
    try:
        existing = {r[0] for r in con.execute("SELECT page_id FROM vectors WHERE model=?", (model,))}
        return bool(existing) and all(p["page_id"] in existing for p in docs
                                      if (p["body"] or p["markdown"]).strip())
    finally:
        con.close()


def embedding_batches(docs, existing, batch_size=48):
    """Group chunks across pages to reduce HTTP round trips."""
    pending = []
    size = 0
    for p in docs:
        if p["page_id"] in existing or not (p["body"] or p["markdown"] or p["semantic_summary"]).strip():
            continue
        body = re.sub(r"\s+", " ", search_text(p))
        chunks = list(dict.fromkeys("search_document: " + body[i:i+1400]
                                    for i in range(0, len(body), 1180)))
        if pending and size + len(chunks) > batch_size:
            yield pending
            pending, size = [], 0
        pending.append((p["page_id"], chunks))
        size += len(chunks)
    if pending:
        yield pending


def embed(company="KVB", *, files=None, db=DATABASE, model="nomic-embed-text"):
    """Cache chunk vectors per page. Interrupted builds resume on the next call."""
    api = client()
    con = connect(db)
    count = 0
    try:
        existing = {r[0] for r in con.execute("SELECT page_id FROM vectors WHERE model=?", (model,))}
        # Close the read cursor before writing. SQLite cannot safely commit
        # against its own still-open reader on a different connection.
        docs = list(pages(company, files=files, db=db))
        for batch in embedding_batches(docs, existing):
            chunks = [chunk for _, group in batch for chunk in group]
            array = np.vstack([vectors(chunks[i:i+48], model, api) for i in range(0, len(chunks), 48)])
            offset = 0
            with con:
                for page_id, group in batch:
                    end = offset + len(group)
                    con.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)",
                                (page_id, model, array[offset:end].tobytes()))
                    offset = end
            count += len(batch)
            if count % 100 < len(batch):
                print(f"  {company} | {count} pages embedded", flush=True)
    finally:
        con.close()
    return count


def search(question, docs, *, db=DATABASE, top_k=8, hybrid=False, model="nomic-embed-text"):
    scores = keyword_scores(question, docs)
    if hybrid:
        query = vectors(["search_query: " + question], model, client())[0]
        semantic = np.full(len(docs), -np.inf)
        con = connect(db)
        try:
            for i, p in enumerate(docs):
                row = con.execute("SELECT embedding FROM vectors WHERE page_id=? AND model=?",
                                  (p["page_id"], model)).fetchone()
                if row:
                    chunks = np.frombuffer(row[0], dtype=np.float32).reshape(-1, len(query))
                    semantic[i] = (chunks @ query).max()
                elif (p["body"] or p["markdown"]).strip():
                    raise LookupError(f"Missing {model} vectors. Run embed() for these files.")
        finally:
            con.close()
        # Fuse ranks because cosine similarity and BM25 use different scales.
        fused = np.zeros(len(docs))
        for values in (scores, semantic):
            order = np.argsort(-values)
            valid = order[values[order] > 0]
            fused[valid] += 1 / (60 + np.arange(len(valid)))
        scores = fused
    return [docs[i] for i in np.argsort(-scores)[:top_k] if scores[i] > 0]
