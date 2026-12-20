# Copyright (c) 2026 Vasanth Pragash
"""Derived vector indexes. SQLite remains the authority for financial evidence."""
import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .store import connect


def fingerprint(value):
    """Unambiguous, reproducible IDs without personal absolute file paths."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Chunk:
    id: str
    page_id: int
    text: str
    metadata: dict


def records_for_page(page, texts):
    """A new source edition or changed evidence gets a different revision ID."""
    page_key = fingerprint([page["company"], page["source"], page["page"]])
    metadata = dict(company=page["company"], source=page["source"],
                    source_digest=page["digest"], page=page["page"],
                    location=page["location"], document_type=page["document_type"],
                    fiscal_end=page["fiscal_end"],
                    semantic_status=page["semantic_status"] or "pending",
                    page_key=page_key, chunk_count=len(texts))
    revision = fingerprint([metadata, texts])
    return [Chunk(fingerprint([revision, i]), page["page_id"], text,
                  dict(metadata, revision=revision, chunk=i))
            for i, text in enumerate(texts, 1)]


def groups_by_page(records):
    groups = defaultdict(list)
    for record in records:
        groups[record.page_id].append(record)
    return groups


def batches(items, size=1000):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def chroma_path(db):
    # Each separate SQLite database (including temporary tests) has its own index.
    return Path(db).resolve().with_suffix(".chroma")


class ChromaIndex:
    """Local on-disk HNSW index with explicit, locally generated embeddings."""

    def __init__(self, db, model, create=False, model_digest=None):
        self.client = self.collection = None
        path = chroma_path(db)
        if not create and not (path / "chroma.sqlite3").is_file():
            return
        try:
            import chromadb
            from chromadb.config import Settings
            from chromadb.errors import NotFoundError
        except ImportError as error:
            raise ImportError("Install chromadb from requirements-v3.txt or select backend='sqlite'.") from error

        self.client = chromadb.PersistentClient(path=str(path),
                                                settings=Settings(anonymized_telemetry=False))
        name = "finance-v1-" + fingerprint(model)[:24]
        try:
            if create:
                self.collection = self.client.get_or_create_collection(
                    name=name, embedding_function=None,
                    configuration={"hnsw": {"space": "cosine"}},
                    metadata={"embedding_model": model, "model_digest": model_digest or "unknown"})
            else:
                try:
                    self.collection = self.client.get_collection(name, embedding_function=None)
                except NotFoundError:
                    return
            if model_digest is not None:
                recorded = (self.collection.metadata or {}).get("model_digest", "unknown")
                if recorded != (model_digest or "unknown"):
                    # Never compare embeddings from changed model weights. Keep the
                    # prior index intact; the operator can archive it and rebuild.
                    if self.collection.count():
                        raise ValueError("Embedding model revision differs. Archive the derived .chroma folder "
                                         "and regenerate vectors from SQLite, or choose a different model tag.")
                    self.collection.modify(metadata={"embedding_model": model,
                                                     "model_digest": model_digest or "unknown"})
        except Exception:
            self.close()
            raise

    def close(self):
        if self.client is not None:
            self.client.close()

    def present(self, records):
        if self.collection is None:
            return set()
        found = set()
        for group in batches(records):
            response = self.collection.get(ids=[r.id for r in group], include=[])
            found.update(response["ids"])
        return found

    def put(self, records, vectors):
        # Upsert deterministic IDs so a stopped build can safely resume.
        for start in range(0, len(records), 1000):
            group = records[start:start + 1000]
            self.collection.upsert(ids=[r.id for r in group],
                                   documents=[r.text for r in group],
                                   metadatas=[r.metadata for r in group],
                                   embeddings=vectors[start:start + len(group)].tolist())

    def documents(self, records):
        """Exact strings stored by Chroma, not a reconstruction of the chunks."""
        if self.collection is None:
            return {}
        found = {}
        for group in batches(records):
            response = self.collection.get(ids=[r.id for r in group], include=["documents"])
            found.update(zip(response["ids"], response["documents"]))
        return found

    def scores(self, records, query, top_k):
        """Restrict ANN search to the precise current source revisions in SQLite."""
        if self.collection is None:
            return {}
        scores = {}
        # Bounded ID filters avoid huge requests and prevent old or out-of-scope
        # chunks (other companies, file versions or selected pages) from leaking in.
        for group in batches(records):
            ids = {record.id: record.page_id for record in group}
            limit = min(len(group), max(32, top_k * 4))
            while limit:
                result = self.collection.query(query_embeddings=[query.tolist()],
                                               ids=list(ids), n_results=limit,
                                               include=["distances"])
                hits = {}
                for key, distance in zip(result["ids"][0], result["distances"][0]):
                    page_id = ids[key]
                    hits[page_id] = max(hits.get(page_id, -np.inf), 1 - distance)
                if len(hits) >= top_k or limit == len(group):
                    break
                limit = min(len(group), limit * 2)
            for page, score in hits.items():
                scores[page] = max(scores.get(page, -np.inf), score)
        return scores


class SQLiteIndex:
    """Optional exact search for small deployments; old unversioned vectors stay untouched."""

    def __init__(self, db, model, create=False, model_digest=None):
        self.con = connect(db) if create or Path(db).is_file() else None
        self.model = model
        self.model_digest = model_digest

    def close(self):
        if self.con is not None:
            self.con.close()

    def present(self, records):
        if self.con is None:
            return set()
        groups = groups_by_page(records)
        found = set()
        for group in batches(list(groups)):
            placeholders = ",".join("?" for _ in group)
            rows = self.con.execute(f"""SELECT r.*, length(v.embedding) AS bytes
                FROM vector_revisions r JOIN vectors v USING(page_id,model)
                WHERE r.model=? AND r.page_id IN ({placeholders})""", (self.model, *group))
            for row in rows:
                chunks = groups[row["page_id"]]
                if (row["revision"] == chunks[0].metadata["revision"]
                        and row["chunks"] == len(chunks)
                        and row["bytes"] == 4 * row["dimension"] * len(chunks)
                        and (self.model_digest is None or row["model_digest"] == self.model_digest)):
                    found.update(r.id for r in chunks)
        return found

    def put(self, records, vectors):
        positions = {record.id: i for i, record in enumerate(records)}
        with self.con:
            for page_id, group in groups_by_page(records).items():
                matrix = vectors[[positions[r.id] for r in group]]
                self.con.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)",
                                 (page_id, self.model, matrix.tobytes()))
                self.con.execute("INSERT OR REPLACE INTO vector_revisions VALUES(?,?,?,?,?,?)",
                                 (page_id, self.model, group[0].metadata["revision"],
                                  len(group), matrix.shape[1], self.model_digest or ""))

    def documents(self, records):
        # The exact backend stores the vector and a content fingerprint, not text.
        return {}

    def scores(self, records, query, top_k):
        scores = {}
        for page_id in groups_by_page(records):
            row = self.con.execute("SELECT embedding FROM vectors WHERE page_id=? AND model=?",
                                   (page_id, self.model)).fetchone()
            if row:
                matrix = np.frombuffer(row[0], dtype=np.float32).reshape(-1, len(query))
                scores[page_id] = float((matrix @ query).max())
        return scores


@contextmanager
def open_index(db, model, backend="chroma", *, create=False, model_digest=None):
    """Keep storage selection separate from ranking and financial validation."""
    backends = {"chroma": ChromaIndex, "sqlite": SQLiteIndex}
    if backend not in backends:
        raise ValueError("Choose vector backend='chroma' or 'sqlite'.")
    index = backends[backend](db, model, create=create, model_digest=model_digest)
    try:
        yield index
    finally:
        index.close()
