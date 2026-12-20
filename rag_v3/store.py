# Copyright (c) 2026 Vasanth Pragash
"""Local, incremental index. Every file replacement is one SQLite transaction."""
import hashlib
import json
import sqlite3
from pathlib import Path

import zlib

from .documents import document
from .layout import extract
from .narrative import transcript_facts
from .sources import contents, metadata

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "index_v3" / "financial_v3.sqlite"
SUPPORTED = {".pdf", ".pptx", ".xlsx", ".xls", ".csv", ".txt", ".md", ".docx"}


def connect(db=DATABASE):
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    con.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS files(
            id INTEGER PRIMARY KEY, company TEXT, source TEXT, path TEXT,
            digest TEXT, version TEXT, fiscal_end INTEGER, UNIQUE(company,source));
        CREATE TABLE IF NOT EXISTS pages(
            id INTEGER PRIMARY KEY, file_id INTEGER REFERENCES files ON DELETE CASCADE,
            page INTEGER, location TEXT, body TEXT, facts TEXT, warning TEXT);
        CREATE INDEX IF NOT EXISTS by_file ON pages(file_id,page);
        CREATE TABLE IF NOT EXISTS artifacts(
            page_id INTEGER PRIMARY KEY REFERENCES pages ON DELETE CASCADE,
            metadata TEXT, layout BLOB, markdown TEXT DEFAULT '', vision_model TEXT DEFAULT '',
            vision_status TEXT DEFAULT '', vision_facts TEXT DEFAULT '[]');
        CREATE TABLE IF NOT EXISTS vectors(
            page_id INTEGER REFERENCES pages ON DELETE CASCADE, model TEXT,
            embedding BLOB, PRIMARY KEY(page_id,model));
        -- Optional exact-search cache: old vectors without a fingerprint
        -- are retained but cannot prove which input was embedded.
        CREATE TABLE IF NOT EXISTS vector_revisions(
            page_id INTEGER NOT NULL, model TEXT NOT NULL, revision TEXT NOT NULL,
            chunks INTEGER NOT NULL, dimension INTEGER NOT NULL, model_digest TEXT NOT NULL,
            PRIMARY KEY(page_id,model),
            FOREIGN KEY(page_id,model) REFERENCES vectors(page_id,model) ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS semantic_pages(
            page_id INTEGER PRIMARY KEY REFERENCES pages ON DELETE CASCADE,
            config TEXT, status TEXT, summary TEXT, facts TEXT, response TEXT,
            error TEXT, calls INTEGER, seconds REAL);
        CREATE TABLE IF NOT EXISTS selective_pages(
            page_id INTEGER PRIMARY KEY REFERENCES pages ON DELETE CASCADE,
            config TEXT, route TEXT, quality TEXT, details TEXT);
    """)
    return con


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# The previous native cache contains exactly the same coordinate format as the
# query-time layout recovery introduced here. Accept only these known parser
# revisions, not arbitrary outdated extraction versions. Normalize new source
# hashes for the cross-platform line-ending check. A future parser edit will
# invalidate this exception automatically until compatibility is re-reviewed.
_LAYOUT_COMPATIBILITY = (
    ('amounts', 'a350415b9b3e62cb0f4cf91b6c4459def02d01cd5d6c498f5e8fda3ca8097c4f',
     {'5915f16be1d6b4316d10c65e17fe9f0a955444a39958f7979757eb7f13e5dd90', 'a191f9f82b23b7a6ad1dfad67ab121f7f1c4a3d00728fb1bad6e66dfb5ee8351', 'cdd6e1ab87e907fc48d62ffbe84a527f0a06d4d7aaf60c71f59b500b23a2b14f', 'd1805de8d3423df35e7a372ef6efcb509b01b2b928751e1d68273c0203819078', 'a350415b9b3e62cb0f4cf91b6c4459def02d01cd5d6c498f5e8fda3ca8097c4f', 'c4df28e74791ef6c9abd3880464ca518ff8098d10607840676926d6be5117ba5'}),
    ('periods', 'd74c7e6cd188270ab56b578427a0fc614ce1430ce05ff73926c927d31ccff963',
     {'5a9987002bba2fa394b784d4b7bb84f83cb3a610bbebdcf73cd59495fc6bba63', '63b27fa0f35fbd9f780f110e2e0213294cd7bd2c03df2f52b71e7621e2001157', '6d70ab66780c2989431f70924c391c7c20b868ca883cab881dd7305c513138f8', 'd74c7e6cd188270ab56b578427a0fc614ce1430ce05ff73926c927d31ccff963'}),
    ('layout', '635b4269cc4c24821a50bb84d19de91e6b470529166b7628e75dd7d9881e4e6a',
     {'1387e4f53a05d3438949ed16e66e1ce7812cfdac8acab6190200b9891934b323', 'bb1a966e664f91e35815ed7f82d7a5ea31468da09658f750a38e84774e0d2b02', 'e0236bbb2fa2d870c171e879b2b3f08e6c086036ab27734b592518aa9ef66993', 'ffb30868e38e3d5f38815cf84b95d88e3f66b3ee5370c0c624c45c7f76285a82', '2032db3444315c0d09ab612ab38bfb4c28bc1f9bf92a7488844a2525f445f1c5', '1c2d9d3f55b5ddf681b2af99c76e2e59941f52aebf788d3f3e9e4f4a61632e80'}),
)


def compatible_layout_cache(con, old, version, unit_model):
    """Keep original observations and embeddings; corrected facts are query-local."""
    if not old:
        return False
    prior = old["version"]
    prefix_length = len(_LAYOUT_COMPATIBILITY)*64
    tail = version[prefix_length:]
    if not (prior[prefix_length:]==tail or (not unit_model and prior[prefix_length:].startswith(tail+"|"))):
        return False
    for i,(module,expected,legacy) in enumerate(_LAYOUT_COMPATIBILITY):
        if prior[i*64:(i+1)*64] not in legacy:
            return False
        content = Path(__file__).with_name(module+".py").read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(content).hexdigest()!=expected:
            return False
    total, cached = con.execute("""SELECT count(*),count(a.layout) FROM pages p
        LEFT JOIN artifacts a ON p.id=a.page_id WHERE p.file_id=?""",(old["id"],)).fetchone()
    return total>0 and total==cached


def index_file(con, key, path, checksum, version, fiscal_end, unit_model):
    """Commit only after the entire report has been read successfully."""
    from .unit_review import local_model, review_table_units
    from .search import client

    if unit_model:
        api = client()
        local_model(api, unit_model)
    count = warnings = n = calls = resolved = 0
    bookmarks = contents(path)
    with con:
        # Cascade invalidation applies only to this file in the active index.
        con.execute("DELETE FROM files WHERE company=? AND source=?", key)
        file_id = con.execute("INSERT INTO files VALUES(NULL,?,?,?,?,?,?)",
                              (*key, str(path), checksum, version, fiscal_end)).lastrowid
        for n, (location, text, tables) in enumerate(document(path), 1):
            info = metadata(key[1], text, bookmarks.get(n, ""), location)
            facts = []
            if info["document_type"] == "transcript":
                facts.extend(transcript_facts(key[1], text, fiscal_end))
            for table in tables:
                cells = list(extract(table, fiscal_end, info["bookmark"] or location))
                if unit_model:
                    requests, changed = review_table_units(api, unit_model, table, cells)
                    calls += requests
                    resolved += changed
                facts.extend(cells)

            # Keep coordinates and cell boundaries for later audits and re-parsing.
            layout = zlib.compress(json.dumps(tables, ensure_ascii=False).encode())
            warning = "Little text. Inspect original or use vision." if len(text.strip()) < 40 else ""
            warnings += bool(warning)
            count += len(facts)
            page_id = con.execute("INSERT INTO pages VALUES(NULL,?,?,?,?,?,?)",
                                  (file_id, n, location, text, json.dumps(facts), warning)).lastrowid
            con.execute("INSERT INTO artifacts(page_id,metadata,layout) VALUES(?,?,?)",
                        (page_id, json.dumps(info), layout))
        if not n:
            raise ValueError(f"No pages found in {path.name}")
    summary = f"{n} pages, {count} cells, {warnings} low-text pages"
    if unit_model:
        summary += f", {calls} Ollama calls, {resolved} units for review"
    return summary


def ingest(company="KVB", *, folder=None, db=DATABASE, fiscal_end=3, force=False,
           files=None, unit_model=None):
    """Re-index new or changed documents. A partial run keeps all other files."""
    if fiscal_end not in range(1, 13):
        raise ValueError("Use a fiscal year end month from 1 to 12.")
    folder = Path(folder or ROOT / f"{company}_documents").resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    # A parser change also invalidates old results, even if the PDFs are identical.
    # The new semantic stage does not change the native parser or its cache.
    # Retain its previous store revision so previously ingested pages survive.
    native_store_revision = "98082e74748b4c1676156566a9edf1aeaac296fdd6f5ac88df74f2474eabf3fc"
    version = "".join(native_store_revision if m == "store" else
                      digest(Path(__file__).with_name(m + ".py"))
                      for m in ("amounts", "periods", "layout", "store", "unit_review",
                                "sources", "documents", "narrative"))
    if unit_model:
        version += "|" + unit_model
    paths = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
             if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() in SUPPORTED | {".ppt"}}
    if not paths:
        raise ValueError(f"No documents in {folder}")
    selected = [files] if isinstance(files, str) else files
    con = connect(db)
    results = []
    try:
        for source in sorted(selected or paths):
            path = paths[source]
            checksum = digest(path)
            key = (company, source)
            old = con.execute("SELECT * FROM files WHERE company=? AND source=?", key).fetchone()
            # A normal refresh can reuse the model-assisted result. Enabling a
            # model for a rules-only file must run the extra pass at least once.
            cached = old and (old["version"] == version or
                              (not unit_model and old["version"].startswith(version + "|")))
            if not force and not cached:
                cached = compatible_layout_cache(con,old,version,unit_model)
            if (not force and cached and old["digest"] == checksum
                    and old["fiscal_end"] == fiscal_end and old["path"] == str(path)):
                results.append((source, "cached"))
                continue

            summary = index_file(con, key, path, checksum, version, fiscal_end, unit_model)
            results.append((source, summary))
        if files is None:
            # Prune only on a complete, successful folder scan.
            with con:
                for row in con.execute("SELECT id,source FROM files WHERE company=?", (company,)).fetchall():
                    if row["source"] not in paths:
                        con.execute("DELETE FROM files WHERE id=?", (row["id"],))
        return results
    finally:
        con.close()


def as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, (str, int)) else list(value)


def pages(company="KVB", *, files=None, pages=None, db=DATABASE):
    """Explicit source filters must match. Never silently expand a bad filename."""
    companies, requested, numbers = map(as_list, (company, files, pages))
    con = connect(db)
    try:
        docs = [dict(r) for r in con.execute("SELECT * FROM files ORDER BY company,source")
                if (not companies or r["company"] in companies) and (not requested or r["source"] in requested)]
        missing = (set(companies) - {r["company"] for r in docs}) | (set(requested) - {r["source"] for r in docs})
        if missing or not docs:
            raise LookupError(f"Not indexed for this selection: {missing}. Run injest_v3 first.")
        for doc in docs:
            query = """SELECT p.id AS page_id,page,location,body,warning,p.facts,
                              metadata,markdown,vision_model,vision_status,vision_facts,
                              s.config AS semantic_config,s.status AS semantic_status,
                              s.summary AS semantic_summary,s.facts AS semantic_facts,
                              s.error AS semantic_error,
                              e.config AS selective_config,e.route AS selective_route,
                              e.quality AS selective_quality,e.details AS selective_details
                       FROM pages p JOIN artifacts a ON p.id=a.page_id
                       LEFT JOIN semantic_pages s ON s.page_id=p.id
                       LEFT JOIN selective_pages e ON e.page_id=p.id
                       WHERE file_id=? ORDER BY page"""
            for row in con.execute(query, (doc["id"],)):
                if not numbers or row["page"] in numbers:
                    data = {**doc, **dict(row), **json.loads(row["metadata"])}
                    data["native_facts"] = row["facts"]
                    if row["semantic_status"] in {"complete", "review", "partial", "native"}:
                        from .semantic import merge_facts
                        combined = merge_facts(json.loads(row["facts"]), json.loads(row["semantic_facts"]))
                        data["facts"] = json.dumps(combined, ensure_ascii=False)
                    elif not row["selective_config"] and row["vision_facts"] != "[]":
                        combined = json.loads(row["facts"]) + json.loads(row["vision_facts"])
                        data["facts"] = json.dumps(combined, ensure_ascii=False)
                    if row["selective_config"]:
                        # The old vision artifact remains on disk for audit,
                        # but must not silently contaminate the new reading.
                        data["markdown"] = ""
                    yield data
    finally:
        con.close()
