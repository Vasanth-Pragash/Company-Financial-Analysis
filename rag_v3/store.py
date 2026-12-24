# Copyright (c) 2026 Vasanth Pragash
"""Local, incremental index. Every file replacement is one SQLite transaction."""
import hashlib
import json
import sqlite3
from pathlib import Path

import zlib

from .documents import document, transcript_facts, contents, metadata
from .layout import extract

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
        CREATE TABLE IF NOT EXISTS document_reviews(
            id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT UNIQUE NOT NULL, digest TEXT NOT NULL,
            expected_company TEXT NOT NULL, assigned_company TEXT NOT NULL, source TEXT NOT NULL,
            fiscal_end INTEGER NOT NULL, status TEXT NOT NULL, metadata TEXT NOT NULL, updated TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS review_digest ON document_reviews(digest);
        CREATE TABLE IF NOT EXISTS document_events(id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL REFERENCES document_reviews(id), action TEXT NOT NULL,
            details TEXT NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS document_vector_cleanup(company TEXT,source TEXT,digest TEXT,
            PRIMARY KEY(company,source,digest));
        -- Legacy rows stay readable until audited. A review is authoritative for
        -- the exact path and edition; excluded/changed/quarantined rows are invisible.
        CREATE VIEW IF NOT EXISTS active_files AS SELECT f.* FROM files f
            LEFT JOIN document_reviews r ON r.path=f.path
            WHERE r.id IS NULL OR (r.digest=f.digest AND r.assigned_company=f.company
            AND r.fiscal_end=f.fiscal_end AND r.status IN ('verified','correctable','approved','trusted'));
    """)
    return con


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Behavior-preserving module consolidation: old cache component names remain
# logical revision keys. A normalized owner hash guards each compatibility
# mapping; if the implementation changes, use a new content fingerprint.
# Baseline hashes below are from the exact files before consolidation.
_RELOCATED_REVISIONS = {
    'documents': (
        'f69e88c36aa4bdd9202f60585a950d11458924f7b8d400c4e067652f27a5678f',
        {
            'documents': 'ee963516b220f520ffb671674fa4429122f7d31933a9b650bb896ae817045d34',
            'sources': '8595a46f5fa4652df2f0ce2ec0c12e0f63cffa9f741887a6c51e87635b5f896a',
            'narrative': '310beec96ca14546042eb39e881221b30560e88099303c4c3a631dab8fdd511f',
        },
    ),
    'vision': (
        'f0bce6ab44d5c436179c4b7ff7675fd599d70a1c8a0d35bf7e435421cfc2eba4',
        {
            'unit_review': '14ab1c47ac5153307ff8d8220e328d98d90722e4ab1297cd2b3e99654ea3f25a',
        },
    ),
    'static_recovery': (
        'b1af8d3b014115b2b61d39fa36579fe017d6b31ae9b7e8c0e8667e547e6f4934',
        {
            'static_recovery': '559e94924dbc3b40c377edb696679c63c045a1c196bb584418376f29ca4a5de8',
            'table_validation': '445af4925e4527593c196696e03cda19ff9c70d5a593c4284769e01bd239d12c',
        },
    ),
    'selective': (
        '48d8185fba82e016c0a3e1a815561e4e67c20b630299801d524f2f83930e1f15',
        {
            'selective': '9c5f1eb6521e0aa3e300b48c826a9cb08185017d6cac6c6a4e46fe4908179d28',
        },
    ),
}


def source_revision(component):
    """Fingerprint a logical ingestion component across module relocation."""
    for owner, (baseline, revisions) in _RELOCATED_REVISIONS.items():
        if component not in revisions:
            continue
        content = Path(__file__).with_name(owner + ".py").read_bytes()
        normalized = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
        if normalized == baseline:
            return revisions[component]
        return hashlib.sha256(content).hexdigest()
    return digest(Path(__file__).with_name(component + ".py"))


# The previous native cache contains exactly the same coordinate format as the
# query-time layout recovery introduced here. Accept only these known parser
# revisions, not arbitrary outdated extraction versions. Normalize new source
# hashes for the cross-platform line-ending check. A future parser edit will
# invalidate this exception automatically until compatibility is re-reviewed.
_LAYOUT_COMPATIBILITY = (
    # Parenthesized percentage parsing changes facts, not stored geometry;
    # query-time layout recovery can correct existing original cells.
    ('amounts', '009cba5f6f0af11f29239d8729846e3311423229fbf81194a0c19c5f18eab06e',
     {'e076ef42edd693b51883c7278761d6bec61703d3fd54fc5e6c93591636d96dee', '009cba5f6f0af11f29239d8729846e3311423229fbf81194a0c19c5f18eab06e', 'c4df28e74791ef6c9abd3880464ca518ff8098d10607840676926d6be5117ba5', '5915f16be1d6b4316d10c65e17fe9f0a955444a39958f7979757eb7f13e5dd90', 'a191f9f82b23b7a6ad1dfad67ab121f7f1c4a3d00728fb1bad6e66dfb5ee8351', 'cdd6e1ab87e907fc48d62ffbe84a527f0a06d4d7aaf60c71f59b500b23a2b14f', 'd1805de8d3423df35e7a372ef6efcb509b01b2b928751e1d68273c0203819078', 'a350415b9b3e62cb0f4cf91b6c4459def02d01cd5d6c498f5e8fda3ca8097c4f', 'c4df28e74791ef6c9abd3880464ca518ff8098d10607840676926d6be5117ba5'}),
    ('periods', 'd74c7e6cd188270ab56b578427a0fc614ce1430ce05ff73926c927d31ccff963',
     {'5a9987002bba2fa394b784d4b7bb84f83cb3a610bbebdcf73cd59495fc6bba63', '63b27fa0f35fbd9f780f110e2e0213294cd7bd2c03df2f52b71e7621e2001157', '6d70ab66780c2989431f70924c391c7c20b868ca883cab881dd7305c513138f8', 'd74c7e6cd188270ab56b578427a0fc614ce1430ce05ff73926c927d31ccff963'}),
    # The optional wider baseline is used only for statement export.
    # Default ingestion coordinates are unchanged, so preserve old caches.
    ('layout', 'bcb3e571d7f85302210119ba816d409922029c01a1d58119ab66e37744c3a460',
     {'1fd7e3e402d74012692f8f898ce34ff9a8fc254f8c66a871d92b8590dd732519', 'bcb3e571d7f85302210119ba816d409922029c01a1d58119ab66e37744c3a460', 'c6d4cbcd69fd49ff5f1e2af2b4712bb5305a1ccc05ca482f504c529d153c5df2', '635b4269cc4c24821a50bb84d19de91e6b470529166b7628e75dd7d9881e4e6a', '1387e4f53a05d3438949ed16e66e1ce7812cfdac8acab6190200b9891934b323', 'bb1a966e664f91e35815ed7f82d7a5ea31468da09658f750a38e84774e0d2b02', 'e0236bbb2fa2d870c171e879b2b3f08e6c086036ab27734b592518aa9ef66993', 'ffb30868e38e3d5f38815cf84b95d88e3f66b3ee5370c0c624c45c7f76285a82', '2032db3444315c0d09ab612ab38bfb4c28bc1f9bf92a7488844a2525f445f1c5', '1c2d9d3f55b5ddf681b2af99c76e2e59941f52aebf788d3f3e9e4f4a61632e80'}),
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


def index_file(con, key, path, checksum, version, fiscal_end, unit_model, review=None):
    """Commit only after the entire report has been read successfully."""
    from .vision import local_model, review_table_units
    from .search import client

    if unit_model:
        api = client()
        local_model(api, unit_model)
    count = warnings = n = calls = resolved = 0
    bookmarks = contents(path)
    with con:
        # Reserve the write transaction and re-check the document decision in
        # case another process excluded this path since the initial scan.
        con.execute('BEGIN IMMEDIATE')
        control=con.execute('SELECT digest,status,assigned_company,fiscal_end FROM document_reviews WHERE path=?',(str(path),)).fetchone()
        if control and (control['status'] not in {'verified','correctable','approved','trusted'} or control['digest']!=checksum or control['assigned_company']!=key[0] or control['fiscal_end']!=fiscal_end):
            raise ValueError('Document decision or edition changed while ingestion was preparing; rerun validation.')
        # Cascade invalidation applies only to this file in the active index.
        con.execute("DELETE FROM files WHERE company=? AND source=?", key)
        con.execute("DELETE FROM files WHERE path=?", (str(path),))
        file_id = con.execute("INSERT INTO files VALUES(NULL,?,?,?,?,?,?)",
                              (*key, str(path), checksum, version, fiscal_end)).lastrowid
        for n, (location, text, tables) in enumerate(document(path), 1):
            info = metadata(key[1], text, bookmarks.get(n, ""), location)
            facts = []
            if review and review.get("status") != "trusted":
                info["document_type"] = review.get("document_type") or "document"
                info["reporting_period"] = review.get("reporting_period", "")
                if info["document_type"] == "transcript" and info["reporting_period"]:
                    from .document_validation import verified_transcript_facts
                    facts.extend(verified_transcript_facts(info["reporting_period"], text, fiscal_end))
            elif info["document_type"] == "transcript":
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
        if digest(path)!=checksum:
            raise ValueError(f"Source changed during parsing: {path.name}")
    summary = f"{n} pages, {count} cells, {warnings} low-text pages"
    if unit_model:
        summary += f", {calls} Ollama calls, {resolved} units for review"
    return summary


def ingest(company="KVB", *, folder=None, db=DATABASE, fiscal_end=3, force=False,
           files=None, unit_model=None, validate_identity=True, validation_model=None,
           validation_ocr=True, revalidate_identity=False, routes=None):
    """Validate and index changed sources. Explicit trusted inputs may opt out of identity checks."""
    from .document_manager import (ACTIVE, BLOCKED, validate_source, review_row, queue_vectors, cleanup_document_vectors, save_review, check_text_duplicate, event)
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
                      source_revision(m)
                      for m in ("amounts", "periods", "layout", "store", "unit_review",
                                "sources", "documents", "narrative"))
    if unit_model:
        version += "|" + unit_model
    paths = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
             if p.is_file() and not p.name.startswith("~$") and p.suffix.lower() in SUPPORTED | {".ppt"}}
    selected = [files] if isinstance(files, str) else files
    if revalidate_identity and (not validate_identity or selected is None or len(selected)!=1):
        raise ValueError('Explicit revalidation requires one selected file and identity validation.')
    if selected is not None and set(selected)-set(paths):
        raise FileNotFoundError(f"Unknown source files: {sorted(set(selected)-set(paths))}")
    con = connect(db)
    results = []
    try:
        for source in sorted(paths if selected is None else selected):
            path = paths[source].resolve()
            try:
                checksum = digest(path)
            except OSError as error:
                previous=review_row(con,path)
                if not previous or previous['status'] not in BLOCKED:
                    with con:
                        save_review(con,path,previous['digest'] if previous else '',company,source,fiscal_end,
                                    dict(status='error',issues=[f'Source could not be read: {error}']),action='read_error')
                print(f"  {source} | held out: unreadable source",flush=True)
                continue
            review = validate_source(con,path,checksum,company,source,fiscal_end,
                                     model=validation_model,ocr=validation_ocr,trusted=not validate_identity,
                                     revalidate=revalidate_identity)
            if review["status"] not in ACTIVE:
                print(f"  {source} | held out: {review['status']} ({'; '.join(review['metadata'].get('issues', []))})",flush=True)
                continue
            assigned, end = review["assigned_company"], review["fiscal_end"]
            key = (assigned, source)
            old = con.execute("SELECT * FROM files WHERE company=? AND source=?",key).fetchone()
            if old and old["path"] != str(path):
                review['metadata'].update(status='conflict',issues=[f'Filename collision for {assigned}; rename or review the source.'])
                with con:
                    save_review(con,path,checksum,company,source,end,review['metadata'],assigned=assigned,action='collision')
                print(f"  {source} | held out: filename collision for {assigned}",flush=True)
                continue
            cached = old and (old["version"] == version or
                              (not unit_model and old["version"].startswith(version + "|")))
            if not force and not cached:
                cached = compatible_layout_cache(con,old,version,unit_model)
            if (not force and cached and old["digest"] == checksum
                    and old["fiscal_end"] == end and old["path"] == str(path)):
                summary = "cached"
            else:
                with con:
                    queue_vectors(con,[dict(f) for f in con.execute("SELECT * FROM files WHERE path=? OR (company=? AND source=?)",(str(path),*key))])
                try:
                    summary = index_file(con,key,path,checksum,version,end,unit_model,review['metadata'])
                except Exception as error:
                    if not validate_identity:
                        raise
                    current=review_row(con,path)
                    if current and current['status'] not in BLOCKED:
                        details=dict(current['metadata'],status='error',issues=[*current['metadata'].get('issues',[]),f'Native extraction failed: {type(error).__name__}: {error}'])
                        with con:
                            save_review(con,path,checksum,company,source,end,details,assigned=assigned,action='extraction_error')
                    print(f"  {source} | held out: extraction error ({error})",flush=True)
                    continue
            if validate_identity:
                review=check_text_duplicate(con,review)
                if review['status'] not in ACTIVE:
                    print(f"  {source} | held out: {review['status']}",flush=True)
                    continue
            if summary != 'cached':
                with con:
                    event(con,review['id'],'native_indexed',{'status':review['status'],'summary':summary})
            results.append((source,summary))
            if routes is not None:
                routes.append((assigned,source,summary))
        if files is None:
            # Prune by actual folder ownership, not company; reclassified sources may live elsewhere.
            with con:
                for row in con.execute("SELECT * FROM files").fetchall():
                    if Path(row['path']).is_relative_to(folder) and Path(row['path']) not in paths.values():
                        queue_vectors(con,[dict(row)])
                        con.execute("DELETE FROM files WHERE id=?",(row['id'],))
        cleanup = cleanup_document_vectors(db=db)
        if cleanup['pending']:
            print(f"Vector deletion pending: {cleanup.get('error','retry cleanup_document_vectors()')}",flush=True)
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
        docs = [dict(r) for r in con.execute("SELECT * FROM active_files ORDER BY company,source")
                if (not companies or r["company"] in companies) and (not requested or r["source"] in requested)]
        missing = (set(companies) - {r["company"] for r in docs}) | (set(requested) - {r["source"] for r in docs})
        if missing or not docs:
            raise LookupError(f"Not indexed for this selection: {missing}. Run injest_v3 first.")
        for doc in docs:
            review = con.execute('SELECT metadata,status FROM document_reviews WHERE path=? AND digest=?',(doc['path'],doc['digest'])).fetchone()
            if review and review['status'] != 'trusted':
                identity = json.loads(review['metadata'])
                doc.update(issuer=identity.get('issuer',''), reporting_period=identity.get('reporting_period',''),
                           verified_document_type=identity.get('document_type','document'))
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
                    if "verified_document_type" in doc:
                        data['document_type'] = doc['verified_document_type']
                        data['reporting_period'] = doc['reporting_period']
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
