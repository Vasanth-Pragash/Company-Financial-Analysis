# Copyright (c) 2026 Vasanth Pragash
"""Document lifecycle, independent of extraction and vector storage.

A review describes one source path and its current SHA-256 edition; no company
master is maintained. Excluded documents cannot reappear on a normal refresh.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from contextlib import closing

from .document_validation import VALIDATION_REVISION, assess_document, classify, incoming_company
from .store import DATABASE, ROOT, SUPPORTED, connect, digest

ACTIVE = {'verified', 'correctable', 'approved', 'trusted'}
BLOCKED = {'excluded', 'deleted'}


def outdated_automatic_hold(review):
    """Retry old identity decisions once; do not undo analyst decisions."""
    return (review is not None and review['status'] in {'uncertain','conflict'} and
            review['metadata'].get('validation_revision') != VALIDATION_REVISION)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def review_row(con, path):
    row = con.execute('SELECT * FROM document_reviews WHERE path=?',(str(Path(path).resolve()),)).fetchone()
    return decode(row) if row else None


def decode(row):
    result = dict(row)
    result['metadata'] = json.loads(result['metadata'])
    return result


def event(con, doc_id, action, details):
    con.execute('INSERT INTO document_events(document_id,action,details,created) VALUES(?,?,?,?)',
                (doc_id,action,json.dumps(details,ensure_ascii=False),now()))


def save_review(con, path, checksum, company, source, fiscal_end, metadata, *, assigned=None, action='validate'):
    path = str(Path(path).resolve())
    previous = review_row(con,path)
    con.execute('''INSERT INTO document_reviews(path,digest,expected_company,assigned_company,source,fiscal_end,status,metadata,updated)
        VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET digest=excluded.digest,
        expected_company=excluded.expected_company,assigned_company=excluded.assigned_company,
        source=excluded.source,fiscal_end=excluded.fiscal_end,status=excluded.status,metadata=excluded.metadata,updated=excluded.updated''',
        (path,checksum,company,assigned or company,source,fiscal_end,metadata['status'],json.dumps(metadata,ensure_ascii=False),now()))
    row = review_row(con,path)
    details = {'status':row['status'],'company':row['assigned_company'],'digest':checksum,'issues':metadata.get('issues',[])}
    if previous:
        changes = []
        for label, old, new in (
            ('Company',previous['assigned_company'],row['assigned_company']),
            ('Document type',previous['metadata'].get('document_type'),metadata.get('document_type')),
            ('Reporting period',previous['metadata'].get('reporting_period'),metadata.get('reporting_period')),
            ('Fiscal year-end month',previous['fiscal_end'],row['fiscal_end']),
        ):
            if old != new and (old or new):
                changes.append(f'{label}: {old or "unconfirmed"} → {new or "unconfirmed"}')
        if previous['digest'] != checksum:
            changes.append('Source file contents changed')
        details.update(previous_status=previous['status'],changes=changes)
    event(con,row['id'],action,details)
    return row


def validate_source(con, path, checksum, company, source, fiscal_end, *, model=None, ocr=True, refresh=False, trusted=False, revalidate=False):
    old = review_row(con,path)
    # Explicit exclusion/deletion persists even if a file at the path is replaced.
    if not revalidate and old and (old['status'] in BLOCKED or old['status']=='possible_duplicate' and old['digest']==checksum):
        return old
    cached = (old and old['digest']==checksum and old['expected_company']==company
              and old['fiscal_end']==fiscal_end and old['status'] not in {'missing','error'}
              and not outdated_automatic_hold(old) and not revalidate
              and (not refresh or old['status'] in {'verified','correctable','approved'})
              and (old['status']!='trusted' or trusted))
    # Explicit single-file re-ingestion rechecks automatic decisions, but a
    # manually approved, unchanged edition remains the analyst's decision.
    approved = (old and old['digest']==checksum and
                (old['status']=='approved' or revalidate and old['status']=='excluded' and old['metadata'].get('status')=='approved'))
    if approved:
        cached = True
    assigned = old['assigned_company'] if cached else company
    end = old['fiscal_end'] if cached else fiscal_end
    if cached:
        metadata=dict(old['metadata'],status='approved' if approved else old['status'])
    elif trusted:
        metadata=dict(status='trusted',issuer='',document_type='',reporting_period='',issues=['Caller explicitly bypassed identity validation'],evidence='')
    else:
        destination=incoming_company(path) if company.casefold()=='incoming' else None
        if destination:
            assigned=destination
        metadata=assess_document(path,assigned,source,end,model=model,ocr=ocr)
        if company.casefold()=='incoming' and not destination:
            metadata['status']='uncertain'
            metadata['issues'].append('Incoming document: select the issuing company before ingestion')
    if not trusted and metadata['status'] in ACTIVE:
        other = con.execute('SELECT path,company,source FROM active_files WHERE digest=? AND path<>? LIMIT 1',(checksum,str(Path(path).resolve()))).fetchone()
        if not other:
            pending=con.execute("SELECT path,assigned_company AS company,source FROM document_reviews WHERE digest=? AND path<>? AND status IN ('verified','correctable','approved') ORDER BY id",(checksum,str(Path(path).resolve()))).fetchall()
            other=next((r for r in pending if Path(r['path']).is_file() and digest(Path(r['path']))==checksum),None)
        if other:
            metadata.update(status='duplicate',duplicate_of=dict(other))
            metadata['issues'] = [*metadata.get('issues',[]),f'Identical bytes already indexed as {other["company"]} / {other["source"]}']
    if cached and old['status']==metadata['status']:
        return old
    with con:
        row = save_review(con,path,checksum,company,source,end,metadata,assigned=assigned)
        # A preliminary scan may also validate a previously indexed file. Make
        # its native facts safe immediately, not only after a subsequent ingest.
        if metadata['status'] in ACTIVE-{'trusted'}:
            from .document_validation import title_kind,title_period
            for f in indexed_rows(con,path):
                if f['digest']==checksum and f['company']==assigned and f['fiscal_end']==end:
                    prior_type = (old or {}).get('metadata',{}).get('document_type') or title_kind(source) or 'document'
                    prior_period = (old or {}).get('metadata',{}).get('reporting_period') or title_period(source,prior_type,end)
                    changed=prior_type!=metadata['document_type'] or prior_period!=metadata['reporting_period']
                    if changed:
                        update_native_metadata(con,f,metadata,invalidate=True)
        return row


def native_text_fingerprint(con, file_id):
    """Ignore whitespace/case changes; compare whole cached text, not just covers."""
    import hashlib
    import re
    hasher=hashlib.sha256()
    length=0
    for row in con.execute('SELECT body FROM pages WHERE file_id=? ORDER BY page',(file_id,)):
        normalized=re.sub(r'\s+',' ',row[0]).strip().casefold()
        if normalized:
            hasher.update(normalized.encode('utf-8')+b' ')
            length+=len(normalized)
    return hasher.hexdigest() if length>=1000 else ''


def check_text_duplicate(con, review):
    """Flag distinct files with identical substantial text before model enrichment.

    Different bytes can encode different image/chart data. Never automatically
    delete or merge these reports, even when all selectable text matches.
    """
    metadata=review['metadata']
    if review['status']=='approved' or not metadata.get('reporting_period') or metadata.get('document_type') in ('document','',None):
        return review
    current=con.execute('SELECT id FROM active_files WHERE path=? AND digest=?',(review['path'],review['digest'])).fetchone()
    if not current:
        return review
    candidates=con.execute("""SELECT f.id,f.path,f.company,f.source,r.metadata FROM active_files f
        JOIN document_reviews r ON r.path=f.path WHERE f.company=? AND f.path<>? AND f.digest<>?
        AND json_extract(r.metadata,'$.document_type')=? AND json_extract(r.metadata,'$.reporting_period')=?""",
        (review['assigned_company'],review['path'],review['digest'],metadata['document_type'],metadata['reporting_period'])).fetchall()
    if not candidates:
        return review
    fingerprint=native_text_fingerprint(con,current['id'])
    if not fingerprint:
        return review
    for other in candidates:
        prior=json.loads(other['metadata'])
        if prior.get('accepted_text_duplicate') and prior.get('duplicate_of',{}).get('path')==review['path']:
            continue
        if native_text_fingerprint(con,other['id'])==fingerprint:
            details=dict(metadata,status='possible_duplicate',duplicate_of={k:other[k] for k in ('path','company','source')},issues=[*metadata.get('issues',[]),
                'Identical normalized native text but different file bytes; images/tables may differ. Review before using both editions.'])
            with con:
                return save_review(con,review['path'],review['digest'],review['expected_company'],review['source'],review['fiscal_end'],details,assigned=review['assigned_company'],action='text_duplicate')
    return review


def indexed_rows(con, path):
    return [dict(r) for r in con.execute('SELECT * FROM files WHERE path=?',(str(Path(path).resolve()),))]


def queue_vectors(con, rows):
    for row in rows:
        con.execute('INSERT OR IGNORE INTO document_vector_cleanup(company,source,digest) VALUES(?,?,?)',
                    (row['company'],row['source'],row['digest']))


def cleanup_document_vectors(*, db=DATABASE):
    """Remove every matching Chroma record in every model collection. Retain failed jobs."""
    from .vector_index import chroma_path
    with closing(connect(db)) as con:
        jobs = [dict(r) for r in con.execute('SELECT * FROM document_vector_cleanup')]
        if not jobs:
            return {'cleaned':0,'pending':0}
        path = chroma_path(db)
        client = None
        try:
            if (path/'chroma.sqlite3').is_file():
                import chromadb
                from chromadb.config import Settings
                client = chromadb.PersistentClient(path=str(path),settings=Settings(anonymized_telemetry=False))
                collections = [client.get_collection(c if isinstance(c,str) else c.name,embedding_function=None) for c in client.list_collections()]
            else:
                collections = []
            cleaned = 0
            for job in jobs:
                # A later restore/reingest could have made this edition indexed
                # again. Protect even a held file's retained native/vector cache.
                keys = ('company','source') if job['digest']=='*' else ('company','source','digest')
                values=tuple(job[k] for k in keys)
                if not con.execute('SELECT 1 FROM files WHERE '+' AND '.join(k+'=?' for k in keys),values).fetchone():
                    where = {'$and':[{k if k!='digest' else 'source_digest':{'$eq':job[k]}} for k in keys]}
                    for collection in collections:
                        collection.delete(where=where)
                with con:
                    con.execute('DELETE FROM document_vector_cleanup WHERE company=? AND source=? AND digest=?',tuple(job[k] for k in ('company','source','digest')))
                cleaned += 1
            return {'cleaned':cleaned,'pending':0}
        except Exception as error:
            return {'cleaned':0,'pending':con.execute('SELECT count(*) FROM document_vector_cleanup').fetchone()[0], 'error':str(error)}
        finally:
            if client is not None:
                client.close()


def document_updates(doc, history):
    """Explain current attribution corrections and the most recent real change.

    A routine scan of an unchanged file is not a correction. Older audit
    records also contain enough information to identify a recovered hold.
    """
    from .document_validation import title_kind, title_period
    metadata = doc['metadata']
    changes = []
    if doc['status'] not in BLOCKED:
        if doc['expected_company'] != doc['assigned_company']:
            changes.append(f"Company: {doc['expected_company']} → {doc['assigned_company']}")
        kind = title_kind(doc['source'])
        stated = title_period(doc['source'],kind,doc['fiscal_end'])
        actual_kind, actual_period = metadata.get('document_type'), metadata.get('reporting_period')
        if kind and actual_kind and actual_kind!='document' and kind!=actual_kind:
            changes.append(f'Document type: {kind} → {actual_kind}')
        if stated and actual_period and stated!=actual_period:
            changes.append(f'Reporting period: {stated} → {actual_period}')
    last_review_changes, transition, previous_status, last_ingestion = [], None, None, None
    for item in history:
        data = json.loads(item['details'])
        action = item['action']
        status = data.get('status') or {'exclude':'excluded','delete':'deleted'}.get(action)
        prior = data.get('previous_status') or previous_status
        if status and prior and status!=prior:
            transition = (prior,status)
        if status:
            previous_status = status
        if data.get('changes'):
            last_review_changes = data['changes']
        if action in {'native_indexed','reingest','reingest_failed'}:
            last_ingestion = dict(action=action,created=item['created'],summary=data.get('summary',{}))
    if doc['status'] not in BLOCKED:
        changes.extend(last_review_changes)
        if transition and transition[1]==doc['status']:
            changes.append(f'Validation: {transition[0]} → {transition[1]}')
    return list(dict.fromkeys(changes)), last_ingestion


def list_documents(company=None, *, db=DATABASE):
    """Include registered and legacy files with concise, source-backed changes."""
    with closing(connect(db)) as con:
        from collections import defaultdict
        histories = defaultdict(list)
        for item in con.execute('SELECT document_id,action,details,created FROM document_events ORDER BY id'):
            histories[item['document_id']].append(dict(item))
        page_counts = {r['path']:r['pages'] for r in con.execute('SELECT f.path,count(p.id) AS pages FROM files f LEFT JOIN pages p ON p.file_id=f.id GROUP BY f.path')}
        pending = {(r['company'],r['source']) for r in con.execute('SELECT company,source FROM document_vector_cleanup')}
        rows = []
        for row in con.execute('SELECT * FROM document_reviews ORDER BY assigned_company,source'):
            doc = decode(row)
            doc['indexed'] = bool(con.execute('SELECT 1 FROM active_files WHERE path=? AND digest=?',(doc['path'],doc['digest'])).fetchone())
            doc['pages'] = page_counts.get(doc['path'],0)
            attributed = {doc['assigned_company']}
            attributed.update(json.loads(item['details']).get('company') for item in histories[doc['id']])
            doc['cleanup_pending'] = any((company,doc['source']) in pending for company in attributed)
            doc['changes'],doc['last_ingestion'] = document_updates(doc,histories[doc['id']])
            rows.append(doc)
        for row in con.execute('SELECT * FROM files WHERE path NOT IN (SELECT path FROM document_reviews) ORDER BY company,source'):
            doc = dict(row)
            doc.update(legacy_file_id=doc['id'],id=None,expected_company=doc['company'],assigned_company=doc['company'],status='legacy',indexed=True,metadata={},
                       pages=page_counts.get(doc['path'],0),changes=[],last_ingestion=None,cleanup_pending=(doc['company'],doc['source']) in pending)
            rows.append(doc)
        return sorted((r for r in rows if company is None or company in (r['assigned_company'],r['expected_company'])),
                      key=lambda row:(row['assigned_company'],row['source']))


def update_native_metadata(con, file_row, metadata, *, invalidate=False):
    """Preserve raw pages/layout. Rebuild filename-derived transcript facts only."""
    from .document_validation import verified_transcript_facts
    for page in con.execute('SELECT p.id,p.body,p.facts,a.metadata FROM pages p JOIN artifacts a ON a.page_id=p.id WHERE p.file_id=?',(file_row['id'],)).fetchall():
        info = json.loads(page['metadata'])
        info['document_type'] = metadata.get('document_type') or 'document'
        info['reporting_period'] = metadata.get('reporting_period','')
        facts = [f for f in json.loads(page['facts']) if f.get('status')!='transcript review']
        if info['document_type']=='transcript' and info['reporting_period']:
            facts.extend(verified_transcript_facts(info['reporting_period'],page['body'],file_row['fiscal_end']))
        con.execute('UPDATE pages SET facts=? WHERE id=?',(json.dumps(facts,ensure_ascii=False),page['id']))
        con.execute('UPDATE artifacts SET metadata=? WHERE page_id=?',(json.dumps(info,ensure_ascii=False),page['id']))
        if invalidate:
            # Company/type/period-dependent generative readings must not survive a correction.
            for table in ('semantic_pages','selective_pages','vectors'):
                con.execute(f'DELETE FROM {table} WHERE page_id=?',(page['id'],))
            con.execute("UPDATE artifacts SET markdown='',vision_model='',vision_status='',vision_facts='[]' WHERE page_id=?",(page['id'],))


def audit_documents(company=None, *, db=DATABASE, apply=False):
    """Audit cached pages and retry unresolved identity from the original.

    No model calls; bounded cover OCR only when needed. Preview by default.
    """
    output = []
    with closing(connect(db)) as con:
        files = [dict(r) for r in con.execute('SELECT * FROM files ORDER BY company,source') if company is None or r['company']==company]
        for f in files:
            existing = review_row(con,f['path'])
            if existing and existing['status'] not in {'trusted'}:
                metadata=dict(existing['metadata'],status=existing['status'])
                if existing['status'] not in BLOCKED:
                    try:
                        intact=Path(f['path']).is_file() and digest(Path(f['path']))==f['digest']
                    except OSError:
                        intact=False
                    if not intact:
                        metadata.update(status='missing' if not Path(f['path']).is_file() else 'uncertain')
                        metadata['issues']=[*metadata.get('issues',[]),'Original missing or modified; re-ingest the current edition']
                        if apply:
                            with con:
                                save_review(con,f['path'],f['digest'],existing['expected_company'],existing['source'],existing['fiscal_end'],metadata,assigned=existing['assigned_company'],action='audit')
                    elif outdated_automatic_hold(existing):
                        # A previous classifier may have hidden an otherwise
                        # intact document. Recheck content, not its filename.
                        if apply:
                            updated=validate_source(con,f['path'],f['digest'],existing['expected_company'],existing['source'],existing['fiscal_end'])
                            metadata=dict(updated['metadata'],status=updated['status'])
                        else:
                            expected=existing['expected_company']
                            assigned=incoming_company(f['path']) if expected.casefold()=='incoming' else expected
                            if assigned:
                                metadata=assess_document(f['path'],assigned,existing['source'],existing['fiscal_end'])
                output.append(dict(company=f['company'],source=f['source'],path=f['path'],**metadata))
                continue
            samples = [r[0] for r in con.execute('SELECT body FROM pages WHERE file_id=? ORDER BY page LIMIT 8',(f['id'],))]
            metadata = classify(samples[:3],f['company'],f['source'],f['fiscal_end'])
            if metadata['status'] not in ACTIVE or metadata['document_type']=='document' or not metadata['reporting_period']:
                metadata = classify(samples,f['company'],f['source'],f['fiscal_end'])
            try:
                intact=Path(f['path']).is_file() and digest(Path(f['path']))==f['digest']
            except OSError:
                intact=False
            if not intact:
                metadata['status']='uncertain'
                metadata['issues'].append('Original missing or modified; re-ingest the current edition')
            elif metadata['status'] not in ACTIVE or metadata['document_type']=='document' or not metadata['reporting_period']:
                # Cached pages may be from a scan or image-heavy cover; the
                # same original-document fallback is used by normal ingestion.
                metadata=assess_document(f['path'],f['company'],f['source'],f['fiscal_end'])
            other = con.execute('SELECT company,source,path FROM active_files WHERE digest=? AND id<? ORDER BY id LIMIT 1',(f['digest'],f['id'])).fetchone()
            if other and metadata['status'] in ACTIVE:
                metadata.update(status='duplicate',duplicate_of=dict(other))
                metadata['issues'].append('Identical bytes already indexed elsewhere')
            output.append(dict(company=f['company'],source=f['source'],path=f['path'],**metadata))
            if apply:
                with con:
                    save_review(con,f['path'],f['digest'],f['company'],f['source'],f['fiscal_end'],metadata,action='audit')
                    if metadata['status'] in ACTIVE:
                        from .document_validation import title_kind,title_period
                        old_kind=title_kind(f['source']) or 'document'
                        old_period=title_period(f['source'],old_kind,f['fiscal_end'])
                        changed=(old_kind!=metadata['document_type'] or old_period!=metadata['reporting_period'])
                        if changed:
                            update_native_metadata(con,f,metadata,invalidate=True)
        return output


def validate_documents(company=None, *, db=DATABASE, root=ROOT, model=None, ocr=True, refresh=False):
    """Scan configured source folders, recording new and conflicting files without indexing."""
    folders = sorted(Path(root).glob('*_documents')) if company is None else [Path(root)/f'{company}_documents']
    with closing(connect(db)) as con:
        for folder in folders:
            if not folder.is_dir():
                continue
            expected = folder.name[:-10]
            for path in sorted(folder.rglob('*')):
                if path.is_file() and not path.name.startswith('~$') and path.suffix.lower() in SUPPORTED|{'.ppt'}:
                    previous=review_row(con,path)
                    legacy=con.execute('SELECT fiscal_end FROM files WHERE path=? LIMIT 1',(str(path.resolve()),)).fetchone()
                    end=previous['fiscal_end'] if previous else legacy['fiscal_end'] if legacy else 3
                    try:
                        validate_source(con,path,digest(path),expected,path.relative_to(folder).as_posix(),end,model=model,ocr=ocr,refresh=refresh)
                    except OSError as error:
                        if previous and previous['status'] in BLOCKED:
                            continue
                        metadata=dict(status='error',issues=[f'Source could not be read: {error}'])
                        with con:
                            save_review(con,path,previous['digest'] if previous else '',expected,path.relative_to(folder).as_posix(),end,metadata,action='read_error')
        for f in con.execute('SELECT * FROM files').fetchall():
            path=Path(f['path'])
            previous=review_row(con,path)
            expected=previous['expected_company'] if previous else f['company']
            if (company is None or company==expected) and path.is_relative_to(Path(root).resolve()) and not path.is_file() and (not previous or previous['status'] not in BLOCKED):
                metadata=dict(previous['metadata'] if previous else {},status='missing',issues=['Original document is missing; restore or delete indexed evidence.'])
                with con:
                    save_review(con,path,f['digest'],expected,f['source'],f['fiscal_end'],metadata,assigned=f['company'],action='missing')
    return list_documents(company,db=db)


def get_document(con, document_id):
    row = con.execute('SELECT * FROM document_reviews WHERE id=?',(document_id,)).fetchone()
    if not row:
        raise LookupError('Document not found. Run a validation or apply the legacy audit first.')
    return decode(row)


def selected_document(con, document_id=None, *, legacy_file_id=None, expected_path=None, expected_digest=None):
    """Resolve a server-owned review or exact legacy file; never accept a path to ingest."""
    if type(document_id) is int and document_id > 0 and legacy_file_id is None:
        row = get_document(con,document_id)
    elif document_id is None and type(legacy_file_id) is int and legacy_file_id > 0:
        file = con.execute('SELECT * FROM files WHERE id=? AND path NOT IN (SELECT path FROM document_reviews)',(legacy_file_id,)).fetchone()
        # SQLite file IDs can be reused after deletion. Require both identity
        # checks before acting on a legacy selection from a browser.
        if not file or expected_path!=file['path'] or expected_digest!=file['digest']:
            raise ValueError('The selected file has changed. Refresh the document list.')
        row = dict(file)
        row.update(id=None,expected_company=row['company'],assigned_company=row['company'],status='legacy',metadata={})
    else:
        raise ValueError('Select one document first.')
    if (expected_path is not None and expected_path!=row['path'] or
            expected_digest is not None and expected_digest!=row['digest']):
        raise ValueError('The selected document has changed. Refresh the document list.')
    return row


def document_history(document_id, *, db=DATABASE):
    with closing(connect(db)) as con:
        get_document(con,document_id)
        return [dict(r) for r in con.execute('SELECT action,details,created FROM document_events WHERE document_id=? ORDER BY id DESC',(document_id,))]


def exclude_document(document_id=None, *, db=DATABASE, legacy_file_id=None, expected_path=None, expected_digest=None):
    """Disable retrieval without removing the selected file's cached evidence."""
    with closing(connect(db)) as con, con:
        row=selected_document(con,document_id,legacy_file_id=legacy_file_id,
                              expected_path=expected_path,expected_digest=expected_digest)
        if row['id'] is None:
            # Legacy indexed files need a review record to persist the exclusion.
            row=save_review(con,row['path'],row['digest'],row['expected_company'],row['source'],row['fiscal_end'],
                            {'status':'trusted','issues':[]},action='legacy_exclude')
        document_id=row['id']
        if row['status']=='deleted':
            raise ValueError('Deleted documents must be restored and revalidated first.')
        if row['status']=='excluded':
            return {'status':'excluded'}
        con.execute("UPDATE document_reviews SET status='excluded',updated=? WHERE id=?",(now(),document_id))
        event(con,document_id,'exclude',{'previous_status':row['status']})
    return {'status':'excluded'}


def delete_document(document_id=None, *, db=DATABASE, legacy_file_id=None, expected_path=None, expected_digest=None):
    """Purge indexed evidence; keep original file and a tombstone to block re-import."""
    with closing(connect(db)) as con, con:
        row=selected_document(con,document_id,legacy_file_id=legacy_file_id,expected_path=expected_path,expected_digest=expected_digest)
        if row['id'] is None:
            # Register a tombstone for an old index entry within this same
            # transaction. No corpus-wide audit is necessary to delete it.
            row=save_review(con,row['path'],row['digest'],row['expected_company'],row['source'],row['fiscal_end'],
                            {'status':'trusted','issues':[]},action='legacy_delete')
        document_id=row['id']
        rows=indexed_rows(con,row['path'])
        # The file's owned index keys can be purged across all revisions.
        # For prior attributions or unindexed reviews, only remove known
        # editions and never erase another file with the same company/name.
        jobs=[dict(f,digest='*') for f in rows]
        editions={(row['assigned_company'],row['digest'])}
        for item in con.execute('SELECT details FROM document_events WHERE document_id=?',(document_id,)):
            details=json.loads(item[0])
            if details.get('company') and details.get('digest'):
                editions.add((details['company'],details['digest']))
        for company,checksum in editions:
            if not checksum or any(f['company']==company and f['source']==row['source'] for f in rows):
                continue
            if not con.execute('SELECT 1 FROM files WHERE company=? AND source=? AND path<>?',(company,row['source'],row['path'])).fetchone():
                jobs.append({'company':company,'source':row['source'],'digest':checksum})
        queue_vectors(con,jobs)
        con.execute('DELETE FROM files WHERE path=?',(row['path'],))
        con.execute("UPDATE document_reviews SET status='deleted',metadata=?,updated=? WHERE id=?",(json.dumps({'status':'deleted','issues':['Indexed evidence removed. Original file retained.']}),now(),document_id))
        event(con,document_id,'delete',{'indexed_files_removed':len(rows)})
    return {'status':'deleted',**cleanup_document_vectors(db=db)}


def reingest_document(document_id=None, *, db=DATABASE, legacy_file_id=None, expected_path=None, expected_digest=None, **ingestion_options):
    """Revalidate and rebuild just the selected original, including its embeddings.

    Use the normal pipeline (including its model preflight and duplicate
    controls). Identical vector revisions can be reused; changed evidence is
    embedded again. Explicit re-ingestion can reactivate a deleted or excluded
    source; unchanged excluded files can also be restored without re-ingestion.
    """
    from .pipeline import run_ingest
    with closing(connect(db)) as con:
        row=selected_document(con,document_id,legacy_file_id=legacy_file_id,expected_path=expected_path,expected_digest=expected_digest)
    path=Path(row['path'])
    source=PurePosixPath(row['source'])
    if source.is_absolute() or not source.parts or '..' in source.parts or len(source.parts)>len(path.parents):
        raise ValueError('Invalid stored source name.')
    folder=path.parents[len(source.parts)-1]
    if (folder.joinpath(*source.parts).resolve()!=path or path.resolve()!=path or not path.is_file()):
        raise FileNotFoundError('The original file is missing or has moved.')
    if row['status']=='deleted':
        # Complete a previous deletion before reactivating its edition, which
        # would otherwise make the old vector cleanup job skip active data.
        cleanup_document_vectors(db=db)
        with closing(connect(db)) as con:
            if con.execute('SELECT 1 FROM document_vector_cleanup WHERE company=? AND source=?',
                           (row['assigned_company'],row['source'])).fetchone():
                raise RuntimeError('Previous embedding deletion is still pending. Retry deleting the selected file.')
    # Do not allow callers to substitute a folder, file filter or unsafe
    # trusted mode for the stored document selection.
    options={**ingestion_options,'db':db,'folder':folder,'files':[row['source']],
             'fiscal_end':row['fiscal_end'],'force':True,'refresh_enrichment':True,
             'validate_identity':True,'revalidate_identity':True,'page_numbers':None}
    try:
        summary=run_ingest(row['expected_company'],**options)
    except Exception as error:
        # Native extraction may already have succeeded before enrichment or
        # embedding failed. Keep the actual checkpoint and record the failure.
        with closing(connect(db)) as con,con:
            current=review_row(con,path)
            if current:
                event(con,current['id'],'reingest_failed',{'status':current['status'],'summary':str(error)[:500]})
        raise
    with closing(connect(db)) as con,con:
        current=review_row(con,path)
        if current:
            indexed=bool(con.execute('SELECT 1 FROM active_files WHERE path=? AND digest=?',(current['path'],current['digest'])).fetchone())
            event(con,current['id'],'reingest',{'status':current['status'],'previous_status':row['status'],
                                               'summary':summary,'digest':current['digest']})
            return {'status':current['status'],'indexed':indexed,'summary':summary,'issues':current['metadata'].get('issues',[])}
    raise RuntimeError('Ingestion did not record a review for the selected file.')


def restore_document(document_id=None, *, db=DATABASE, legacy_file_id=None, expected_path=None, expected_digest=None):
    """Restore an unchanged reviewed edition; revalidate changed/deleted originals."""
    with closing(connect(db)) as con:
        row=selected_document(con,document_id,legacy_file_id=legacy_file_id,
                              expected_path=expected_path,expected_digest=expected_digest)
        if row['status'] not in BLOCKED:
            raise ValueError('Only an excluded or deleted document can be restored.')
        path=Path(row['path'])
        checksum=digest(path)
        assigned=row['expected_company']
        prior=row['metadata']
        if row['status']=='excluded' and row['digest']==checksum and prior.get('status') in ACTIVE:
            assigned=row['assigned_company']
            metadata=dict(prior)
        else:
            destination=incoming_company(path) if assigned.casefold()=='incoming' else None
            assigned=destination or assigned
            metadata=assess_document(path,assigned,row['source'],row['fiscal_end'])
        duplicate=con.execute('SELECT company,source FROM active_files WHERE digest=? AND path<>?',(checksum,row['path'])).fetchone()
        if duplicate and metadata['status'] in ACTIVE:
            metadata.update(status='duplicate',duplicate_of=dict(duplicate))
            metadata['issues'].append('Identical edition already indexed elsewhere')
        with con:
            result=save_review(con,path,checksum,row['expected_company'],row['source'],row['fiscal_end'],metadata,assigned=assigned,action='restore')
        return check_text_duplicate(con,result) if result['status'] in ACTIVE else result


def approve_document(document_id, *, company=None, reporting_period=None, document_type=None, fiscal_end=None, db=DATABASE, expected_path=None, expected_digest=None):
    """Explicit review of the exact edition. Never silently resolve a changed file."""
    from .periods import period
    from .document_validation import reporting_period_end
    with closing(connect(db)) as con:
        row=selected_document(con,document_id,expected_path=expected_path,expected_digest=expected_digest)
        if row['status'] in BLOCKED:
            raise ValueError('Restore this document before approving it.')
        path=Path(row['path'])
        if digest(path)!=row['digest']:
            raise ValueError('File changed after validation. Scan it again before approving.')
        target=(company or row['assigned_company']).strip()
        if not target or target.casefold()=="incoming" or len(target)>100 or any(ch in target for ch in '\\/:\n\r'):
            raise ValueError('Enter a valid company identifier.')
        end=row['fiscal_end'] if fiscal_end is None else int(fiscal_end)
        if end not in range(1,13):
            raise ValueError('Fiscal year-end must be a month from 1 to 12.')
        metadata=dict(row['metadata'],status='approved')
        if row['status']=='possible_duplicate':
            metadata['accepted_text_duplicate']=True
        if document_type is not None:
            if document_type not in ('annual report','presentation','transcript','results','document'):
                raise ValueError('Unknown document type.')
            metadata['document_type']=document_type
        if reporting_period is not None:
            parsed=period(reporting_period,fiscal_end=end) if reporting_period else ''
            if reporting_period and not parsed:
                raise ValueError('Use a fiscal period such as FY2025 or Q1 FY2026.')
            metadata['reporting_period']=parsed
        metadata['reporting_period_end']=reporting_period_end(metadata.get('reporting_period',''),end)
        with con:
            conflict=con.execute('SELECT path FROM files WHERE company=? AND source=? AND path<>?',(target,row['source'],row['path'])).fetchone()
            if conflict:
                raise ValueError('Target company already has a document with this filename. Rename the original and validate it again.')
            duplicate=con.execute('SELECT path FROM active_files WHERE digest=? AND path<>?',(row['digest'],row['path'])).fetchone()
            if duplicate:
                raise ValueError('Identical bytes already indexed. Exclude the other copy first.')
            for f in indexed_rows(con,row['path']):
                if f['digest']==row['digest'] and f['fiscal_end']==end:
                    changed=f['company']!=target or any(metadata.get(k)!=row['metadata'].get(k) for k in ('document_type','reporting_period')) or row['status'] not in ACTIVE
                    if changed:
                        queue_vectors(con,[dict(f,digest='*') if f['company']!=target else f])
                    con.execute('UPDATE files SET company=? WHERE id=?',(target,f['id']))
                    if changed:
                        update_native_metadata(con,f,metadata,invalidate=True)
                else:
                    queue_vectors(con,[f])
                    con.execute('DELETE FROM files WHERE id=?',(f['id'],))
            reviewed=save_review(con,path,row['digest'],row['expected_company'],row['source'],end,metadata,assigned=target,action='approve')
        return {**reviewed, "vector_cleanup":cleanup_document_vectors(db=db)}


def reclassify_document(document_id, new_company, **options):
    return approve_document(document_id,company=new_company,**options)
