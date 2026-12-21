# Copyright (c) 2026 Vasanth Pragash
"""Registry-free validation and lifecycle tests on isolated local indexes."""
import json
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from rag_v3 import (ingest, pages, run_ingest, list_documents, validate_documents,
                    audit_documents, approve_document, reclassify_document,
                    exclude_document, restore_document, delete_document, reingest_document, document_history)
from rag_v3.document_validation import classify, assess_document
from rag_v3.query_plan import catalog, document_periods, file_type
from rag_v3.store import connect
from rag_v3.search import chunk_groups, flat
from rag_v3.vector_index import open_index
from rag_web.app import make_app
from rag_web.presentation import stale_sources


class DocumentTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.folder=self.root/'ALPHABETA_documents'
        self.folder.mkdir()
        self.db=self.root/'index.sqlite'

    def write(self,name,body):
        path=self.folder/name
        path.write_text(body,encoding='utf-8')
        return path

    def scan(self):
        return validate_documents(db=self.db,root=self.root,ocr=False)

    def ingest(self):
        return ingest('ALPHABETA',folder=self.folder,db=self.db,validation_ocr=False)

    def test_filename_period_and_type_are_not_authority(self):
        self.write('Other Name Annual Report Q1 FY25.txt','Alpha Beta Limited\nQ2 FY2025 Earnings Call Transcript\nNIM was 4.8%')
        self.ingest()
        row=list_documents(db=self.db)[0]
        self.assertEqual(row['status'],'correctable')
        page=next(pages('ALPHABETA',db=self.db))
        self.assertEqual(file_type(page),'transcript')
        self.assertEqual(document_periods(page),['Q2 FY2025'])
        self.assertNotIn('Other Name',catalog(self.db)['ALPHABETA']['aliases'])
        self.assertTrue(all(f['period']=='Q2 FY2025' for f in json.loads(page['native_facts'])))

    def test_conflict_and_unknown_are_held_until_manual_review(self):
        wrong=self.write('Alpha Beta Annual Report FY2025.txt','Gamma Delta Limited\nAnnual Report FY2025\nRevenue 20')
        unknown=self.write('mystery.txt','Revenue data with no issuer')
        self.assertEqual(self.ingest(),[])
        records={d['source']:d for d in list_documents(db=self.db)}
        self.assertEqual(records[wrong.name]['status'],'conflict')
        self.assertEqual(records[unknown.name]['status'],'uncertain')
        with self.assertRaises(LookupError):list(pages('ALPHABETA',db=self.db))
        approve_document(records[wrong.name]['id'],company='GAMMADELTA',db=self.db)
        routes=[]
        ingest('ALPHABETA',folder=self.folder,db=self.db,validation_ocr=False,routes=routes)
        self.assertEqual(routes[0][0],'GAMMADELTA')
        self.assertEqual(Path(next(pages('GAMMADELTA',db=self.db))['path']).resolve(),wrong.resolve())
        self.assertTrue(wrong.exists())

    def test_duplicate_scan_and_explicit_exclusion_survive_refresh(self):
        a=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        shutil.copyfile(a,self.folder/'B.txt')
        rows=self.scan()
        self.assertEqual({d['status'] for d in rows},{'verified','duplicate'})
        self.ingest()
        good=next(d for d in list_documents(db=self.db) if d['indexed'])
        exclude_document(good['id'],db=self.db)
        self.ingest()
        with self.assertRaises(LookupError):list(pages('ALPHABETA',db=self.db))
        restore_document(good['id'],db=self.db)
        self.assertEqual(next(pages('ALPHABETA',db=self.db))['source'],a.name)
        self.assertIn('exclude',[x['action'] for x in document_history(good['id'],db=self.db)])

    def test_exclusion_filters_retrieval_and_reuses_cached_embeddings_on_restore(self):
        from rag_v3 import inspect_retrieval
        from test import model_response, planned_call
        from rag_v3.search import indexed
        target=self.write('Annual Report FY2025.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        sibling=self.write('Annual Report FY2024.txt','Alpha Beta Limited\nAnnual Report FY2024\nRevenue 10')
        self.ingest()
        all_pages=list(pages('ALPHABETA',db=self.db))
        records=flat(chunk_groups(all_pages))
        for backend in ('chroma','sqlite'):
            with open_index(self.db,'test-model',backend,create=True) as index:
                index.put(records,np.tile([[1.,0.]],(len(records),1)).astype(np.float32))
        doc=next(d for d in list_documents(db=self.db) if d['source']==target.name)
        exclude_document(doc['id'],db=self.db)
        self.assertEqual(self.ingest(),[(sibling.name,'cached')])
        active=list(pages('ALPHABETA',db=self.db))
        self.assertEqual([p['source'] for p in active],[sibling.name])
        with self.assertRaises(LookupError):
            list(pages('ALPHABETA',files=target.name,db=self.db))
        result=planned_call(inspect_retrieval,'Explain revenue for Alpha Beta Limited',model_response(['ALPHABETA'],research=['Explain revenue']),company='ALPHABETA',
                                 db=self.db,progress=lambda *_:None)
        self.assertEqual({p['source'] for selection in result['selections'] for p in selection['pages']},{sibling.name})
        for backend in ('chroma','sqlite'):
            with open_index(self.db,'test-model',backend) as index:
                # Only current active chunk IDs reach the vector search.
                scores=index.scores(flat(chunk_groups(active)),np.array([1.,0.],dtype=np.float32),10)
                self.assertEqual(set(scores),{p['page_id'] for p in active})
                self.assertEqual(index.present(records),{r.id for r in records})
        self.assertEqual(restore_document(doc['id'],db=self.db)['status'],'verified')
        restored=list(pages('ALPHABETA',db=self.db))
        self.assertEqual({p['page_id'] for p in restored},{p['page_id'] for p in all_pages})
        for backend in ('chroma','sqlite'):
            self.assertTrue(indexed(restored,self.db,'test-model',backend))

    def test_restore_does_not_expose_changed_or_wrong_issuer(self):
        target=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest()
        doc=list_documents(db=self.db)[0]
        exclude_document(doc['id'],db=self.db)
        target.write_text('Gamma Delta Limited\nAnnual Report FY2025\nRevenue 99',encoding='utf8')
        self.assertEqual(restore_document(doc['id'],db=self.db)['status'],'conflict')
        self.assertFalse(list_documents(db=self.db)[0]['indexed'])

    def test_resaved_text_duplicate_needs_review(self):
        content='Alpha Beta Limited\nAnnual Report FY2025\n'+('Operations discussed in the annual report. '*50)
        self.write('A.txt',content)
        self.write('B.txt',content.replace('Operations','OPERATIONS').replace('discussed','  discussed'))
        self.ingest()
        rows=list_documents(db=self.db)
        self.assertEqual({r['status'] for r in rows},{'verified','possible_duplicate'})
        self.assertEqual(len(list(pages('ALPHABETA',db=self.db))),1)
        held=next(r for r in rows if r['status']=='possible_duplicate')
        approve_document(held['id'],db=self.db)
        self.assertEqual(len(list(pages('ALPHABETA',db=self.db))),2)
        self.ingest()
        self.assertEqual(len(list(pages('ALPHABETA',db=self.db))),2)

    def test_reclassification_reuses_native_pages_and_flags_old_answers(self):
        p=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest()
        old=next(pages('ALPHABETA',db=self.db))
        doc=list_documents(db=self.db)[0]
        message={'created':'2000-01-01T00:00:00+00:00','payload':{'sources':[{'company':'ALPHABETA','file':p.name,'digest':old['digest']}]}}
        reclassify_document(doc['id'],'NEWCOMPANY',db=self.db)
        current=next(pages('NEWCOMPANY',db=self.db))
        self.assertEqual(old['page_id'],current['page_id'])
        self.assertEqual(old['body'],current['body'])
        self.assertTrue(stale_sources(message,self.db))
        self.ingest()  # Scanning the old folder cannot undo the reclassification.
        self.assertEqual(next(pages('NEWCOMPANY',db=self.db))['page_id'],old['page_id'])

    def test_delete_cascades_and_purges_chroma_for_all_model_collections(self):
        original=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest()
        docs=list(pages('ALPHABETA',db=self.db)); records=flat(chunk_groups(docs))
        for model in ['first-model','second-model']:
            with open_index(self.db,model,create=True) as index:
                index.put(records,np.tile([[1.,0.]],(len(records),1)))
                self.assertEqual(index.collection.count(),len(records))
        row=list_documents(db=self.db)[0]
        result=delete_document(row['id'],db=self.db)
        self.assertEqual(result['pending'],0,result)
        with closing(connect(self.db)) as con:
            for table in ('files','pages','artifacts','vectors'):
                self.assertEqual(con.execute(f'SELECT count(*) FROM {table}').fetchone()[0],0)
        for model in ['first-model','second-model']:
            with open_index(self.db,model) as index:self.assertEqual(index.collection.count(),0)
        self.assertTrue(original.exists())
        self.assertEqual(self.ingest(),[])
        self.assertEqual(list_documents(db=self.db)[0]['status'],'deleted')

    def test_delete_unindexed_name_collision_preserves_other_file_cache(self):
        original=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest()
        records=flat(chunk_groups(list(pages('ALPHABETA',db=self.db))))
        with open_index(self.db,'test-model',create=True) as index:
            index.put(records,np.tile([[1.,0.]],(len(records),1)))
            original_ids=set(index.collection.get()['ids'])
        other=self.root/'other'
        other.mkdir()
        collision=other/original.name
        collision.write_text('Alpha Beta Limited\nAnnual Report FY2026\nRevenue 30',encoding='utf8')
        ingest('ALPHABETA',folder=other,db=self.db,validation_ocr=False)
        docs={d['path']:d for d in list_documents(db=self.db)}
        self.assertFalse(docs[str(collision.resolve())]['indexed'])
        exclude_document(docs[str(original.resolve())]['id'],db=self.db)
        self.assertEqual(delete_document(docs[str(collision.resolve())]['id'],db=self.db)['pending'],0)
        with open_index(self.db,'test-model') as index:
            self.assertEqual(set(index.collection.get()['ids']),original_ids)
        restore_document(docs[str(original.resolve())]['id'],db=self.db)
        self.assertEqual(len(list(pages('ALPHABETA',db=self.db))),1)

    @patch('rag_v3.pipeline.client')
    @patch('rag_v3.search.client')
    def test_reingest_one_file_refreshes_vectors_and_reports_changes(self, search_client, pipeline_client):
        from rag_v3.search import embed, indexed
        api=search_client.return_value
        pipeline_client.return_value=api
        api.list.return_value={'models':[{'model':'test-embed','digest':'test-digest'}]}
        api.show.return_value={'modelinfo':{'test.context_length':8192}}
        api.embed.side_effect=lambda **kw:{'embeddings':[[1.,0.] for _ in kw['input']]}
        target=self.write('Annual Report FY2025.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        sibling=self.write('Annual Report FY2024.txt','Alpha Beta Limited\nAnnual Report FY2024\nRevenue 10')
        self.ingest()
        embed('ALPHABETA',db=self.db,model='test-embed')
        untouched=next(pages('ALPHABETA',files=sibling.name,db=self.db))
        doc=next(d for d in list_documents(db=self.db) if d['source']==target.name)
        target.write_text('Alpha Beta Limited\nAnnual Report FY2026\nRevenue 30',encoding='utf8')
        options=dict(db=self.db,semantic=False,vision='off',embed_model='test-embed',validation_ocr=False)
        result=reingest_document(doc['id'],**options)
        self.assertTrue(result['indexed'])
        self.assertEqual(result['summary']['files'],1)
        self.assertEqual(result['summary']['embedded_pages'],1)
        current=next(pages('ALPHABETA',files=target.name,db=self.db))
        self.assertIn('Revenue 30',current['body'])
        self.assertTrue(indexed([current],self.db,'test-embed'))
        same=next(pages('ALPHABETA',files=sibling.name,db=self.db))
        self.assertEqual((same['page_id'],same['digest'],same['body']),(untouched['page_id'],untouched['digest'],untouched['body']))
        self.assertTrue(indexed([same],self.db,'test-embed'))
        updated=next(d for d in list_documents(db=self.db) if d['source']==target.name)
        self.assertEqual(updated['status'],'correctable')
        self.assertIn('Reporting period: FY2025 → FY2026',updated['changes'])
        self.assertIn('Source file contents changed',updated['changes'])
        self.assertEqual(updated['last_ingestion']['action'],'reingest')
        self.assertEqual(updated['pages'],1)
        self.assertEqual(delete_document(doc['id'],db=self.db)['pending'],0)
        self.assertTrue(target.exists())
        with open_index(self.db,'test-embed') as index:
            self.assertFalse(index.collection.get(where={'source':target.name})['ids'])
            self.assertTrue(index.collection.get(where={'source':sibling.name})['ids'])
        self.assertEqual(self.ingest(),[(sibling.name,'cached')])
        self.assertTrue(reingest_document(doc['id'],**options)['indexed'])
        self.assertTrue(indexed(list(pages('ALPHABETA',files=target.name,db=self.db)),self.db,'test-embed'))

    def test_reingest_rechecks_identity_without_bypassing_a_conflict(self):
        target=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest()
        doc=list_documents(db=self.db)[0]
        target.write_text('Gamma Delta Limited\nAnnual Report FY2025\nRevenue 99',encoding='utf8')
        result=reingest_document(doc['id'],db=self.db,semantic=False,vision='off',embed_model=None,validation_ocr=False)
        self.assertFalse(result['indexed'])
        self.assertEqual(result['status'],'conflict')
        with self.assertRaises(LookupError):list(pages('ALPHABETA',db=self.db))

    def test_legacy_file_actions_are_scoped_to_exact_selection(self):
        original=self.write('Legacy.txt','Alpha Beta Limited\nAnnual Report FY2025')
        self.ingest()
        with closing(connect(self.db)) as con,con:
            con.execute('DELETE FROM document_events')
            con.execute('DELETE FROM document_reviews')
        doc=list_documents(db=self.db)[0]
        self.assertEqual(doc['status'],'legacy')
        selection=dict(legacy_file_id=doc['legacy_file_id'],expected_path=doc['path'],expected_digest=doc['digest'],db=self.db)
        with self.assertRaises(ValueError):delete_document(**{**selection,'expected_path':'wrong path'})
        self.assertTrue(list(pages('ALPHABETA',db=self.db)))
        self.assertEqual(delete_document(**selection)['status'],'deleted')
        self.assertTrue(original.exists())
        deleted=list_documents(db=self.db)[0]
        self.assertEqual(deleted['status'],'deleted')
        self.assertTrue(reingest_document(deleted['id'],db=self.db,semantic=False,vision='off',embed_model=None,validation_ocr=False)['indexed'])

    def test_legacy_audit_dry_run_and_apply(self):
        self.write('A.txt','Gamma Delta Limited\nAnnual Report FY2025\nRevenue 20')
        ingest('ALPHABETA',folder=self.folder,db=self.db,validate_identity=False)
        self.assertEqual(audit_documents(db=self.db)[0]['status'],'conflict')
        self.assertTrue(list(pages('ALPHABETA',db=self.db)))
        audit_documents(db=self.db,apply=True)
        with self.assertRaises(LookupError):list(pages('ALPHABETA',db=self.db))

    def test_changed_edition_cannot_inherit_approval(self):
        file=self.write('A.txt','No issuer; raw notes')
        self.scan()
        row=list_documents(db=self.db)[0]
        approve_document(row['id'],db=self.db)
        file.write_text('Gamma Delta Limited\nAnnual Report FY2025',encoding='utf-8')
        self.assertEqual(self.ingest(),[])
        self.assertEqual(list_documents(db=self.db)[0]['status'],'conflict')

    def test_empty_folder_prunes_without_rebuilding(self):
        path=self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest(); path.unlink(); self.assertEqual(self.ingest(),[])
        with self.assertRaises(LookupError):list(pages('ALPHABETA',db=self.db))

    def test_period_range_and_end_date(self):
        result=classify(['City Union Bank Limited\n3QFY24/25 Earnings Conference Call'], 'CUB','CUB Earnings Call Q3 FY25.pdf')
        self.assertEqual(result['reporting_period'],'Q3 FY2025')
        self.assertEqual(result['reporting_period_end'],'2024-12-31')
        self.assertEqual(result['status'],'verified')

    def test_first_party_annual_report_without_text_logo(self):
        samples=['Annual Report\n2021-22',
                 'At Alpha Beta Limited (ABL), our commitment to customers is unwavering.']
        result=classify(samples,'ALPHABETA','misnamed.pdf')
        self.assertEqual((result['status'],result['issuer'],result['reporting_period']),
                         ('verified','Alpha Beta Limited','FY2022'))
        # A different legal name on the real cover cannot be overridden by
        # a quotation mentioning the expected issuer inside the document.
        wrong=classify(['Gamma Delta Limited\nAnnual Report\n2021-22',samples[1]],
                       'ALPHABETA','Alpha Beta Annual Report.pdf')
        self.assertNotIn(wrong['status'],{'verified','correctable'})

    def test_registrar_and_noisy_ocr_cover(self):
        native=['', '', 'Registrar & Share Transfer Agents\nWebsite: www.alphabetabank.com\n(Unit : Alpha Beta Bank Limited)']
        cover='ANNUAL\nREPORT\n2021 - 22\nALPHA B3TA BANK LIMITED'
        def read(_path,limit=3,*,ocr=False,start=0):
            return [cover] if ocr and start==0 else native[start:start+limit]
        with patch('rag_v3.document_validation.read_samples',side_effect=read):
            result=assess_document('unrelated-filename.pdf','ABB')
        self.assertEqual((result['status'],result['issuer'],result['document_type'],result['reporting_period']),
                         ('verified','Alpha Beta Bank Limited','annual report','FY2022'))
        # A contact block for another issuer is not sufficient to approve the
        # file under a different company or an arbitrary matching filename.
        self.assertNotIn(classify(native,'GAMMA','Gamma Annual Report.pdf')['status'],{'verified','correctable'})

    def test_presentation_month_needs_financial_reporting_evidence(self):
        cover='INVESTOR\nPRESENTATION\nMarch 2024'
        overview='Overview\nPosition as on 31.03.2024\nFACTS & FIGURES\nAlpha Beta Bank Ltd., the oldest bank, was founded in 1904.'
        result=classify([cover,'Disclaimer',overview],'ABB','Presentation.pdf')
        self.assertEqual((result['status'],result['reporting_period']),('verified','Q4 FY2024'))
        no_period=classify([cover,'Alpha Beta Bank Limited'],'ABB','Q4 FY24.pdf')
        self.assertEqual(no_period['reporting_period'],'')

    def test_auditor_addressee_and_combined_reporting_duration(self):
        for subject, expected in [('quarter/nine months ended 31st\nDecember 2024','Q3 FY2025'),
                                  ('quarter / year ended March 31, 2026','Q4 FY2026')]:
            with self.subTest(subject=subject):
                result=classify(['January 20, 2025\nReg : Audited Financial Results of the Bank for the '+subject,
                                 'Independent Auditors’ Report\nTo The Board of Directors of The Alpha Beta Bank Limited'],
                                'ABB','Financial Results.pdf')
                self.assertEqual((result['status'],result['document_type'],result['reporting_period']),
                                 ('verified','results',expected))

    def test_stale_automatic_hold_recovers_without_reingesting(self):
        self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        self.ingest()
        original=next(pages('ALPHABETA',db=self.db))
        document=list_documents(db=self.db)[0]
        metadata=dict(document['metadata'],status='uncertain',validation_revision=1)
        with closing(connect(self.db)) as con,con:
            con.execute('UPDATE document_reviews SET status=?,metadata=? WHERE id=?',
                        ('uncertain',json.dumps(metadata),document['id']))
            con.execute('INSERT INTO selective_pages(page_id,config,route,quality,details) VALUES(?,?,?,?,?)',
                        (original['page_id'],'prior-checkpoint','native','complete','{}'))
        # Existing automatic decisions are retried after a policy upgrade, but
        # an unchanged approved source and checkpoint need no parser/model run.
        self.assertEqual(audit_documents(db=self.db)[0]['status'],'verified')
        self.assertEqual(list_documents(db=self.db)[0]['status'],'uncertain')
        self.assertEqual(self.ingest(),[('A.txt','cached')])
        self.assertEqual(next(pages('ALPHABETA',db=self.db))['page_id'],original['page_id'])
        with closing(connect(self.db)) as con:
            self.assertEqual(con.execute('SELECT config FROM selective_pages').fetchone()[0],'prior-checkpoint')
        exclude_document(document['id'],db=self.db)
        self.assertEqual(self.ingest(),[])

    def test_incoming_folder_route_without_registry(self):
        inbox=self.root/'Incoming_documents';inbox.mkdir()
        (inbox/'unknown_filename.txt').write_text('Alpha Beta Limited\nAnnual Report FY2025',encoding='utf-8')
        (inbox/'new_company.txt').write_text('Unique Holdings Limited\nNSE: UNIQUE\nAnnual Report FY2025',encoding='utf-8')
        (inbox/'uncertain.txt').write_text('No identifying name',encoding='utf-8')
        routes=[]
        ingest('Incoming',folder=inbox,db=self.db,validation_ocr=False,routes=routes)
        self.assertEqual({r[0] for r in routes},{'ALPHABETA','UNIQUE'})
        self.assertEqual({r['status'] for r in list_documents(db=self.db)},{'verified','uncertain'})
        self.assertEqual(len(list(pages(['ALPHABETA','UNIQUE'],db=self.db))),2)

    def test_previous_selective_checkpoint_reused_after_document_migration(self):
        from rag_v3.selective import config_key, document_routing_compatible, _PRE_DOCUMENT_ROUTING_REVISIONS
        from rag_v3.regions import tesseract_data
        self.assertTrue(document_routing_compatible())
        self.write('A.txt','Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20')
        args=dict(folder=self.folder,db=self.db,semantic=False,vision='off',embed_model=None,validation_ocr=False)
        run_ingest('ALPHABETA',**args)
        previous=config_key([], 'off',8192,2048,4096,1600,{},tesseract_data(),document_routing_revision=_PRE_DOCUMENT_ROUTING_REVISIONS[0])
        with closing(connect(self.db)) as con,con:
            con.execute('UPDATE selective_pages SET config=?',(previous,))
        result=run_ingest('ALPHABETA',**args)
        self.assertEqual(result['semantic_cached'],1)
        self.assertEqual(result['model_calls'],0)

    def test_pipeline_with_only_quarantined_sources(self):
        self.write('A.txt','Gamma Delta Limited\nAnnual Report FY2025')
        result=run_ingest('ALPHABETA',folder=self.folder,db=self.db,semantic=False,vision='off',embed_model=None,validation_ocr=False)
        self.assertEqual(result['files'],0)


class DocumentWebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        folder=self.root/'ALPHABETA_documents';folder.mkdir()
        (folder/'Report.txt').write_text('Alpha Beta Limited\nAnnual Report FY2025\nRevenue 20',encoding='utf-8')
        self.db=self.root/'test.sqlite'
        app=make_app(db=self.db,data_dir=self.root/'web',source_root=self.root,worker=False,defaults={'llm':False})
        self.http=TestClient(TestServer(app));await self.http.start_server();self.addAsyncCleanup(self.http.close)
        self.headers={'X-Query-Client':'local'}

    async def test_document_endpoints_and_local_mutation_security(self):
        scan=await self.http.post('/api/documents/scan',json={},headers=self.headers)
        self.assertEqual(scan.status,200)
        doc=(await scan.json())['documents'][0]
        self.assertEqual(doc['status'],'verified')
        forbidden=await self.http.post('/api/documents/delete',json={'id':doc['id']})
        self.assertEqual(forbidden.status,403)
        await self.http.post('/api/documents/exclude',json={'id':doc['id']},headers=self.headers)
        response=await self.http.get('/api/documents')
        self.assertEqual((await response.json())['documents'][0]['status'],'excluded')
        history=await self.http.post('/api/documents/history',json={'id':doc['id']},headers=self.headers)
        self.assertEqual((await history.json())['result'][0]['action'],'exclude')

    @patch("rag_v3.search.client")
    @patch("rag_v3.pipeline.client")
    async def test_selected_file_reingest_delete_and_restore_from_gui(self,pipeline_client,search_client):
        api = search_client.return_value
        pipeline_client.return_value = api
        api.list.return_value = {"models":[{"model":"nomic-embed-text","digest":"test-embed"},
                                           {"model":"gemma4:12b","digest":"test-vision"}]}
        api.show.return_value = {"modelinfo":{"test.context_length":8192}}
        api.embed.side_effect = lambda **kw: {"embeddings":[[1.,0.] for _ in kw["input"]]}
        scan=await self.http.post('/api/documents/scan',json={},headers=self.headers)
        doc=(await scan.json())['documents'][0]
        selection={'id':doc['id'],'expected_path':doc['path'],'expected_digest':doc['digest']}
        forbidden=await self.http.post('/api/documents/reingest',json=selection)
        self.assertEqual(forbidden.status,403)
        bad=await self.http.post('/api/documents/reingest',json={**selection,'expected_path':'wrong path'},headers=self.headers)
        self.assertEqual(bad.status,400)
        response=await self.http.post('/api/documents/reingest',json=selection,headers=self.headers)
        self.assertEqual(response.status,200,await response.text())
        self.assertTrue((await response.json())['result']['indexed'])
        response=await self.http.post('/api/documents/delete',json=selection,headers=self.headers)
        self.assertEqual(response.status,200)
        self.assertTrue(Path(doc['path']).exists())
        response=await self.http.get('/api/documents')
        deleted=(await response.json())['documents'][0]
        self.assertEqual((deleted['status'],deleted['pages']),('deleted',0))
        response=await self.http.post('/api/documents/reingest',json=selection,headers=self.headers)
        self.assertEqual(response.status,200,await response.text())
        self.assertTrue((await response.json())['result']['indexed'])

    async def test_include_exclude_from_gui_for_indexed_legacy_file(self):
        folder=self.root/'ALPHABETA_documents'
        ingest('ALPHABETA',folder=folder,db=self.db,validation_ocr=False)
        with closing(connect(self.db)) as con,con:
            con.execute('DELETE FROM document_events')
            con.execute('DELETE FROM document_reviews')
        doc=list_documents(db=self.db)[0]
        selection={'legacy_file_id':doc['legacy_file_id'],'expected_path':doc['path'],'expected_digest':doc['digest']}
        forbidden=await self.http.post('/api/documents/exclude',json=selection)
        self.assertEqual(forbidden.status,403)
        bad=await self.http.post('/api/documents/exclude',json={**selection,'expected_digest':'stale'},headers=self.headers)
        self.assertEqual(bad.status,400)
        self.assertTrue(list_documents(db=self.db)[0]['indexed'])
        response=await self.http.post('/api/documents/exclude',json=selection,headers=self.headers)
        self.assertEqual(response.status,200,await response.text())
        excluded=(await (await self.http.get('/api/documents')).json())['documents'][0]
        self.assertEqual((excluded['status'],excluded['indexed'],excluded['pages']),('excluded',False,1))
        restore={'id':excluded['id'],'expected_path':excluded['path'],'expected_digest':excluded['digest']}
        bad=await self.http.post('/api/documents/restore',json={**restore,'expected_path':'wrong'},headers=self.headers)
        self.assertEqual(bad.status,400)
        response=await self.http.post('/api/documents/restore',json=restore,headers=self.headers)
        self.assertEqual(response.status,200,await response.text())
        included=(await (await self.http.get('/api/documents')).json())['documents'][0]
        self.assertEqual((included['indexed'],included['pages']),(True,1))


if __name__=='__main__':
    unittest.main()
