"""Source-bound statement export: exact cells, scope, periods and fail-closed checks."""
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook, Workbook

from rag_v3.layout import grid_rows
from rag_v3.query_plan import QueryPlan
from rag_v3.statement_export import (StatementValidationError, parse_table, target_match,
                                     validate_statement, validated_export, eligible_statement_sources,
                                     native_statement_manifest, review_source_manifest)
from rag_v3.store import digest, ROOT, DATABASE, ingest, pages
from rag_v3.query import answer_question
from test import model_response, planned_call
from rag_v3.excel import write_validated_statements


KINDS = ['balance_sheet','income_statement','cash_flow']


def make_table(kind, rows, *, caption='INR million', title=None):
    title = title or {'balance_sheet':'Consolidated Balance Sheet',
                      'income_statement':'Consolidated Income Statement',
                      'cash_flow':'Consolidated Cash Flow Statement'}[kind]
    grid = grid_rows([[title], [caption], ['Particulars','FY2026','FY2025'], *rows])
    page = dict(company='TEST',source='Annual Report.pdf',path='unused.pdf',page=1,
                location='p. 1',digest='test',fiscal_end=3)
    spec = dict(kind=kind,scope='consolidated',grid=1,first=4,last=len(grid),
                headers=[dict(date='3:2',duration=''),dict(date='3:3',duration='')],
                scope_evidence='1:1',caption='2:1',note='',join_previous=[])
    return parse_table(spec,[grid],page)[0],spec,grid,page


def equation(name,result,*terms):
    return dict(name=name,result=str(result),terms=[dict(row=str(row),sign=sign) for row,sign in terms])


BALANCE = [['Cash', '30', '20'], ['Other assets','70','60'], ['Total assets','100','80'],
           ['Equity','60','50'], ['Liabilities','40','30'], ['Total equity and liabilities','100','80']]
INCOME = [['Revenue','100','80'],['Expenses','60','50'],['Profit before tax','40','30'],
          ['Tax','10','8'],['Profit for the year','30','22']]
CASH = [['Operating receipts','50','40'],['Operating payments','(20)','(20)'],['Net cash from operating activities','30','20'],
        ['Purchase of assets','(10)','(5)'],['Sale of assets','2','1'],['Net cash from investing activities','(8)','(4)'],
        ['Borrowings','10','5'],['Dividends','(12)','(6)'],['Net cash from financing activities','(2)','(1)'],
        ['Net increase in cash and cash equivalents','20','15'],['Opening cash','20','5'],
        ['FX on cash','(10)','-'],['Cash and cash equivalents at end of year','30','20']]
CHECKS = {
    'balance_sheet':[equation('Assets',3,(1,1),(2,1)),equation('Equity and liabilities',6,(4,1),(5,1)),equation('Balance',3,(6,1))],
    'income_statement':[equation('Before tax',3,(1,1),(2,-1)),equation('Profit',5,(3,1),(4,-1))],
    'cash_flow':[equation('Operating',3,(1,1),(2,1)),equation('Investing',6,(4,1),(5,1)),equation('Financing',9,(7,1),(8,1)),
                 equation('Net movement',10,(3,1),(6,1),(9,1)),equation('Ending cash',13,(10,1),(11,1),(12,1))]
}


class StatementExportTests(unittest.TestCase):
    def checked(self,table):
        with patch('rag_v3.statement_export.request_json',return_value={'complete':True,'checks':CHECKS[table.kind]}):
            return validate_statement(None,'test',16384,[table])

    def test_three_tabs_exact_numeric_cells_and_checks(self):
        tables = [make_table(kind,rows)[0] for kind,rows in zip(KINDS,(BALANCE,INCOME,CASH))]
        audit = []
        for table in tables:
            audit.extend(dict(check, company='TEST',statement=table.kind,scope=table.scope,file=table.page['source']) for check in self.checked(table))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'financials.xlsx'
            write_validated_statements(path,KINDS,[(t,[0,1]) for t in tables],audit)
            with path.open('rb') as stream:
                book = load_workbook(stream,data_only=True)
                self.assertEqual(book.sheetnames,['Balance Sheet','Income Statement','Cash Flow','Source Cells','Checks'])
                self.assertEqual([c.value for c in book['Balance Sheet'][3]],['Line item','FY2025','FY2026','Source (file and page)'])
                self.assertEqual(book['Balance Sheet']['C4'].value,30)
                self.assertEqual(book['Cash Flow']['C5'].value,-20)
                self.assertEqual(book['Cash Flow']['B15'].value,'-')
                self.assertEqual(book['Source Cells']['J4'].value,30_000_000)
                self.assertEqual(book['Balance Sheet']['D4'].value,'Annual Report.pdf, p. 1')
                self.assertEqual(book['Source Cells']['L4'].value,'Annual Report.pdf, p. 1')
                self.assertEqual(book['Source Cells']['O4'].value,'Balance Sheet!C4')
                book.close()
            with self.assertRaises(FileExistsError):
                write_validated_statements(path,KINDS,[(t,[0,1]) for t in tables],audit)

    def test_incorrect_amount_rejected(self):
        wrong = [row.copy() for row in BALANCE]
        wrong[0][1]='33'
        with self.assertRaisesRegex(StatementValidationError,'difference'):
            self.checked(make_table('balance_sheet',wrong)[0])

    def test_missing_column_or_unknown_unit_rejected(self):
        wrong = [row.copy() for row in INCOME]
        wrong[0][2]=''
        with self.assertRaisesRegex(StatementValidationError,'Missing or misaligned'):
            make_table('income_statement',wrong)
        with self.assertRaisesRegex(StatementValidationError,'currency'):
            make_table('income_statement',INCOME,caption='million')

    def test_omitted_rows_cannot_pass(self):
        table=make_table('balance_sheet',BALANCE)[0]
        with patch('rag_v3.statement_export.native_accounting_plan',return_value=[]), patch('rag_v3.statement_export.request_json',return_value={'complete':True,'checks':CHECKS['balance_sheet'][-1:]}):
            with self.assertRaisesRegex(StatementValidationError,'Unreconciled'):
                validate_statement(None,'test',16384,[table])

    def test_original_filing_query_to_workbook(self):
        # No cached financial values are supplied to the export. Simulate only
        # Qwen's decisions; exercise real ingestion, original XLSX source
        # rereading, source-cell parsing, checks and workbook publication.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'TEST Annual Report FY2026.xlsx'; db=root/'index.sqlite'
            book=Workbook(); book.remove(book.active)
            for kind,rows in zip(KINDS,(BALANCE,INCOME,CASH)):
                ws=book.create_sheet(kind)
                _,spec,grid,_=make_table(kind,rows)
                for values in grid:
                    ws.append([v.text for v in values])
            book.save(source);book.close()
            ingest('TEST',folder=root,db=db,validate_identity=False)
            destination=root/'validated.xlsx'
            def reply(api,model,context,prompt,payload,**kwargs):
                if 'Locate ALL pages' in prompt:
                    return {'pages':[p['page'] for p in payload['pages']]}
                if 'Identify primary financial' in prompt:
                    text=payload['grids'][0][0][0]
                    kind=next(kind for kind,term in zip(KINDS,('Balance Sheet','Income Statement','Cash Flow Statement')) if term in text)
                    spec=make_table(kind,dict(zip(KINDS,(BALANCE,INCOME,CASH)))[kind])[1]
                    return {'tables':[spec]}
                if 'Independently check' in prompt:
                    return {'complete':True}
                return {'complete':True,'checks':CHECKS[payload['kind']]}
            with patch('rag_v3.statement_export.request_json',side_effect=reply):
                result=planned_call(answer_question,'Export the consolidated financial statements for TEST FY2026 to Excel',
                                    model_response(['TEST'],statements=KINDS,export=True),db=db,
                                    export_destination=destination,show_retrieval=False)
            self.assertEqual(result,destination)
            book=load_workbook(result,data_only=True)
            self.assertEqual(book['Income Statement']['B4'].value,100)
            self.assertEqual(book['Cash Flow']['B5'].value,-20)
            self.assertEqual(book['Checks']['I4'].value,'PASS')
            book.close()

    def test_quarterly_three_statements_from_different_company(self):
        # A non-bank-style workbook with actual standalone quarter columns.
        # The same source-cell tools work without company-specific row rules.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'TEST Investor Presentation Q2 FY2026.xlsx'; db=root/'index.sqlite'
            book=Workbook(); book.remove(book.active); manifests={}
            for kind,rows in zip(KINDS,(BALANCE,INCOME,CASH)):
                ws=book.create_sheet(kind)
                _,spec,grid,_=make_table(kind,rows)
                manifests[kind]=spec
                for i,values in enumerate(grid):
                    ws.append(['Particulars','Q2 FY2026','Q1 FY2026'] if i==2 else [v.text for v in values])
            book.save(source); book.close(); ingest('TEST',folder=root,db=db,validate_identity=False)
            def reply(api,model,context,prompt,payload,**kwargs):
                if 'Locate ALL pages' in prompt:
                    return {'pages':[p['page'] for p in payload['pages']]}
                if 'Identify primary financial' in prompt:
                    title=payload['grids'][0][0][0]
                    kind=next(k for k,t in zip(KINDS,('Balance Sheet','Income Statement','Cash Flow Statement')) if t in title)
                    return {'tables':[manifests[kind]]}
                if 'Independently check' in prompt:
                    return {'complete':True}
                return {'complete':True,'checks':CHECKS[payload['kind']]}
            with patch('rag_v3.statement_export.request_json',side_effect=reply):
                result=planned_call(answer_question,'Export TEST consolidated financial statements for Q1-Q2 FY2026 to Excel',
                    model_response(['TEST'],statements=KINDS,export=True),db=db,export_destination=root/'quarterly.xlsx',show_retrieval=False)
            book=load_workbook(result,data_only=True)
            try:
                for name in ['Balance Sheet','Income Statement','Cash Flow']:
                    self.assertEqual([c.value for c in book[name][3]],['Line item','Q1 FY2026','Q2 FY2026','Source (file and page)'])
                self.assertEqual(book['Cash Flow']['C5'].value,-20)
                self.assertTrue(all(row[8]=='PASS' for row in book['Checks'].iter_rows(min_row=4,values_only=True)))
            finally:book.close()

    @unittest.skipUnless((ROOT/'KVB_documents'/'KYB 2024-2025 Annual Report.pdf').exists(),'Local KVB report required')
    def test_real_bank_source_grouped_numbers(self):
        import fitz
        from rag_v3.layout import pdf_rows
        source=ROOT/'KVB_documents'/'KYB 2024-2025 Annual Report.pdf'
        with fitz.open(source) as pdf:
            grid=pdf_rows(pdf[198])
        page=dict(company='KVB',source=source.name,path=str(source),page=199,location='p. 199',digest=digest(source),fiscal_end=3)
        spec=dict(kind='balance_sheet',scope='unspecified',grid=1,first=6,last=24,
                  headers=[dict(date='5:1',duration=''),dict(date='5:2',duration='')],caption='3:1',
                  scope_evidence='',note='4:1',join_previous=[],join_next=[14,16])
        table,_=parse_table(spec,[grid],page)
        capital=next(row for row in table.rows if row['label']=='Capital')
        self.assertEqual(capital['values'][0],Decimal('1610249'))
        self.assertEqual(capital['factor'],Decimal('1000'))
        self.assertIn('Cash and Balances with Reserve Bank of India',[r['label'] for r in table.rows])

    def test_annual_source_constraint_survives_failed_extraction(self):
        def filing(name,kind,period):
            return dict(company='TEST',source=name,path=name,page=1,fiscal_end=3,
                        verified_document_type=kind,reporting_period=period)
        annual=filing('Annual 2025.pdf','annual report','FY2025')
        later=filing('Annual 2026.pdf','annual report','FY2026')
        quarterly=filing('Q4 FY2025.pdf','presentation','Q4 FY2025')
        unclassified=filing('Quarterly deck.pdf','document','')
        plan=QueryPlan('Export all statements for FY2025',['TEST'],[],['FY2025'],KINDS,None,[],None,None,False,False,False)
        files=[annual,later,quarterly,unclassified]
        options=eligible_statement_sources([[p] for p in files],'FY2025',3,plan)
        self.assertEqual(options,[[annual]])
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'not_generated.xlsx'
            with patch('rag_v3.statement_export.client'),patch('rag_v3.statement_export.read_tables',side_effect=StatementValidationError('unreadable')) as read:
                with self.assertRaises(StatementValidationError):
                    validated_export(plan,files,target,model='test',context=16384,progress=lambda *_:None)
                self.assertEqual(read.call_count,2)
                self.assertTrue(all(call.args[3]==[annual] for call in read.call_args_list))
            self.assertFalse(target.exists())
        # An explicit alternative source and a specifically quarterly request
        # still use the requested source. No quarterly fallback on annual FY.
        plan.document_types=['presentation']
        self.assertEqual(eligible_statement_sources([[annual],[quarterly]],'FY2025',3,plan),[[quarterly]])
        plan.document_types=[]
        self.assertEqual(eligible_statement_sources([[quarterly]],'FY2025',3,plan),[])
        self.assertEqual(eligible_statement_sources([[later],[quarterly]],'FY2025',3,plan),[[later]])

    @unittest.skipUnless((ROOT/'KVB_documents'/'KYB 2024-2025 Annual Report.pdf').exists() and DATABASE.exists(),'Local KVB report and index required')
    def test_real_kvb_fy2025_query_exports_all_statements_and_sources(self):
        # Simulate only the model's initial natural-language interpretation.
        # All extraction and accounting validation run on the actual PDF.
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)/'KVB_FY2025.xlsx'
            question="Export KVB's balance sheet, income statement and cashflow statement for FY2025."
            with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('No model layout or check calls needed for clear native report')):
                result=planned_call(answer_question,question,model_response(['KVB'],statements=KINDS,export=True,
                                    scope='consolidated',document_types=['presentation']),
                                    export_destination=destination,show_retrieval=False)
            self.assertEqual(result,destination)
            book=load_workbook(result,data_only=True)
            self.assertEqual(book.sheetnames,['Balance Sheet','Income Statement','Cash Flow','Source Cells','Checks'])
            source_rows=list(book['Source Cells'].iter_rows(min_row=4,values_only=True))
            self.assertEqual({row[11].split(', p.')[0] for row in source_rows},{'KYB 2024-2025 Annual Report.pdf'})
            self.assertEqual({row[11].split(', ')[-1] for row in source_rows},{'p. 199','p. 200','p. 274','p. 275'})
            capital=next(row for row in source_rows if row[2]=='Capital')
            self.assertEqual(capital[6],1610249)
            self.assertEqual(capital[9],1610249000)
            self.assertTrue(all(row[8]=='PASS' for row in book['Checks'].iter_rows(min_row=4,values_only=True)))
            book.close()

    @unittest.skipUnless((ROOT/'KVB_documents'/'KVB Investor Presentation Q2 FY 26.pdf').exists() and DATABASE.exists(),'Local quarterly reports required')
    def test_real_quarterly_export_and_append(self):
        with tempfile.TemporaryDirectory() as folder:
            first=Path(folder)/'Q2.xlsx'; updated=Path(folder)/'Q3.xlsx'; fresh=Path(folder)/'series.xlsx'; mixed=Path(folder)/'annual_and_quarters.xlsx'
            kinds=['balance_sheet','income_statement']
            def export(question,target,existing=None):
                return planned_call(answer_question,question,model_response(['KVB'],statements=kinds,export=True),
                                    export_destination=target,existing_workbook=existing,show_retrieval=False)
            with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('Native quarterly data should reconcile')):
                export('Export KVB balance sheet and income statement Q2 FY2026 to Excel',first)
                checksum=digest(first)
                export('Append KVB balance sheet and income statement Q3 FY2026 to Excel',updated,first)
                export('Export KVB balance sheet and income statement Q2-Q3 FY2026 to Excel',fresh)
                export('Start from the FY2025 annual report and add Q2-Q3 FY2026 to the KVB balance sheet and income statement',mixed)
            self.assertEqual(digest(first),checksum)
            for result in [updated,fresh]:
                book=load_workbook(result,data_only=True)
                try:
                    for name in ['Balance Sheet','Income Statement']:
                        self.assertEqual([cell.value for cell in book[name][3]],['Line item','Q2 FY2026','Q3 FY2026','Source (file and page)'])
                    ws=book['Income Statement']; row=next(r for r in ws.iter_rows(min_row=4,values_only=True) if r[0]=='Net Profit')
                    self.assertEqual(row[2],690)
                    self.assertIn('Q3 FY 26.pdf',row[3])
                    self.assertNotIn('9M FY2026',[c.value for c in ws[3]])
                    self.assertTrue(all(r[8]=='PASS' for r in book['Checks'].iter_rows(min_row=4,values_only=True)))
                finally: book.close()
            book=load_workbook(mixed,data_only=True)
            try:
                self.assertEqual([c.value for c in book['Balance Sheet'][3]],['Line item','FY2025','Q2 FY2026','Q3 FY2026','Source (file and page)'])
                self.assertEqual(len([r for r in book['Balance Sheet'].iter_rows(min_row=4,values_only=True) if r[0]=='Capital']),1)
            finally: book.close()

    @unittest.skipUnless((ROOT/'ICICIBANK_documents'/'ICICI Bank Investor Presentation Q3 FY26.pdf').exists() and DATABASE.exists(),'Local ICICI report required')
    def test_real_other_company_quarterly_balance_sheet(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'ICICI.xlsx'
            with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('Native condensed balance sheet should reconcile')):
                result=planned_call(answer_question,'Export ICICIBANK consolidated balance sheet for Q3 FY2026 to Excel',
                    model_response(['ICICIBANK'],statements=['balance_sheet'],export=True,scope='consolidated'),
                    export_destination=target,show_retrieval=False)
            book=load_workbook(result,data_only=True)
            try:
                row=next(r for r in book['Balance Sheet'].iter_rows(min_row=4,values_only=True) if r[0]=='Total assets')
                self.assertEqual(row[1],27534.71)
                self.assertIn('p. 47',row[2])
            finally: book.close()

    @unittest.skipUnless((ROOT/'AUROPHARMA_documents'/'Aurobindo Pharma Investor Presentation Q1 FY26.pdf').exists()
                         and DATABASE.exists(),'Local Aurobindo quarterly presentation required')
    def test_real_aurobindo_quarterly_partial_export(self):
        # Exact user query that previously failed: the P&L is independently
        # validated, the balance sheet and cash flow are not fabricated.
        question="Give me AUROPHARMAs Q1 FY26 financial statements(all three or whats possible) in an excel."
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)/'AUROPHARMA_Q1.xlsx'
            messages=[]
            with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('No unnecessary model recovery for unavailable statements')):
                result=planned_call(answer_question,question,model_response(['AUROPHARMA'],statements=KINDS,export=True),
                                    export_destination=destination,show_retrieval=False,on_audit=messages.append)
            self.assertEqual(result,destination)
            book=load_workbook(result,data_only=True)
            try:
                self.assertEqual(book.sheetnames,['Income Statement','Source Cells','Checks','Export Coverage'])
                ws=book['Income Statement']
                self.assertIn('Condensed statement as published',ws['A2'].value)
                self.assertEqual([c.value for c in ws[3]],['Line item','Q1 FY2026','Source (file and page)'])
                rows={r[0]:r for r in ws.iter_rows(min_row=4,values_only=True)}
                self.assertEqual(len(rows),17)
                self.assertEqual(rows['Revenue from Operations'][1],7868)
                self.assertEqual(rows['Gross Margin (%)'][1],58.8)
                self.assertEqual(rows['Overheads'][1],-3025)
                self.assertEqual(rows['EBITDA (before Forex and Other Income)'][1],1603)
                self.assertEqual(rows['Profit after Tax'][1],824)
                self.assertEqual(rows['Reported EPS (INR per share)'][1],14.2)
                self.assertEqual({r[2] for r in rows.values()},{'Aurobindo Pharma Investor Presentation Q1 FY26.pdf, p. 15'})
                checkrows=list(book['Checks'].iter_rows(min_row=4,values_only=True))
                self.assertEqual(len(checkrows),6)
                self.assertTrue(all(r[8]=='PASS' for r in checkrows))
                self.assertEqual({r[2] for r in book['Export Coverage'].iter_rows(min_row=4,values_only=True)},
                                 {'Balance Sheet','Cash Flow'})
                self.assertTrue(any(m.startswith('### Export coverage') for m in messages))
            finally:
                book.close()

    def test_manifest_review_retries_impossible_omission(self):
        table,spec,grid,page=make_table('income_statement',INCOME)
        contradictions={'complete':False,'reason':'Row 5 is omitted','omitted_rows':[{'grid':1,'row':5}]}
        accepted={'complete':True,'reason':'All financial rows included','omitted_rows':[]}
        with patch('rag_v3.statement_export.request_json',side_effect=[contradictions,accepted]) as reviewer:
            review_source_manifest(None,'test',16384,[spec],[grid],['income_statement'],None)
            self.assertEqual(reviewer.call_count,2)
            self.assertIn(5,reviewer.call_args.args[-1]['membership'][0]['included_rows'])
        # A genuine rejection cannot be overridden by the retry.
        with patch('rag_v3.statement_export.request_json',return_value=contradictions):
            with self.assertRaises(StatementValidationError):
                review_source_manifest(None,'test',16384,[spec],[grid],['income_statement'],None)

    def test_partial_export_requires_explicit_consent(self):
        # Source is deliberately limited to one statement. The same request
        # without permission for partial results must still fail closed.
        file=Path('test-presentation.pdf')
        page=dict(company='TEST',source=file.name,path=str(file),page=1,fiscal_end=3,
                  verified_document_type='presentation',reporting_period='Q1 FY2026',digest='test',body='',location='p. 1')
        table=make_table('income_statement',INCOME)[0]
        table.page=page; table.periods=['Q1 FY2026','Q1 FY2025']
        for permitted in (False,True):
            phrase=' (all three or what is possible)' if permitted else ''
            plan=QueryPlan('Export financial statements Q1 FY2026'+phrase,['TEST'],[],['Q1 FY2026'],KINDS,None,[],None,None,False,False,False)
            with tempfile.TemporaryDirectory() as folder:
                target=Path(folder)/'test.xlsx'
                with patch('rag_v3.statement_export.read_tables',return_value=[table]), \
                     patch('rag_v3.statement_export.digest',return_value='test'), \
                     patch('rag_v3.statement_export.request_json',return_value={'complete':True,'checks':CHECKS['income_statement']}):
                    if permitted:
                        self.assertEqual(validated_export(plan,[page],target,model='test',context=16384,progress=lambda _:None),target)
                        self.assertTrue(target.exists())
                    else:
                        with self.assertRaises(StatementValidationError):
                            validated_export(plan,[page],target,model='test',context=16384,progress=lambda _:None)
                        self.assertFalse(target.exists())

    @unittest.skipUnless(DATABASE.exists(),'Local indexed quarterly presentations required')
    def test_real_aurobindo_quarterly_income_layout_changes(self):
        # Earlier reports print positive expenses, later reports use signed
        # expenses and sometimes an adjusted operating EBITDA subtotal.
        examples=['Q1 FY24','Q1 FY26','Q1 FY27','Q2 FY27']
        with tempfile.TemporaryDirectory() as folder:
            for text in examples:
                source=ROOT/'AUROPHARMA_documents'/f'Aurobindo Pharma Investor Presentation {text}.pdf'
                if not source.exists():
                    continue
                with self.subTest(period=text):
                    target=Path(folder)/(text+'.xlsx')
                    with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('Clearly published statements should reconcile natively')):
                        result=planned_call(answer_question,f'Export Aurobindo Pharma income statement for {text} to Excel',
                                            model_response(['AUROPHARMA'],statements=['income_statement'],export=True),
                                            export_destination=target,show_retrieval=False)
                    book=load_workbook(result,data_only=True)
                    try:
                        self.assertEqual(book.sheetnames,['Income Statement','Source Cells','Checks'])
                        self.assertEqual({r[11].split(', p.')[0] for r in book['Source Cells'].iter_rows(min_row=4,values_only=True)},
                                         {source.name})
                    finally:
                        book.close()

    @unittest.skipUnless(DATABASE.exists(),'Local indexed reports required')
    def test_real_latest_annual_statements_across_industries(self):
        # These are optional local-source integration tests, not company
        # special cases in the extractor. Only the query planner is mocked.
        cases=[
            ('ICICIBANK','ICICI Bank','ICICI Bank Annual Report 2024-2025.pdf','FY2025'),
            ('CUB','City Union Bank','City Union Bank Annual Report 2024 - 2025.pdf','FY2025'),
            ('AUROPHARMA','Aurobindo Pharma','Aurobindo Pharma Annual Report 2025-2026.pdf','FY2026'),
            ('SUNPHARMA','Sun Pharma','Sun Pharma Annual Report 2025-2026.pdf','FY2026'),
            ('ICICI_Lombard','ICICI Lombard','ICICI Lombard Annual Report FY 2026.pdf','FY2026'),
        ]
        ran=0
        with tempfile.TemporaryDirectory() as folder:
            for company,name,source,latest in cases:
                if not (ROOT/f'{company}_documents'/source).exists():
                    continue
                with self.subTest(company=company):
                    ran+=1
                    destination=Path(folder)/f'{company}.xlsx'
                    question=f"Export {name}'s financial statements from the latest annual report to Excel"
                    with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('Clear source statements must reconcile without model-generated values')):
                        result=planned_call(answer_question,question,model_response([company],statements=KINDS,export=True),
                                            export_destination=destination,show_retrieval=False)
                    book=load_workbook(result,data_only=True)
                    try:
                        self.assertEqual(book.sheetnames,['Balance Sheet','Income Statement','Cash Flow','Source Cells','Checks'])
                        sources=list(book['Source Cells'].iter_rows(min_row=4,values_only=True))
                        self.assertEqual({r[11].split(', p.')[0] for r in sources},{source})
                        self.assertEqual({r[1] for r in sources},{'Balance Sheet','Income Statement','Cash Flow'})
                        self.assertTrue(all(r[8]=='PASS' for r in book['Checks'].iter_rows(min_row=4,values_only=True)))
                        self.assertIn(latest,[c.value for c in book['Income Statement'][3]])
                        if company=='ICICIBANK':
                            # Exact original consolidated values: all three
                            # statements, EPS (not scaled) and continuation.
                            by_label={r[2]:r for r in sources if r[3] in {latest,'2025-03-31'}}
                            self.assertEqual(by_label['TOTAL ASSETS'][6],26422414134)
                            self.assertEqual(by_label['Basic (`)'][6],72.41)
                            self.assertEqual(by_label['Cash and cash equivalents at end of the year'][6],2140234637)
                    finally:
                        book.close()
        if not ran:
            self.skipTest('No indexed local-source integration fixtures')

    @unittest.skipUnless((ROOT/'AUROPHARMA_documents'/'Aurobindo Pharma Annual Report 2024-2025.pdf').exists() and
                         (ROOT/'AUROPHARMA_documents'/'Aurobindo Pharma Annual Report 2025-2026.pdf').exists() and
                         DATABASE.exists(),'Two local annual reports required')
    def test_historical_annual_series_uses_each_years_report(self):
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)/'historical.xlsx'
            with patch('rag_v3.statement_export.request_json',side_effect=AssertionError('Both annual reports must reconcile')):
                result=planned_call(answer_question,'Export Aurobindo Pharma financial statements for FY2025 to FY2026 to Excel',
                                    model_response(['AUROPHARMA'],statements=KINDS,export=True),
                                    export_destination=destination,show_retrieval=False)
            book=load_workbook(result,data_only=True)
            try:
                for kind in ['Balance Sheet','Income Statement','Cash Flow']:
                    self.assertEqual([c.value for c in book[kind][3]],['Line item','FY2025','FY2026','Source (file and page)'])
                source_rows=list(book['Source Cells'].iter_rows(min_row=4,values_only=True))
                self.assertEqual({r[11].split(', p.')[0] for r in source_rows},
                                {'Aurobindo Pharma Annual Report 2024-2025.pdf','Aurobindo Pharma Annual Report 2025-2026.pdf'})
            finally: book.close()

    def test_append_analyst_workbook_preserves_formulas_and_converts_scale(self):
        table=make_table('income_statement',INCOME)[0]
        table.periods=['Q3 FY2026','Q3 FY2025']
        table.headings=list(table.periods)
        checks=[dict(check,company='TEST',statement=table.kind,scope=table.scope,file=table.page['source']) for check in self.checked(table)]
        with tempfile.TemporaryDirectory() as folder:
            old=Path(folder)/'analyst.xlsx'; new=Path(folder)/'extended.xlsx'
            book=Workbook(); ws=book.active;ws.title='P&L'
            ws.append(['TEST']);ws.append(['INR thousand']);ws.append(['Particulars','Q2 FY2026'])
            for label,amount in [('Revenue',90000),('Expenses',50000),('Profit before tax','=B4-B5'),('Tax',10000),('Profit for the year','=B6-B7')]:ws.append([label,amount])
            book.create_sheet('Forecast')['A1']='=\'P&L\'!B8';book.save(old);book.close()
            write_validated_statements(new,['income_statement'],[(table,[0])],checks,requested_periods=['Q3 FY2026'],existing_workbook=old)
            book=load_workbook(new,data_only=False)
            try:
                ws=book['P&L'];self.assertEqual(ws['B6'].value,'=B4-B5');self.assertEqual(ws['C4'].value,100000)
                self.assertEqual(book['Forecast']['A1'].value,"='P&L'!B8")
                self.assertEqual(book['Source Cells']['O4'].value,'P&L!C4')
            finally: book.close()
            with self.assertRaisesRegex(LookupError,'already contains'):
                write_validated_statements(Path(folder)/'duplicate.xlsx',['income_statement'],[(table,[0])],checks,
                    requested_periods=['Q3 FY2026'],existing_workbook=new)

    def test_snapshot_not_duration(self):
        self.assertTrue(target_match('2026-03-31','FY2026','balance_sheet',3))
        self.assertFalse(target_match('2026-03-15','FY2026','balance_sheet',3))
        self.assertFalse(target_match('FY2026','Q4 FY2026','income_statement',3))
        self.assertFalse(target_match('H1 FY2026','Q2 FY2026','cash_flow',3))

    def test_source_filing_and_requested_set_must_pass_before_write(self):
        with tempfile.TemporaryDirectory() as folder:
            report=Path(folder)/'Test Annual Report FY2026.csv'
            report.write_text('original source',encoding='utf-8')
            doc=dict(company='TEST',source=report.name,path=str(report),page=1,location='CSV',digest=digest(report),fiscal_end=3)
            plan=QueryPlan('Export all financial statements to Excel',['TEST'],[],['FY2026'],KINDS,'consolidated',[],[report.name],None,False,False,False)
            tables=[make_table(kind,rows)[0] for kind,rows in zip(KINDS,(BALANCE,INCOME,CASH))]
            for table in tables:
                table.page=doc
            destination=Path(folder)/'financials.xlsx'
            with patch('rag_v3.statement_export.client'),patch('rag_v3.statement_export.read_tables',return_value=tables[:2]):
                with self.assertRaises(StatementValidationError):
                    validated_export(plan,[doc],destination,model='test',context=16384,progress=lambda *_:None)
            self.assertFalse(destination.exists())
            with patch('rag_v3.statement_export.client'),patch('rag_v3.statement_export.read_tables',return_value=tables),patch('rag_v3.statement_export.validate_statement',side_effect=lambda a,m,c,g,**kwargs:self.checked(g[0])):
                result=validated_export(plan,[doc],destination,model='test',context=16384,progress=lambda *_:None)
            self.assertEqual(result,destination)
            book=load_workbook(destination,data_only=True)
            self.assertEqual(book['Balance Sheet']['B4'].value,30)
            self.assertNotIn('FY2025',[cell.value for cell in book['Balance Sheet'][3]])
            book.close()


if __name__=='__main__':
    unittest.main()
