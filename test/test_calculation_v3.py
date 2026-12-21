"""Regression coverage for request-local financial formula execution."""
import json
import re
import unittest
from decimal import Decimal
from unittest.mock import patch

from rag_v3.calculation import (
    Quantity, bind_inputs, calculation_result, check_statement_balance, evaluate_formula, validate_recipe,
)
from rag_v3.query import answer_question
from rag_v3.query_plan import plan_question
from rag_v3.store import DATABASE, pages
from rag_web.context import resolve_question


def spec(description, statement, period="current", aggregation="single"):
    return dict(description=description, statement=statement, period=period,
                aggregation=aggregation, unit="currency")


ROIC_RECIPE = {
    "status": "calculate",
    "assumptions": ["Effective tax rate; EBIT = pretax profit + finance costs; closing group equity and borrowings excluding leases, less cash equivalents."],
    "inputs": {
        "pbt": spec("Profit before tax", "income_statement"),
        "finance": spec("Finance costs", "income_statement"),
        "tax": spec("Total tax expense", "income_statement"),
        "equity": spec("Total group equity", "balance_sheet"),
        "debt": spec("Current plus non-current borrowings", "balance_sheet", aggregation="sum"),
        "cash": spec("Cash and cash equivalents", "balance_sheet"),
    },
    "outputs": [{"name": "ROIC", "expression": "(pbt + finance) * (1 - tax / pbt) / (equity + debt - cash)",
                 "unit": "percent", "direction": "higher"}],
}

DUPONT_RECIPE = {
    "status": "calculate",
    "assumptions": ["Three-factor DuPont: group profit, revenue, average total assets and average group equity."],
    "inputs": {
        "profit": spec("Profit for the year before non-controlling interests", "income_statement"),
        "sales": spec("Revenue from operations", "income_statement"),
        "assets": spec("Total assets", "balance_sheet"),
        "assets_prior": spec("Total assets", "balance_sheet", period="prior"),
        "equity": spec("Total group equity", "balance_sheet"),
        "equity_prior": spec("Total group equity", "balance_sheet", period="prior"),
    },
    "outputs": [
        {"name": "Net profit margin", "expression": "profit / sales", "unit": "percent"},
        {"name": "Asset turnover", "expression": "sales / ((assets + assets_prior) / 2)", "unit": "multiple"},
        {"name": "Equity multiplier", "expression": "(assets + assets_prior) / (equity + equity_prior)", "unit": "multiple"},
        {"name": "ROE", "expression": "profit / ((equity + equity_prior) / 2)", "unit": "percent"},
    ],
}


class MockSelector:
    """Simulate choosing actual source cells, not model-generated amounts."""
    def __init__(self, recipe):
        self.recipe = recipe

    def chat(self, **kwargs):
        payload = json.loads(kwargs["messages"][-1]["content"])
        if "rows" not in payload:
            return {"message": {"content": json.dumps(self.recipe)}}
        mapping = {}
        for name, definition in payload["inputs"].items():
            patterns = {
                "pbt": r"profit before tax", "finance": r"^finance costs",
                "tax": r"^total tax expense", "equity": r"^total equity$",
                "equity_prior": r"^total equity$", "cash": r"cash and cash equivalents",
                "debt": r"borrowings", "sales": r"revenue from operations",
                "assets": r"^total assets$", "assets_prior": r"^total assets$",
                "profit": r"^IX PROFIT FOR THE YEAR \(|profit for the year before non-controlling interests",
            }
            year = int(payload["period"][2:]) - (definition["period"] == "prior")
            mapping[name] = [
                row[0] for row in payload["rows"]
                if row[2] == definition["statement"] and str(year) in row[3]
                and re.search(patterns[name], row[4], re.I)
            ]
        return {"message": {"content": json.dumps({"mapping": mapping, "missing": {}})}}


class ArithmeticTests(unittest.TestCase):
    def test_units_and_safe_arithmetic(self):
        inputs = {"a": Quantity(Decimal(100), (("INR", 1),)),
                  "b": Quantity(Decimal(40), (("INR", 1),)),
                  "c": Quantity(Decimal(0), (("INR", 1),)),
                  "usd": Quantity(Decimal(1), (("USD", 1),))}
        self.assertAlmostEqual(evaluate_formula("b/(a+b)", inputs).value, Decimal(40)/Decimal(140), places=26)
        for expression in ("a/c", "a+usd", "a+1", "a**2", "__import__('os')", "a.real", "a/unknown", "a*9999"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate_formula(expression, inputs)

    def test_mapping_withholds_wrong_period_and_duplicate_id(self):
        inputs = {"assets": spec("Assets", "balance_sheet"),
                  "prior": spec("Assets", "balance_sheet", "prior")}
        cells = {"c1": {"statement": "balance_sheet", "period": "2026-03-31", "base": Decimal(100), "unit": "INR"}}
        bound, _, missing = bind_inputs(inputs, {"mapping": {"assets": ["c1"], "prior": ["c1"]}},
                                        cells, "FY2026", 3)
        self.assertEqual(bound["assets"].value, Decimal(100))
        self.assertIn("prior", missing)
        bound, _, missing = bind_inputs({"prior": inputs["prior"]}, {"mapping": {"prior": ["c1"]}},
                                        cells, "FY2026", 3)
        self.assertFalse(bound)
        self.assertIn("period", missing["prior"])

    def test_recipe_rejects_undeclared_variables(self):
        recipe = {**ROIC_RECIPE, "outputs": [{"name":"ROIC", "expression":"pbt / guessed", "unit":"percent"}]}
        with self.assertRaises(ValueError):
            validate_recipe(recipe)

    def test_sum_does_not_silently_omit_unverified_component(self):
        inputs = {"debt": spec("Total borrowings", "balance_sheet", aggregation="sum")}
        row = {"statement": "balance_sheet", "period": "2026-03-31", "unit": "INR",
               "label": "Borrowings", "status": "parsed", "base": Decimal(100)}
        cells = {"c1": row, "c2": {**row, "base": None, "status": "missing"}}
        for ids in (["c1"], ["c1","c2"]):
            bound, _, missing = bind_inputs(inputs, {"mapping": {"debt": ids}}, cells, "FY2026", 3)
            self.assertFalse(bound)
            self.assertIn("debt", missing)

    def test_balance_sheet_mismatch_withholds_inputs(self):
        def row(label, total):
            return dict(label=label, statement="balance_sheet", period="2026-03-31",
                        unit="INR million", reported=Decimal(total), multiplier=Decimal(1000000),
                        base=Decimal(total)*1000000, status="parsed")
        records = [row("Total assets","100.0"), row("Total equity and liabilities","99.9"),
                   row("Total equity","80")]
        check_statement_balance(records)
        self.assertTrue(all(r["base"] is not None for r in records))
        records[1] = row("Total equity and liabilities","95.0")
        check_statement_balance(records)
        self.assertTrue(all(r["base"] is None for r in records))


@unittest.skipUnless(DATABASE.exists(), "Local financial index required")
class RealReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = [page for page in pages(["AUROPHARMA","SUNPHARMA"], db=DATABASE)
                    if page.get("reporting_period") == "FY2026" and page.get("verified_document_type") == "annual report"]
        if not cls.docs:
            raise unittest.SkipTest("FY2026 annual reports not indexed")

    def test_roic_real_report_rows_and_source_links(self):
        question = "Calculate ROIC for Aurobindo and Sun Pharma using the latest annual reports, consolidated."
        plan = plan_question(question, db=DATABASE, llm=False)
        frames = []
        text = calculation_result(plan, self.docs, db=DATABASE, model="test", context=16384,
                                  progress=lambda *_: None, api=MockSelector(ROIC_RECIPE), on_data=frames.append)
        frame = frames[0].set_index("company")
        # Values independently read from the two primary statement pages, INR million.
        for company, pbt, finance, tax, equity, debt, cash in [
            ("AUROPHARMA","51118.5","3839.7","16088.8","378828.1","76762","71914"),
            ("SUNPHARMA","151188.8","3389.1","35543.6","838797.4","40816.1","97705.1"),
        ]:
            pbt, finance, tax, equity, debt, cash = map(Decimal,(pbt,finance,tax,equity,debt,cash))
            expected = (pbt+finance)*(1-tax/pbt)/(equity+debt-cash)
            self.assertAlmostEqual(frame.loc[company,"base"], expected, places=12)
            self.assertIn("Annual Report 2025-2026.pdf", frame.loc[company,"source"])
        self.assertIn("not presented as directly reported", text)
        self.assertIn("p. 201", text)
        self.assertIn("p. 242", text)

    def test_dupont_reconciles(self):
        plan = plan_question("Perform a DuPont analysis of Aurobindo and Sun Pharma using latest annual reports",
                             db=DATABASE, llm=False)
        frames = []
        calculation_result(plan, self.docs, db=DATABASE, model="test", context=16384,
                           progress=lambda *_: None, api=MockSelector(DUPONT_RECIPE), on_data=frames.append)
        result = frames[-1]
        for _, group in result.groupby("company"):
            factors = group.set_index("metric").base
            self.assertTrue(factors.notna().all(), group.to_string())
            self.assertAlmostEqual(factors["NET PROFIT MARGIN"] * factors["ASSET TURNOVER"] *
                                   factors["EQUITY MULTIPLIER"], factors["ROE"], places=12)

    def test_followup_formula_and_query_routes_to_calculation(self):
        previous = "Compare ROIC for Aurobindo Pharma and Sun Pharma in FY2026"
        formula = "Calculate using the latest annual reports.\nROIC = EBIT * (1+tax rate)/(equity+debt-cash)"
        history = [{"role":"assistant","status":"complete","standalone":previous,"content":"Not verified"}]
        question, clarification = resolve_question(formula,history,db=DATABASE,model="test",llm=False)
        self.assertEqual(clarification,"")
        self.assertIn(formula, question)
        self.assertIn("AUROPHARMA", question)
        self.assertIn("SUNPHARMA", question)
        ask = {"status":"clarify", "clarification":"Did you intend (1 - tax rate) or (1 + tax rate)?"}
        with patch("rag_v3.calculation.client", return_value=MockSelector(ask)):
            text = answer_question(question, db=DATABASE, model="test", show_retrieval=False)
        self.assertEqual(text, ask["clarification"])


if __name__ == "__main__":
    unittest.main()
