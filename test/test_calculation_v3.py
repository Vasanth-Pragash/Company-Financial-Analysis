"""Regression coverage for request-local financial formula execution."""
import json
import re
import unittest
from decimal import Decimal
from unittest.mock import Mock, patch

import pandas as pd

from rag_v3.calculation import (
    Quantity, bind_inputs, calculation_result, check_statement_balance, evaluate_formula, validate_recipe,
)
from rag_v3.query import answer_question
from rag_v3.metrics import RULES, metric_name
from rag_v3.query_plan import plan_question
from rag_v3.store import DATABASE, pages
from rag_web.context import resolve_question
from test import model_response, planned_call
from rag_web.presentation import references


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

    def test_expenses_are_not_operating_income(self):
        inputs = {"operating_income": spec("Operating income, after operating expenses", "income_statement")}
        row = dict(statement="income_statement", period="FY2026", unit="INR million",
                   label="TOTAL EXPENSES (II)", status="parsed", base=Decimal("289695100000"))
        bound, _, missing = bind_inputs(inputs, {"mapping": {"operating_income": ["c1"]}},
                                        {"c1": row}, "FY2026", 3)
        self.assertFalse(bound)
        self.assertIn("cannot be substituted", missing["operating_income"])

    def test_effective_tax_rate_cannot_use_operating_profit(self):
        recipe = {"inputs": {"ebit": spec("Operating income", "income_statement"),
                             "tax": spec("Total tax expense", "income_statement")},
                  "outputs": [{"name": "After-tax operating profit", "unit": "currency",
                               "expression": "ebit * (1 - tax / ebit)"}]}
        with self.assertRaisesRegex(ValueError, "effective tax rate"):
            validate_recipe(recipe)

    def test_exact_label_prevents_similar_subtotal_substitution(self):
        inputs = {"pbt": spec("Profit before tax", "income_statement")}
        row = dict(statement="income_statement", period="FY2026", unit="INR million",
                   status="parsed", base=Decimal("51118500000"))
        cells = {"c1": {**row, "label": "VII PROFIT BEFORE TAX (V-VI)"},
                 "c2": {**row, "label": "V PROFIT BEFORE EXCEPTIONAL ITEMS AND TAX (III+IV)"}}
        bound, _, missing = bind_inputs(inputs, {"mapping": {"pbt": ["c2"]}}, cells, "FY2026", 3)
        self.assertFalse(bound)
        self.assertIn("c1", missing["pbt"])

    def test_recipe_rejects_undeclared_variables(self):
        recipe = {**ROIC_RECIPE, "outputs": [{"name":"ROIC", "expression":"pbt / guessed", "unit":"percent"}]}
        with self.assertRaises(ValueError):
            validate_recipe(recipe)

    def test_intermediate_chain_and_named_output_references(self):
        recipe = {**ROIC_RECIPE, "intermediates": {
            "ebit": "pbt + finance", "tax_rate": "tax / pbt",
            "nopat": "EBIT * (1 - tax_rate)", "invested_capital": "equity + debt - cash",
        }, "outputs": [{"name":"ROIC", "expression":"NOPAT / invested_capital", "unit":"percent"}]}
        inputs, outputs = validate_recipe(recipe)
        self.assertEqual(set(inputs), set(ROIC_RECIPE["inputs"]))
        self.assertNotIn("NOPAT", outputs[0]["expression"])
        values = {key:Quantity(Decimal(value), (("INR",1),)) for key,value in
                  zip(inputs, [100,10,20,200,50,25])}
        self.assertAlmostEqual(evaluate_formula(outputs[0]["expression"], values).value,
                               Decimal(88)/Decimal(225), places=25)
        recipe = {**recipe, "intermediates": {"nopat":"invested_capital", "invested_capital":"nopat"}}
        with self.assertRaisesRegex(ValueError,"Circular"):
            validate_recipe(recipe)
        # Independently displayed components can be reused in a final ratio.
        recipe = {**ROIC_RECIPE, "outputs": [
            {"name":"NOPAT", "expression":"(pbt+finance)*(1-tax/pbt)", "unit":"currency"},
            {"name":"Invested capital", "expression":"equity+debt-cash", "unit":"currency"},
            {"name":"ROIC", "expression":"nopat / invested_capital", "unit":"percent"},
        ]}
        _, outputs = validate_recipe(recipe)
        self.assertAlmostEqual(evaluate_formula(outputs[-1]["expression"], values).value,
                               Decimal(88)/Decimal(225), places=25)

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
        plan = planned_call(plan_question,question,model_response(["AUROPHARMA","SUNPHARMA"],calculation="Calculate ROIC"),db=DATABASE)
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

    def test_compare_returns_and_sustainability_survives_invalid_statement_argument(self):
        question = ("Why are the ROTA and ROIC better for Sun Pharma than Aurobindo Pharma in FY2026, "
                    "and are the reasons sustainable? Verify both with the same definitions.")
        recipe = {**ROIC_RECIPE, "inputs": {**ROIC_RECIPE["inputs"],
                                            "assets": DUPONT_RECIPE["inputs"]["assets"]},
                  "outputs": [*ROIC_RECIPE["outputs"],
                              {"name":"ROTA", "expression":"(pbt + finance) / assets", "unit":"percent"}]}
        planner, frames, audits = Mock(), [], []
        planner.chat.return_value = model_response(["AUROPHARMA", "SUNPHARMA"],
            calculation="Calculate ROIC and ROTA consistently for both companies", calculation_metrics=["ROIC", "ROTA"],
            statements=["profitability_analysis"], research_requested=True,
            research=["Explain the differences in return drivers", "Assess whether these drivers are sustainable"])
        with patch("rag_v3.search.client", return_value=planner), \
             patch("rag_v3.calculation.client", return_value=MockSelector(recipe)), \
             patch("rag_v3.query.retrieval_run", return_value={"selections": []}) as retrieval, \
             patch("rag_v3.query.research", return_value="Evidence-based sustainability analysis.") as research:
            answer = answer_question(question, db=DATABASE, model="test", show_retrieval=False,
                                     on_data=frames.append, on_audit=audits.append)
        self.assertEqual(len(frames[0]), 4)
        self.assertTrue(frames[0].base.notna().all())
        self.assertEqual(set(frames[0].company), {"SUNPHARMA", "AUROPHARMA"})
        self.assertTrue(all(group.qualification.nunique()==1 for _, group in frames[0].groupby("metric")))
        self.assertIn("sustainability analysis", answer)
        self.assertIn("Ignored unsupported statement tool", "\n".join(audits))
        retrieval.assert_called_once()
        self.assertEqual(len(research.call_args.kwargs["resolved"]), 4)

    def test_duplicate_roic_plan_recovers_spread_before_planning_and_repairs_only_bad_input(self):
        class IncorrectFirstSelection(MockSelector):
            def __init__(self):
                super().__init__(ROIC_RECIPE)
                self.recipe_calls = 0
                self.selections = []

            def chat(self, **kwargs):
                payload = json.loads(kwargs["messages"][-1]["content"])
                response = super().chat(**kwargs)
                if "rows" not in payload:
                    self.recipe_calls += 1
                    # The old native parser had no typed income-statement
                    # rows for this spread. Formula planning must see them.
                    self.assert_labels(payload)
                    return response
                self.selections.append(set(payload["inputs"]))
                if len(self.selections) == 1:
                    mapping = json.loads(response["message"]["content"])
                    mapping["mapping"]["pbt"] = [row[0] for row in payload["rows"] if "TOTAL EXPENSES" in row[4]]
                    return {"message": {"content": json.dumps(mapping)}}
                return response

            @staticmethod
            def assert_labels(payload):
                labels = payload["available_statement_labels"]["income_statement"].upper()
                assert "PROFIT BEFORE TAX" in labels and "FINANCE COSTS" in labels

        selector, frames = IncorrectFirstSelection(), []
        planner = Mock()
        planner.chat.return_value = model_response(["AUROPHARMA"], ["Return on invested capital (ROIC)"],
            calculation="Calculate ROIC", calculation_metrics=["ROIC"], research_requested=False,
            research=["What is NOPAT?", "What is invested capital?"])
        with patch("rag_v3.search.client", return_value=planner), \
             patch("rag_v3.calculation.client", return_value=selector), \
             patch("rag_v3.query.retrieval_run") as retrieval, patch("rag_v3.query.research") as research:
            answer = answer_question("What is the ROIC for Aurobindo Pharma using the latest material?",
                                     db=DATABASE, model="test", show_retrieval=False, on_data=frames.append)
        retrieval.assert_not_called()
        research.assert_not_called()
        self.assertEqual(selector.recipe_calls, 1)
        self.assertEqual(selector.selections, [set(ROIC_RECIPE["inputs"]), {"pbt"}])
        self.assertEqual(len(frames[0]), 1)
        self.assertEqual(answer.count("### Calculated financial analysis"), 1)
        self.assertNotIn("Not verified", answer)
        self.assertNotIn("TOTAL EXPENSES", answer)
        self.assertAlmostEqual(frames[0].iloc[0].base, Decimal("0.0981580833433804"), places=12)

    def test_invalid_formula_repaired_and_sources_preserved(self):
        # Reproduce the observed planner failure without assuming we know the
        # exact raw model response (the old app did not retain it).
        bad_recipe = {**ROIC_RECIPE, "outputs": [
            {"name":"ROIC", "expression":"nopat / invested_capital", "unit":"percent"},
        ]}
        class RepairSelector(MockSelector):
            def __init__(self, repairs):
                super().__init__({**bad_recipe, "intermediates": {
                    "nopat": "(pbt + finance) * (1 - tax / pbt)",
                    "invested_capital": "equity + debt - cash",
                }})
                self.repairs = repairs
                self.attempts = 0
            def chat(self, **kwargs):
                payload = json.loads(kwargs["messages"][-1]["content"])
                if "rows" not in payload:
                    self.attempts += 1
                    if self.attempts == 1 or not self.repairs:
                        return {"message":{"content":json.dumps(bad_recipe)}}
                    assert "Undeclared formula variable" in payload["validation_error"]
                return super().chat(**kwargs)

        plan = planned_call(plan_question,"Calculate ROIC for Sun Pharma from the latest annual report",
                             model_response(["SUNPHARMA"],calculation="Calculate ROIC"),db=DATABASE)
        for repairs in (True, False):
            selector, audits = RepairSelector(repairs), []
            text = calculation_result(plan, self.docs, db=DATABASE, model="test", context=16384,
                                      progress=lambda *_: None, api=selector, on_audit=audits.append)
            self.assertEqual(selector.attempts, 2)
            self.assertIn("Undeclared formula variable: nopat", "\n".join(audits))
            self.assertIn("Sun Pharma Annual Report 2025-2026.pdf | p. 242", "\n".join(audits))
            # The GUI resolves its source panel from the answer plus audit.
            resolved = references(text+"\n"+"\n".join(audits),DATABASE)
            self.assertTrue(any(r["company"]=="SUNPHARMA" and r["location"]=="p. 242" for r in resolved))
            if repairs:
                self.assertIn("ROIC: 15.12%", text)
            else:
                self.assertIn("after a repair attempt", text)
                self.assertIn("not proof", text)
                self.assertIn("not yet verified as calculation inputs", text)

    def test_dupont_reconciles(self):
        plan = planned_call(plan_question,"Perform a DuPont analysis of Aurobindo and Sun Pharma using latest annual reports",
                             model_response(["AUROPHARMA","SUNPHARMA"],calculation="DuPont analysis"),db=DATABASE)
        frames = []
        calculation_result(plan, self.docs, db=DATABASE, model="test", context=16384,
                           progress=lambda *_: None, api=MockSelector(DUPONT_RECIPE), on_data=frames.append)
        result = frames[-1]
        for _, group in result.groupby("company"):
            factors = group.set_index("metric").base
            self.assertTrue(factors.notna().all(), group.to_string())
            self.assertAlmostEqual(factors["NET PROFIT MARGIN"] * factors["ASSET TURNOVER"] *
                                   factors["EQUITY MULTIPLIER"], factors["ROE"], places=12)

    def test_quarterly_calculation_does_not_substitute_annual_statements(self):
        plan = planned_call(plan_question,"Calculate ROTA for Sun Pharma using the latest quarter",
                            model_response(["SUNPHARMA"],calculation="Calculate latest quarter ROTA"),db=DATABASE)
        api = Mock()
        text = calculation_result(plan, self.docs, db=DATABASE, model="test", context=16384,
                                  progress=lambda *_: None, api=api)
        self.assertIn("supports full fiscal years", text)
        api.chat.assert_not_called()

    def test_model_plans_unregistered_ratio_and_mixed_research(self):
        # The user does not need to say "calculate" or add a registry entry.
        recipe = {
            "status": "calculate",
            "assumptions": ["EBIT divided by average total assets."],
            "inputs": {**{k: ROIC_RECIPE["inputs"][k] for k in ("pbt", "finance")},
                       **{k: DUPONT_RECIPE["inputs"][k] for k in ("assets", "assets_prior")}},
            "outputs": [{"name": "ROTA", "expression": "(pbt + finance) / ((assets + assets_prior) / 2)",
                         "unit": "percent"}],
        }
        self.assertNotIn(metric_name("ROTA"), RULES)
        for research_questions in ([], ["Explain what the ratio indicates about asset efficiency."]):
            with self.subTest(research=research_questions):
                planner = Mock()
                planner.chat.return_value = {"message": {"content": json.dumps({
                    "companies": ["SUNPHARMA"], "reported_metrics": [],
                    "calculation": "Derive ROTA from EBIT and average total assets.",
                    "research_questions": research_questions, "statements": [], "clarification": "",
                })}}
                frames, audits = [], []
                with patch("rag_v3.search.client", return_value=planner), \
                     patch("rag_v3.calculation.client", return_value=MockSelector(recipe)), \
                     patch("rag_v3.query.retrieval_run", return_value={"selections": []}), \
                     patch("rag_v3.query.research", return_value="Asset efficiency analysis.") as reader:
                    question = "What is ROTA for Sun Pharma using its latest annual report?"
                    if research_questions:
                        question += " Explain what it indicates about asset efficiency."
                    text = answer_question(question, db=DATABASE, model="test", show_retrieval=False,
                                           on_data=frames.append, on_audit=audits.append)
                planner.chat.assert_called_once()
                self.assertEqual(len(frames), 1)
                row = frames[0].iloc[0]
                expected = (Decimal("151188.8") + Decimal("3389.1")) / (
                    (Decimal("1087852.2") + Decimal("921005.8")) / 2)
                self.assertEqual(row.metric, "ROTA")
                self.assertAlmostEqual(row.base, expected, places=12)
                self.assertIn("p. 240", row.source)
                self.assertIn("p. 242", row.source)
                self.assertIn("not presented as directly reported", text)
                self.assertIn("Model-directed plan: yes", "\n".join(audits))
                if research_questions:
                    self.assertIn("Asset efficiency analysis.", text)
                    self.assertEqual(reader.call_args.kwargs["resolved"].iloc[0].base, row.base)
                else:
                    reader.assert_not_called()

    def test_missing_unregistered_reported_metric_can_be_derived(self):
        planner = Mock()
        metric = "Operating earnings to asset base"
        planner.chat.return_value = {"message": {"content": json.dumps({
            "companies": ["SUNPHARMA"],
            "reported_metrics": [{"name": metric, "unit_kind": "any"}],
            "calculation": "", "research_questions": [], "statements": [],
        })}}
        recipe = {"status": "calculate",
                  "inputs": {**{k: ROIC_RECIPE["inputs"][k] for k in ("pbt", "finance")},
                             **{k: DUPONT_RECIPE["inputs"][k] for k in ("assets", "assets_prior")}},
                  "outputs": [{"name": metric, "expression": "(pbt + finance) / ((assets + assets_prior) / 2)",
                               "unit": "percent"}]}
        # Even a missing metric without a known ratio unit can reach the
        # arbitrary-formula engine. It stays distinct from a reported value.
        frames = []
        with patch("rag_v3.search.client", return_value=planner), \
             patch("rag_v3.calculation.client", return_value=MockSelector(recipe)), \
             patch("rag_v3.query.retrieval_run", return_value={"selections": []}), \
             patch("rag_v3.query.recover_missing_metrics", return_value=pd.DataFrame()):
            text = answer_question(f"What is {metric} for Sun Pharma in FY2026 using its annual report?",
                                   db=DATABASE, model="test", show_retrieval=False, on_data=frames.append)
        self.assertIn("Calculated financial analysis", text)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), 1)
        self.assertEqual(frames[0].base.notna().sum(), 1)
        self.assertNotIn("requested value(s) could not be verified", text)
        self.assertIn("calculated from reported inputs", set(frames[0].status))

    def test_followup_formula_and_query_routes_to_calculation(self):
        previous = "Compare ROIC for Aurobindo Pharma and Sun Pharma in FY2026"
        formula = "Calculate using the latest annual reports.\nROIC = EBIT * (1+tax rate)/(equity+debt-cash)"
        history = [{"role":"assistant","status":"complete","standalone":previous,"content":"Not verified"}]
        api = Mock()
        api.chat.return_value = {"message":{"content":json.dumps({"question":"Calculate for AUROPHARMA and SUNPHARMA. "+formula,"clarification":""})}}
        question, clarification = resolve_question(formula,history,db=DATABASE,model="test",api=api)
        self.assertEqual(clarification,"")
        self.assertIn(formula, question)
        self.assertIn("AUROPHARMA", question)
        self.assertIn("SUNPHARMA", question)
        ask = {"status":"clarify", "clarification":"Did you intend (1 - tax rate) or (1 + tax rate)?"}
        planner = Mock()
        planner.chat.return_value = model_response(["AUROPHARMA","SUNPHARMA"],calculation="Calculate ROIC using supplied formula")
        with patch("rag_v3.search.client", return_value=planner), patch("rag_v3.calculation.client", return_value=MockSelector(ask)):
            text = answer_question(question, db=DATABASE, model="test", show_retrieval=False)
        self.assertEqual(text, ask["clarification"])


if __name__ == "__main__":
    unittest.main()
