# Copyright (c) 2026 Vasanth Pragash
"""Reconcile only identities with unambiguous inputs. Never change a source."""
import re


def checks(data):
    # Generated alternatives can duplicate a native subtotal. Reconcile native
    # figures only; model-only statements still need human review.
    if "origin" in data:
        data = data[data.origin != "semantic"]
    for (company, source, scope, period), group in data.groupby(
            ["company", "source", "scope", "period"], sort=False):
        def compare(name, calculated, printed):
            difference = calculated - printed
            return [company, period, name, calculated, printed, difference,
                    "Review" if difference else "OK", scope, source]

        def one(statement, pattern):
            rows = group[(group.statement == statement) &
                         group.label.str.match(pattern, flags=re.I)]
            return rows.iloc[0].base if len(rows) == 1 else None

        # For a bank, compare both reported totals AND re-add each side.
        # Do not add subtotals twice in an insurer's or industrial firm's layout.
        bs = group[group.statement == "balance_sheet"].reset_index(drop=True)
        totals = bs.index[bs.label.str.match(r"^total(?:$| assets$| capital and liabilities$)", flags=re.I)]
        if len(totals) == 2:
            a, b = totals
            if bs.base.iloc[[a, b]].notna().all():
                yield compare("Balance sheet totals", bs.base.iloc[a], bs.base.iloc[b])
            bank_heading = r"capital (?:and|&) liabilities"
            if (bs.section.str.contains(bank_heading, case=False).any()
                    or re.search(bank_heading, bs.label.iloc[a], re.I)):
                for start, end, label in [(0, a, "Capital and liabilities"), (a+1, b, "Assets")]:
                    values = bs.base.iloc[start:end]
                    if len(values) and values.notna().all() and bs.base.iloc[end] is not None:
                        yield compare(label, sum(values), bs.base.iloc[end])

        opening = one("cash_flow", r"^cash and cash equivalents at (?:the )?beginning")
        change = one("cash_flow", r"^net increase.*cash and cash equivalents")
        closing = one("cash_flow", r"^cash and cash equivalents at (?:the )?end")
        if None not in (opening, change, closing):
            yield compare("Opening cash plus net change", opening + change, closing)

        profit = one("income_statement", r"^net profit$")
        cash_profit = one("cash_flow", r"^net profit as per (?:profit and loss|P&L) account")
        if None not in (profit, cash_profit):
            yield compare("Net profit vs cash flow opening profit", profit, cash_profit)
