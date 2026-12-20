"""Calculate explicitly defined ratios from reconciled financial observations.

Never evaluate user-supplied Python or model-supplied arithmetic. Source-backed
inputs must have compatible dimensions, period, accounting scope and basis.
"""
from decimal import Decimal
from itertools import product

import pandas as pd

from .comparison import rule_for
from .metrics import metric_name, unit_kind


def formula_inputs(plan):
    inputs, formulas = [], {}
    for name in plan.metrics:
        rule = rule_for(plan,name)
        if not rule.formula:
            inputs.append(name)
            continue
        numerator,denominator = map(metric_name,rule.formula)
        if rule.unit_kind not in {"percent","multiple","ratio"} or name in {numerator,denominator}:
            raise ValueError(f"Custom ratio {name} needs a percentage or multiple unit and distinct input metrics.")
        if any(rule_for(plan,m).formula for m in (numerator,denominator)):
            raise ValueError("Nested custom formulas are not supported; use source-reported input metrics.")
        formulas[name] = (numerator,denominator)
        inputs.extend((numerator,denominator))
    return list(dict.fromkeys(inputs)),formulas


def calculated_rows(plan, resolved, formulas):
    """Produce observations only after resolving both independently cited inputs."""
    indexed = {(row.company,row.metric.lower(),row.period):row for row in resolved.itertuples()}
    rows = []
    for (metric,(numerator,denominator)), company, period in product(formulas.items(),plan.companies,resolved.attrs["periods"]):
        left,right = (indexed.get((company,name,period)) for name in (numerator,denominator))
        refs = " ".join(dict.fromkeys(row.source for row in (left,right) if row is not None and row.source))
        rule = rule_for(plan,metric)
        unit = "%" if rule.unit_kind=="percent" else "multiple"
        reason = ""
        if left is None or right is None or pd.isna(left.base) or pd.isna(right.base):
            reason = "One or both formula inputs were not verified."
        elif right.base==0:
            reason = "The denominator is zero."
        elif left.unit!=right.unit or unit_kind(left.unit)=="unknown":
            reason = "Input dimensions or currencies differ."
        elif left.scope!=right.scope or left.basis!=right.basis or (left.basis=="adjusted" and left.qualification!=right.qualification):
            reason = "Input reporting scope or adjustment basis differs."
        value = None if reason else Decimal(left.base)/Decimal(right.base)
        reported = None if reason else value*(100 if unit=="%" else 1)
        quote = reason or (f"{numerator} ({left.value}) divided by {denominator} ({right.value}); no implicit annualization.")
        rows.append(dict(company=company,label=metric,period=period,heading=period,source="Calculated ratio",page=0,location="",
                         source_refs=refs,source_quote=quote,kind="actual",statement="",section="",
                         raw=quote,reported=reported,base=value,unit=unit,scope=left.scope if left is not None else "",
                         basis=left.basis if left is not None else "unspecified",qualification="Computed: "+numerator+" / "+denominator,
                         status="calculation review only" if reason else "calculated from reported inputs",recovery_source="calculated"))
    return pd.DataFrame(rows)
