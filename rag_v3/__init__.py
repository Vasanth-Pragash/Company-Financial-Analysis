# Copyright (c) 2026 Vasanth Pragash
"""Notebook entry points. See query_v3.ipynb for examples."""
import re
from datetime import datetime

from .excel import export_excel
from .lookup import lookup, requested
from .pipeline import run_ingest
from .reader import ask
from .search import embed
from .store import ingest, pages


def answer_question(question, company="KVB", *, files=None, mode="auto", excel=None, **options):
    """Use source cells for lookups and exports. Use Ollama for analysis."""
    plan = requested(question)
    plan.update(options)
    if excel or re.search(r"\b(?:excel|xlsx)\b", question, re.I):
        output = excel or datetime.now().strftime("Financials_%Y%m%d_%H%M%S.xlsx")
        return export_excel(output, company=company, files=files, **plan)

    automatic = mode == "auto"
    if automatic:
        analysis = re.search(r"\b(why|compare|explain|rank|drivers|analy[sz]e|trend|summari[sz]e|"
                             r"guidance|outlook|forecast|expectations|target)\b", question, re.I)
        if (plan["statements"] or plan["metrics"]) and not analysis:
            mode = "data"
    if mode == "data":
        try:
            data = lookup(company, files=files, **plan)
        except LookupError:
            if not automatic:
                raise
            # A figure may exist in the source or semantic summary without a
            # usable structured row. Automatic mode can ask the reader.
            return ask(question, company, files=files, mode="auto",
                       **{k: v for k, v in options.items() if k in {"db", "pages"}})
        if data.attrs["missing"]:
            print("Missing:", ", ".join(data.attrs["missing"]))
        return data[["company", "label", "period", "reported", "unit", "base",
                     "source", "location", "scope", "status"]]
    return ask(question, company, mode=mode, files=files, **options)
