# Copyright (c) 2026 Vasanth Pragash
"""Notebook entry points. See query_v3.ipynb for examples."""
import re
from datetime import datetime

from .excel import export_excel
from .lookup import lookup, requested
from .pipeline import run_ingest
from .reader import ask
from .search import embed, inspect_embedding_chunks
from .store import ingest, pages


def answer_question(question, company="KVB", *, files=None, mode="auto", excel=None, **options):
    """Use source cells for lookups and exports. Use Ollama for analysis."""
    plan = requested(question)
    # Retrieval options belong to ask(), not to structured lookups or exports.
    reader_only = {"model", "context", "top_k", "overflow", "embed_model", "vector_backend", "progress"}
    plan.update({key: value for key, value in options.items() if key not in reader_only})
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
        except LookupError as error:
            # Do not silently replace a missing structured figure with an LLM
            # answer. The reader is available separately for source research.
            raise LookupError("No structured figure found. Inspect the original report or use ask() for source review.") from error
        if data.attrs["missing"]:
            print("Missing:", ", ".join(data.attrs["missing"]))
        return data[["company", "label", "period", "raw", "reported", "unit", "base",
                     "source", "location", "scope", "status"]]
    return ask(question, company, mode=mode, files=files, **options)
