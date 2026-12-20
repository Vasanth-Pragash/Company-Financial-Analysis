# Copyright (c) 2026 Vasanth Pragash
"""Notebook entry points. See query_v3.ipynb for examples."""
from .excel import export_excel
from .lookup import lookup, requested
from .pipeline import run_ingest, run_ingest_batch
from .selective import inspect_enrichment
from .reader import ask as _read_selected
from .search import embed, inspect_embedding_chunks
from .store import DATABASE, ingest, pages
from .query import answer_question, inspect_retrieval
from .query_plan import plan_question


def ask(question, company=None, **options):
    """Natural-language research. Explicit legacy selections keep the direct reader."""
    if ((company is not None and options.get("mode") in {"search", "hybrid"})
            or (options.get("files") and options.get("mode") in {"full", "vision"})):
        # Legacy direct reader calls are intentionally preserved for targeted
        # source inspection, including explicit read/vision modes and custom models.
        if company is None:
            plan = plan_question(question, files=options.get("files"), db=options.get("db", DATABASE))
            company = plan.companies
        return _read_selected(question,company,**options)
    return answer_question(question, company=company, **options)

from .template import inspect_dcf_template, read_template_range, export_evidence_to_workbook, ask_about_model_assumption
