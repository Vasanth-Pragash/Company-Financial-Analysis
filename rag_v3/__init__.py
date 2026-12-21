# Copyright (c) 2026 Vasanth Pragash
"""Notebook entry points. See query_v3.ipynb for examples."""
import importlib as _importlib
import sys as _sys

from . import documents as sources

# Keep exhaustive-mode checkpoint keys stable (enrich.py hashes its own source).
_sys.modules[__name__ + ".sources"] = sources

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

from .excel import inspect_dcf_template, read_template_range, export_evidence_to_workbook, ask_about_model_assumption

from .document_manager import (list_documents, validate_documents, audit_documents, approve_document,
    reclassify_document, exclude_document, restore_document, delete_document, reingest_document, document_history, cleanup_document_vectors)


# Former module names remain valid for existing notebooks and integrations.
# They resolve to the same implementation, not duplicated forwarding files.
_MODULE_ALIASES = {
    'cached_layout': 'layout_recovery',
    'calculated_metrics': 'comparison',
    'checks': 'excel',
    'driver_evidence': 'research_evidence',
    'narrative': 'documents',
    'query_visual_recovery': 'metric_recovery',
    'research_intent': 'query_plan',
    'statement_query': 'layout_recovery',
    'table_validation': 'static_recovery',
    'template': 'excel',
    'unit_review': 'vision',
}
for _old_name, _owner in _MODULE_ALIASES.items():
    _module = _importlib.import_module("." + _owner, __name__)
    _sys.modules[__name__ + "." + _old_name] = _module
    globals()[_old_name] = _module
