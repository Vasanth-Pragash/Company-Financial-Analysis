"""Regression tests for Company Financial Analysis."""

import json
from unittest.mock import Mock, patch


def model_response(companies=(), metrics=(), research=(), statements=(), calculation="", export=False, **extra):
    """Explicit simulated model tool arguments; no query-routing heuristics."""
    return {"message": {"content": json.dumps(dict(
        companies=list(companies), reported_metrics=list(metrics),
        research_questions=list(research), statements=list(statements),
        calculation=calculation, export_excel=export, **extra))}}


def planned_call(function, question, response, *args, **kwargs):
    """Exercise mandatory planning with controlled model output and real source tools."""
    planner = Mock()
    planner.chat.return_value = response
    # These tests verify the source tools rather than live model or embedding quality.
    # A successful planner is still mandatory; failed reading preserves the source audit.
    with patch("rag_v3.search.client", return_value=planner), \
         patch("rag_v3.retrieval.client", side_effect=ConnectionError), \
         patch("rag_v3.reader.client", side_effect=ConnectionError), \
         patch("rag_v3.metric_recovery.client", side_effect=ConnectionError), \
         patch("rag_v3.calculation.client") as calculator:
        calculator.return_value.chat.return_value = {"message":{"content":'{"status":"reported"}'}}
        result = function(question, *args, **kwargs)
    planner.chat.assert_called_once()
    return result
