"""Single-machine query worker. Keep GPU-heavy work off the web event loop."""
import logging
import re
from pathlib import Path
from time import perf_counter

import pandas as pd

from rag_v3.query import answer_question
from rag_v3.query_plan import PlanningError
from rag_v3.comparison import comparison_markdown, comparison_audit_markdown
from .context import resolve_question
from .presentation import build_charts, dataframe_markdown, references, stale_sources

LOG = logging.getLogger(__name__)

DEFAULT_SETTINGS = {
    "model":"qwen3:14b", "embed_model":"nomic-embed-text", "vector_backend":"chroma",
    "context":16384, "top_k":8, "top_files":10,
    "fallback_full_files":1, "fallback_full_scan":False,
}


def _prepare_response(result, frames, audit_details, export, standalone, db, started, context_seconds):
    """Format the result, with optional charts and source previews isolated from the answer."""
    payload = {}
    if isinstance(result,pd.DataFrame):
        plan = result.attrs.get("plan")
        content = comparison_markdown(result,plan) if plan and {"metric","candidates","rank_direction"}<=set(result) else dataframe_markdown(result)
        if not frames:
            frames.append(result)
    elif isinstance(result,Path):
        if result.resolve() != export.resolve() or not export.is_file():
            raise ValueError("Unexpected export destination.")
        content = ("### Financial workbook ready\nThe workbook contains reported values, units and source references. "
                   "For full financial statements, source-cell and accounting reconciliation checks must pass before publication.")
        coverage=next((detail for detail in audit_details if detail.startswith("### Export coverage")),None)
        if coverage:
            content += "\n\n"+coverage
        payload["download"] = True
    else:
        content = str(result)
    for frame in frames:
        if {"candidates","source_quote","base"}<=set(frame):
            details = comparison_audit_markdown(frame)
            if details: audit_details.insert(0,details)
    if audit_details:
        audit_details.insert(0,f"### Execution time\nTotal query processing: {perf_counter()-started:.1f}s, including conversation context {context_seconds:.1f}s.")
    audit = "\n\n".join(audit_details)
    if audit: payload["audit"] = audit
    # Presentation enhancements must not discard a completed research answer.
    visual_request = bool(re.search(r"\b(chart|graph|image|visual|plot|figure)\b|\bshow\b.*\b(?:page|slide)\b",standalone,re.I))
    try:
        # Full statements may have hundreds of line items; keep them tabular
        # unless the user explicitly asks for visuals.
        payload["charts"] = []
        for frame in frames:
            plan = frame.attrs.get("plan")
            if visual_request or not getattr(plan,"statements",[]):
                payload["charts"].extend(build_charts(frame))
    except Exception:
        LOG.exception("Could not generate chart presentation")
        payload["charts"] = []
    try:
        payload["sources"] = references(content+"\n"+audit,db)
    except Exception:
        LOG.exception("Could not resolve source preview references")
        payload["sources"] = []
    payload["visual_request"] = visual_request
    return content, payload


def run_job(store, job, db, data_dir, defaults=None, answer=answer_question):
    message_id = job["id"]
    user = store.previous_user(job)
    if not user:
        store.finish(message_id,"No question found.",{},status="error")
        return
    question = user["content"]
    settings = {**DEFAULT_SETTINGS, **(defaults or {}), **job["payload"].get("settings",{})}
    # Previously queued questions can contain a manual mode selection. Web
    # questions always use automatic planning, including after a server restart.
    settings.pop("mode",None)
    settings.pop("llm",None)  # Old queued requests cannot disable model planning.
    vision_model = settings.pop("vision_model",None)
    upload_token = settings.pop("workbook_upload",None)
    upload = Path(data_dir)/"uploads"/(upload_token+".xlsx") if isinstance(upload_token,str) and re.fullmatch(r"[0-9a-f]{32}",upload_token) else None
    def progress(text):
        # Keep the actual execution trace in the server console; the browser
        # only needs the latest status and the completed answer's audit.
        LOG.info("Query %s | %s", message_id, text)
        store.progress(message_id, text)
    standalone = question
    export = None
    started=perf_counter()
    try:
        history = store.relevant_history(job["chat_id"], user["seq"], question)
        # Do not feed superseded evidence into a follow-up context prompt.
        history = [m for m in history if not stale_sources(m,db)]
        if history:
            progress("Resolving conversation context")
            standalone, clarification = resolve_question(question,history,db=db,
                model=settings["model"],context=settings["context"])
            if clarification:
                store.finish(message_id,clarification,{})
                return
        frames = []
        audit_details = []
        context_seconds=perf_counter()-started
        # Explicit workbook requests receive a unique private path. Never let
        # user/model text control a download path or overwrite an existing file.
        export = Path(data_dir) / "exports" / (message_id + ".xlsx")
        options = dict(settings, db=db, progress=progress, on_data=frames.append, on_audit=audit_details.append)
        if vision_model:
            options["fallback_vision_model"] = vision_model
        options["export_destination"] = export
        if upload_token:
            if not upload or not upload.is_file():
                raise LookupError("The attached workbook is unavailable. Attach it again and retry.")
            options["existing_workbook"] = upload
        result = answer(standalone, **options)
        content, payload = _prepare_response(
            result, frames, audit_details, export, standalone, db, started, context_seconds,
        )
        if not store.finish(message_id,content,payload,standalone) and export.is_file():
            export.unlink()
    except Exception as error:
        LOG.exception("Query failed for message %s",message_id)
        if export and export.is_file():
            export.unlink()
        # Expected query errors are useful to the analyst. Internal exceptions
        # can contain private paths or stack traces; keep them in local logs.
        explanation = str(error) if isinstance(error,(PlanningError,LookupError,FileNotFoundError)) else (
            "Query V3 could not finish this request. Check that Ollama and the financial index are available, then try again. Details are in the server console.")
        store.finish(message_id,explanation,{},standalone,status="error")
    finally:
        if upload:
            upload.unlink(missing_ok=True)
