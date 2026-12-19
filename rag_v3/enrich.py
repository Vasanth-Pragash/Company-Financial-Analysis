# Copyright (c) 2026 Vasanth Pragash
"""Process pages with a bounded queue and checkpoint each completed model read."""
import hashlib
import json
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import fitz

from .semantic import PROMPT, SCHEMA, extract_facts, validate_payload
from .sources import rendered_pdf, render
from .store import connect, pages, digest
from .search import client


def text_parts(text, limit=14000):
    """Split unusually large sheets/text documents without dropping the tail."""
    text = text or ""
    while len(text) > limit:
        end = text.rfind("\n", 0, limit)
        if end < limit // 2:
            end = limit
        yield text[:end]
        # Small overlap retains sentences spanning the boundary.
        text = text[max(1, end - 250):]
    yield text


def needs_image(page, mode):
    if mode == "off":
        return False
    if Path(page["path"]).suffix.lower() not in {".pdf", ".ppt", ".pptx"}:
        return False
    if mode == "all" or page["warning"]:
        return True
    if page["document_type"] in {"presentation", "results"} or page["statement"]:
        return True
    if page["document_type"] == "transcript":
        return False
    # Every page still gets a model call. Use images when layout is important,
    # without rendering hundreds of ordinary annual-report narrative pages.
    if json.loads(page["facts"]):
        return True
    return bool(re.search(r"\b(?:chart|graph|table|figures in|particulars)\b", page["body"], re.I))


def model_read(api, page, pieces, image, models, context, retries):
    """Make a model call for every text part, with an image where appropriate."""
    start = time.monotonic()
    calls = 0
    outputs = []
    for idx, piece in enumerate(pieces, 1):
        user = (f"Company: {page['company']}\nFile: {page['source']}\n"
                f"Location: {page['location']}; part {idx}/{len(pieces)}\n"
                f"Fiscal year ends in month {page['fiscal_end']}.\n"
                f"Previous page ending (context only): {page.get('previous', '')}\n"
                f"TARGET text and layout:\n{piece}\n"
                f"Next page beginning (context only): {page.get('next', '')}")
        errors = []
        for model in models:
            payload = {"role": "user", "content": user}
            if image:
                payload["images"] = [image]
            for _ in range(retries + 1):
                calls += 1
                try:
                    response = api.chat(model=model, format=SCHEMA, stream=False, keep_alive="5m",
                                        messages=[{"role": "system", "content": PROMPT}, payload],
                                        options={"temperature": 0, "num_ctx": context,
                                                 "num_predict": min(8192, context // 2)},
                                        think=False)
                    if response.get("done_reason") == "length":
                        raise ValueError("Response reached token limit")
                    data = validate_payload(json.loads(response["message"]["content"]))
                    outputs.append((model, data))
                    break
                except Exception as error:
                    errors.append(f"{model}: {str(error)[:200]}")
            else:
                continue
            break
        else:
            # A partial response is not marked complete. Revisit on next run.
            raise RuntimeError(" / ".join(errors))
    return outputs, calls, time.monotonic() - start


def prepare(con, page):
    """Read the original coordinate groups as an additional model input."""
    blob = con.execute("SELECT layout FROM artifacts WHERE page_id=?", (page["page_id"],)).fetchone()[0]
    tables = json.loads(zlib.decompress(blob))
    aligned = "\n".join(" | ".join(cell[2] for cell in row) for table in tables for row in table)
    # Full native text is always included; coordinates are hints for row/column mapping.
    text = page["body"]
    if aligned.strip() and aligned.strip() != text.strip():
        text += "\n\nAligned source lines:\n" + aligned
    return list(text_parts(text))


def checkpoint(con, page, config, output=None, error=""):
    """Only the main thread writes to SQLite; keep failure details for resumption."""
    if output:
        readings, calls, seconds = output
        facts = [fact for model, data in readings
                 for fact in extract_facts(page, data, model, page["image_used"])]
        summary = "\n".join(data["summary"] for _, data in readings)
        raw = json.dumps(readings, ensure_ascii=False)
        status = "complete"
    else:
        facts, summary, raw, status, calls, seconds = [], "", "[]", "failed", 0, 0
    with con:
        previous = con.execute("SELECT status FROM semantic_pages WHERE page_id=?", (page["page_id"],)).fetchone()
        # A failed re-read must not destroy a previous successful extraction.
        if error and previous and previous[0] == "complete":
            return 0
        con.execute("""INSERT OR REPLACE INTO semantic_pages
                    (page_id,config,status,summary,facts,response,error,calls,seconds)
                    VALUES(?,?,?,?,?,?,?,?,?)""",
                    (page["page_id"], config, status, summary, json.dumps(facts, ensure_ascii=False),
                     raw, error, calls, seconds))
        con.execute("DELETE FROM vectors WHERE page_id=?", (page["page_id"],))
    return len(facts)


def read_file(company, source, db, *, text_models, vision_models, vision, workers,
              context, retries, strict):
    """Render on the main thread (PyMuPDF is not thread-safe); parallelize HTTP."""
    docs = list(pages(company, files=source, db=db))
    if not docs:
        return dict(completed=0, failed=0, cached=0, facts=0, calls=0)
    path = Path(docs[0]["path"])
    if digest(path) != docs[0]["digest"]:
        raise ValueError(f"Source changed during ingestion: {source}")
    # Changing prompts, model or settings invalidates just the semantic pass.
    config = hashlib.sha256(json.dumps([PROMPT, SCHEMA, text_models, vision_models,
                                        vision, context, Path(__file__).read_text(encoding="utf8"),
                                        Path(__file__).with_name("semantic.py").read_text(encoding="utf8")],
                                       sort_keys=True).encode()).hexdigest()
    con = connect(db)
    summary = dict(completed=0, failed=0, cached=0, facts=0, calls=0)
    consecutive_failures = 0
    queue = []
    pool = ThreadPoolExecutor(max_workers=workers)

    def finish():
        nonlocal consecutive_failures
        page, future = queue.pop(0)
        try:
            result = future.result()
            summary["facts"] += checkpoint(con, page, config, result)
            summary["completed"] += 1
            summary["calls"] += result[1]
            consecutive_failures = 0
            print(f"  {source} | {page['location']} | {result[1]} model calls, "
                  f"{sum(len(d['observations']) + sum(len(t['rows']) for t in d['tables']) for _, d in result[0])} rows/observations "
                  f"| {result[2]:.1f}s", flush=True)
        except Exception as exc:
            checkpoint(con, page, config, error=str(exc)[:500])
            summary["failed"] += 1
            consecutive_failures += 1
            print(f"  {source} | {page['location']} | FAILED: {exc}", flush=True)
            if strict:
                raise
            if consecutive_failures >= 3:
                raise RuntimeError("Three consecutive model failures. Check Ollama, then resume.")

    try:
        with ExitStack() as stack:
            pdf = None
            if any(needs_image(p, vision) for p in docs):
                try:
                    rendered = stack.enter_context(rendered_pdf(path))
                    pdf = stack.enter_context(fitz.open(rendered))
                except FileNotFoundError as exc:
                    # Native slide text is still sent to the model. Report
                    # the unavailable visual component explicitly.
                    if strict:
                        raise
                    print(f"  {source} | image unavailable: {exc}", flush=True)
            for idx, page in enumerate(docs):
                if page["semantic_config"] == config and page["semantic_status"] == "complete":
                    summary["cached"] += 1
                    continue
                previous = docs[idx-1]["body"] if idx else ""
                page["previous"] = previous[:500] + "\n...\n" + previous[-500:] if previous else ""
                page["next"] = docs[idx+1]["body"][:600] if idx+1 < len(docs) else ""
                use_image = pdf is not None and needs_image(page, vision)
                try:
                    image = render(pdf, page["page"]) if use_image else None
                except Exception as exc:
                    checkpoint(con, page, config, error=f"Render failed: {exc}")
                    summary["failed"] += 1
                    print(f"  {source} | {page['location']} | render failed: {exc}", flush=True)
                    if strict:
                        raise
                    continue
                page["image_used"] = use_image
                models = vision_models if use_image else text_models
                pieces = prepare(con, page)
                # Bound memory and concurrent GPU requests. The GPU often
                # prefers one request, so workers is configurable.
                queue.append((page, pool.submit(model_read, client(), page, pieces,
                                                image, models, context, retries)))
                if len(queue) >= workers:
                    finish()
            while queue:
                finish()
    finally:
        # On interruption, already committed pages survive and unfinished
        # requests are not allowed to write into the database.
        pool.shutdown(wait=False, cancel_futures=True)
        con.close()
    return summary
