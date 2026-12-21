# Copyright (c) 2026 Vasanth Pragash
"""Process pages with a bounded queue and checkpoint each completed model read."""
import hashlib
import json
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import fitz
from PIL import Image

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
        text = text[max(1, end - min(250, limit // 10)):]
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


class PageReadError(RuntimeError):
    """Separate document-format problems from server or connection failures."""

    def __init__(self, message, *, content_error, calls):
        super().__init__(message)
        self.content_error = content_error
        self.calls = calls


def region_plans(pdf_page):
    """Prepare overlapping, full-width regions on the PDF-owning thread.

    Full width preserves table columns. Overlap protects rows near a boundary.
    The original page image is cropped in memory only if recovery is needed.
    """
    plans = {}
    for count in (2, 4):
        bands = []
        for i in range(count):
            top = max(0, i / count - 0.045)
            bottom = min(1, (i + 1) / count + 0.045)
            rect = pdf_page.rect
            clip = fitz.Rect(rect.x0, rect.y0 + rect.height * top,
                             rect.x1, rect.y0 + rect.height * bottom)
            # Rotated pages use the visual region and full-page header context.
            text = pdf_page.get_text(clip=clip, sort=True) if not pdf_page.rotation else ""
            bands.append((top, bottom, text))
        plans[count] = bands
    return plans


def cropped_targets(image, bands):
    """Crop original PNG bytes without PyMuPDF access from worker threads."""
    with Image.open(BytesIO(image)) as original:
        width, height = original.size
        targets = []
        for top, bottom, text in bands:
            with original.crop((0, int(top * height), width, min(height, int(bottom * height) + 1))) as crop:
                buffer = BytesIO()
                crop.save(buffer, format="PNG")
                targets.append((text, buffer.getvalue()))
    return targets


def model_read(api, page, pieces, image, models, context, retries):
    """Read a page normally, then split difficult content instead of guessing cells."""
    start = time.monotonic()
    calls = 0

    def read_part(piece, visual, idx, total, regional=False):
        nonlocal calls
        context_only = ""
        if regional:
            context_only = (
                "This is one overlapping region of the target page. Extract only data "
                "visible in this region or present in TARGET text. Do not extract "
                "other page rows. The following full-page text is CONTEXT ONLY; "
                "use it solely to understand headings, units and periods.\n"
                + page["body"][:6000] + "\n")
        user = (f"Company: {page['company']}\nFile: {page['source']}\n"
                f"Location: {page['location']}; part {idx}/{total}\n"
                f"Fiscal year ends in month {page['fiscal_end']}.\n"
                f"Previous page ending (context only): {page.get('previous', '')}\n"
                f"{context_only}TARGET text and layout:\n{piece}\n"
                f"Next page beginning (context only): {page.get('next', '')}")
        if page.get('verified_document_type'):
            user += (f"\nContent-derived document type: {page['verified_document_type']}; "
                     f"reporting period: {page.get('reporting_period') or 'unconfirmed'}. "
                     "Original filename is citation-only; transcribe printed dates, not inferred ones.")
        errors = []
        content_error = False
        for model in models:
            correction = ""
            for _ in range(retries + 1):
                calls += 1
                payload = {"role": "user", "content": user + correction}
                if visual:
                    payload["images"] = [visual]
                try:
                    response = api.chat(model=model, format=SCHEMA, stream=False, keep_alive="5m",
                                        messages=[{"role": "system", "content": PROMPT}, payload],
                                        options={"temperature": 0, "num_ctx": context,
                                                 "num_predict": min(8192, context // 2)},
                                        think=False)
                    if response.get("done_reason") == "length":
                        content_error = True
                        errors.append(f"{model}: Response reached token limit")
                        # Repeating the same output limit is unlikely to help.
                        break
                    data = validate_payload(json.loads(response["message"]["content"]))
                    return model, data
                except (ValueError, KeyError, TypeError) as error:
                    content_error = True
                    correction = ("\nPrevious attempt was invalid. Recheck every table's column "
                                  "count and each row's value count. Use empty strings for actual "
                                  "blank cells and preserve the real columns. Return valid JSON.")
                    errors.append(f"{model}: {str(error)[:200]}")
                except Exception as error:
                    errors.append(f"{model}: {str(error)[:200]}")
        raise PageReadError(" / ".join(errors), content_error=content_error, calls=calls)

    def read_targets(targets, regional=False):
        return [read_part(text, visual, i, len(targets), regional)
                for i, (text, visual) in enumerate(targets, 1)]

    try:
        # On an unusually long image page, do not repeatedly attach the whole image.
        if image and len(pieces) > 1 and page.get("region_plans"):
            raise PageReadError("Large visual page", content_error=True, calls=0)
        outputs = read_targets([(piece, image) for piece in pieces])
        return outputs, calls, time.monotonic() - start
    except PageReadError as error:
        if not error.content_error:
            raise
        last_error = error

    # Content failures are retried using smaller, overlapping targets. A page is
    # complete only after every region validates; no malformed rows are padded.
    for count in (2, 4):
        if image and page.get("region_plans"):
            targets = cropped_targets(image, page["region_plans"][count])
        elif not image and max(map(len, pieces), default=0) >= 600:
            limit = max(300, max(map(len, pieces)) // count)
            targets = [(part, None) for piece in pieces for part in text_parts(piece, limit)]
        else:
            break
        try:
            outputs = read_targets(targets, regional=True)
            return outputs, calls, time.monotonic() - start
        except PageReadError as error:
            last_error = error
            if not error.content_error:
                raise
    raise PageReadError(f"Unresolved structured page after recovery: {last_error}",
                        content_error=True, calls=calls)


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


def checkpoint(con, page, config, output=None, error="", failed_calls=0):
    """Only the main thread writes to SQLite; keep failure details for resumption."""
    if output:
        readings, calls, seconds = output
        facts = [fact for model, data in readings
                 for fact in extract_facts(page, data, model, page["image_used"])]
        summary = "\n".join(data["summary"] for _, data in readings)
        raw = json.dumps(readings, ensure_ascii=False)
        status = "complete"
    else:
        facts, summary, raw, status, calls, seconds = [], "", "[]", "failed", failed_calls, 0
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
        con.execute("DELETE FROM selective_pages WHERE page_id=?", (page["page_id"],))
    return len(facts)


def read_file(company, source, db, *, text_models, vision_models, vision, workers,
              context, retries, strict, reuse_completed=False, page_numbers=None):
    """Render on the main thread (PyMuPDF is not thread-safe); parallelize HTTP."""
    docs = list(pages(company, files=source, db=db))
    if not docs:
        return dict(completed=0, failed=0, cached=0, facts=0, calls=0, operational_failures=0)
    selected = set(page_numbers) if page_numbers is not None else None
    if selected is not None and not selected <= {p["page"] for p in docs}:
        raise ValueError(f"Requested page number is outside {source}: {sorted(selected - {p['page'] for p in docs})}")
    path = Path(docs[0]["path"])
    if digest(path) != docs[0]["digest"]:
        raise ValueError(f"Source changed during ingestion: {source}")
    # Changing prompts, model or settings invalidates just the semantic pass.
    config = hashlib.sha256(json.dumps([PROMPT, SCHEMA, text_models, vision_models,
                                        vision, context, Path(__file__).read_text(encoding="utf8"),
                                        Path(__file__).with_name("semantic.py").read_text(encoding="utf8")],
                                       sort_keys=True).encode()).hexdigest()
    con = connect(db)
    summary = dict(completed=0, failed=0, cached=0, facts=0, calls=0, operational_failures=0)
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
            checkpoint(con, page, config, error=str(exc)[:500], failed_calls=getattr(exc, "calls", 0))
            summary["failed"] += 1
            content_error = isinstance(exc, PageReadError) and exc.content_error
            summary["calls"] += getattr(exc, "calls", 0)
            if content_error:
                # A difficult document page is not an unavailable Ollama server.
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                summary["operational_failures"] += 1
            print(f"  {source} | {page['location']} | FAILED (will retry): {exc}", flush=True)
            if strict:
                raise
            if consecutive_failures >= 3:
                raise RuntimeError("Three consecutive operational failures. Check Ollama, then resume.")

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
                if selected is not None and page["page"] not in selected:
                    continue
                if page["semantic_status"] == "complete" and (reuse_completed or page["semantic_config"] == config):
                    summary["cached"] += 1
                    continue
                previous = docs[idx-1]["body"] if idx else ""
                page["previous"] = previous[:500] + "\n...\n" + previous[-500:] if previous else ""
                page["next"] = docs[idx+1]["body"][:600] if idx+1 < len(docs) else ""
                use_image = pdf is not None and needs_image(page, vision)
                try:
                    image = render(pdf, page["page"]) if use_image else None
                    if image:
                        page["region_plans"] = region_plans(pdf[page["page"] - 1])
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
