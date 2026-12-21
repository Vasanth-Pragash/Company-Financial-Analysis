# Copyright (c) 2026 Vasanth Pragash
"""One entry point for the complete ingestion run."""
from .enrich import read_file
from .search import client, embed
from .store import DATABASE, ingest
from .vision import enrich_file, local_model

TEXT = "qwen3:14b"
VISION = ("gemma4:12b",)
LEGACY_VISION = ("qwen3-vl:8b", "gemma4:12b")
EMBED = "nomic-embed-text"


def embed_routes(routes, db, model, backend):
    """Embed only approved sources, grouped into one call where names cannot cross scopes."""
    from collections import defaultdict
    grouped = defaultdict(set)
    for company, source, _ in routes:
        grouped[company].add(source)
    if not grouped:
        return 0
    if len(grouped)==1:
        company, sources = next(iter(grouped.items()))
        return embed(company, files=sorted(sources), db=db, model=model, backend=backend)
    # All active documents are safe to embed; one model load and SSD pass for a batch.
    return embed(list(grouped),db=db,model=model,backend=backend)


def _run_exhaustive(company="KVB", *, folder=None, files=None, fiscal_end=3,
               unit_model=None, vision="auto", vision_models=LEGACY_VISION,
               embed_model=EMBED, force=False, retries=1, strict=False, db=DATABASE,
               semantic=True, text_models=("gemma4:12b", TEXT), workers=2, context=16384,
               reuse_completed=False, page_numbers=None, vector_backend="chroma",
               validate_identity=True, validation_model=None, validation_ocr=True, revalidate_identity=False, routes_out=None):
    """Run extraction, optional model review, page transcription and embeddings."""
    if vision not in {"auto", "selective", "all", "off"}:
        raise ValueError("Choose auto, all or off for vision.")
    if not 1 <= workers <= 4:
        raise ValueError("Choose between 1 and 4 model workers.")
    if vector_backend not in {"chroma", "sqlite"}:
        raise ValueError("Choose vector_backend='chroma' or 'sqlite'.")
    if page_numbers is not None and (not semantic or not files):
        raise ValueError("Select a file and enable semantic reading for page_numbers.")
    if vision != "off" and not vision_models:
        raise ValueError("Choose a local vision model or turn vision off.")

    # Check the model inventory before modifying the index. Do not download
    # anything or silently skip a requested model when the server is offline.
    api = None
    if semantic or unit_model or embed_model or vision != "off":
        api = client()
        for model in (unit_model, embed_model):
            if model:
                local_model(api, model)
        available = {m["model"] for m in api.list()["models"]}
        if semantic:
            text_models = [m for m in text_models if m in available]
            if not text_models:
                raise ValueError(f"No text model installed. Available: {available}")
            for model in text_models:
                local_model(api, model)
        if vision != "off":
            vision_models = [m for m in vision_models if m in available]
            if not vision_models:
                raise ValueError(f"No selected vision model installed. Available: {available}")
            for model in vision_models:
                local_model(api, model)

    # Keep model stages sequential so one GPU does not switch models per page.
    print(f"{company} | Reading source files")
    routes = []
    results = ingest(company, folder=folder, db=db, files=files, fiscal_end=fiscal_end,
                     force=force, unit_model=unit_model, validate_identity=validate_identity,
                     validation_model=validation_model, validation_ocr=validation_ocr, revalidate_identity=revalidate_identity, routes=routes)
    if routes_out is not None:
        routes_out.extend(routes)
    summary = {"files": len(results), "updated": 0, "vision_pages": 0,
               "vision_failures": 0, "embedded_pages": 0}
    summary.update(semantic_pages=0, semantic_cached=0, semantic_failures=0,
                   model_facts=0, model_calls=0)
    for assigned, source, message in routes:
        if message != "cached":
            print(f"  {source} | {message}")
            summary["updated"] += 1
        if semantic:
            print(f"{company} | Model reading {source}", flush=True)
            report = read_file(assigned, source, db, text_models=text_models,
                               vision_models=vision_models, vision=vision, workers=workers,
                               context=context, retries=retries, strict=strict,
                               reuse_completed=reuse_completed, page_numbers=page_numbers)
            summary["semantic_pages"] += report["completed"]
            summary["semantic_cached"] += report["cached"]
            summary["semantic_failures"] += report["failed"]
            summary["model_facts"] += report["facts"]
            summary["model_calls"] += report["calls"]
            if report["operational_failures"] and not report["completed"] and not report["cached"]:
                raise RuntimeError(f"All pages failed in {source}. Check Ollama and rerun to resume.")
        elif vision != "off":
            done, failed = enrich_file(assigned, source, db, api, vision_models,
                                       vision, retries, strict)
            summary["vision_pages"] += done
            summary["vision_failures"] += failed

    # Embeddings include the raw text, normalized rows and saved visual reading.
    # A stopped job resumes from the first page without vectors.
    if embed_model:
        print(f"{company} | Embedding with {embed_model} into {vector_backend}")
        summary["embedded_pages"] = embed_routes(routes, db, embed_model, vector_backend)
    return summary


def run_ingest_batch(companies, *, folder=None, files=None, fiscal_end=3,
                     unit_model=None, vision="auto", vision_models=None,
                     embed_model=EMBED, force=False, retries=1, strict=False, db=DATABASE,
                     semantic=True, text_models=("gemma4:12b", TEXT), workers=1, context=8192,
                     reuse_completed=False, page_numbers=None, vector_backend="chroma",
                     strategy="selective", output_tokens=2048, retry_output_tokens=4096,
                     max_side=1600, refresh_enrichment=False,
                     ocr_tessdata=None, visual_request_timeout=180,
                     validate_identity=True, validation_model=None, validation_ocr=True, revalidate_identity=False):
    """Index a corpus, then process visual regions grouped by model, not file.

    Selective is the V3 default. Exhaustive retains the historical all-page
    reader for diagnostics. Fiscal year-end may be a month or company mapping.
    No per-query lazy extraction or image vector database is used.
    """
    from .selective import enrich_batch
    from .regions import tesseract_data
    from .store import as_list

    companies = list(dict.fromkeys(as_list(companies)))
    if not companies:
        raise ValueError("Select at least one company.")
    if len(companies) > 1 and (folder is not None or files is not None or page_numbers is not None):
        raise ValueError("File, folder and page filters require a single company.")
    if strategy not in {"selective", "exhaustive"}:
        raise ValueError("Choose selective or exhaustive ingestion.")
    if vision_models is None:
        vision_models = VISION if strategy == "selective" else LEGACY_VISION
    if vision not in {"auto", "selective", "all", "off"}:
        raise ValueError("Choose auto, all or off for vision.")
    if vector_backend not in {"chroma", "sqlite"}:
        raise ValueError("Choose chroma or sqlite vector backend.")
    if not 1 <= workers <= 4:
        raise ValueError("Choose between 1 and 4 model workers.")
    if page_numbers is not None:
        if not files:
            raise ValueError("Select the exact file for page_numbers.")
        page_numbers = as_list(page_numbers)

    def year_end(company):
        return fiscal_end.get(company, 3) if isinstance(fiscal_end, dict) else fiscal_end

    if strategy == "exhaustive":
        results = {}
        for company in companies:
            routes = []
            results[company] = _run_exhaustive(
                company, folder=folder, files=files, fiscal_end=year_end(company),
                unit_model=unit_model, vision=vision, vision_models=vision_models,
                embed_model=None, force=force, retries=retries, strict=strict, db=db,
                semantic=semantic, text_models=text_models, workers=workers, context=context,
                reuse_completed=reuse_completed, page_numbers=page_numbers,
                vector_backend=vector_backend, validate_identity=validate_identity,
                validation_model=validation_model, validation_ocr=validation_ocr, revalidate_identity=revalidate_identity, routes_out=routes)
            if embed_model:
                results[company]["embedded_pages"] = embed_routes(routes,db,embed_model,vector_backend)
        return results[companies[0]] if len(companies) == 1 else results

    if not 4096 <= context or not 256 <= output_tokens <= retry_output_tokens <= context // 2:
        raise ValueError("Use context >= 4096, with 256 <= output_tokens <= retry_output_tokens <= half the context.")
    if not 800 <= max_side <= 3000:
        raise ValueError("Use 800-3000 pixels per crop.")
    if visual_request_timeout <= 0:
        raise ValueError("Visual request timeout must be positive.")
    effective_vision = vision if semantic else "off"
    api = None
    models = []
    model_revisions = {}
    if effective_vision != "off" or unit_model or embed_model:
        api = client(timeout=visual_request_timeout)
        for model in (unit_model, embed_model):
            if model:
                local_model(api, model)
        if effective_vision != "off":
            inventory = {m["model"]: m.get("digest") or "" for m in api.list()["models"]}
            available = set(inventory)
            models = [model for model in dict.fromkeys(vision_models)
                      if model in available or model + ":latest" in available][:1]
            if not models:
                raise ValueError(f"Install a local vision model from {vision_models}.")
            for model in models:
                local_model(api, model)
                model_revisions[model] = inventory.get(model, inventory.get(model + ":latest", ""))
    if workers != 1:
        print("V3 selective uses one GPU request at a time; workers applies to exhaustive mode.")

    # Stage 1 is CPU/native extraction for the entire selected corpus. Reuse
    # unchanged source data, even though the selective enrichment is new.
    selected, updated, all_routes = [], 0, []
    for company in companies:
        print(f"{company} | Native source extraction", flush=True)
        routes = []
        results = ingest(company, folder=folder, db=db, files=files, fiscal_end=year_end(company),
                         force=force, unit_model=unit_model, validate_identity=validate_identity,
                         validation_model=validation_model, validation_ocr=validation_ocr, revalidate_identity=revalidate_identity, routes=routes)
        all_routes.extend(routes)
        for assigned, source, message in routes:
            selected.append((assigned, source))
            if message != "cached":
                updated += 1
                print(f"  {source} | {message}", flush=True)

    summary = enrich_batch(selected, db, api, models, vision=effective_vision,
                           context=context, output_tokens=output_tokens,
                           retry_output_tokens=retry_output_tokens, max_side=max_side,
                           refresh=refresh_enrichment,
                           page_numbers=page_numbers, strict=strict, model_revisions=model_revisions,
                           tessdata=tesseract_data(ocr_tessdata))
    summary.update(files=len(selected), updated=updated, embedded_pages=0,
                   vision_failures=summary["semantic_failures"], vision_pages=summary["visual_pages"])
    # Embed only once, after all enrichment, avoiding duplicate SSD writes
    # and embedding-model loads between files or companies.
    if embed_model:
        summary["embedded_pages"] = embed_routes(all_routes,db,embed_model,vector_backend)
    return summary


def run_ingest(company="KVB", **options):
    """Single-company V3 ingestion; see run_ingest_batch for settings."""
    return run_ingest_batch(company, **options)
