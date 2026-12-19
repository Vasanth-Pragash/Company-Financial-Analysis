# Copyright (c) 2026 Vasanth Pragash
"""One entry point for the complete ingestion run."""
from .search import client, embed
from .store import DATABASE, ingest
from .unit_review import local_model
from .vision import enrich_file
from .enrich import read_file

TEXT = "qwen3:14b"
VISION = ("gemma4:12b", "qwen3-vl:8b")
EMBED = "nomic-embed-text"


def run_ingest(company="KVB", *, folder=None, files=None, fiscal_end=3,
               unit_model=None, vision="auto", vision_models=VISION,
               embed_model=EMBED, force=False, retries=1, strict=False, db=DATABASE,
               semantic=True, text_models=("gemma4:12b", TEXT), workers=2, context=16384,
               reuse_completed=False, page_numbers=None, vector_backend="chroma"):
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
    results = ingest(company, folder=folder, db=db, files=files, fiscal_end=fiscal_end,
                     force=force, unit_model=unit_model)
    summary = {"files": len(results), "updated": 0, "vision_pages": 0,
               "vision_failures": 0, "embedded_pages": 0}
    summary.update(semantic_pages=0, semantic_cached=0, semantic_failures=0,
                   model_facts=0, model_calls=0)
    for source, message in results:
        if message != "cached":
            print(f"  {source} | {message}")
            summary["updated"] += 1
        if semantic:
            print(f"{company} | Model reading {source}", flush=True)
            report = read_file(company, source, db, text_models=text_models,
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
            done, failed = enrich_file(company, source, db, api, vision_models,
                                       vision, retries, strict)
            summary["vision_pages"] += done
            summary["vision_failures"] += failed

    # Embeddings include the raw text, normalized rows and saved visual reading.
    # A stopped job resumes from the first page without vectors.
    if embed_model:
        print(f"{company} | Embedding with {embed_model} into {vector_backend}")
        summary["embedded_pages"] = embed(company, files=files, db=db, model=embed_model,
                                          backend=vector_backend)
    return summary
