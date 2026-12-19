# Copyright (c) 2026 Vasanth Pragash
"""Rendering and page metadata. Original reports remain read-only."""
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import fitz

from .layout import statement_title


@contextmanager
def rendered_pdf(path):
    """Use the original PDF or a temporary LibreOffice rendering of a deck."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        yield path
        return
    converter = shutil.which("soffice") or r"C:\Program Files\LibreOffice\program\soffice.exe"
    if not Path(converter).exists():
        raise FileNotFoundError("Slide images need LibreOffice. Alternatively supply a PDF export.")
    with tempfile.TemporaryDirectory() as folder:
        profile = (Path(folder) / "profile").as_uri()
        subprocess.run([converter, "-env:UserInstallation=" + profile, "--headless",
                        "--convert-to", "pdf", "--outdir", folder, str(path)],
                       check=True, timeout=180, capture_output=True)
        yield Path(folder) / (path.stem + ".pdf")


def render(pdf, number, max_side=1650):
    page = pdf[number - 1]
    zoom = max_side / max(page.rect.width, page.rect.height)
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png")


def contents(path):
    """Prefer embedded PDF bookmarks over guessing a printed-to-PDF offset."""
    if path.suffix.lower() != ".pdf":
        return {}
    with fitz.open(path) as pdf:
        return {n: text for _, text, n in pdf.get_toc() if n > 0 and statement_title(text)}


def metadata(source, text, bookmark, location):
    name = source.lower()
    types = {"annual": "annual report", "presentation": "presentation",
             "earnings call": "transcript", "financial results": "results"}
    kind = next((v for k, v in types.items() if k in name), "document")
    lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
    heading = bookmark or next((s for s in lines[:8] if statement_title(s)), "")
    printed = ""
    for line in lines[:2] + lines[-2:]:
        footer = re.search(r"^(\d{1,4})\s*(?:[>|]|\s+.*report)|(?:[>|]\s*)(\d{1,4})$", line, re.I)
        if footer:
            printed = footer[1] or footer[2]
    return dict(document_type=kind, heading=heading or (lines or [location])[0][:120],
                printed_page=printed, bookmark=bookmark, statement=statement_title(heading))
