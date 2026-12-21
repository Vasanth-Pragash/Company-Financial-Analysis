# Copyright (c) 2026 Vasanth Pragash
"""Read source files, render pages, collect metadata and extract transcript facts."""
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import fitz

from .layout import extract, grid_rows, pdf_rows, statement_title


def document(path):
    """Yield a source location, full text and zero or more independent grids."""
    ext = path.suffix.lower()
    if ext == ".ppt":
        # Older PowerPoint slides need conversion before text extraction.
        with rendered_pdf(path) as pdf:
            for n, (_, text, tables) in enumerate(document(pdf), 1):
                yield f"slide {n}", text, tables
        return

    if ext == ".pdf":
        with fitz.open(path) as pdf:
            if pdf.needs_pass:
                raise ValueError(f"Password required for {path.name}")
            for p in pdf:
                rows = pdf_rows(p)
                # Keep vertical text and footnotes in the full-document view.
                text = p.get_text(sort=True)
                yield f"p. {p.number+1}", text, [rows]
        return

    if ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8-sig")
        tables = []
        for block in text.split("\n\n"):
            matrix = [s.strip().strip("|").split("|") for s in block.splitlines() if "|" in s]
            if matrix:
                tables.append(grid_rows(matrix))
        yield "text", text, tables
        return

    if ext == ".xlsx":
        from openpyxl import load_workbook
        from decimal import Decimal
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book:
                matrix = []
                for row in sheet:
                    values = []
                    for cell in row:
                        value = cell.value
                        # Excel stores 3.77% as 0.0377. Restore the printed
                        # convention before applying the shared unit logic.
                        if isinstance(value, (int, float)) and "%" in cell.number_format:
                            value = f"{Decimal(str(value)) * 100:f}%"
                        values.append("" if value is None else str(value))
                    matrix.append(values)
                yield sheet.title, table_text([matrix]), [grid_rows(matrix)]
        finally:
            book.close()
        return

    if ext in {".xls", ".csv"}:
        import pandas as pd
        sheets = ({"CSV": pd.read_csv(path, header=None, keep_default_na=False, dtype=str)}
                  if ext == ".csv" else pd.read_excel(path, sheet_name=None, header=None,
                                                       keep_default_na=False, dtype=object))
        for name, frame in sheets.items():
            yield name, frame.to_csv(index=False, header=False), [grid_rows(frame.values)]
        return

    if ext == ".docx":
        from docx import Document
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs)
        tables = [[[c.text for c in row.cells] for row in t.rows] for t in doc.tables]
        yield "document", text + "\n" + table_text(tables), [grid_rows(t) for t in tables]
        return

    if ext == ".pptx":
        from pptx import Presentation
        for n, slide in enumerate(Presentation(path).slides, 1):
            text = "\n".join(s.text for s in slide.shapes if s.has_text_frame)
            tables = [[[c.text for c in row.cells] for row in s.table.rows]
                      for s in slide.shapes if s.has_table]
            yield f"slide {n}", text + "\n" + table_text(tables), [grid_rows(t) for t in tables]
        return
    raise ValueError(f"Convert {path.name} to PDF or PPTX before indexing.")


def table_text(tables):
    return "\n".join(" | ".join(row) for t in tables for row in t)


# Rendering and source metadata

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


# Transcript extraction

# Keep guidance, movements and comparative ranges out of reported metrics.
RATIO = re.compile(
    r"\b(NIM|net interest margin|ROE|ROA|GNPA|NNPA|cost of funds|cost of deposits)"
    r"(?: for the quarter)?\s+(?:was|is|at|stood at|stands at|came in at)\s+"
    r"(\d{1,2}(?:\.\d+)?\s*%)(?!\s*(?:to|-))", re.I)


def transcript_facts(source, text, fiscal_end):
    # A transcript filename is weaker evidence than a printed period heading.
    quarter = re.search(r"\bQ[1-4]\s*FY\s*\d{2,4}\b", source, re.I)
    if not quarter:
        return
    for line_no, line in enumerate(text.splitlines(), 1):
        line = " ".join(line.split())
        if re.search(r"guidance|target|forecast|prior|last year|previous quarter|expect", line, re.I):
            continue
        for match in RATIO.finditer(line):
            # Reuse the same number parser and percentage conversion as tables.
            grid = grid_rows([["Metric", quarter[0]], [match[1], match[2]]])
            for fact in extract(grid, fiscal_end):
                fact.update(line=line_no, status="transcript review", unit_source="inline %",
                            caption=line, heading=quarter[0] + " (filename)")
                yield fact
