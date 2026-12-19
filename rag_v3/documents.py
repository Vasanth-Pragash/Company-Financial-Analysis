# Copyright (c) 2026 Vasanth Pragash
"""File readers share a simple interface: location, complete text, tables."""
import fitz

from .layout import grid_rows, pdf_rows
from .sources import rendered_pdf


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
