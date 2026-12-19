# Copyright (c) 2026 Vasanth Pragash
"""Capture explicitly stated ratios in transcripts as review candidates."""
import re

from .layout import extract, grid_rows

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
