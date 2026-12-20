"""Targeted, query-local original-page recovery; never writes to the index."""
from decimal import Decimal
from dataclasses import replace
from pathlib import Path
import re

import fitz

from .amounts import number, units
from .layout import (cell_units, extract, grid_rows, line_text, pdf_rows,
                     row_qualification, table_footnotes, unit_heading)
from .metrics import metric_name, compatible_unit, metric_rule
from .periods import period
from .table_validation import dated_header, word_rows


RENDERABLE = {".pdf", ".ppt", ".pptx"}
NONACTUAL_HEADING = re.compile(
    r"\b(?:forecast|projected|estimate[ds]?|guidance|target|budget|pro forma)\b|\bFY\s*\d{2,4}[EF]\b", re.I)


def is_visual_candidate(page):
    """Select pages where images can add information beyond ordinary prose."""
    return Path(page.get("path", "")).suffix.lower() in RENDERABLE and (
        page.get("warning") or page.get("selective_route") == "visual"
        or page.get("selective_quality") in {"review", "partial", "failed"}
        or len(page.get("body", "").strip()) < 80 or dated_header(page.get("body", "")))


def read_original_tables(page):
    """Try two independently aligned native PDF views and explicit grid edges.

    Do not render PowerPoint just to repeat its already indexed native cells.
    Opening original PDFs is inexpensive and only happens on selected gaps.
    """
    if Path(page["path"]).suffix.lower() != ".pdf":
        return []
    title = page.get("bookmark") or page.get("heading") or page["location"]
    if NONACTUAL_HEADING.search(title):
        return []
    with fitz.open(page["path"]) as pdf:
        source = pdf[page["page"] - 1]
        layouts = [("original PDF coordinates", pdf_rows(source)),
                   ("original PDF word coordinates", word_rows(source))]
        # Prefer real cell borders, not invented text-based table boundaries.
        try:
            paths = [d for d in source.get_drawings() if d.get("fill") is None
                     and any(item[0] in {"l", "re", "qu"} for item in d.get("items", []))]
            if sum(len(d.get("items", [])) for d in paths) >= 3:
                for table in source.find_tables(strategy="lines_strict", paths=paths).tables:
                    matrix = table.extract()
                    if len(matrix) >= 2 and max(map(len, matrix), default=0) >= 2:
                        layouts.append(("original PDF grid borders", grid_rows(matrix)))
        except (ValueError, TypeError, RuntimeError, AttributeError):
            pass
        return [(method, cell) for method, rows in layouts
                for cell in extract(rows, page["fiscal_end"], title)]


def verified_table_rows(page, records, task, scope, question):
    """Accept only geometrically tied, exact metric, period, unit and scope.

    Conflicting interpretations remain separate; the comparison layer will
    withhold them rather than choose one arbitrarily.
    """
    rule = metric_rule(task.metric, question)
    if getattr(task, "unit_kind", "auto") != "auto":
        rule = replace(rule, unit_kind=task.unit_kind)
    for method, cell in records:
        if (cell.get("status") != "parsed" or cell.get("base") is None
                or metric_name(cell.get("label", "")) != task.metric
                or cell.get("period") != task.period
                or (scope and cell.get("scope") != scope)
                or not compatible_unit(rule, cell["unit"])
                or NONACTUAL_HEADING.search(cell.get("heading", ""))):
            continue
        row = {**cell, **{k: page[k] for k in ("company", "source", "page", "location", "digest")}}
        for field in ("reported", "multiplier", "base"):
            row[field] = Decimal(row[field])
        row.update(kind="actual", recovery_source=method, status="source text verified; original table coordinates")
        yield row


def same_text(left, right):
    return " ".join(str(left).casefold().split()) == " ".join(str(right).casefold().split())


def verify_visual_cell(page, claim, task, scope, question):
    """Check a model-located table cell using independently measured coordinates.

    This handles isolated or poorly segmented tables that do not meet the
    normal parser's whole-table requirements. The image model identifies the
    printed header/row; the original PDF must prove their exact association.
    Unlabelled charts, raster-only tables and ambiguous headers remain review.
    """
    if Path(page["path"]).suffix.lower() != ".pdf":
        return None
    label, heading, raw, printed_unit = (claim.get(key) for key in ("label", "header", "value", "unit"))
    if not all(isinstance(item, str) and 0 < len(item) <= 200 for item in (label, heading, raw, printed_unit)):
        return None
    wanted = number(raw)
    if (wanted is None or metric_name(label) != task.metric
            or period(heading, fiscal_end=page["fiscal_end"]) != task.period):
        return None
    rule = metric_rule(task.metric, question)
    if getattr(task, "unit_kind", "auto") != "auto":
        rule = replace(rule, unit_kind=task.unit_kind)
    claimed_unit, claimed_factor = units(printed_unit, "", raw)
    if claimed_factor is None or not compatible_unit(rule, claimed_unit):
        return None
    matches = []
    with fitz.open(page["path"]) as pdf:
        source = pdf[page["page"] - 1]
        for rows in (pdf_rows(source), word_rows(source)):
            headers = [(i, cell) for i, row in enumerate(rows) for cell in row if same_text(cell.text, heading)]
            labels = [(i, cell) for i, row in enumerate(rows) for cell in row if same_text(cell.text, label)]
            # Never choose between repeated headers/labels on a page using the
            # model's assertion alone. The whole-table parser handles them.
            if len(headers) != 1 or len(labels) != 1:
                continue
            (header_i, header_cell), (row_i, label_cell) = headers[0], labels[0]
            if row_i <= header_i or header_cell.center <= label_cell.right:
                continue
            if any(other.center > label_cell.right and period(other.text, fiscal_end=page["fiscal_end"])
                   for row in rows[header_i+1:row_i] for other in row):
                continue  # another dated column heading appears before the row
            amounts = [cell for cell in rows[row_i] if cell.center > label_cell.right and number(cell.text) is not None]
            if not amounts:
                continue
            chosen = min(amounts, key=lambda cell: abs(cell.center - header_cell.center))
            spacing = min((abs(chosen.center - cell.center) for cell in amounts if cell != chosen), default=100)
            if (number(chosen.text) != wanted or abs(chosen.center - header_cell.center) > min(30, spacing * .35)):
                continue
            # A standalone FY heading beneath a duration group is not proof
            # of an annual amount; require the whole-table parser in that case.
            if task.period.startswith("FY") and any(
                re.search(r"\b(?:Q[1-4]|H[12]|9M|6M|quarter|half.year|nine months|six months|YTD)\b", other.text, re.I)
                and abs(other.center-header_cell.center) <= spacing * .45
                for row in rows[max(0, header_i-3):header_i] for other in row):
                continue
            # If another dated heading is closer to this amount, the selected
            # value does not belong to the model's requested header.
            if any(other != header_cell and period(other.text, fiscal_end=page["fiscal_end"])
                   and abs(other.center - chosen.center) <= abs(header_cell.center - chosen.center)
                   for other in rows[header_i]):
                continue
            near = rows[max(0, header_i-3):header_i+1]
            context = " ".join([page.get("heading", ""), *(line_text(row) for row in near)])
            scopes = set(re.findall(r"\b(standalone|consolidated)\b", context.lower()))
            if len(scopes) > 1 or (scope and scopes != {scope}) or NONACTUAL_HEADING.search(context):
                continue
            captions = {unit_heading(cell.text) for row in near for cell in row
                        if cell.center < header_cell.center - spacing * .35 and unit_heading(cell.text)}
            column_units = {unit_heading(cell.text) for row in near for cell in row
                            if abs(cell.center-header_cell.center) <= min(30, spacing*.35) and unit_heading(cell.text)}
            if len(captions) > 1 or len(column_units) > 1:
                continue
            unit, factor, _ = cell_units(next(iter(captions), ""), next(iter(column_units), ""), label_cell.text, chosen.text)
            if factor is None or unit != claimed_unit or factor != claimed_factor:
                continue
            basis, qualification = row_qualification(chosen.text, label_cell.text, table_footnotes(rows[row_i+1:]))
            matches.append(dict(company=page["company"], source=page["source"], page=page["page"],
                location=page["location"], digest=page["digest"], label=label_cell.text, period=task.period,
                heading=header_cell.text, raw=chosen.text, reported=wanted, base=wanted*factor,
                multiplier=factor, unit=unit, scope=next(iter(scopes), ""), kind="actual", statement="",
                section="", status="source text verified; image-located table coordinates", basis=basis,
                qualification=qualification, recovery_source="image-located original table coordinates",
                source_quote=f"{header_cell.text} | {label_cell.text} | {chosen.text} | {unit}"))
    # Different geometric interpretations must not be silently reconciled.
    if matches and len({(row["base"], row["unit"], row["scope"], row["basis"]) for row in matches}) == 1:
        return matches[0]
    return None
