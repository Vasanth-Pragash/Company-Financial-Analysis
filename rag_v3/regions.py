# Copyright (c) 2026 Vasanth Pragash
"""CPU-only PDF layout routing using native blocks, vector paths and table geometry.

No full-page model, OCR downloads, or persistent raster files are needed for
layout detection. It is deliberately conservative: complex/unknown regions
are visual candidates, not claimed to be perfectly classified.
"""
from dataclasses import dataclass
from collections import Counter
from math import ceil
import os
from pathlib import Path
import re

import fitz


@dataclass(frozen=True)
class Region:
    box: tuple
    kind: str
    reason: str
    priority: int = 1


def compact(text):
    """Remove PDF alignment whitespace without losing line boundaries."""
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def area(rect):
    return max(0, rect.width) * max(0, rect.height)


def union(rects):
    result = fitz.Rect(rects[0])
    for rect in rects[1:]:
        result |= rect
    return result


def visible_blocks(page, bounds):
    blocks = []
    for b in page.get_text("blocks", flags=fitz.TEXTFLAGS_TEXT):
        rect = fitz.Rect(b[:4]) & bounds
        # Ignore horizontal printing footers and vertical navigation strips.
        # Small two-digit chart labels and short legends are meaningful.
        if area(rect) and rect.width > 3 and rect.height < bounds.height * .85:
            text = compact(b[4])
            if text and (rect.width > 12 or rect.height < 30):
                blocks.append((rect, text))
    return blocks


def path_signature(drawing, bounds):
    """Stable, document-local signature for recurring decorative strokes."""
    if not area(bounds):
        return None
    rect = drawing["rect"]
    # Repeated filled logos, tiny illustrations and template backgrounds
    # are also decorations. Do not suppress substantive interior chart plots
    # merely because the same chart format repeats elsewhere.
    fraction = area(rect & bounds) / area(bounds)
    near_margin = (rect.y0 < bounds.y0 + bounds.height * .10 or
                   rect.y1 > bounds.y1 - bounds.height * .10)
    if drawing.get("fill") is not None:
        if fraction < .5 and (fraction > .012 or not near_margin):
            return None
    items = drawing.get("items", [])
    # Repeated axes/template rules can be ignored, but an interior
    # plotted line or curve is not a reusable decoration solely because
    # its bounding box and number of segments are similar.
    if (drawing.get("fill") is None and not near_margin and .005 < fraction < .5
            and (len(items) > 4 or any(item[0] in {"c", "qu"} for item in items))):
        return None
    # Quantise position relative to the page, not the company's identity.
    box = tuple(round((v - (bounds.x0 if i % 2 == 0 else bounds.y0)) /
                      (bounds.width if i % 2 == 0 else bounds.height) * 1000)
                for i, v in enumerate(rect))
    color = tuple(round(v, 2) for v in (drawing.get("color") or ()))
    fill = tuple(round(v, 2) for v in (drawing.get("fill") or ()))
    return box, len(items), tuple(i[0] for i in items[:8]), color, fill


def recurring_decorations(pdf, sample_size=16):
    """Find repeated template strokes in a bounded sample, with no LLM calls."""
    if len(pdf) < 3:
        return set()
    n = min(len(pdf), sample_size)
    indices = sorted({round(i * (len(pdf) - 1) / (n - 1)) for i in range(n)})
    frequencies = Counter()
    image_frequencies = Counter()
    for index in indices:
        page = pdf[index]
        keys = {path_signature(d, page.rect) for d in page.get_drawings()}
        frequencies.update(keys - {None})
        # Image hashes distinguish reusable layout assets from a chart which
        # happens to occupy the same rectangle as another chart. Hash only
        # pages that contain images, and only once during document sampling.
        if page.get_image_info():
            image_frequencies.update({("image", im.get("digest")) for im in page.get_image_info(hashes=True)
                                      if im.get("digest") is not None
                                      and area(fitz.Rect(im["bbox"]) & page.rect) < area(page.rect)*.08})
    threshold = max(3, ceil(n * .25))
    return ({key for key, frequency in frequencies.items() if frequency >= threshold}
            | {key for key, frequency in image_frequencies.items() if frequency >= threshold})


def visual_shapes(page, bounds, decorations=None):
    """Only meaningful graphical objects, not page backgrounds or table rules."""
    size = area(bounds)
    full = page.rect
    draws = page.get_drawings()
    shapes, bars, bar_plots = [], [], []
    for d in draws:
        if decorations and path_signature(d, page.rect) in decorations:
            continue
        rect = d["rect"] & bounds
        if not area(rect) or min(rect.width, rect.height) < 7:
            continue
        if area(rect) < 50 or area(rect) > size * .65:
            continue
        # Even non-recurring page numbers and small margin logos are not data
        # graphics. Do not remove a substantive chart just because it lies near
        # a page edge; only small peripheral shapes are excluded.
        fraction = area(rect) / area(full)
        near_margin = (rect.y0 < full.y0 + full.height * .10 or
                       rect.y1 > full.y1 - full.height * .10)
        if near_margin and fraction < .012:
            continue
        items = d.get("items", [])
        # Filled non-rectangular paths, plotted lines, and diagram shapes.
        # Plain rectangular cell backgrounds on their own are weak evidence.
        curve = any(item[0] in {"c", "qu"} for item in items)
        # An unfilled rounded page border is not an infographic. A single
        # large, sparse stroke (including a line/curve around the page) is
        # especially likely to be a template decoration.
        if d.get("fill") is None and len(items) <= 4 and area(rect) > size * .08:
            continue
        nonrect = len(items) >= 3 and any(item[0] != "re" for item in items) and (d.get("fill") is not None or curve)
        if (curve or nonrect) and rect.width >= 10 and rect.height >= 10:
            shapes.append(rect)
        elif d.get("fill") is not None and len(items) == 1 and items[0][0] == "re":
            # Native vector bar charts may have only rectangles. Repeated
            # bars of varying length sharing a baseline distinguish them
            # from solid backgrounds and uniformly shaded table rows.
            if min(rect.width, rect.height) >= 7 and area(rect) < size * .075:
                bars.append(rect)
    for axis in (0, 1):
        groups = {}
        for rect in bars:
            baseline = rect.y1 if axis == 0 else rect.x0
            groups.setdefault(round(baseline / 4), []).append(rect)
        for group in groups.values():
            pos = [r.x0 if axis == 0 else r.y0 for r in group]
            lengths = [r.height if axis == 0 else r.width for r in group]
            thickness = [r.width if axis == 0 else r.height for r in group]
            ordered = sorted(group, key=lambda r: r.x0 if axis == 0 else r.y0)
            spaces = [(b.x0-a.x1 if axis == 0 else b.y0-a.y1)
                      for a, b in zip(ordered, ordered[1:])]
            separated = all(gap >= -2 for gap in spaces)
            # Adjacent background cells touch exactly; real stand-alone bars
            # have spacing between categories. Dense stacked/clustered plots
            # with other chart paths can still qualify on the other evidence.
            spaced = sum(gap > max(1, min(thickness)*.06) for gap in spaces) >= 2
            length_counts = Counter(round(length/3) for length in lengths)
            varied = len(length_counts) >= 3 and max(length_counts.values()) < len(lengths)*.7
            if (len(set(round(x / 5) for x in pos)) >= 3 and max(lengths) > min(lengths) * 1.2
                    and max(thickness) <= min(thickness) * 1.6 and separated and (spaced or varied)):
                # Treat all bars sharing an axis as one visual object. A
                # whitespace cut must never split the plot into separate bars.
                plot = union(group)
                shapes.append(plot)
                bar_plots.append(plot)
    known_images = any(key[0] == "image" for key in (decorations or ()))
    for image in page.get_image_info(hashes=known_images):
        if decorations and ("image", image.get("digest")) in decorations:
            continue
        rect = fitz.Rect(image["bbox"]) & bounds
        fraction = area(rect) / size
        if .025 <= fraction <= .85 and min(rect.width, rect.height) >= 45:
            shapes.append(rect)
    return shapes, draws, bar_plots


def gaps(rects, axis):
    """Whitespace cuts do not cross any text block or graphical object."""
    intervals = sorted((r[axis], r[axis + 2]) for r in rects)
    if not intervals:
        return []
    end = intervals[0][1]
    result = []
    for start, stop in intervals[1:]:
        if start > end:
            result.append((start - end, (end + start) / 2))
        end = max(end, stop)
    return result


def columns(rects, bounds):
    # Recursively cut at significant inter-column whitespace. Preserve a
    # spanning chart title/legend and do not impose fixed grid coordinates.
    if not rects:
        return [bounds]
    candidates = [(gap, cut) for gap, cut in gaps(rects, 0)
                  if gap >= max(16, bounds.width * .035)
                  and cut - bounds.x0 >= 85 and bounds.x1 - cut >= 85]
    if not candidates:
        return [bounds]
    _, cut = max(candidates)
    left = fitz.Rect(bounds.x0, bounds.y0, cut, bounds.y1)
    right = fitz.Rect(cut, bounds.y0, bounds.x1, bounds.y1)
    return (columns([r for r in rects if r.x1 <= cut], left)
            + columns([r for r in rects if r.x0 >= cut], right))


def count_numbers(text):
    return len(re.findall(r"(?<!\w)\d[\d,.]*(?:%|\+)?(?!\w)", text))


def overlaps(rect, bounds):
    """Inclusive intersection, including zero-width/height table rules."""
    return (rect.x0 <= bounds.x1 and rect.x1 >= bounds.x0
            and rect.y0 <= bounds.y1 and rect.y1 >= bounds.y0)


def table_lines(draws, bounds):
    """Long horizontal/vertical rules signal a tabular layout, not a chart."""
    return sum(1 for d in draws if overlaps(d["rect"], bounds)
               and (d["rect"].width > 40 and d["rect"].height < 2
                    or d["rect"].height > 30 and d["rect"].width < 2))


def is_dense_table(blocks):
    # Repeated numeric cells across many baselines; not prose containing dates.
    rows = {}
    for rect, text in blocks:
        if re.fullmatch(r"[-+()\d.,%\s]+", text):
            rows.setdefault(round(rect.y0 / 5), set()).add(round(rect.x0 / 8))
    return sum(len(xs) >= 2 for xs in rows.values()) >= 4


def aligned_grid(words, bounds):
    """Repeated numeric columns/rows, even when PDF blocks merge table cells.

    Require rows with a substantial numeric-cell share. Numbers in unrelated
    narrative columns or numbered legal paragraphs are not a table.
    """
    rows = {}
    word_counts = Counter()
    for x0, y0, x1, y1, text, *_ in words:
        if not (bounds.x0 <= (x0 + x1) / 2 <= bounds.x1 and bounds.y0 <= (y0 + y1) / 2 <= bounds.y1):
            continue
        row = round((y0 + y1) / 8)
        word_counts[row] += 1
        if re.fullmatch(r"[-+()]?\d[\d,.]*(?:%|\))?", text):
            rows.setdefault(row, set()).add(round(x1 / 12))
    aligned = [xs for row, xs in rows.items()
               if len(xs) >= 2 and len(xs) / word_counts[row] >= .24]
    column_counts = Counter(x for xs in aligned for x in xs)
    return len(aligned) >= 4 and sum(n >= 3 for n in column_counts.values()) >= 2


def spread_bounds(page, blocks, shapes):
    bounds = page.rect
    if page.rotation or bounds.width / max(1, bounds.height) < 1.42:
        return [bounds]
    # A wide slide is not automatically a two-page spread. Split only if
    # text leaves a genuine central gutter across the content area.
    mid = bounds.x0 + bounds.width / 2
    central = [r for r in [*(r for r, _ in blocks), *shapes] if r.x0 < mid - 5 and r.x1 > mid + 5]
    if not central and any(r.x1 < mid for r, _ in blocks) and any(r.x0 > mid for r, _ in blocks):
        return [fitz.Rect(bounds.x0, bounds.y0, mid, bounds.y1),
                fitz.Rect(mid, bounds.y0, bounds.x1, bounds.y1)]
    return [bounds]


def shape_clusters(shapes, bounds):
    """Merge neighboring graphical parts into candidate plots without merging columns."""
    clusters = []
    # A modest gap allows pie wedges, neighboring bars and diagram components
    # to stay together, but a distant page logo cannot promote unrelated prose.
    distance = max(8, min(bounds.width, bounds.height) * .025)
    for shape in shapes:
        rect = fitz.Rect(shape) & bounds
        merged = True
        while merged:
            merged = False
            for i, other in enumerate(clusters):
                padded = fitz.Rect(other.x0-distance, other.y0-distance,
                                   other.x1+distance, other.y1+distance)
                if padded.intersects(rect):
                    rect |= clusters.pop(i)
                    merged = True
                    break
        clusters.append(rect)
    return clusters


def graph_evidence(column, blocks, shapes, bar_plots):
    """Require a substantive local plot and nearby visual labels.

    Whole-column numeric frequency is not chart evidence: notes, page numbers,
    total rows and tables often contain hundreds of unrelated numbers.
    """
    chart_word = re.compile(r"\b(?:chart|graph|breakdown|distribution|composition|contribution|mix|share|trend|segment|growth|performance)\b", re.I)
    explicit_graph = re.compile(r"\b(?:chart|graph|breakdown|distribution|composition|trend)\b", re.I)
    for shape in shape_clusters(shapes, column):
        # Tiny isolated icons and ornamental lettering cannot trigger vision.
        if min(shape.width, shape.height) < 22 or area(shape) < max(900, area(column) * .004):
            continue
        padding_x = min(column.width * .35, max(35, shape.width * .75))
        padding_y = min(column.height * .18, max(25, shape.height * .4))
        near = fitz.Rect(shape.x0-padding_x, shape.y0-padding_y,
                         shape.x1+padding_x, shape.y1+padding_y) & column
        nearby = [(r, t) for r, t in blocks if r.intersects(near)]
        short_numbers = [(r, t) for r, t in nearby if len(t) < 65 and count_numbers(t)]
        # Numeric labels *inside or directly alongside* the plot, not a table
        # on another portion of the page, are stronger evidence.
        inside = sum(count_numbers(t) for r, t in short_numbers if r.intersects(shape))
        local_numbers = sum(count_numbers(t) for _, t in short_numbers)
        caption = any(len(t) < 100 and chart_word.search(t) for _, t in nearby)
        explicit = any(len(t) < 100 and explicit_graph.search(t) for _, t in nearby)
        bars = any(shape.intersects(p) for p in bar_plots)
        prose = sum(len(t) for _, t in nearby if len(t.split()) >= 14)
        total = sum(len(t) for _, t in nearby)
        mostly_prose = total > 250 and prose / max(total, 1) > .72
        # Substantive textless/raster plots with a short chart caption remain
        # eligible, but an unrelated photo beside a long discussion does not.
        if (inside >= 2 and local_numbers >= 3
                or bars and local_numbers >= 3 and not mostly_prose
                or caption and local_numbers >= 3 and not mostly_prose
                or explicit and not mostly_prose and area(shape) >= area(column)*.04 and total < 350):
            return True
    return False


def analyze(page, *, force_visual=False, native_facts=0, decorations=None):
    """Classify source geometry; static extraction takes priority over vision."""
    bounds = page.rect
    core = fitz.Rect(bounds.x0 + bounds.width * .025, bounds.y0 + bounds.height * .055,
                     bounds.x1 - bounds.width * .025, bounds.y1 - bounds.height * .045)
    blocks = visible_blocks(page, core)
    text = compact(page.get_text())
    if len(text) < 40:
        raster = any(area(fitz.Rect(i["bbox"]) & bounds) >= area(bounds) * .025
                     for i in page.get_image_info())
        if force_visual or raster:
            return [Region(tuple(bounds), "visual", "scan or image-only page", 4)], [], 0
        shapes, _, _ = visual_shapes(page, core, decorations)
        if shapes:
            return [Region(tuple(bounds), "visual", "scan or image-only page", 4)], [], 0
        return [], [], 0
    if not force_visual:
        heading = next((line.strip() for line in text.splitlines() if len(line.strip()) >= 5), "")
        if (re.fullmatch(r"(?:table of contents|contents|agenda|thank you|disclaimer|safe harbor(?: statement)?)[:.]?", heading, re.I)
                and not re.search(r"\b(chart|graph|composition|breakdown|data table)\b", text, re.I)):
            return [], [], 0
    if page.rotation:
        # Rotation alone is not missing data. Native coordinates still retain
        # the text; only explicit all-pages mode forces a generative reading.
        return ([Region(tuple(bounds), "visual", "rotated page (explicit)", 3)] if force_visual else []), [], 0
    shapes, draws, bar_plots = visual_shapes(page, core, decorations)
    words = page.get_text("words") if count_numbers(text) >= 12 else []
    table_candidates, visual = [], []
    for side in spread_bounds(page, blocks, shapes):
        side_core = side & core
        sb = [(r, t) for r, t in blocks if r.intersects(side_core)]
        ss = [r for r in shapes if r.intersects(side_core)]
        grid = is_dense_table(sb) or aligned_grid(words, side_core) or table_lines(draws, side_core) >= 8
        if not force_visual and (grid or native_facts >= 4) and not graph_evidence(side_core, sb, ss, bar_plots):
            table_candidates.append(Region(tuple(side), "table", "numeric grid", 2))
            continue
        rectangles = [r & side_core for r, _ in sb] + [r & side_core for r in ss]
        for column in columns(rectangles, side_core):
            cb = [(r, t) for r, t in sb if r.intersects(column)]
            cs = [r for r in ss if r.intersects(column)]
            dense = is_dense_table(cb) or aligned_grid(words, column) or table_lines(draws, column) >= 8
            graph = graph_evidence(column, cb, cs, bar_plots)
            # Native tabular and textual numeric callouts need positional rows,
            # not a costly model which only repeats values already in the PDF.
            callouts = sum(1 for _, t in cb if len(t) < 65 and count_numbers(t))
            if not force_visual and not graph:
                if dense:
                    table_candidates.append(Region(tuple(column), "table", "numeric grid", 2))
                elif callouts >= 5 and native_facts < 4:
                    table_candidates.append(Region(tuple(column), "positional", "native numeric callouts", 2))
                continue
            objects = [r for r, _ in cb] + cs
            extent = union(objects) if objects else column
            clip = fitz.Rect(extent.x0 - 12, extent.y0 - 15,
                             extent.x1 + 12, extent.y1 + 15) & side
            visual.append(Region(tuple(clip), "visual", "numeric chart or infographic" if graph
                                 else "explicit all-pages mode", 5 if graph else 1))
    if force_visual and not visual:
        visual = [Region(tuple(bounds), "visual", "explicit all-pages mode")]
    visual.sort(key=lambda r: (-r.priority, r.box[0], r.box[1]))
    return visual, table_candidates, 0


def estimated_output(text):
    """Conservative size estimate, not the model's tokenizer.

    A value in delimited evidence carries a label, units and period, so a
    dense table requires much more output than its bare numeric tokens.
    """
    return max(512, len(text) // 4 + 20 * count_numbers(text))


def split_box(box, axis, cut):
    left, right = fitz.Rect(box), fitz.Rect(box)
    left[axis + 2] = cut
    right[axis] = cut
    return left, right


def native_cut(page, box, kind, target_tokens, shapes):
    """Choose a genuine whitespace boundary between substantial content panels."""
    text = region_text(page, box)
    if estimated_output(text) <= target_tokens:
        return None
    if kind == "table":
        # Split only between rows, never through a numeric column. The prompt
        # for each resulting chunk also carries the table's original header.
        objects = [fitz.Rect(w[:4]) for w in page.get_text("words", clip=box)]
        axes = (1,)
    else:
        objects = [fitz.Rect(b[:4]) & box for b in page.get_text("blocks", clip=box,
                                                                flags=fitz.TEXTFLAGS_TEXT)]
        objects += [r & box for r in shapes if r.intersects(box)]
        axes = (0, 1)
    choices = []
    for axis in axes:
        for gap, cut in gaps(objects, axis):
            length = box[axis + 2] - box[axis]
            if min(cut - box[axis], box[axis + 2] - cut) < max(85, length * .18):
                continue
            if gap < (1 if kind == "table" else max(10, length * .025)):
                continue
            left, right = split_box(box, axis, cut)
            a, b = region_text(page, left), region_text(page, right)
            # Do not isolate an ordinary heading, legend, or footer.
            if min(count_numbers(a), count_numbers(b)) < 4:
                continue
            choices.append((min(estimated_output(a), estimated_output(b)), gap, axis, cut))
    if not choices:
        return None
    _, _, axis, cut = max(choices)
    return split_box(box, axis, cut)


def raster_cut(page, box):
    """Find wide empty gutters in image-only pages, without writing images.

    Do not arbitrarily tile a single continuous chart. If no genuine gutter
    separates substantial content, keep the full image and allow more tokens.
    """
    import numpy as np
    if min(box.width, box.height) < 220:
        return None
    scale = min(1.0, 500 / max(box.width, box.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=box,
                          colorspace=fitz.csGRAY, alpha=False)
    ink = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 232
    choices = []
    for axis in (0, 1):
        projection = ink.mean(axis=0 if axis == 0 else 1)
        length = len(projection)
        blank = np.flatnonzero(projection < .004)
        for group in np.split(blank, np.where(np.diff(blank) != 1)[0] + 1):
            if len(group) < max(10, length * .045):
                continue
            middle = (group[0] + group[-1]) / 2
            if not .24 * length <= middle <= .76 * length:
                continue
            index = int(middle)
            left, right = (ink[:, :index], ink[:, index:]) if axis == 0 else (ink[:index], ink[index:])
            if min(left.mean(), right.mean()) < .025:
                continue
            cut = box[axis] + middle / length * (box[axis+2] - box[axis])
            choices.append((len(group) / length, axis, cut))
    if choices:
        _, axis, cut = max(choices)
        return split_box(box, axis, cut)
    return None


def chunk_regions(page, regions, target_tokens, decorations=None):
    """Split high-output regions by content, never by a page/region quota."""
    from dataclasses import asdict
    if not regions:
        return []
    # Only collect extra vector geometry when a dense region might need it.
    shapes = None
    result = []
    for region in regions:
        original = fitz.Rect(region.box)
        header = ""
        if region.kind == "table":
            header = "\n".join(region_text(page, original).splitlines()[:8])[:700]
        queue = [original]
        while queue:
            box = queue.pop(0)
            text = region_text(page, box)
            parts = None
            if len(text) < 40 and "scan or image-only" in region.reason:
                parts = raster_cut(page, box)
            elif estimated_output(text) > target_tokens:
                if shapes is None:
                    shapes, _, _ = visual_shapes(page, page.rect, decorations)
                parts = native_cut(page, box, region.kind, target_tokens, shapes)
            if parts:
                queue[0:0] = list(parts)
            else:
                entry = asdict(region)
                entry["box"] = tuple(box)
                entry["estimated_tokens"] = estimated_output(text)
                if tuple(box) != tuple(original):
                    entry["parent_box"] = tuple(original)
                    if header:
                        entry["header_context"] = header
                result.append(entry)
    return result


def render_region(page, box, max_side=1800):
    """Render a bounded, high-resolution crop in memory only."""
    clip = fitz.Rect(box) & page.rect
    scale = min(4.0, max_side / max(clip.width, clip.height))
    return page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip,
                           alpha=False).tobytes("png")


def region_text(page, box):
    return compact(page.get_text(clip=fitz.Rect(box), sort=True))


def tesseract_data(explicit=None):
    """Use local language data if present; never download or install OCR assets."""
    if explicit:
        path = Path(explicit)
        if not (path / "eng.traineddata").is_file():
            raise FileNotFoundError(f"Missing eng.traineddata in {path}")
        return str(path)
    candidates = [os.environ.get("TESSDATA_PREFIX"),
                  Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR" / "tessdata"]
    return next((str(p) for p in candidates if p and (Path(p) / "eng.traineddata").is_file()), None)


def scan_ocr(page, tessdata):
    """CPU OCR only for a low-text scan, not every image on every page.

    OCR is a review transcription. Skip vision only for clearly text-heavy
    scans; graphics and ambiguous layouts still receive the visual pass.
    """
    if not tessdata:
        return "", False
    tp = page.get_textpage_ocr(language="eng", dpi=150, full=True, tessdata=tessdata)
    text = compact(page.get_text(textpage=tp, sort=True))
    lines = text.splitlines()
    prose = [line for line in lines if len(line.split()) >= 8 and count_numbers(line) <= 2]
    mostly_prose = (len(text) >= 1200 and bool(lines) and len(prose) / len(lines) >= .8
                    and not re.search(r"\b(chart|graph|table|figure|diagram|legend)\b", text, re.I))
    return text, mostly_prose


def parse_tables(page, regions, native_facts):
    """Use PyMuPDF's specialised table parser on plausible unresolved grids.

    Do not replace the existing verified-row rules with a guessed grid. Store
    table reconstructions as additional review evidence. Limit text strategies
    to unresolved pages to avoid a CPU cost on every long financial statement.
    """
    tables = []
    if not regions:
        return tables
    # Avoid processing decorative curves and fills again in the native table
    # finder. Reuse only paths that contain straight grid edges; the text
    # strategy does not need vector paths at all.
    paths = [d for d in page.get_drawings()
             if d.get("fill") is None and any(item[0] in {"l", "re", "qu"} for item in d.get("items", []))]
    for region in regions:
        try:
            clip = fitz.Rect(region.box)
            relevant = [d for d in paths if overlaps(d["rect"], clip)]
            edges = sum(len(d.get("items", [])) for d in relevant)
            found = (page.find_tables(clip=clip, strategy="lines_strict", paths=relevant).tables
                     if edges >= 3 else [])
            if not found and not native_facts:
                found = page.find_tables(clip=clip, strategy="text", paths=[]).tables
            for table in found:
                matrix = table.extract()
                if len(matrix) < 3 or max(map(len, matrix), default=0) < 2:
                    continue
                values = [" | ".join(compact(str(cell or "")).replace("\n", " ") for cell in row)
                          for row in matrix]
                if count_numbers("\n".join(values)) >= 4:
                    tables.append("\n".join(values))
        except (ValueError, RuntimeError, TypeError, AttributeError):
            # Native evidence remains available if a particular PDF uses
            # unsupported drawing commands or an irregular grid.
            continue
    return list(dict.fromkeys(tables))
