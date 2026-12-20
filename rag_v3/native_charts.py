# Copyright (c) 2026 Vasanth Pragash
"""Conservative native vector-chart extraction using actual marker geometry.

A repeated color is meaningful only within a local composition with a unique
legend and printed values. Never estimate a value from an unlabelled shape.
"""
from collections import defaultdict
from decimal import Decimal
import re

import fitz

from .amounts import currencies, number, scale_of
from .regions import area, shape_clusters, union, visual_shapes
from .semantic import normalized
from .periods import period
from .amounts import units


def text_lines(page, box):
    lines = []
    for block in page.get_text("dict", clip=box, flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
        for item in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in item["spans"]).replace("\x07", "").split())
            if text:
                lines.append((fitz.Rect(item["bbox"]), text))
    return lines


def center(rect):
    return fitz.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)


def legend_label(marker, markers, lines):
    """Find a short label next to the marker, including wrapped legend labels."""
    options = []
    for rect, text in lines:
        dy = abs(center(rect).y - center(marker).y)
        gap = rect.x0 - marker.x1
        if (-2 <= gap <= max(12, marker.width * 1.25)
                and dy <= max(4, marker.height * .65)
                and 1 <= len(text) <= 80 and number(text) is None
                and not re.search(r"^\(?[%\d]", text)):
            options.append((dy + abs(gap), rect, text))
    if not options:
        return None
    _, rect, label = min(options, key=lambda v: v[0])
    following = [(r, t) for r,t in lines if 0 <= r.y0 - rect.y1 + 1 <= max(3,rect.height*.45)
                 and abs(r.x0-rect.x0) <= 5 and len(t) <= 65 and number(t) is None
                 and not any(abs(center(r).y-center(other).y) <= max(4,other.height*.65)
                             and -2 <= r.x0-other.x1 <= max(12,other.width*1.25)
                             for other, _ in markers if other != marker)]
    if following:
        label += " " + min(following, key=lambda v: v[0].y0)[1]
    return rect, label


def adjacent_amount(marker, label_rect, lines):
    """A nearby explicitly printed, currency-scaled amount above a labelled card."""
    candidates = []
    for rect, text in lines:
        if not (-5 <= marker.y0 - rect.y1 <= 20 and
                abs(rect.x0 - marker.x0) <= 18 and len(text) < 50):
            continue
        ccy = currencies(text)
        scale, _ = scale_of(text)
        if len(ccy) != 1 or not scale:
            continue
        match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if not match or number(match.group()) is None:
            continue
        candidates.append((abs(marker.y0-rect.y1), match.group(), next(iter(ccy)) + " " + scale))
    if not candidates:
        return None
    _, raw, unit = min(candidates, key=lambda v:v[0])
    return raw, unit


def composition_from_pdf(page, box, decorations=None):
    """Return independently color-linked printed values, or None if ambiguous.

    Requires a complete, uniquely labelled 100% composition and an explicit
    percent heading. Marker fills must match exactly in the PDF color space.
    A large diagram or an unlabelled wedge is not enough.
    """
    box = fitz.Rect(box)
    lines = text_lines(page, box)
    if not any("%" in text or re.search(r"\bpercent(?:age)?\b", text,re.I) for _,text in lines):
        return None
    markers = []
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        rect = drawing["rect"]
        if (fill is None or not box.intersects(rect) or min(rect.width,rect.height) < 3
                or max(rect.width,rect.height) > 32 or len(drawing.get("items",[])) > 16):
            continue
        markers.append((rect, tuple(round(v,3) for v in fill)))
    # A printed number inside a small colored bubble, not arbitrary overlap
    # with a wedge's broad bounding rectangle.
    values = defaultdict(list)
    for rect, text in lines:
        value = number(text)
        if value is None or not 0 < value <= 100 or len(text) > 8:
            continue
        matches = [(area(m),m,c) for m,c in markers if m.contains(center(rect))
                   and m.width <= max(17,rect.width*3) and m.height <= max(16,rect.height*3)]
        if matches:
            _, marker, color = min(matches,key=lambda x:x[0])
            values[color].append((value,text,marker))
    if len(values) < 2 or any(len(v)!=1 for v in values.values()):
        return None
    if abs(sum(v[0][0] for v in values.values())-100) > Decimal("0.7"):
        return None
    labels = defaultdict(dict)
    amounts = defaultdict(set)
    for marker, color in markers:
        if color not in values or marker == values[color][0][2]:
            continue
        label = legend_label(marker, markers, lines)
        if label is None:
            continue
        label_rect, name = label
        key = normalized(name)
        if not key:
            continue
        labels[color][key] = name
        amount = adjacent_amount(marker,label_rect,lines)
        if amount:
            amounts[color].add(amount)
    if any(len(labels[c])!=1 for c in values):
        return None
    if len({next(iter(labels[c])) for c in values})!=len(values):
        return None
    rows = []
    for color, ((_, raw, marker),) in values.items():
        name = next(iter(labels[color].values()))
        rows.append(dict(label=name,value=raw.rstrip("%"),unit="%",period="",kind="other",scope="",quote=""))
    # If all labels also have unambiguous nearby amounts in the same unit, the
    # independent arithmetic must agree with the color-linked printed shares.
    reconciled = False
    if all(len(amounts[c])==1 for c in values):
        matches = {c:next(iter(amounts[c])) for c in values}
        if len({u for _,u in matches.values()})==1:
            total = sum(number(v) for v,_ in matches.values())
            if total <= 0 or any(abs(values[c][0][0] - 100*number(matches[c][0])/total) > Decimal("0.6") for c in values):
                return None
            for color,(raw,unit) in matches.items():
                rows.append(dict(label=next(iter(labels[color].values())),value=raw,unit=unit,period="",kind="other",scope="",quote=""))
            reconciled = True
    # A second substantial plot or raster image elsewhere in this region may
    # still need vision. It must not disappear just because one pie was decoded.
    bubbles = union([v[0][2] for v in values.values()])
    padding = max(20, bubbles.width*.20, bubbles.height*.20)
    plot = fitz.Rect(bubbles.x0-padding,bubbles.y0-padding,bubbles.x1+padding,bubbles.y1+padding)
    shapes,_,_ = visual_shapes(page,box,decorations)
    other = any(area(g)>900 and min(g.width,g.height)>22 and not plot.intersects(g)
                for g in shape_clusters(shapes,box))
    return dict(box=tuple(box), observations=rows, method="native PDF color-linked legend",
                reconciled_amounts=reconciled, complete=not other,
                transcription="\n".join(f"{r['label']} | {r['value']} | {r['unit']}" for r in rows))


def native_bar_series(page, box, decorations=None, fiscal_end=3):
    """Read a single-series bar chart with explicit native value/date labels.

    The bars establish which printed value belongs to each printed date.
    Require unique one-to-one geometry, consistent scale, a labeled series,
    and no separate unresolved plot. Never calculate numbers from bar height.
    """
    box = fitz.Rect(box)
    lines = text_lines(page, box)
    if sum(bool(period(text, fiscal_end=fiscal_end)) for _,text in lines) < 3:
        return None
    shapes, drawings, plots = visual_shapes(page, page.rect, decorations)
    shapes = [r & box for r in shapes if r.intersects(box)]
    plots = [r for r in plots if box.contains(r)]
    if not plots:
        return None
    results, covered = [], []
    for plot in plots:
        rectangles = [d["rect"] for d in drawings if d.get("fill") is not None
                      and len(d.get("items", [])) == 1 and d["items"][0][0] == "re"
                      and plot.contains(d["rect"]) and min(d["rect"].width, d["rect"].height) >= 7]
        for vertical in (True, False):
            # The plot was already identified as a row of separated bars.
            bars = [r for r in rectangles if abs((r.y1-plot.y1) if vertical else (r.x0-plot.x0)) <= 4]
            bars.sort(key=lambda r: center(r).x if vertical else center(r).y)
            if len(bars) < 3:
                continue
            thickness = min(r.width if vertical else r.height for r in bars)
            if any((b.x0-a.x1 if vertical else b.y0-a.y1) < 1
                   for a,b in zip(bars,bars[1:])):
                continue
            rows, matched = [], set()
            for bar in bars:
                dates, values = [], []
                for i,(rect,text) in enumerate(lines):
                    c = center(rect)
                    delta = abs(c.x-center(bar).x) if vertical else abs(c.y-center(bar).y)
                    if delta > max(4,thickness*.45):
                        continue
                    gap = rect.y0-bar.y1 if vertical else bar.x0-rect.x1
                    printed_period = period(text, fiscal_end=fiscal_end)
                    if printed_period and -3 <= gap <= max(20,thickness*1.8):
                        dates.append((i,text))
                    value = number(text)
                    tip_gap = bar.y0-rect.y1 if vertical else rect.x0-bar.x1
                    if value is not None and not printed_period and -max(10, rect.height) <= tip_gap <= max(20,thickness*.8):
                        values.append((i,text,value))
                if len(dates)!=1 or len(values)!=1:
                    break
                date_i,date = dates[0]
                value_i,raw,val = values[0]
                if date_i in matched or value_i in matched:
                    break
                matched.update((date_i,value_i))
                rows.append((date,raw,val,bar.height if vertical else bar.width))
            if len(rows)!=len(bars) or len({r[0] for r in rows})!=len(rows):
                continue
            # Bar heights/widths are used only as a check on label pairing;
            # values are always the source's printed values.
            if any(row[2] <= 0 for row in rows):
                continue
            ratios = [float(row[2])/row[3] for row in rows]
            if max(ratios) > min(ratios)*1.12:
                continue
            titles = [(rect,text) for rect,text in lines
                      if 0 <= plot.y0-rect.y1 <= max(100,plot.height*.9)
                      and abs(center(rect).x-center(plot).x) <= plot.width*.45
                      and re.search(r"[A-Za-z]",text) and 3<=len(text)<=100
                      and not period(text, fiscal_end=fiscal_end) and number(text) is None]
            if not titles:
                continue
            title_rect,title = max(titles,key=lambda item:item[0].y1)
            # Printed currency/scale or percentage, not a guessed unit.
            unit,_ = units(title, "", rows[0][1])
            if unit == "unknown":
                continue
            if any(units(title, "", row[1])[0] != unit for row in rows):
                continue
            # Refuse extra series or raster-only data over the plot. A
            # nearby table/other diagram remains a separate visual candidate.
            if any(area(fitz.Rect(im["bbox"]) & plot) >= area(plot)*.04
                   for im in page.get_image_info()):
                continue
            results.extend(dict(label=title, value=raw, unit=unit, period=date,
                                kind="other", scope="", quote="")
                           for date,raw,_,_ in rows)
            covered.append(plot)
            break
    if not results:
        return None
    other = any(area(g)>900 and min(g.width,g.height)>22
                and not any(area(g & plot) >= area(g)*.85 for plot in covered)
                for g in shape_clusters(shapes,box))
    return dict(box=tuple(box), observations=results,
                method="native PDF bar/date alignment", reconciled_amounts=False,
                complete=not other and len(covered)==len(plots),
                transcription="\n".join(f"{r['label']} | {r['value']} | {r['unit']} | {r['period']}"
                                        for r in results))
