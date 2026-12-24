# Copyright (c) 2026 Vasanth Pragash
"""Parse one bounded cell at a time. Never split or join an entire row."""
import re
from decimal import Decimal

# Accept both 1,234,567 and 12,34,567. A final two-digit group is a
# different convention, allowed only with evidence from neighbouring rows.
GROUPED = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})"
PAIRS = re.compile(r"\d+(?:[ ,]\d{2}){2,}")
MISSING = {"", "-", "–", "—", "n/a", "na", "n.m.", ".."}
SCALES = {
    "thousand": (1_000, r"thousands?|000['’]?s?"),
    "lakh": (100_000, r"lakhs?|lacs?"),
    "million": (1_000_000, r"millions?|mn|mln"),
    "crore": (10_000_000, r"crores?|crs?"),
    "billion": (1_000_000_000, r"billions?|bn"),
    "trillion": (1_000_000_000_000, r"trillions?|tn"),
}
CURRENCY = {"INR": r"₹|\x60|\b(?:rs|inr|rupees?)\b", "USD": r"\bUSD\b|US\$",
            "EUR": r"€|\bEUR\b", "GBP": r"£|\bGBP\b", "$": r"\$"}


def clean(value):
    text = " ".join(str(value).replace("\u2212", "-").split())
    # Preserve the raw cell separately; trailing reference symbols are not digits.
    return text.rstrip("*#+~\u2020\u2021^ ").strip()

def number(raw, *, pairs=False):
    """Return an exact reported number or None. No leading-number guesses."""
    s = clean(raw).lower()
    if s == "nil":
        return Decimal(0)
    s = re.sub(r"\s*(%|bps?|basis points?|times|x|days)$", "", s).strip()
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1].strip()
        # Percentages on investor slides can enclose the percent sign too.
        s = re.sub(r"\s*(%|bps?|basis points?|times|x|days)$", "", s).strip()
    s = re.sub(r"^(?:rs\.?|inr|usd|gbp|eur|[₹$£€])\s*", "", s)
    sign = -1 if negative else 1
    if not negative and s.startswith(("-", "+")):
        sign = -1 if s[0] == "-" else 1
        s = s[1:].strip()

    # Space and comma are grouping marks here, never decimal separators.
    # Mixed formats and arbitrary lists such as "12 34 567 89" stay unresolved.
    if " " in s and "," in s:
        return None
    s = s.replace(" ", ",")
    if pairs and re.fullmatch(r"\d+(?:,\d{2})+", s):
        return sign * Decimal(s.replace(",", ""))
    if re.fullmatch(rf"(?:\d+|{GROUPED})(?:\.\d+)?|\.\d+", s):
        return sign * Decimal(s.replace(",", ""))
    return None


def scales(text):
    # Exclude 000 in 1,000. It is a scale only in a separate unit caption.
    text = re.sub(r"\bRs\.\s*", "Rs ", text, flags=re.I)
    return [(name, factor) for name, (factor, pattern) in SCALES.items()
            if re.search(rf"(?<![\w,.])(?:{pattern})\b", text, re.I)]


def scale_of(text):
    hits = scales(text)
    return hits[0] if len(hits) == 1 else ("", None)


def currencies(text):
    found = {c for c, pat in CURRENCY.items() if re.search(pat, text, re.I)}
    if "USD" in found:
        found.discard("$")
    return found


def is_caption(text):
    """Accept unit headings, excluding currency amounts in notes or prior rows."""
    if not text or len(text) > 140:
        return False
    # A digit other than a scale marker is usually a comparison or a footnote.
    without_scale = re.sub(r"(?<![.,\d])000\b", "", text)
    if re.search(r"[1-9]", without_scale):
        return False
    if re.fullmatch(r"percent(?:age)?", text, re.I):
        return True
    if re.fullmatch(r"\(?\s*(?:%|bps?|basis points?|times|multiple[s]?|x|days|count)\s*\)?",text,re.I):
        return True
    if currencies(text) or re.search(r"\b000['’]?s?\b", text, re.I):
        return True
    # Do not treat a standalone 'Cr' (credit) or 'Mn' inside prose as a scale.
    return bool(scales(text)) and bool(re.search(
        r"\bin\s+(?:crs?|mn|bn|mln|tn)\b|\b(?:thousands?|lakhs?|lacs?|crores?|millions?|billions?|trillions?)\b",
        text, re.I))


def units(caption, label, raw):
    """Return display unit and multiplier to base units (ratios as fractions)."""
    row = f"{label} {raw}"
    if re.search(r"\bbps?\b|basis points?", row, re.I):
        return "bps", Decimal("0.0001")
    if "%" in row or re.search(r"\bpercent(?:age)?\b", row, re.I):
        return "%", Decimal("0.01")
    # A ratio is not necessarily a percent. Only explicit printed multiples,
    # counts or day units establish a dimension for otherwise custom metrics.
    if re.search(r"(?:\(\s*(?:x|times|multiple[s]?)\s*\)|\d\s*(?:x|times)\s*$)", row,re.I):
        return "multiple", Decimal(1)
    if re.search(r"\bdays\b",label,re.I) or re.search(r"\d\s*days\s*$",raw,re.I):
        return "days",Decimal(1)
    if re.fullmatch(r"\(?\s*(?:x|times|multiple[s]?)\s*\)?",caption,re.I):
        return "multiple",Decimal(1)
    if re.fullmatch(r"\(?\s*(?:days|count)\s*\)?",caption,re.I):
        return caption.strip("() ").lower(),Decimal(1)
    candidates = currencies(row) or currencies(caption)
    if len(candidates) > 1:
        return "unknown", None
    currency = next(iter(candidates), "")
    if re.search(r"\b(?:eps|per (?:equity )?share)\b", label, re.I):
        return (currency + " per share").strip(), Decimal(1)
    if re.search(r"^(?:number of |no\. of |employees$|branches$|atms$)", label, re.I):
        return "count", Decimal(1)
    if re.search(r"^\s*(?:percent|%)(?:\s|$)", caption, re.I) and not currency:
        return "%", Decimal("0.01")
    available = scales(label) or scales(caption)
    if len(available) > 1:
        return "unknown", None
    if available:
        scale, factor = available[0]
        return f"{currency} {scale}".strip(), Decimal(factor)
    if currency and not re.search(r"million|thousand|lakh|crore|billion|000", caption, re.I):
        return currency, Decimal(1)
    return "unknown", None
