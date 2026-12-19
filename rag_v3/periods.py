# Copyright (c) 2026 Vasanth Pragash
"""Keep the printed heading alongside a searchable period."""
import calendar
import re
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
YEAR = r"(?:19\d{2}|20\d{2}|\d{2})"


def year(s):
    return int(s) if len(s) == 4 else 2000 + int(s)


def period(text, group="", fiscal_end=3):
    """Only convert a calendar date to a quarter when the header says so."""
    s = text.strip(" *†‡^.").replace("’", "'")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?: 00:00:00)?", s):
        return s[:10]
    s = re.sub(r"^(?:as (?:at|on|of)|at|year ended)\s+", "", s, flags=re.I)
    match = re.fullmatch(rf"([QH][1-4])?\s*[-/]?\s*(FY)?\s*'?\s*({YEAR})(?:\s*[-/]\s*({YEAR}))?", s, re.I)
    if match:
        part, fy, first, last = match.groups()
        if not part and not fy and len(first) < 4:
            return ""
        if last and year(last) != year(first) + 1:
            return ""
        prefix = part.upper() + " " if part else ""
        return f"{prefix}FY{year(last or first)}"

    numeric = re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", s)
    named = re.fullmatch(rf"(?:(\d{{1,2}})(?:st|nd|rd|th)?[- ]+)?({MONTH})\.?[- ,']+(?:(\d{{1,2}}),?\s+)?({YEAR})", s, re.I)
    if numeric:
        day, month, y = map(int, numeric.groups())
        if month > 12 and day <= 12:
            day, month = month, day
    elif named:
        before, name, after, y = named.groups()
        day = int(before or after or 0)
        month, y = MONTHS[name[:3].lower()], year(y)
    else:
        return ""
    try:
        stamp = date(y, month, day).isoformat() if day else f"{y}-{month:02}"
    except ValueError:
        return ""
    fy = y + int(month > fiscal_end)
    offset = (month - fiscal_end) % 12 or 12
    if re.search(r"quarter|three months", group, re.I) and offset % 3 == 0:
        return f"Q{offset // 3} FY{fy}"
    if re.search(r"half|six months", group, re.I) and offset % 6 == 0:
        return f"H{offset // 6} FY{fy}"
    return stamp


def matches(actual, requested, fiscal_end=3):
    """An annual request can also select the fiscal closing date."""
    wanted = period(requested) or requested
    if actual == wanted:
        return True
    if re.fullmatch(r"FY\d{4}", wanted):
        y = int(wanted[2:])
        end = date(y, fiscal_end, calendar.monthrange(y, fiscal_end)[1])
        return actual == end.isoformat()
    return False
