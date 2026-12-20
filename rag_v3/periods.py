# Copyright (c) 2026 Vasanth Pragash
"""Keep the printed heading alongside a searchable period."""
import calendar
import re
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
YEAR = r"(?:19\d{2}|20\d{2}|\d{2})"

# Keep duration separate from the date: March 2026 can be both Q4 and FY26.
DURATION = (r"quarter(?:ly| ended)?|(?:three|3)[ -]?months?(?: ended)?|3M|"
            r"half[- ]year(?:ly| ended)?|(?:six|6)[ -]?months?(?: ended)?|6M|"
            r"(?:nine|9)[ -]?months?(?: ended)?|9M|"
            r"(?:full |fiscal |financial )?year(?:ly| ended)?|annual(?:ly)?|"
            r"(?:twelve|12)[ -]?months?(?: ended)?|12M|year[ -]to[ -]date|YTD")


def dated_period(stamp, y, month, group, fiscal_end):
    """Interpret an explicitly labelled date by the reporting duration."""
    fy = y + int(month > fiscal_end)
    offset = (month - fiscal_end) % 12 or 12
    if re.fullmatch(r"quarter(?:ly| ended)?|(?:three|3)[ -]?months?(?: ended)?|3M", group, re.I) and offset % 3 == 0:
        return f"Q{offset // 3} FY{fy}"
    if re.fullmatch(r"half[- ]year(?:ly| ended)?|(?:six|6)[ -]?months?(?: ended)?|6M", group, re.I) and offset % 6 == 0:
        return f"H{offset // 6} FY{fy}"
    if re.fullmatch(r"(?:nine|9)[ -]?months?(?: ended)?|9M", group, re.I):
        return f"9M FY{fy}" if offset == 9 else ""
    if re.fullmatch(r"(?:full |fiscal |financial )?year(?:ly| ended)?|annual(?:ly)?|(?:twelve|12)[ -]?months?(?: ended)?|12M", group, re.I):
        return f"FY{fy}" if offset == 12 else ""
    if re.fullmatch(r"year[ -]to[ -]date|YTD", group, re.I):
        return {3:f"Q1 FY{fy}", 6:f"H1 FY{fy}", 9:f"9M FY{fy}", 12:f"FY{fy}"}.get(offset, "")
    return stamp


def year(s):
    return int(s) if len(s) == 4 else 2000 + int(s)


def period(text, group="", fiscal_end=3):
    """Only convert a calendar date to a quarter when the header says so."""
    s = text.strip(" *†‡^.").replace("’", "'")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?: 00:00:00)?", s):
        try:
            stamp = date.fromisoformat(s[:10])
        except ValueError:
            return ""
        return dated_period(s[:10],stamp.year,stamp.month,group,fiscal_end)
    s = re.sub(r"^(?:as (?:at|on|of)|at|year ended)\s+", "", s, flags=re.I)
    match = re.fullmatch(rf"(Q[1-4]|H[12]|9M)?\s*[-/]?\s*(FY)?\s*'?\s*({YEAR})(?:\s*[-/]\s*({YEAR}))?", s, re.I)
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
    return dated_period(stamp,y,month,group,fiscal_end)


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
