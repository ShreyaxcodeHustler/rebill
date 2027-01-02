"""
date_check.py -- Stage 2: read the bill date and check it is inside the category's window.

Rule: never guess. A date that is unreadable or has two possible meanings goes to human review.
"""
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# India has no daylight saving, so a fixed offset is exact (and needs no tzdata on Windows)
IST = timezone(timedelta(hours=5, minutes=30))
CONFIG = Path(__file__).resolve().parents[1] / "config" / "date_windows.json"

MONTHS = {}
for number, name in enumerate(["january", "february", "march", "april", "may", "june", "july",
                               "august", "september", "october", "november", "december"], 1):
    MONTHS[name] = MONTHS[name[:3]] = number
MONTHS["sept"] = 9

# A time after the date ("25/12/2018 8:13:39 PM") is allowed and ignored
TIME = r"(?:[ ,T]+\d{1,2}:\d{2}(?::\d{2})?(?: ?[ap]\.?m\.?)?)?"


def _valid(year, month, day):
    """The date, or None if it does not exist (31/04, 29 Feb in a non-leap year)."""
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _year(text):
    return int(text) + 2000 if len(text) == 2 else int(text)


def parse_date(text):
    """
    Returns every date the text could mean, as a sorted list:
      [] = unreadable or impossible, [d] = certain, [d1, d2] = ambiguous.
    """
    s = " ".join(str(text).strip().lower().split())
    found = set()

    # Year first: 2026-01-12, 2026/01/12
    if m := re.fullmatch(r"(\d{4})([-/.])(\d{1,2})\2(\d{1,2})" + TIME, s):
        found.add(_valid(int(m[1]), int(m[3]), int(m[4])))
    # Numbers with the year last: could be day/month or month/day
    elif m := re.fullmatch(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})" + TIME, s):
        a, b, year = int(m[1]), int(m[3]), _year(m[4])
        found.add(_valid(year, b, a))   # day first
        found.add(_valid(year, a, b))   # month first
    # 12 Jan 2026, 28-May-25, 12th January, 2026
    elif m := re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[ -]([a-z]+)\.?,?[ -](\d{4}|\d{2})" + TIME, s):
        if m[2] in MONTHS:
            found.add(_valid(_year(m[3]), MONTHS[m[2]], int(m[1])))
    # January 12, 2026
    elif m := re.fullmatch(r"([a-z]+)\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})" + TIME, s):
        if m[1] in MONTHS:
            found.add(_valid(int(m[3]), MONTHS[m[1]], int(m[2])))

    return sorted(d for d in found if d is not None)


def load_windows(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_date(text, category, now, windows=None):
    """
    Returns (decision, reason). decision is "pass", "review" or "reject".
    now must be timezone-aware; "today" is the date in India at that moment.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    windows = load_windows() if windows is None else windows
    if category not in windows:
        return "review", "unknown category"

    candidates = parse_date(text)
    if not candidates:
        return "review", "date unreadable or impossible"
    if len(candidates) > 1:
        return "review", "ambiguous date: " + " or ".join(d.isoformat() for d in candidates)

    age = (now.astimezone(IST).date() - candidates[0]).days
    if age < 0:
        return "review", "date is in the future"
    if age > windows[category]:
        return "reject", f"{age} days old, limit is {windows[category]}"
    return "pass", f"{age} days old"