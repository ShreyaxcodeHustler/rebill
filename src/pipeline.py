"""
pipeline.py -- combine the checks into one decision for a bill.

Not checked yet: forgery (Stage 4) and product photos (Stage 5). "approve" only means
the date is inside the window and the bill has not been seen before.
"""
from date_check import check_date, parse_date
from duplicate_check import _clean

RANK = {"pass": 0, "review": 1, "reject": 2}


def _single(values, same=_clean):
    """(value, problem). Several different values for one field are not guessed between."""
    if not values:
        return None, "missing"
    if len({same(v) for v in values}) > 1:
        return None, "conflicting values: " + " / ".join(values)
    return values[0], None


def decide(fields, image, category, now, seen):
    """
    fields: {"COMPANY": [...], "DATE": [...], "ORDER_ID": [...], ...} from extract.predict_fields
    seen:   duplicate_check.SeenBills
    Returns {"decision": approve|review|reject, "reasons": [...], "values": {...}}.
    """
    reasons, worst, values = [], "pass", {}
    for name in ("COMPANY", "DATE", "ORDER_ID"):
        # "25/12/2026" and "25 Dec 2026" are the same date, not a conflict
        same = (lambda v: str(parse_date(v) or _clean(v))) if name == "DATE" else _clean
        values[name], problem = _single(fields.get(name, []), same)
        if problem:
            reasons.append(f"{name}: {problem}")
            worst = "review"

    checks = [("duplicate", seen.check(image, values["COMPANY"], values["ORDER_ID"], values["DATE"]))]
    if values["DATE"]:
        checks.append(("date", check_date(values["DATE"], category, now)))
    for label, (outcome, reason) in checks:
        reasons.append(f"{label}: {reason}")
        worst = max(worst, outcome, key=RANK.get)

    return {"decision": "approve" if worst == "pass" else worst, "reasons": reasons, "values": values}