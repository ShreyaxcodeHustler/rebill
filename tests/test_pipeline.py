from datetime import datetime

from PIL import Image

from date_check import IST
from duplicate_check import SeenBills
from pipeline import decide

NOW = datetime(2027, 1, 2, 12, 0, tzinfo=IST)
IMG = Image.new("L", (100, 100), 200)
GOOD = {"COMPANY": ["Acme"], "DATE": ["25 Dec 2026"], "ORDER_ID": ["OD-1"]}


def run(fields, seen=None, category="clothing"):
    return decide(fields, IMG, category, NOW, seen or SeenBills())["decision"]


def test_pipeline_new_recent_bill_is_approved():
    assert run(GOOD) == "approve"


def test_pipeline_reused_bill_is_rejected():
    seen = SeenBills()
    seen.add(IMG, "Acme", "OD-1", "25/12/2026")
    assert run(GOOD, seen) == "reject"


def test_pipeline_old_bill_is_rejected():
    assert run({**GOOD, "DATE": ["25 Dec 2025"]}) == "reject"


def test_pipeline_missing_or_conflicting_fields_go_to_review():
    assert run({**GOOD, "ORDER_ID": []}) == "review"
    assert run({**GOOD, "DATE": []}) == "review"
    assert run({**GOOD, "DATE": ["25 Dec 2026", "26 Dec 2026"]}) == "review"


def test_pipeline_same_date_written_twice_is_not_a_conflict():
    assert run({**GOOD, "DATE": ["25 Dec 2026", "25/12/2026"]}) == "approve"