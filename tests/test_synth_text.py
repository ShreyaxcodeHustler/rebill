import random
from collections import defaultdict

from labels import LABEL2ID
from synth_text import generate_invoice, bio_labels


def make(n=300, seed=0):
    rng = random.Random(seed)
    return [generate_invoice(rng) for _ in range(n)]


def spans(words, labels):
    """Independent span reader: BIO strings -> {field: [text, ...]}."""
    out, cur_f, cur = defaultdict(list), None, []
    for w, lab in list(zip(words, labels)) + [("", "O")]:   # sentinel closes the last span
        pre, _, f = lab.partition("-")
        if cur_f is not None and not (pre == "I" and f == cur_f):
            out[cur_f].append(" ".join(cur))
            cur_f, cur = None, []
        if pre == "B":
            cur_f, cur = f, [w]
        elif pre == "I" and cur_f == f:
            cur.append(w)
    return out


def test_bio_labels_basic():
    assert bio_labels(["COMPANY", "COMPANY", None, "DATE", "TOTAL", "TOTAL"]) == [
        "B-COMPANY", "I-COMPANY", "O", "B-DATE", "B-TOTAL", "I-TOTAL"]


def test_spans_recover_truth():
    for inv in make():
        got = spans(inv["words"], inv["labels"])
        for field, expected in inv["truth"].items():
            assert got[field] == expected, (field, got[field], expected)


def test_no_unexpected_fields():
    for inv in make(100):
        assert set(spans(inv["words"], inv["labels"])) == {"COMPANY", "ADDRESS", "ORDER_ID", "DATE", "TOTAL", "ITEM"}


def test_lengths_and_label_ids():
    for inv in make(100):
        assert len(inv["words"]) == len(inv["labels"])
        assert all(lab in LABEL2ID for lab in inv["labels"])


def test_deterministic():
    a = generate_invoice(random.Random(7))
    b = generate_invoice(random.Random(7))
    assert a["words"] == b["words"] and a["labels"] == b["labels"]
    assert a["words"] != generate_invoice(random.Random(8))["words"]


def test_total_amount_appears_once():
    for inv in make(200):
        amount = inv["truth"]["TOTAL"][0].split()[-1]
        assert inv["words"].count(amount) == 1


def test_variety():
    invs = make(400)
    id_lengths = {len(i["truth"]["ORDER_ID"][0].split()) for i in invs}
    assert id_lengths == {1, 3}                                   # single-word and multi-word ids both occur
    assert len({i["truth"]["ORDER_ID"][0][:2] for i in invs}) >= 3  # several id formats
    assert {len(i["truth"]["ITEM"]) for i in invs} == {1, 2, 3, 4}


def test_hard_negatives_are_background():
    for inv in make(100):
        for w, lab in zip(inv["words"], inv["labels"]):
            if w.startswith(("INV-", "SKU-")):
                assert lab == "O"
