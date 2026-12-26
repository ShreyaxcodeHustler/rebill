"""
labels.py -- the single place where the label scheme is defined.

BIO tags: B-X = first word of field X, I-X = continuation, O = not a target.
Example: a date "12 Jan 2026" -> B-DATE I-DATE I-DATE.
"""

FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL", "ORDER_ID", "ITEM"]

# "O" first so LABEL2ID["O"] == 0, then a B-/I- pair per field in FIELDS order.
LABELS = ["O"] + [f"{prefix}-{field}" for field in FIELDS for prefix in ("B", "I")]

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}


def to_bio(tag_names, tag_ids):
    """
    Convert SROIE per-word tags ("S-COMPANY", no B-/I-) to BIO labels.

    tag_names: list mapping id -> name, in the dataset's own order. Read it from the
               dataset (features["ner_tags"].feature.names); never hardcode it.
               Real SROIE: ["S-COMPANY", "S-DATE", "S-ADDRESS", "S-TOTAL", "O"]
    tag_ids:   one id per word, e.g. [0, 0, 4, 1]
    returns:   one BIO label per word, e.g. ["B-COMPANY", "I-COMPANY", "O", "B-DATE"]

    A word gets B- if the previous word was not the same field, else I-.
    An "O" resets the span. Raises ValueError on a field not in FIELDS.
    """
    out = []
    prev = None
    for t in tag_ids:
        name = tag_names[t]
        if name == "O":
            out.append("O")
            prev = None
            continue
        field = name[2:]
        if field not in FIELDS:
            raise ValueError(f"Unknown field {field} in tag_names")
        out.append(("I-" if field == prev else "B-") + field)
        prev = field
    return out