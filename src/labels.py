"""
labels.py -- the single place where the label scheme is defined.

Background :
  A token-classification model predicts one label per word. We use BIO tags:
    B-X = first word of a field X, I-X = continuation of the same field, O = not a target.
  Example: "Rs. 1,234.50" after "Total" -> ["B-TOTAL"]; a date "12 Jan 2026" -> B-DATE I-DATE I-DATE.
"""

FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL", "ORDER_ID", "ITEM"]  # 1: the 6 field names: COMPANY, DATE, ADDRESS, TOTAL, ORDER_ID, ITEM

LABELS = ["O"] + [f"{prefix}-{field}" for field in FIELDS for prefix in ("B", "I")]             #         Hint: a list comprehension with two loops, or build it with a normal for-loop.

LABEL2ID = {label:i for i, label in enumerate(LABELS)}  #  3: label string -> integer id (models need numbers). "O" must be 0.
ID2LABEL = {i:label for i, label in enumerate(LABELS)}  #  3b: the reverse mapping.


def to_bio(tag_names, tag_ids):
    """
    SROIE gives each word a tag like "S-COMPANY" (no B-/I-). Convert to BIO.

    tag_names: list mapping id -> name, e.g. ["O", "S-COMPANY", "S-DATE", "S-ADDRESS", "S-TOTAL"]
    tag_ids:   one id per word,        e.g. [1, 1, 0, 2]
    returns:   one BIO label per word, e.g. ["B-COMPANY", "I-COMPANY", "O", "B-DATE"]

    Rule: a word gets B- if the previous word was NOT the same field, else I-.
    """
    #  4: write this. Think about: how do you strip "S-" from the name? What state do you
    # need to remember between words? What should happen after an "O"? What if the field is unknown?
    out = []
    prev = None
    for t in tag_ids:                    # ONE loop; t is one word's tag id
        name = tag_names[t]              # step 1 (done for you)
        if name=="O":
            out.append("O")               # step 2: if name is exactly "O": append "O" to out, reset prev, skip to next word
            prev = None
            continue
        #         (hint: the keyword that jumps to the next loop iteration is `continue`)
        field=name[2:]
        if field not in FIELDS:
            raise ValueError(f"Unknown field {field} in tag_names")
        # step 3:  (slice off the first two characters)

        # step 4: if field is not in FIELDS: raise ValueError(...)

        # step 5: append "I-"+field if field == prev, else "B-"+field; then update prev
        if field==prev:
            out.append("I-"+field)
        else:
            out.append("B-"+field)
        prev=field
    return out                           # outside the loop, so it runs after all words

