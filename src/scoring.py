"""Span and value-level scoring, moved out of the training notebook so it can be tested."""
import re


def bio_spans(labels):
    """BIO strings -> set of (field, start, end), end exclusive. A stray I- opens nothing."""
    spans, start, field = set(), None, None
    for i, lab in enumerate(list(labels) + ["O"]):  # final "O" closes a span at the end
        prefix, _, f = lab.partition("-")
        if field is not None and not (prefix == "I" and f == field):
            spans.add((field, start, i))
            start, field = None, None
        if prefix == "B":
            start, field = i, f
    return spans


def norm_value(s):
    """Lowercase, strip edge punctuation and a leading currency mark (RM or Rp)."""
    s = s.lower().strip("[](){}.,:;*# ")
    return re.sub(r"^(rm|rp)[\s.:]*", "", s)


def value_scores(chunk_words, y_true, y_pred, field):
    """Position-free precision/recall/F1 for one field, matched within each chunk."""
    hit_true = n_true = hit_pred = n_pred = 0
    for words, yt, yp in zip(chunk_words, y_true, y_pred):
        t = [norm_value(" ".join(words[s:e])) for g, s, e in bio_spans(yt) if g == field]
        p = [norm_value(" ".join(words[s:e])) for g, s, e in bio_spans(yp) if g == field]
        n_true += len(t)
        n_pred += len(p)
        hit_true += sum(v in p for v in t)
        hit_pred += sum(v in t for v in p)
    r = hit_true / n_true if n_true else 0.0
    p = hit_pred / n_pred if n_pred else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def keep_field(rows, field):
    """Replace every label of other fields with "O" (CORD only has TOTAL gold)."""
    return [[lab if lab.endswith("-" + field) else "O" for lab in row] for row in rows]