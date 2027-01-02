import json

from cord_adapter import cord_to_words


def word(text, row, x0, y0, key=0):
    """Build one CORD word: a 50x20 pixel box with its top-left corner at (x0, y0)."""
    quad = dict(x1=x0, y1=y0, x2=x0 + 50, y2=y0, x3=x0 + 50, y3=y0 + 20, x4=x0, y4=y0 + 20)
    return {"text": text, "row_id": row, "is_key": key, "quad": quad}


def gt(*lines):
    """Build a ground_truth string from (category, [words]) pairs."""
    return json.dumps({"valid_line": [{"category": c, "words": w} for c, w in lines]})


def test_cord_rows_are_put_in_reading_order():
    raw = gt(("menu.price", [word("60.000", 2, 200, 100)]),
             ("menu.nm", [word("TICKET", 1, 150, 50)]),
             ("menu.num", [word("901016", 1, 40, 52)]))
    words, _, tags = cord_to_words(raw, 500, 1000)
    assert words == ["901016", "TICKET", "60.000"]
    assert tags == ["O", "O", "O"]


def test_cord_tags_total_value_not_key_and_scales_boxes():
    raw = gt(("total.total_price", [word("TOTAL", 1, 50, 500, key=1), word("60.000", 1, 250, 500)]))
    words, boxes, tags = cord_to_words(raw, 500, 1000)
    assert tags == ["O", "B-TOTAL"]
    assert boxes[1] == [500, 500, 600, 520]