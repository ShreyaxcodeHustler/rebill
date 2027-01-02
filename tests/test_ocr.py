from extract import fields_from_labels
from ocr import words_from_doctr, words_from_tesseract


def test_ocr_output_drops_empty_rows_and_scales_boxes():
    data = {"text": ["", "Total", "  ", "9.00"], "left": [0, 100, 0, 300],
            "top": [0, 50, 0, 50], "width": [500, 100, 0, 250], "height": [100, 20, 0, 20]}
    words, boxes = words_from_tesseract(data, 500, 100)
    assert words == ["Total", "9.00"]
    assert boxes == [[200, 500, 400, 700], [600, 500, 1000, 700]]


def test_ocr_fields_are_joined_from_bio_labels():
    found = fields_from_labels(["Acme", "Ltd", "x", "9.00"],
                               ["B-COMPANY", "I-COMPANY", "O", "B-TOTAL"])
    assert found["COMPANY"] == ["Acme Ltd"] and found["TOTAL"] == ["9.00"]
    assert found["ORDER_ID"] == []

def test_ocr_doctr_export_is_ordered_and_scaled():
    line = lambda y, *words: {"geometry": ((0.1, y), (0.9, y + 0.05)), "words": [
        {"value": w, "geometry": ((x, y), (x + 0.2, y + 0.05))} for x, w in words]}
    export = {"pages": [{"blocks": [{"lines": [line(0.5, (0.1, "Total"), (0.6, "9.00"))]},
                                    {"lines": [line(0.1, (0.1, "Acme"))]}]}]}
    words, boxes = words_from_doctr(export)
    assert words == ["Acme", "Total", "9.00"]
    assert boxes[0] == [100, 100, 300, 150]