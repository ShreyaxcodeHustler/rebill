from extract import fields_from_labels
from ocr import words_from_tesseract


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