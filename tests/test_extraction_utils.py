import pytest
from extraction_utils import chunk_ranges, normalize_boxes, per_field_report

def test_empty():
    assert chunk_ranges(0, 150) == []

def test_shorter_than_size():
    assert chunk_ranges(100, 150) == [(0, 100)]

def test_exact_size():
    assert chunk_ranges(150, 150) == [(0, 150)]

def test_one_over():
    assert chunk_ranges(151, 150) == [(0, 150), (150, 151)]

def test_two_chunks():
    assert chunk_ranges(240, 150) == [(0, 150), (150, 240)]

def test_covers_every_word_once():
    for n in (1, 7, 149, 150, 151, 300, 301):
        covered = []
        for s, e in chunk_ranges(n, 150):
            covered.extend(range(s, e))
        assert covered == list(range(n))

def test_bad_size_raises():
    with pytest.raises(ValueError):
        chunk_ranges(10, 0)

def test_in_range_unchanged():
    boxes = [[0, 10, 500, 1000], [100, 200, 300, 400]]
    assert normalize_boxes(boxes) == boxes

def test_clamps_out_of_range():
    assert normalize_boxes([[-5, 0, 1003, 1200]]) == [[0, 0, 1000, 1000]]

def test_does_not_mutate_input():
    boxes = [[-5, 0, 1003, 1200]]
    normalize_boxes(boxes)
    assert boxes == [[-5, 0, 1003, 1200]]

def test_normalize_empty():
    assert normalize_boxes([]) == []

def test_report_boundary_mismatch():
    y_true = [["B-COMPANY", "I-COMPANY", "O", "B-DATE"]]
    y_pred = [["B-COMPANY", "O", "O", "B-DATE"]]
    r = per_field_report(y_true, y_pred)
    assert r["COMPANY"]["f1"] == pytest.approx(0.0)
    assert r["COMPANY"]["support"] == 1
    assert r["DATE"]["f1"] == pytest.approx(1.0)
    assert r["overall"]["f1"] == pytest.approx(0.5)

def test_report_perfect():
    y = [["B-TOTAL", "O", "B-DATE", "I-DATE"]]
    r = per_field_report(y, y)
    assert r["TOTAL"]["f1"] == pytest.approx(1.0)
    assert r["DATE"]["f1"] == pytest.approx(1.0)
    assert r["overall"]["f1"] == pytest.approx(1.0)

def test_report_order_id_field():
    # ORDER_ID contains an underscore; make sure it survives as a key.
    y = [["B-ORDER_ID", "O"]]
    r = per_field_report(y, y)
    assert r["ORDER_ID"]["f1"] == pytest.approx(1.0)