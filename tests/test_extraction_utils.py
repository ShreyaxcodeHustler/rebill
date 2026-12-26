import pytest
from extraction_utils import chunk_ranges, normalize_boxes, per_field_report, align_labels
from extraction_utils import make_chunks, decode_predictions
import labels

REAL_NAMES = ["S-COMPANY", "S-DATE", "S-ADDRESS", "S-TOTAL", "O"]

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

def test_align_basic():
    word_ids = [None, 0, 0, 1, 2, 2, 2, None]
    word_labels = [5, 7, 0]
    assert align_labels(word_ids, word_labels) == [-100, 5, -100, 7, 0, -100, -100, -100]

def test_align_only_special_tokens():
    assert align_labels([None, None], []) == [-100, -100]

def test_align_length_matches_word_ids():
    word_ids = [None, 0, 1, 1, 1, 2, None]
    assert len(align_labels(word_ids, [1, 2, 3])) == len(word_ids)

def test_align_label_zero_is_kept():
    # label id 0 is a real label, not "missing"
    assert align_labels([None, 0, None], [0]) == [-100, 0, -100]
def test_make_chunks_single_chunk():
    words = ["ACME", "SDN", "BHD", "TOTAL", "9.00"]
    boxes = [[0, 0, 10, 10]] * 5
    out = make_chunks(words, boxes, [0, 0, 0, 4, 3], REAL_NAMES, size=150)
    assert len(out) == 1
    assert out[0]["words"] == words
    expected = ["B-COMPANY", "I-COMPANY", "I-COMPANY", "O", "B-TOTAL"]
    assert out[0]["labels"] == [labels.LABEL2ID[x] for x in expected]

def test_make_chunks_span_restarts_with_B():
    words = ["a", "b", "c", "d", "e"]
    boxes = [[0, 0, 1, 1]] * 5
    out = make_chunks(words, boxes, [0, 0, 0, 0, 4], REAL_NAMES, size=2)
    assert len(out) == 3
    for c in out:
        assert len(c["words"]) == len(c["boxes"]) == len(c["labels"])
    assert out[1]["labels"] == [labels.LABEL2ID["B-COMPANY"], labels.LABEL2ID["I-COMPANY"]]
    assert out[2]["labels"] == [labels.LABEL2ID["O"]]

def test_make_chunks_clamps_boxes():
    out = make_chunks(["a"], [[-5, 0, 1003, 1200]], [4], REAL_NAMES)
    assert out[0]["boxes"] == [[0, 0, 1000, 1000]]

def test_make_chunks_empty():
    assert make_chunks([], [], [], REAL_NAMES) == []

def test_decode_skips_ignored():
    label_ids = [[-100, 1, -100, 2, 0, -100]]
    pred_ids  = [[0,    1,  1,   2, 3,  0]]
    y_true, y_pred = decode_predictions(pred_ids, label_ids, labels.ID2LABEL)
    assert y_true == [["B-COMPANY", "I-COMPANY", "O"]]
    assert y_pred == [["B-COMPANY", "I-COMPANY", "B-DATE"]]

def test_decode_keeps_chunks_separate():
    label_ids = [[-100, 1, -100], [-100, 3, 4]]
    pred_ids  = [[0, 1, 0], [0, 3, 4]]
    y_true, y_pred = decode_predictions(pred_ids, label_ids, labels.ID2LABEL)
    assert y_true == [["B-COMPANY"], ["B-DATE", "I-DATE"]]
    assert y_pred == y_true

def test_decode_empty():
    assert decode_predictions([], [], labels.ID2LABEL) == ([], [])

def test_decode_length_mismatch_raises():
    with pytest.raises(ValueError):
        decode_predictions([[0, 1]], [[0]], labels.ID2LABEL)
    with pytest.raises(ValueError):
        decode_predictions([[0]], [[0], [1]], labels.ID2LABEL)