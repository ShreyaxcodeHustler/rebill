import pytest
import labels

NAMES = ["O", "S-COMPANY", "S-DATE", "S-ADDRESS", "S-TOTAL"]
REAL_SROIE_NAMES = ["S-COMPANY", "S-DATE", "S-ADDRESS", "S-TOTAL", "O"]



def test_adjacent_same_field():
    assert labels.to_bio(NAMES, [1, 1, 0, 2, 3, 3, 4]) == [
        "B-COMPANY", "I-COMPANY", "O", "B-DATE", "B-ADDRESS", "I-ADDRESS", "B-TOTAL"]


def test_o_resets_span():
    # Two dates separated by an O: the second one starts a NEW span, so B-DATE, not I-DATE.
    assert labels.to_bio(NAMES, [2, 0, 2]) == ["B-DATE", "O", "B-DATE"]


def test_label_count():
    # 1 "O" + 6 fields x 2 tags (B- and I-) = 13
    assert len(labels.LABELS) == 13
    assert labels.LABEL2ID["O"] == 0


def test_label_order():
    assert labels.LABELS[:5] == ["O", "B-COMPANY", "I-COMPANY", "B-DATE", "I-DATE"]


def test_unknown_field_raises():
    # The test passes only if to_bio raises ValueError. If it returns normally, the test fails.
    with pytest.raises(ValueError):
        labels.to_bio(["O", "S-WEIRD"], [1])

def test_real_sroie_order():
    assert labels.to_bio(REAL_SROIE_NAMES, [4, 0, 0, 4, 1]) == [
        "O", "B-COMPANY", "I-COMPANY", "O", "B-DATE"]