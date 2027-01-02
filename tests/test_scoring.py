from scoring import bio_spans, keep_field, norm_value, value_scores


def test_scoring_bio_spans_ignores_stray_inside_tag():
    assert bio_spans(["O", "I-DATE", "B-TOTAL", "I-TOTAL"]) == {("TOTAL", 2, 4)}


def test_scoring_norm_value_strips_currency():
    assert norm_value("Rp. 45,500") == "45,500"
    assert norm_value("RM9.00") == "9.00"


def test_scoring_value_match_ignores_position():
    result = value_scores([["45,500", "x", "45,500"]],
                          [["B-TOTAL", "O", "O"]], [["O", "O", "B-TOTAL"]], "TOTAL")
    assert result["f1"] == 1.0


def test_scoring_value_wrong_amount_and_extra_prediction():
    result = value_scores([["10", "20"]], [["B-TOTAL", "O"]], [["B-TOTAL", "B-TOTAL"]], "TOTAL")
    assert (result["precision"], result["recall"]) == (0.5, 1.0)


def test_scoring_keep_field_drops_other_fields():
    assert keep_field([["B-DATE", "B-TOTAL", "O"]], "TOTAL") == [["O", "B-TOTAL", "O"]]