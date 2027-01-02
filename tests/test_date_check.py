from datetime import date, datetime, timezone

import pytest

from date_check import IST, check_date, load_windows, parse_date

WINDOWS = {"clothing": 90}
NOW = datetime(2027, 1, 2, 12, 0, tzinfo=IST)


@pytest.mark.parametrize("text", [
    "2026-12-25", "25/12/2026", "25-12-26", "25.12.2026", "25 Dec 2026", "25-Dec-26",
    "25th December, 2026", "December 25, 2026", "25/12/2026 8:13:39 PM",
])
def test_date_formats(text):
    assert parse_date(text) == [date(2026, 12, 25)]


@pytest.mark.parametrize("text", [
    "", "hello", "31/04/2026", "29/02/2025", "13/13/2026", "20180428/191204", "25/12-2026",
])
def test_date_bad_input_is_not_guessed(text):
    assert parse_date(text) == []
    assert check_date(text, "clothing", NOW, WINDOWS)[0] == "review"


def test_date_leap_day():
    assert parse_date("29/02/2024") == [date(2024, 2, 29)]


def test_date_ambiguous_goes_to_review():
    assert parse_date("03/04/2026") == [date(2026, 3, 4), date(2026, 4, 3)]
    assert check_date("12/11/2026", "clothing", NOW, WINDOWS)[0] == "review"
    assert parse_date("05/05/2026") == [date(2026, 5, 5)]   # same either way


def test_date_window_edges():
    assert check_date("2026-10-04", "clothing", NOW, WINDOWS) == ("pass", "90 days old")
    assert check_date("2026-10-03", "clothing", NOW, WINDOWS)[0] == "reject"
    assert check_date("2027-01-03", "clothing", NOW, WINDOWS)[0] == "review"
    assert check_date("2026-12-25", "cars", NOW, WINDOWS)[0] == "review"


def test_date_today_is_the_indian_date():
    # 20:00 UTC on 1 Jan is already 2 Jan in India
    late_utc = datetime(2027, 1, 1, 20, 0, tzinfo=timezone.utc)
    assert check_date("2027-01-02", "clothing", late_utc, WINDOWS) == ("pass", "0 days old")


def test_date_naive_time_is_refused():
    with pytest.raises(ValueError):
        check_date("2026-12-25", "clothing", datetime(2027, 1, 2), WINDOWS)


def test_date_config_file_loads():
    windows = load_windows()
    assert windows and all(isinstance(v, int) and v > 0 for v in windows.values())