import pytest
from extraction_utils import chunk_ranges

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