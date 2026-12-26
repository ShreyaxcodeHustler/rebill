import pytest
from splits import split_receipts, build_groups, make_train_val


def test_split_disjoint_and_complete():
    train, val = split_receipts(list(range(100)))
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == list(range(100))

def test_split_size_singletons():
    train, val = split_receipts(list(range(100)), 0.1)
    assert len(val) == 10
    assert len(train) == 90

def test_split_deterministic():
    ids = list(range(100))
    assert split_receipts(ids, 0.1, 42) == split_receipts(ids, 0.1, 42)
    assert split_receipts(ids, 0.1, 42)[1] != split_receipts(ids, 0.1, 1)[1]

def test_split_keeps_groups_together():
    ids = [i // 2 for i in range(100)]          # 50 groups of 2 receipts each
    train, val = split_receipts(ids, 0.1)
    val_set = set(val)
    for g in range(50):
        assert ((2 * g) in val_set) == ((2 * g + 1) in val_set)

@pytest.mark.parametrize("frac", [0, 1, -0.1, 1.5])
def test_split_bad_fraction_raises(frac):
    with pytest.raises(ValueError):
        split_receipts([0, 1, 2], frac)

def test_groups_no_pairs():
    assert build_groups(3, []) == [0, 1, 2]

def test_groups_pair():
    g = build_groups(4, [(0, 2)])
    assert g == [0, 1, 0, 3]

def test_groups_transitive():
    g = build_groups(5, [(0, 1), (1, 2)])
    assert g == [0, 0, 0, 3, 4]

def test_groups_id_is_smallest_index():
    assert build_groups(5, [(4, 1), (1, 3)]) == [0, 1, 2, 1, 1]
def test_mtv_dropped_excluded():
    drop = {3, 50}
    train, val = make_train_val(100, drop, [])
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == [i for i in range(100) if i not in drop]

def test_mtv_val_size_after_drop():
    train, val = make_train_val(100, set(range(10)), [], 0.1)
    assert len(val) == 9
    assert len(train) == 81

def test_mtv_pairs_stay_together():
    pairs = [(0, 1), (2, 3), (10, 11), (20, 21)]
    train, val = make_train_val(100, set(), pairs)
    val_set = set(val)
    for a, b in pairs:
        assert (a in val_set) == (b in val_set)

def test_mtv_pair_with_dropped_member():
    train, val = make_train_val(10, {1}, [(0, 1)])
    assert sorted(train + val) == [0, 2, 3, 4, 5, 6, 7, 8, 9]

def test_mtv_deterministic():
    pairs = [(0, 1)]
    assert make_train_val(100, {5}, pairs, 0.1, 42) == make_train_val(100, {5}, pairs, 0.1, 42)