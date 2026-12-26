import random


def split_receipts(group_ids, val_fraction=0.1, seed=42):
    """Group-aware train/val split. Receipts sharing a group id stay on the same side."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1 (exclusive)")
    n = len(group_ids)
    target = round(n * val_fraction)

    members = {}
    for idx, g in enumerate(group_ids):
        members.setdefault(g, []).append(idx)

    groups = sorted(members)
    random.Random(seed).shuffle(groups)

    val = []
    for g in groups:
        if len(val) >= target:
            break
        val.extend(members[g])

    val_set = set(val)
    train = [i for i in range(n) if i not in val_set]
    return train, sorted(val)

def build_groups(n, pairs):
    """Group id per receipt (smallest index in its group), given duplicate pairs."""
    parent = list(range(n))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:          # shorten the path for next time
            parent[x], x = root, parent[x]
        return root

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            # the larger root points to the smaller, so every root is the
            # smallest index in its group
            parent[max(ra, rb)] = min(ra, rb)

    return [find(i) for i in range(n)]

def make_train_val(n, drop, pairs, val_fraction=0.1, seed=42):
    """Train/val split over receipts 0..n-1: drop some, keep duplicate pairs together."""
    drop = set(drop)
    groups = build_groups(n, pairs)                  # group id per ORIGINAL index
    kept = [i for i in range(n) if i not in drop]
    sub_groups = [groups[i] for i in kept]
    tr, va = split_receipts(sub_groups, val_fraction, seed)   # positions within `kept`
    train = [kept[p] for p in tr]
    val = [kept[p] for p in va]
    return sorted(train), sorted(val)