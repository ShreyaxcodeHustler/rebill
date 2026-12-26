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