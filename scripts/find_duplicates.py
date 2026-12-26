from collections import defaultdict
from datasets import load_dataset

NEAR_THRESHOLD = 0.9   # my choice, untested; check flagged pairs by eye


def signature(words):
    return " ".join(" ".join(words).lower().split())


def jaccard(a, b):
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


data = {}
for split in ("train", "test"):
    ds = load_dataset("mp-02/sroie", split=split).remove_columns("image")
    data[split] = [row["words"] for row in ds]

sigs = {s: [signature(w) for w in data[s]] for s in data}
sets = {s: [set(x.lower() for x in w) for w in data[s]] for s in data}


def by_signature(sig_list):
    m = defaultdict(list)
    for i, s in enumerate(sig_list):
        m[s].append(i)
    return m


# Exact duplicates inside each split
for split in ("train", "test"):
    groups = [idxs for idxs in by_signature(sigs[split]).values() if len(idxs) > 1]
    print(f"{split}: exact duplicate groups: {len(groups)}")
    print(groups[:10])

# Exact duplicates between train and test
train_map = by_signature(sigs["train"])
cross = [(train_map[s], j) for j, s in enumerate(sigs["test"]) if s in train_map]
print("train vs test exact duplicates:", len(cross))
print(cross[:10])


def near_within(split):
    out = []
    n = len(sets[split])
    for i in range(n):
        for j in range(i + 1, n):
            if sigs[split][i] != sigs[split][j]:
                sim = jaccard(sets[split][i], sets[split][j])
                if sim >= NEAR_THRESHOLD:
                    out.append((i, j, round(sim, 3)))
    return sorted(out, key=lambda t: -t[2])


def near_cross():
    out = []
    for i in range(len(sets["train"])):
        for j in range(len(sets["test"])):
            if sigs["train"][i] != sigs["test"][j]:
                sim = jaccard(sets["train"][i], sets["test"][j])
                if sim >= NEAR_THRESHOLD:
                    out.append((i, j, round(sim, 3)))
    return sorted(out, key=lambda t: -t[2])


near_train = near_within("train")
print("train near duplicates (not exact):", len(near_train))
print(near_train[:10])

near_test = near_within("test")
print("test near duplicates (not exact):", len(near_test))
print(near_test[:10])

near_x = near_cross()
print("train vs test near duplicates (not exact):", len(near_x))
print(near_x[:10])

# The pairs flagged earlier by eye
for a, b in [(12, 15), (16, 18)]:
    sim = jaccard(sets["train"][a], sets["train"][b])
    same = sigs["train"][a] == sigs["train"][b]
    print(f"train ({a}, {b}): jaccard={sim:.3f}, identical text={same}")