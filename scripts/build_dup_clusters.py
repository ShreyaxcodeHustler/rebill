import json
import os
from collections import defaultdict
from datasets import load_dataset
from splits import build_groups


def norm(s):
    return " ".join(s.lower().split())


def field_text(words, tags, names, field):
    return norm(" ".join(w for w, t in zip(words, tags) if names[t] == field))


entries = []   # (split, index, (company, date, total), full text)
for split in ("train", "test"):
    ds = load_dataset("mp-02/sroie", split=split).remove_columns("image")
    names = ds.features["ner_tags"].feature.names
    for i, row in enumerate(ds):
        w = row["words"]
        key = tuple(field_text(w, row["ner_tags"], names, f)
                    for f in ("S-COMPANY", "S-DATE", "S-TOTAL"))
        entries.append((split, i, key, norm(" ".join(w))))

n = len(entries)
pairs = []
for pos in (2, 3):                       # 2 = (company, date, total) key, 3 = full text
    buckets = defaultdict(list)
    for p, e in enumerate(entries):
        k = e[pos]
        if pos == 2 and not all(k):      # skip receipts with a missing field tag
            continue
        buckets[k].append(p)
    for members in buckets.values():
        for m in members[1:]:
            pairs.append((members[0], m))

group = build_groups(n, pairs)
by_group = defaultdict(list)
for p, g in enumerate(group):
    by_group[g].append(p)

within_train, within_test, mixed = [], [], []
for members in by_group.values():
    if len(members) < 2:
        continue
    labelled = [(entries[p][0], entries[p][1]) for p in members]
    kinds = {s for s, _ in labelled}
    if kinds == {"train"}:
        within_train.append(labelled)
    elif kinds == {"test"}:
        within_test.append(labelled)
    else:
        mixed.append(labelled)

for name, lst in (("within train", within_train), ("within test", within_test),
                  ("train+test (leak candidates)", mixed)):
    print(f"{name}: {len(lst)} clusters, {sum(len(c) for c in lst)} receipts")
    print(lst[:30])

os.makedirs("data", exist_ok=True)
with open("data/dup_clusters.json", "w") as f:
    json.dump({"within_train": within_train, "within_test": within_test,
               "mixed": mixed}, f)