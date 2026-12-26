import json
import os
from splits import make_train_val

N_TRAIN = 626   # verified train size

with open("data/dup_clusters.json") as f:
    clusters = json.load(f)      # JSON turns the (split, index) tuples into lists

# Train receipts that also appear in test: drop them from training.
drop = {idx for cluster in clusters["mixed"] for split, idx in cluster if split == "train"}

# Duplicate groups inside train: keep each group on one side of the split.
pairs = []
for cluster in clusters["within_train"]:
    first = cluster[0][1]
    for _, idx in cluster[1:]:
        pairs.append((first, idx))

train_idx, val_idx = make_train_val(N_TRAIN, drop, pairs, 0.1, 42)

print("dropped:", len(drop), "| train:", len(train_idx), "| val:", len(val_idx))
assert set(drop).isdisjoint(train_idx) and set(drop).isdisjoint(val_idx)
assert set(train_idx).isdisjoint(val_idx)
assert sorted(train_idx + val_idx + sorted(drop)) == list(range(N_TRAIN))

os.makedirs("splits", exist_ok=True)
with open("splits/split_v1.json", "w") as f:
    json.dump({"train": train_idx, "val": val_idx, "dropped": sorted(drop),
               "seed": 42, "val_fraction": 0.1}, f)
print("wrote splits/split_v1.json")