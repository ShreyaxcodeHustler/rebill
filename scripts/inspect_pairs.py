import os
from datasets import load_dataset
from PIL import Image

os.makedirs("data/dup_check", exist_ok=True)
ds = {s: load_dataset("mp-02/sroie", split=s) for s in ("train", "test")}
names = ds["train"].features["ner_tags"].feature.names   # read from the dataset

PAIRS = [
    (("train", 235), ("train", 237)),
    (("train", 444), ("train", 445)),
    (("train", 16), ("train", 18)),
    (("train", 12), ("train", 15)),
    (("train", 277), ("train", 452)),
    (("train", 471), ("train", 472)),
    (("train", 453), ("test", 176)),
    (("train", 486), ("test", 289)),
]


def field_text(row, field):
    return " ".join(w for w, t in zip(row["words"], row["ner_tags"]) if names[t] == field)


for (sa, a), (sb, b) in PAIRS:
    ra, rb = ds[sa][a], ds[sb][b]
    print(f"\n{sa}[{a}]  vs  {sb}[{b}]")
    for f in ("S-COMPANY", "S-DATE", "S-TOTAL"):
        print(f"  {f}: {field_text(ra, f)!r}  |  {field_text(rb, f)!r}")
    ia, ib = ra["image"].convert("RGB"), rb["image"].convert("RGB")
    canvas = Image.new("RGB", (ia.width + ib.width, max(ia.height, ib.height)), "white")
    canvas.paste(ia, (0, 0))
    canvas.paste(ib, (ia.width, 0))
    canvas.save(f"data/dup_check/{sa}{a}_{sb}{b}.png")