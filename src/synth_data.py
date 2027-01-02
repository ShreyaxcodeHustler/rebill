"""
synth_data.py -- build train / val / test sets of rendered synthetic invoices.

The columns match SROIE (image, words, bboxes, ner_tags), so SroieChunks reads them unchanged.
The test split uses company and brand names that never appear in train or val.
It does NOT hold out layouts, addresses or product types.
"""
import random

from labels import FIELDS
from synth_render import render_invoice
from synth_text import BRANDS, COMPANY_STEMS, generate_invoice

# Several names are both company stems and brands, so one held-out set covers both lists
HELD_OUT = {"Kelvo", "Nimbus", "Redwood", "Saffron", "Larkspur", "Meridian", "Juniper", "Vyra", "Mavro"}

# Same "S-FIELD" style as SROIE, so labels.to_bio converts it
TAG_NAMES = ["O"] + ["S-" + f for f in FIELDS]

# split -> (number of invoices, seed). Fixed before any training result is seen.
SPLITS = {"train": (600, 1000), "val": (60, 2000), "test": (200, 3000)}


def name_pools(split):
    """(company stems, brands) allowed in this split."""
    held = split == "test"
    return ([s for s in COMPANY_STEMS if (s in HELD_OUT) == held],
            [b for b in BRANDS if (b in HELD_OUT) == held])


def make_rows(split, n=None):
    """Column dict for one split. n overrides the size (for quick tests)."""
    size, seed = SPLITS[split]
    rng = random.Random(seed)
    stems, brands = name_pools(split)
    rows = {"image": [], "words": [], "bboxes": [], "ner_tags": []}
    for _ in range(size if n is None else n):
        inv = generate_invoice(rng, stems, brands)
        img, boxes = render_invoice(inv, rng)
        tags = [0 if lab == "O" else TAG_NAMES.index("S-" + lab[2:]) for lab in inv["labels"]]
        rows["image"].append(img)
        rows["words"].append(inv["words"])
        rows["bboxes"].append(boxes)
        rows["ner_tags"].append(tags)
    return rows


def make_dataset(split, n=None):
    """The same rows as a Hugging Face Dataset."""
    from datasets import Dataset, Features, Image, Sequence, Value

    features = Features({
        "image": Image(),
        "words": Sequence(Value("string")),
        "bboxes": Sequence(Sequence(Value("int64"))),
        "ner_tags": Sequence(Value("int64")),
    })
    return Dataset.from_dict(make_rows(split, n), features=features)