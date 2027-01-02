"""How much accuracy does OCR cost? Same model, same receipts: dataset words vs OCR words.

  python scripts/eval_ocr.py CHECKPOINT OUT_DIR [--engine tesseract|doctr]

Uses the 62 SROIE validation receipts (the test set is not touched). A value counts as correct
only if the text matches the gold value after removing case, spaces and punctuation.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, LayoutLMv3ForTokenClassification,
                          LayoutLMv3ImageProcessor)

from extract import fields_from_labels, predict_fields
from labels import ID2LABEL, LABEL2ID, LABELS, to_bio
from ocr import run_ocr

FIELDS_SCORED = ["COMPANY", "DATE", "ADDRESS", "TOTAL"]
BASE = "microsoft/layoutlmv3-base"


def key(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def count(totals, gold, pred):
    """Add one receipt's hits to the running counts."""
    for field in FIELDS_SCORED:
        g = {key(v) for v in gold[field]} - {""}
        p = {key(v) for v in pred[field]} - {""}
        c = totals[field]
        c["hit"] += len(g & p)
        c["gold"] += len(g)
        c["pred"] += len(p)


def word_hits(totals, row_words, labels, ocr_words):
    """Did OCR read the gold field words at all? Separates OCR errors from model errors."""
    seen = {key(w) for w in ocr_words}
    for word, label in zip(row_words, labels):
        field = label.partition("-")[2]
        if field in totals and key(word):
            totals[field][0] += key(word) in seen
            totals[field][1] += 1


def scores(totals):
    out = {}
    for field, c in totals.items():
        p = c["hit"] / c["pred"] if c["pred"] else 0.0
        r = c["hit"] / c["gold"] if c["gold"] else 0.0
        out[field] = {"precision": round(p, 3), "recall": round(r, 3),
                      "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--engine", choices=["tesseract", "doctr"], default="tesseract")
    args = parser.parse_args()

    ds = load_dataset("mp-02/sroie", split="train")
    names = ds.features["ner_tags"].feature.names
    indices = json.loads((ROOT / "splits" / "split_v1.json").read_text())["val"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE, add_prefix_space=True)
    image_proc = LayoutLMv3ImageProcessor(apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    totals = {mode: {f: {"hit": 0, "gold": 0, "pred": 0} for f in FIELDS_SCORED}
              for mode in ("dataset_words", "ocr_words")}
    read = {f: [0, 0] for f in FIELDS_SCORED}  # field -> [gold words OCR read, gold words]
    for i in indices:
        row = ds[i]
        labels = to_bio(names, row["ner_tags"])
        gold = fields_from_labels(row["words"], labels)
        ocr = run_ocr(row["image"], args.engine)
        word_hits(read, row["words"], labels, ocr[0])
        for mode, (words, boxes) in {
            "dataset_words": (row["words"], row["bboxes"]),
            "ocr_words": ocr,
        }.items():
            pred = predict_fields(model, tok, image_proc, row["image"], words, boxes)
            count(totals[mode], gold, pred)

    result = {"receipts": len(indices), "checkpoint": args.checkpoint, "engine": args.engine,
              "ocr_word_recall": {f: round(h / n, 3) if n else 0.0 for f, (h, n) in read.items()},
              **{mode: scores(t) for mode, t in totals.items()}}
    print(json.dumps(result, indent=2))
    (args.out_dir / f"ocr_val_{args.engine}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()