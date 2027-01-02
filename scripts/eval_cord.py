"""Score the SROIE-trained checkpoint on CORD-v2, TOTAL field only (run on a Colab GPU).

Usage: python scripts/eval_cord.py CHECKPOINT OUT_DIR [--split validation|test]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, LayoutLMv3ForTokenClassification

from cord_adapter import cord_to_words
from dataset import SroieChunks
from extraction_utils import decode_predictions, per_field_report
from labels import ID2LABEL, LABEL2ID, LABELS
from scoring import keep_field, value_scores

TAG_NAMES = ["S-TOTAL", "O"]  # same S- style as SROIE, so SroieChunks works unchanged


def add_words(row):
    """Add the SROIE-style columns to one CORD row."""
    words, boxes, tags = cord_to_words(row["ground_truth"], *row["image"].size)
    return {"words": words, "bboxes": boxes, "ner_tags": [1 if t == "O" else 0 for t in tags]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out_dir")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    # One-shot guard: the test split is scored exactly once
    out_path = Path(args.out_dir) / f"cord_{args.split}_metrics.json"
    if args.split == "test" and out_path.exists():
        sys.exit("CORD test already scored: do not re-run")

    raw = load_dataset("naver-clova-ix/cord-v2", split=args.split)
    # Boxes are scaled by image size, so check it agrees with the annotation's own size
    mismatched = 0
    for row in raw:
        meta = json.loads(row["ground_truth"])["meta"]["image_size"]
        mismatched += (meta["width"], meta["height"]) != row["image"].size
    print("receipts:", len(raw), "| image size mismatches:", mismatched)

    data_rows = raw.map(add_words, remove_columns=["ground_truth"])
    tok = AutoTokenizer.from_pretrained("microsoft/layoutlmv3-base", add_prefix_space=True)
    data = SroieChunks(data_rows, tok, TAG_NAMES)
    print("chunks:", len(data))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base", num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    preds, golds = [], []
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=4, shuffle=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(**batch).logits
            preds.extend(logits.argmax(-1).cpu().tolist())
            golds.extend(batch["labels"].cpu().tolist())

    y_true, y_pred = decode_predictions(preds, golds, ID2LABEL)
    y_pred = keep_field(y_pred, "TOTAL")  # CORD has no gold for other fields
    chunk_words = [chunk["words"] for _, chunk in data.items]
    # Every word must have a label, otherwise words and predictions are misaligned
    assert all(len(w) == len(y) for w, y in zip(chunk_words, y_true)), "truncated chunk"

    result = {
        "split": args.split,
        "checkpoint": args.checkpoint,
        "receipts": len(raw),
        "value_level_primary": value_scores(chunk_words, y_true, y_pred, "TOTAL"),
        "strict_secondary": per_field_report(y_true, y_pred)["TOTAL"],
    }
    print(json.dumps(result, indent=2))
    out_path.write_text(json.dumps(result, indent=2))
    print("saved", out_path)


if __name__ == "__main__":
    main()