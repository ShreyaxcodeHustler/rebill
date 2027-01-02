"""One bill, start to finish: image -> OCR -> fields -> date and duplicate checks -> decision.

  python scripts/verify_bill.py IMAGE CATEGORY CHECKPOINT [--db bills.sqlite] [--engine doctr]

Approved bills are remembered in the database, so running the same bill twice is caught.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from PIL import Image, ImageOps
from transformers import (AutoTokenizer, LayoutLMv3ForTokenClassification,
                          LayoutLMv3ImageProcessor)

from date_check import IST
from duplicate_check import SeenBills
from extract import predict_fields
from labels import ID2LABEL, LABEL2ID, LABELS
from ocr import run_ocr
from pipeline import decide

BASE = "microsoft/layoutlmv3-base"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("category")
    parser.add_argument("checkpoint")
    parser.add_argument("--db", default="bills.sqlite")
    parser.add_argument("--engine", choices=["doctr", "tesseract"], default="doctr")
    args = parser.parse_args()

    # Phone photos store their rotation in metadata, so apply it before reading
    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE, add_prefix_space=True)
    image_proc = LayoutLMv3ImageProcessor(apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    words, boxes = run_ocr(image, args.engine)
    fields = predict_fields(model, tok, image_proc, image, words, boxes)
    seen = SeenBills(args.db)
    result = decide(fields, image, args.category, datetime.now(IST), seen)
    if result["decision"] == "approve":
        values = result["values"]
        seen.add(image, values["COMPANY"], values["ORDER_ID"], values["DATE"])
    print(json.dumps({**result, "all_fields": fields}, indent=2))


if __name__ == "__main__":
    main()