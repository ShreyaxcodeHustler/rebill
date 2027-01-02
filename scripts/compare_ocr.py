"""Which OCR setup reads the most words? No extraction model needed (use a GPU).

  python scripts/compare_ocr.py [OUT_FILE]

Word recall = share of gold words the OCR read exactly (ignoring case and punctuation).
Measured on validation receipts only: 62 small SROIE scans and 100 larger CORD photos.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from datasets import load_dataset
from doctr.models import ocr_predictor
from PIL import Image

from cord_adapter import cord_to_words
from ocr import words_from_doctr

# name -> (text detector, text reader, image enlargement)
CONFIGS = {
    "default": ("fast_base", "crnn_vgg16_bn", 1),
    "default_2x": ("fast_base", "crnn_vgg16_bn", 2),
    "parseq": ("db_resnet50", "parseq", 1),
    "parseq_2x": ("db_resnet50", "parseq", 2),
}


def keys(words):
    return Counter(k for w in words if (k := re.sub(r"[^a-z0-9]", "", w.lower())))


def samples():
    """{dataset name: [(image, gold words), ...]}"""
    sroie = load_dataset("mp-02/sroie", split="train")
    val = json.loads((ROOT / "splits" / "split_v1.json").read_text())["val"]
    cord = load_dataset("naver-clova-ix/cord-v2", split="validation")
    return {
        "sroie_val": [(sroie[i]["image"], sroie[i]["words"]) for i in val],
        "cord_val": [(r["image"], cord_to_words(r["ground_truth"], *r["image"].size)[0])
                     for r in cord],
    }


def main():
    data = samples()
    result = {}
    for name, (det, reco, factor) in CONFIGS.items():
        model = ocr_predictor(det_arch=det, reco_arch=reco, pretrained=True)
        if torch.cuda.is_available():
            model = model.cuda()
        result[name] = {}
        for dataset, rows in data.items():
            hit = total = 0
            for image, gold in rows:
                img = image.convert("RGB")
                if factor != 1:
                    img = img.resize((img.width * factor, img.height * factor), Image.LANCZOS)
                words, _ = words_from_doctr(model([np.asarray(img)]).export())
                want, got = keys(gold), keys(words)
                hit += sum((want & got).values())
                total += sum(want.values())
            result[name][dataset] = round(hit / total, 3)
        print(name, result[name], flush=True)
    text = json.dumps(result, indent=2)
    print(text)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)


if __name__ == "__main__":
    main()