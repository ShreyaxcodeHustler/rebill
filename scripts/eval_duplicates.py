"""Measure the image-hash check on simulated re-uploads (synthetic invoices, no GPU).

  python scripts/eval_duplicates.py          # synthetic
  python scripts/eval_duplicates.py --sroie  # also the 3 real duplicate pairs in SROIE

The threshold is chosen on one set of invoices and scored on a different set.
Only the image hash is measured; the field fingerprint depends on extraction quality.
"""
import argparse
import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageEnhance, ImageFilter

from duplicate_check import hamming, phash
from synth_render import render_invoice
from synth_text import generate_invoice

N = 200


def jpeg(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=35)
    return Image.open(buf).convert("RGB")


def crop(img):
    w, h = img.size
    return img.crop((w * 3 // 100, h * 3 // 100, w * 97 // 100, h * 97 // 100))


# Each stands for one way someone might re-upload the same bill
ATTACKS = {
    "recompressed": jpeg,
    "resized": lambda i: i.resize((i.width // 2, i.height // 2)),
    "darker": lambda i: ImageEnhance.Brightness(i).enhance(0.7),
    "blurred": lambda i: i.filter(ImageFilter.GaussianBlur(1.2)),
    "cropped_3pct": crop,
    "rotated_2deg": lambda i: i.rotate(2, fillcolor=i.getpixel((0, 0)), resample=Image.BICUBIC),
}


def distances(seed):
    """(distances for same bill under each attack, distances between different bills)."""
    rng = random.Random(seed)
    images = [render_invoice(generate_invoice(rng), rng, augmented=False)[0] for _ in range(N)]
    hashes = [phash(i) for i in images]
    same = {name: [hamming(h, phash(f(i))) for i, h in zip(images, hashes)]
            for name, f in ATTACKS.items()}
    different = [hamming(a, b) for k, a in enumerate(hashes) for b in hashes[k + 1:]]
    return same, different


def rate(values, threshold):
    return sum(v <= threshold for v in values) / len(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sroie", action="store_true")
    args = parser.parse_args()

    _, dev_different = distances(seed=10)
    # Rule: largest threshold with NO false alarm on the dev set. A new bill is compared with
    # every stored bill, so even a small per-pair rate would flag almost everything.
    threshold = min(dev_different) - 1
    same, different = distances(seed=30)
    result = {
        "threshold_bits_chosen_on_dev": threshold,
        "false_alarm_pairs": f"{sum(d <= threshold for d in different)} of {len(different)}",
        "closest_different_bills_bits": min(different),
        "detection_rate": {k: round(rate(v, threshold), 3) for k, v in same.items()},
        "test_invoices": N,
    }

    if args.sroie:
        from datasets import load_dataset
        train = load_dataset("mp-02/sroie", split="train")
        test = load_dataset("mp-02/sroie", split="test")
        pairs = {"train12-train15": (train[12], train[15]),
                 "train16-train18": (train[16], train[18]),
                 "train453-test176": (train[453], test[176])}
        result["real_sroie_pairs_bits"] = {
            k: hamming(phash(a["image"]), phash(b["image"])) for k, (a, b) in pairs.items()}

    print(json.dumps(result, indent=2))
    (ROOT / "results" / "stage3_phash.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()