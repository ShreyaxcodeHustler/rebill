"""Save 6 sample invoices with their boxes drawn on, to check them by eye."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import ImageDraw

from synth_render import render_invoice
from synth_text import generate_invoice

out = ROOT / "data" / "preview"   # data/ is gitignored
out.mkdir(parents=True, exist_ok=True)
for seed in range(6):
    rng = random.Random(seed)
    inv = generate_invoice(rng)
    img, boxes = render_invoice(inv, rng)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for (x0, y0, x1, y1), label in zip(boxes, inv["labels"]):
        colour = (180, 180, 180) if label == "O" else (220, 0, 0)  # red = a field to extract
        draw.rectangle((x0 * w / 1000, y0 * h / 1000, x1 * w / 1000, y1 * h / 1000), outline=colour)
    img.save(out / f"invoice_{seed}.png")
print("saved 6 images to", out)