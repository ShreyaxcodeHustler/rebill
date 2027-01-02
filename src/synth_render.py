"""
synth_render.py -- draw a synthetic invoice as an image and record one box per word.

generate_invoice() (synth_text.py) decides WHAT is written; this file decides WHERE.
Boxes are [x0, y0, x1, y1] on the 0-1000 scale, the same scale SROIE uses.
Word order and labels are never changed, so labels stay aligned with boxes.
"""
import io
import math

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# Windows fonts first, then the DejaVu fonts found on Colab/Linux
FONT_NAMES = [
    "arial.ttf", "calibri.ttf", "verdana.ttf", "times.ttf", "consola.ttf",
    "DejaVuSans.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf",
]
SUMMARY_STARTS = {"Subtotal", "GST", "Shipping", "Total", "Grand"}


def usable_fonts():
    """Names of installed fonts that can draw the rupee sign (others would print an empty box)."""
    found = []
    for name in FONT_NAMES:
        try:
            font = ImageFont.truetype(name, 20)
        except OSError:
            continue  # not installed on this machine
        # A missing glyph renders the same as an unassigned code point
        if bytes(font.getmask("\u20b9")) != bytes(font.getmask("\U0010fffd")):
            found.append(name)
    if not found:
        raise RuntimeError("no installed font can draw the rupee sign")
    return found


def _wrap(line, font, max_width, space):
    """Split one logical line into rows that fit the page."""
    rows, row, used = [], [], 0
    for word, field in line:
        w = font.getlength(word)
        if row and used + space + w > max_width:
            rows.append(row)
            row, used = [], 0
        used += (space if row else 0) + w
        row.append((word, field))
    return rows + [row]


def _row_width(row, font, space):
    return sum(font.getlength(w) for w, _ in row) + space * (len(row) - 1)


def layout_invoice(inv, rng):
    """Draw the clean page. Returns (image, pixel_boxes)."""
    font_name = rng.choice(usable_fonts())
    size = rng.randint(18, 24)
    body = ImageFont.truetype(font_name, size)
    title = ImageFont.truetype(font_name, size + rng.randint(4, 10))
    width = rng.randint(760, 1000)
    margin = rng.randint(45, 80)            # wide enough that rotation cannot push text off the page
    gap = rng.randint(8, 18)                # space between rows
    centred_header = rng.random() < 0.5     # layout choice 1: company and address centred
    right_totals = rng.random() < 0.5       # layout choice 2: summary amounts at the right edge
    space = body.getlength(" ")

    placed = []  # (word, x, y, font)
    y = margin
    for n, line in enumerate(inv["lines"]):
        font = title if n == 0 else body    # line 0 is the company name
        sp = font.getlength(" ")
        is_summary = line[0][0] in SUMMARY_STARTS

        if is_summary and right_totals:
            # Label on the left, amount on the right of the same row
            split = next((i for i, (_, f) in enumerate(line) if f == "TOTAL"),
                         2 if line[0][0] == "GST" else 1)
            left, right = line[:split], line[split:]
            x = margin
            for word, _ in left:
                placed.append((word, x, y, font))
                x += font.getlength(word) + sp
            x = width - margin - _row_width(right, font, space)
            for word, _ in right:
                placed.append((word, x, y, font))
                x += font.getlength(word) + sp
            y += font.size + gap
            continue

        for row in _wrap(line, font, width - 2 * margin, sp):
            x = margin
            if centred_header and n < 2:
                x = (width - _row_width(row, font, sp)) / 2
            for word, _ in row:
                placed.append((word, x, y, font))
                x += font.getlength(word) + sp
            y += font.size + gap

    paper = rng.randint(235, 255)
    ink = rng.randint(0, 70)
    img = Image.new("L", (width, int(y + margin)), paper)
    draw = ImageDraw.Draw(img)
    boxes = []
    for word, x, y, font in placed:
        draw.text((x, y), word, font=font, fill=ink)
        boxes.append(draw.textbbox((x, y), word, font=font))  # tight box around the ink
    return img, boxes


def rotate_boxes(boxes, angle, width, height):
    """Where each box lands after PIL's rotate(angle) about the page centre (counter-clockwise)."""
    cx, cy = width / 2, height / 2
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    out = []
    for x0, y0, x1, y1 in boxes:
        pts = [(cx + (x - cx) * cos + (y - cy) * sin, cy - (x - cx) * sin + (y - cy) * cos)
               for x in (x0, x1) for y in (y0, y1)]
        xs, ys = zip(*pts)
        out.append((min(xs), min(ys), max(xs), max(ys)))
    return out


def augment(img, boxes, rng):
    """Make the clean page look more like a photo or scan: tilt, contrast, blur, JPEG."""
    angle = rng.uniform(-2.0, 2.0)
    paper = img.getpixel((0, 0))
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=paper)
    boxes = rotate_boxes(boxes, angle, *img.size)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.05))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.2))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.9)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(40, 90))
    return Image.open(buf).convert("L"), boxes


def render_invoice(inv, rng, augmented=True):
    """Returns (RGB image, boxes on the 0-1000 scale), one box per word in inv["words"]."""
    img, boxes = layout_invoice(inv, rng)
    if augmented:
        img, boxes = augment(img, boxes, rng)
    w, h = img.size
    scale = lambda v, s: max(0, min(1000, round(1000 * v / s)))
    boxes = [[scale(x0, w), scale(y0, h), scale(x1, w), scale(y1, h)] for x0, y0, x1, y1 in boxes]
    return img.convert("RGB"), boxes