import random

from PIL import Image, ImageDraw

from synth_render import render_invoice, rotate_boxes
from synth_text import generate_invoice


def sample(seed, augmented):
    rng = random.Random(seed)
    inv = generate_invoice(rng)
    img, boxes = render_invoice(inv, rng, augmented=augmented)
    return inv, img, boxes


def test_render_one_valid_box_per_word():
    for seed in range(40):
        inv, _, boxes = sample(seed, augmented=True)
        assert len(boxes) == len(inv["words"])
        for x0, y0, x1, y1 in boxes:
            assert 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000


def test_render_every_box_contains_ink():
    for augmented in (False, True):
        for seed in range(20):
            _, img, boxes = sample(seed, augmented)
            grey = img.convert("L")
            w, h = grey.size
            paper = grey.getpixel((2, 2))
            for x0, y0, x1, y1 in boxes:
                crop = grey.crop((x0 * w // 1000, y0 * h // 1000,
                                  x1 * w // 1000 + 1, y1 * h // 1000 + 1))
                assert crop.getextrema()[0] < paper - 40


def test_render_rotated_box_follows_the_ink():
    img = Image.new("L", (600, 400), 0)
    ImageDraw.Draw(img).rectangle((450, 80, 500, 100), fill=255)
    found = img.rotate(10).point(lambda p: 255 if p > 127 else 0).getbbox()
    expected = rotate_boxes([(450, 80, 501, 101)], 10, 600, 400)[0]
    assert all(abs(a - b) <= 2 for a, b in zip(found, expected))


def test_render_is_deterministic():
    _, img_a, boxes_a = sample(5, augmented=True)
    _, img_b, boxes_b = sample(5, augmented=True)
    assert boxes_a == boxes_b and img_a.tobytes() == img_b.tobytes()