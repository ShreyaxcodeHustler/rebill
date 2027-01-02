import random

from PIL import Image

from duplicate_check import SeenBills, hamming, phash
from synth_render import render_invoice
from synth_text import generate_invoice


def noise_image(seed):
    """Blocky random picture; different seeds look completely different."""
    rng = random.Random(seed)
    small = Image.new("L", (8, 8))
    small.putdata([rng.randrange(256) for _ in range(64)])
    return small.resize((400, 400), Image.BICUBIC)


def test_dup_phash_same_and_resized_image_match():
    img = noise_image(1)
    assert hamming(phash(img), phash(img)) == 0
    assert hamming(phash(img), phash(img.resize((200, 200)))) <= 10
    assert hamming(phash(img), phash(noise_image(2))) > 60


def test_dup_same_fields_rejected_even_with_new_photo():
    seen = SeenBills()
    seen.add(noise_image(1), "Acme Ltd", "OD-123 456", "25/12/2026")
    decision, _ = seen.check(noise_image(2), "ACME LTD.", "od123456", "25 Dec 2026")
    assert decision == "reject"


def test_dup_same_order_new_date_goes_to_review():
    seen = SeenBills()
    seen.add(noise_image(1), "Acme", "A1", "2026-12-01")
    assert seen.check(noise_image(2), "Acme", "A1", "2026-12-30")[0] == "review"


def test_dup_similar_image_goes_to_review_not_reject():
    seen = SeenBills()
    seen.add(noise_image(1), "Acme", "A1", "2026-12-01")
    assert seen.check(noise_image(1), "Acme", "B2", "2026-12-01")[0] == "review"


def test_dup_new_bill_passes_and_missing_fields_do_not():
    seen = SeenBills()
    seen.add(noise_image(1), "Acme", "A1", "2026-12-01")
    assert seen.check(noise_image(2), "Acme", "B2", "2026-12-02")[0] == "pass"
    assert seen.check(noise_image(2), "Acme", None, "2026-12-02")[0] == "review"


def test_dup_works_on_rendered_invoice():
    rng = random.Random(0)
    img, _ = render_invoice(generate_invoice(rng), rng, augmented=False)
    seen = SeenBills()
    seen.add(img)
    assert seen.check(img)[0] == "review"