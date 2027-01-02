"""
synth_text.py -- text-only synthetic invoice generator (no images, no boxes yet).

Each invoice is a list of lines; each line is a list of (word, field) pairs, where
field is one of labels.FIELDS or None (None = background, label "O").
Boxes and rendering come later and will use these lines as the reading order.

Design choices (all are assumptions to revisit, not facts about real invoices):
- ORDER_ID is defined by its cue label ("Order ID:", "Order No."). An "Invoice No." number is a
  hard negative tagged O. SROIE also tags document numbers O, so the cue is the only signal.
- DATE is the order date. A later "Delivered On" date is a hard negative tagged O.
- TOTAL includes a separate currency word ("Rs.", "INR") when there is one.
- SKU is NOT a label (labels.FIELDS has no SKU). A SKU code is printed beside each item as an O word.
- The total amount appears exactly once on the invoice (tax > 0 guarantees it differs from the subtotal).
  Real receipts repeat the total, so this is easier than reality.
"""
import random
from datetime import date, timedelta

from labels import FIELDS, LABEL2ID

COMPANY_STEMS = [
    "Bluefern", "Kelvo", "Orbix", "Zentra", "Marigold", "Tidewell", "Quillon", "Harbor",
    "Pinecrest", "Solace", "Ironbark", "Lumora", "Veritas", "Cobalt", "Nimbus", "Redwood",
    "Saffron", "Alder", "Brightwave", "Copperleaf", "Driftwood", "Evergreen", "Fableton",
    "Granite", "Hollis", "Indigo", "Juniper", "Kestrel", "Larkspur", "Meridian",
]
COMPANY_NOUNS = [
    "Home Goods", "Electronics", "Retail", "Traders", "Fashion", "Lifestyle", "Mart",
    "Supplies", "Outfitters", "Gadgets", "Essentials", "Bazaar",
]
COMPANY_SUFFIXES = ["Pvt Ltd", "LLP", "Private Limited", "Co.", "Ltd", "Enterprises"]
CITIES = {
    "Bengaluru": (["Indiranagar", "Koramangala", "Whitefield"], "560"),
    "Mumbai": (["Andheri East", "Bandra West", "Powai"], "400"),
    "Pune": (["Kothrud", "Baner", "Viman Nagar"], "411"),
    "Hyderabad": (["Madhapur", "Gachibowli", "Banjara Hills"], "500"),
    "Chennai": (["Adyar", "T Nagar", "Velachery"], "600"),
}
STREETS = ["MG Road", "Park Street", "Station Road", "Lake View Road", "Temple Road", "5th Cross", "Ring Road"]
FIRST = ["Aarav", "Diya", "Rohan", "Meera", "Kabir", "Ananya", "Vikram", "Isha", "Arjun", "Neha"]
LAST = ["Sharma", "Iyer", "Nair", "Reddy", "Patil", "Gupta", "Menon", "Rao", "Kulkarni", "Das"]
BRANDS = ["Zentra", "Orbix", "Kelvo", "Nimbus", "Vyra", "Tolka", "Brisa", "Quanto", "Ledger", "Mavro"]
TYPES = [
    "Wireless Earbuds", "Steel Water Bottle", "Cotton T-Shirt", "Running Shoes", "Desk Lamp",
    "Backpack", "Bluetooth Speaker", "Yoga Mat", "Phone Case", "Notebook Set", "Table Fan",
    "Coffee Mug", "Power Bank", "Analog Watch", "Face Wash",
]
VARIANTS = ["Black", "Blue", "Pack of 2", "Size M", "128 GB", "500 ml", "Large", "Grey", "Set of 3", "Red"]
ORDER_CUES = ["Order ID:", "Order No.", "Order #", "Order Number:"]
DATE_CUES = ["Order Date:", "Ordered On:", "Date of Order:"]


def bio_labels(fields):
    """Per-word field names (None = background) -> BIO label strings. Consecutive same field = one span."""
    out, prev = [], None
    for f in fields:
        out.append("O" if f is None else ("I-" if f == prev else "B-") + f)
        prev = f
    return out


def _line(*parts):
    """Build a line. A part is plain text (background) or a (text, field) pair; text is split on spaces."""
    out = []
    for p in parts:
        text, field = (p, None) if isinstance(p, str) else p
        out += [(w, field) for w in text.split()]
    return out


def _money(paise, style):
    """Integer paise -> list of words. Integer arithmetic everywhere, so totals are exact."""
    rupees, p = divmod(paise, 100)
    if style == "rs":
        return ["Rs.", f"{rupees:,}.{p:02d}"]
    if style == "sym":
        return [f"\u20b9{rupees:,}.{p:02d}"]
    return ["INR", f"{rupees}.{p:02d}"]


def _date(d, fmt):
    return {
        0: d.strftime("%d %b %Y"),
        1: d.strftime("%d/%m/%Y"),
        2: d.strftime("%Y-%m-%d"),
        3: f"{d.strftime('%B')} {d.day}, {d.year}",
        4: d.strftime("%d-%b-%y"),
    }[fmt]


def _order_id(rng):
    """Returns the order id as written (may contain spaces = several words)."""
    kind = rng.randrange(4)
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    if kind == 0:
        return "OD-" + digits(9)
    if kind == 1:
        return f"#{digits(3)}-{digits(7)}-{digits(7)}"
    if kind == 2:
        return "ORD" + digits(10)
    return f"{rng.randint(2024, 2026)} {digits(4)} {digits(4)}"   # multi-word id


def generate_invoice(rng, stems=COMPANY_STEMS, brands=BRANDS):
    """One invoice. rng is a random.Random, so the same seed gives the same invoice.
    stems / brands: name pools, so a test set can use names never seen in training."""
    company = f"{rng.choice(stems)} {rng.choice(COMPANY_NOUNS)} {rng.choice(COMPANY_SUFFIXES)}"
    city = rng.choice(list(CITIES))
    areas, pin = CITIES[city]
    pin6 = pin + "".join(rng.choice("0123456789") for _ in range(3))
    address = f"No. {rng.randint(1, 250)}, {rng.choice(STREETS)}, {rng.choice(areas)}, {city} {pin6}"
    order_id = _order_id(rng)
    d0 = date(2024, 1, 1) + timedelta(days=rng.randrange(0, 3 * 365))
    dfmt = rng.randrange(5)
    order_date = _date(d0, dfmt)
    delivered = _date(d0 + timedelta(days=rng.randint(2, 9)), dfmt)
    style = rng.choice(["rs", "sym", "inr"])

    items, subtotal = [], 0
    for _ in range(rng.randint(1, 4)):
        name = f"{rng.choice(brands)} {rng.choice(TYPES)} {rng.choice(VARIANTS)}"
        qty = rng.randint(1, 3)
        unit = rng.randint(99, 14999) * 100 + rng.choice((0, 0, 50, 99))
        items.append((name, qty, unit))
        subtotal += qty * unit
    tax = subtotal * 18 // 100                       # > 0 because subtotal >= 9900 paise
    shipping = rng.choice((0, 4900, 9900))
    total = subtotal + tax + shipping
    total_words = _money(total, style)

    cust = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    letters = lambda n: "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(n))
    gstin = f"{rng.randint(10, 37)}{letters(5)}{rng.randint(1000, 9999)}{letters(1)}1Z{rng.randint(1, 9)}"
    inv_no = f"INV-{rng.randint(100000, 999999)}"

    lines = [
        _line((company, "COMPANY")),
        _line((address, "ADDRESS")),
        _line("GSTIN:", gstin),                                   # hard negative
        _line(rng.choice(ORDER_CUES), (order_id, "ORDER_ID")),
        _line("Invoice No.", inv_no),                             # hard negative
        _line(rng.choice(DATE_CUES), (order_date, "DATE")),
        _line("Bill To:", cust),
        _line(f"{rng.randint(1, 250)}, {rng.choice(STREETS)}, {rng.choice(areas)}, {city}", phone),
        _line("Item", "SKU", "Qty", "Price", "Amount"),
    ]
    for name, qty, unit in items:
        sku = f"SKU-{letters(3)}{rng.randint(1000, 9999)}"
        lines.append(_line((name, "ITEM"), sku, str(qty),
                           " ".join(_money(unit, style)), " ".join(_money(qty * unit, style))))
    lines += [
        _line("Subtotal", " ".join(_money(subtotal, style))),
        _line("GST 18%", " ".join(_money(tax, style))),
        _line("Shipping", " ".join(_money(shipping, style))),
        _line(rng.choice(["Total", "Grand Total", "Total Payable"]), (" ".join(total_words), "TOTAL")),
        _line("Delivered On:", delivered),                        # hard negative
        _line("Thank you for shopping with us"),
    ]
    words = [w for ln in lines for w, _ in ln]
    fields = [f for ln in lines for _, f in ln]
    assert all(f is None or f in FIELDS for f in fields)
    labels = bio_labels(fields)
    assert all(lab in LABEL2ID for lab in labels)
    return {
        "lines": lines, "words": words, "labels": labels,
        "truth": {"COMPANY": [company], "ADDRESS": [address], "ORDER_ID": [order_id],
                  "DATE": [order_date], "TOTAL": [" ".join(total_words)],
                  "ITEM": [n for n, _, _ in items]},
    }