"""
duplicate_check.py -- Stage 3: has this bill been used before?

Two independent signals:
  1. Fingerprint of merchant + order ID + date (exact, survives any photo of the same bill).
  2. Perceptual hash of the image (catches re-uploads when fields are missing or edited).
Only the fingerprint can reject. A similar-looking image only asks for human review, because
different bills from one shop share a layout and can look alike.
"""
import hashlib
import re
import sqlite3

import numpy as np
from PIL import Image

from date_check import parse_date

HASH_SIZE = 16      # 16 x 16 low frequencies = 256-bit hash
IMAGE_SIZE = 64


def phash(image):
    """DCT perceptual hash as an integer: similar images give hashes differing in few bits."""
    pixels = np.asarray(image.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS), float)
    n = np.arange(IMAGE_SIZE)
    basis = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * IMAGE_SIZE))  # DCT-II matrix
    low = (basis @ pixels @ basis.T)[:HASH_SIZE, :HASH_SIZE]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    """Number of differing bits between two hashes."""
    return bin(a ^ b).count("1")


def _clean(text):
    """Ignore case, spaces and punctuation: 'OD-123 456' == 'od123456'."""
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _date_key(text):
    dates = parse_date(text or "")
    return "|".join(d.isoformat() for d in dates) if dates else _clean(text)


class SeenBills:
    """SQLite table of bills already accepted."""

    def __init__(self, path=":memory:", threshold=37):
        self.threshold = threshold  # max differing bits to call two images similar
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS bills "
                        "(order_key TEXT, fingerprint TEXT, phash TEXT)")

    @staticmethod
    def keys(merchant, order_id, bill_date):
        """(order_key, fingerprint); both None if merchant or order ID is missing."""
        merchant, order_id = _clean(merchant), _clean(order_id)
        if not merchant or not order_id:
            return None, None
        order_key = f"{merchant}|{order_id}"
        day = _date_key(bill_date)
        full = hashlib.sha256(f"{order_key}|{day}".encode()).hexdigest() if day else None
        return order_key, full

    def check(self, image, merchant=None, order_id=None, bill_date=None):
        """Returns (decision, reason): "reject", "review" or "pass". Does not store anything."""
        order_key, fingerprint = self.keys(merchant, order_id, bill_date)
        if fingerprint and self.db.execute(
                "SELECT 1 FROM bills WHERE fingerprint = ?", (fingerprint,)).fetchone():
            return "reject", "same merchant, order ID and date already used"
        if order_key and self.db.execute(
                "SELECT 1 FROM bills WHERE order_key = ?", (order_key,)).fetchone():
            return "review", "same order ID with a different date (possible edit)"

        new_hash = phash(image)
        rows = self.db.execute("SELECT phash FROM bills").fetchall()
        # Linear scan: fine for thousands of bills, needs an index beyond that
        closest = min((hamming(new_hash, int(h, 16)) for (h,) in rows), default=None)
        if closest is not None and closest <= self.threshold:
            return "review", f"image similar to a stored bill ({closest} bits differ)"
        if fingerprint is None:
            return "review", "merchant, order ID or date missing"
        return "pass", "not seen before"

    def add(self, image, merchant=None, order_id=None, bill_date=None):
        order_key, fingerprint = self.keys(merchant, order_id, bill_date)
        self.db.execute("INSERT INTO bills VALUES (?, ?, ?)",
                        (order_key, fingerprint, format(phash(image), "x")))
        self.db.commit()