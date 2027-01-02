"""
ocr.py -- turn a bill image into words and boxes with Tesseract.

Output matches the training data: words in reading order, boxes on the 0-1000 scale.
Needs the Tesseract program installed as well as the pytesseract package.
"""
from PIL import Image

MIN_WIDTH = 1200  # Tesseract reads small text badly, so narrow images are enlarged first


def words_from_tesseract(data, width, height):
    """Tesseract's column dict -> (words, boxes). Layout-only rows have empty text."""
    words, boxes = [], []
    scale = lambda v, size: max(0, min(1000, round(1000 * v / size)))
    for text, left, top, w, h in zip(data["text"], data["left"], data["top"],
                                     data["width"], data["height"]):
        if not str(text).strip():
            continue
        words.append(str(text).strip())
        boxes.append([scale(left, width), scale(top, height),
                      scale(left + w, width), scale(top + h, height)])
    return words, boxes


def run_ocr(image):
    import pytesseract  # imported here so the rest of the project works without it

    img = image.convert("L")
    if img.width < MIN_WIDTH:
        factor = MIN_WIDTH / img.width
        img = img.resize((MIN_WIDTH, round(img.height * factor)), Image.LANCZOS)
    # psm 4: a single column of text with varying sizes, which suits receipts
    data = pytesseract.image_to_data(img, config="--psm 4", output_type=pytesseract.Output.DICT)
    return words_from_tesseract(data, img.width, img.height)