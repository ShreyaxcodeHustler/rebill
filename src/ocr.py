"""
ocr.py -- turn a bill image into words and boxes with Tesseract or docTR.

Output matches the training data: words in reading order, boxes on the 0-1000 scale.
Tesseract needs its program plus pytesseract; docTR needs the python-doctr package.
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


def words_from_doctr(export):
    """docTR export dict (geometry is ((x0, y0), (x1, y1)) as page fractions) -> (words, boxes)."""
    lines = [line for block in export["pages"][0]["blocks"] for line in block["lines"]]
    # Top to bottom, then left to right
    lines.sort(key=lambda ln: (ln["geometry"][0][1], ln["geometry"][0][0]))
    words, boxes = [], []
    scale = lambda v: max(0, min(1000, round(1000 * float(v))))
    for line in lines:
        for word in line["words"]:
            (x0, y0), (x1, y1) = word["geometry"][:2]
            words.append(word["value"])
            boxes.append([scale(x0), scale(y0), scale(x1), scale(y1)])
    return words, boxes


_doctr_model = None  # loading it is slow, so it is done once


def run_doctr(image):
    global _doctr_model
    import numpy as np
    import torch
    from doctr.models import ocr_predictor

    if _doctr_model is None:
        _doctr_model = ocr_predictor(pretrained=True)
        if torch.cuda.is_available():
            _doctr_model = _doctr_model.cuda()
    return words_from_doctr(_doctr_model([np.asarray(image.convert("RGB"))]).export())


def run_ocr(image, engine="tesseract"):
    if engine == "doctr":
        return run_doctr(image)
    if engine != "tesseract":
        raise ValueError(f"unknown OCR engine: {engine}")
    import pytesseract  # imported here so the rest of the project works without it

    img = image.convert("L")
    if img.width < MIN_WIDTH:
        factor = MIN_WIDTH / img.width
        img = img.resize((MIN_WIDTH, round(img.height * factor)), Image.LANCZOS)
    # psm 4: a single column of text with varying sizes, which suits receipts
    data = pytesseract.image_to_data(img, config="--psm 4", output_type=pytesseract.Output.DICT)
    return words_from_tesseract(data, img.width, img.height)