"""extract.py -- words + boxes + image -> field values, using a trained LayoutLMv3 model."""
import torch

from extraction_utils import chunk_ranges
from labels import FIELDS, ID2LABEL
from scoring import bio_spans


def fields_from_labels(words, labels):
    """BIO labels -> {field: [text, ...]} in reading order."""
    found = {field: [] for field in FIELDS}
    for field, start, end in sorted(bio_spans(labels), key=lambda s: s[1]):
        found[field].append(" ".join(words[start:end]))
    return found


def predict_fields(model, tokenizer, image_proc, image, words, boxes, size=150):
    """Same preprocessing as training: 150-word chunks, label read from each word's first sub-token."""
    device = next(model.parameters()).device
    labels = ["O"] * len(words)  # words cut off by truncation stay "O"
    if words:
        pixels = image_proc(image.convert("RGB"), return_tensors="pt")["pixel_values"].to(device)
    model.eval()
    for start, end in chunk_ranges(len(words), size):
        enc = tokenizer(words[start:end], boxes=boxes[start:end], truncation=True,
                        max_length=512, padding="max_length")
        batch = {k: torch.tensor([enc[k]], device=device)
                 for k in ("input_ids", "attention_mask", "bbox")}
        with torch.no_grad():
            ids = model(**batch, pixel_values=pixels).logits[0].argmax(-1).tolist()
        seen = set()
        for position, word in enumerate(enc.word_ids()):
            if word is not None and word not in seen:
                seen.add(word)
                labels[start + word] = ID2LABEL[ids[position]]
    return fields_from_labels(words, labels)