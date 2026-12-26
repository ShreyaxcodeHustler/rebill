import torch
from torch.utils.data import Dataset
from transformers import LayoutLMv3ImageProcessor
from extraction_utils import make_chunks, align_labels


class SroieChunks(Dataset):
    """One item = one chunk (<= size words) of one receipt, ready for LayoutLMv3."""

    def __init__(self, hf_ds, tokenizer, tag_names, size=150, max_length=512):
        chunks=[]
        self.hf_ds = hf_ds
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_proc = LayoutLMv3ImageProcessor(apply_ocr=False)
        text_ds = hf_ds.remove_columns("image")   # avoids decoding images here
        self.items = []
        for i in range(len(text_ds)):
            row = text_ds[i]
            for chunk in make_chunks(row["words"], row["bboxes"], row["ner_tags"], tag_names, size):
                self.items.append((i, chunk))



    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        receipt_idx, chunk = self.items[idx]
        image = self.hf_ds[receipt_idx]["image"].convert("RGB")
        enc = self.tokenizer(
            chunk["words"], boxes=chunk["boxes"],
            truncation=True, max_length=self.max_length, padding="max_length",
        )
        labels = align_labels(enc.word_ids(), chunk["labels"])
        pixel_values = self.image_proc(image, return_tensors="pt")["pixel_values"][0]
        return {
            "input_ids": torch.tensor(enc["input_ids"]),
            "attention_mask": torch.tensor(enc["attention_mask"]),
            "bbox": torch.tensor(enc["bbox"]),
            "labels": torch.tensor(labels),
            "pixel_values": pixel_values,
        }