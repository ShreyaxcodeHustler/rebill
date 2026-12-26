from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer
from dataset import SroieChunks
from extraction_utils import align_labels
from labels import ID2LABEL

tok = AutoTokenizer.from_pretrained("microsoft/layoutlmv3-base", add_prefix_space=True)

for split in ("train", "test"):
    ds = load_dataset("mp-02/sroie", split=split)
    tag_names = ds.features["ner_tags"].feature.names
    data = SroieChunks(ds, tok, tag_names)

    mismatches = 0
    field_counts = Counter()
    for _, chunk in data.items:
        enc = tok(chunk["words"], boxes=chunk["boxes"], truncation=True, max_length=512)
        aligned = align_labels(enc.word_ids(), chunk["labels"])
        if sum(1 for x in aligned if x != -100) != len(chunk["words"]):
            mismatches += 1
        for lab in chunk["labels"]:
            name = ID2LABEL[lab]
            field_counts["O" if name == "O" else name[2:]] += 1   # drop B-/I-

    print(split, "chunks:", len(data), "| mismatches:", mismatches)
    print(split, dict(field_counts))