# Measure how many sub-tokens a 150-word chunk of SROIE produces.
from datasets import load_dataset
from transformers import AutoTokenizer
from extraction_utils import chunk_ranges, normalize_boxes

ds = load_dataset("mp-02/sroie", split="test")
ds = ds.remove_columns("image")  # skip decoding images; we only need words and boxes
tok = AutoTokenizer.from_pretrained("microsoft/layoutlmv3-base", add_prefix_space=True)

lengths = []
for r in range(len(ds)):
    receipt = ds[r]
    words = receipt["words"]
    bboxes = receipt["bboxes"]
    for s, e in chunk_ranges(len(words), 150):
        enc = tok(words[s:e], boxes=normalize_boxes(bboxes[s:e]), truncation=False)
        lengths.append(len(enc["input_ids"]))

print("chunks:", len(lengths))
print("mean tokens:", sum(lengths) / len(lengths))
print("max tokens:", max(lengths))
print("chunks over 512:", sum(1 for n in lengths if n > 512))