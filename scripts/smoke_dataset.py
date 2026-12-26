from datasets import load_dataset
from transformers import AutoTokenizer
from dataset import SroieChunks

ds = load_dataset("mp-02/sroie", split="train")
tag_names = ds.features["ner_tags"].feature.names      # read from the dataset, never hardcode
tok = AutoTokenizer.from_pretrained("microsoft/layoutlmv3-base", add_prefix_space=True)

small = ds.select(range(5))
data = SroieChunks(small, tok, tag_names)
print("chunks:", len(data))

item = data[0]
for k, v in item.items():
    print(k, tuple(v.shape), v.dtype)

n_labelled = (item["labels"] != -100).sum().item()
n_words = len(data.items[0][1]["words"])
print("labelled positions:", n_labelled, "| words in chunk:", n_words)
print("labels[0]:", item["labels"][0].item())
print("decoded start:", tok.decode(item["input_ids"][:30]))