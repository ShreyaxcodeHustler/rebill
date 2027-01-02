"""Stage 1b: retrain LayoutLMv3 on SROIE + synthetic invoices (run on a Colab GPU).

  python scripts/train_stage1b.py train OUT_DIR [--debug]   # train, pick the best epoch
  python scripts/train_stage1b.py test  OUT_DIR             # score the test sets, once

Same hyperparameters as stage 1a, so the data is the only intended change.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from datasets import load_dataset
from torch.utils.data import ConcatDataset, DataLoader, Subset
from transformers import (AutoTokenizer, LayoutLMv3ForTokenClassification,
                          get_linear_schedule_with_warmup)

from dataset import SroieChunks
from extraction_utils import decode_predictions, per_field_report
from labels import ID2LABEL, LABEL2ID, LABELS
from synth_data import TAG_NAMES, make_dataset

SEED, EPOCHS, BATCH, LR = 42, 10, 4, 2e-5
BASE = "microsoft/layoutlmv3-base"
STAGE1A_SROIE_F1 = 0.8243  # strict overall F1 on SROIE test, SROIE-only model


def build_model(device):
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    return model.to(device)


def evaluate(model, data, device):
    """Strict entity-level report, scored per chunk (same method as stage 1a)."""
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=BATCH, shuffle=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(**batch).logits
            preds.extend(logits.argmax(-1).cpu().tolist())
            golds.extend(batch["labels"].cpu().tolist())
    return per_field_report(*decode_predictions(preds, golds, ID2LABEL))


def f1(report, key="overall"):
    return report.get(key, {}).get("f1", 0.0)


def sroie_chunks(split, tok, indices=None):
    ds = load_dataset("mp-02/sroie", split=split)
    names = ds.features["ner_tags"].feature.names
    return SroieChunks(ds if indices is None else ds.select(indices), tok, names)


def train(out, tok, device, debug):
    split = json.loads((ROOT / "splits" / "split_v1.json").read_text())
    sroie_train = sroie_chunks("train", tok, split["train"])
    sroie_val = sroie_chunks("train", tok, split["val"])
    synth_train = SroieChunks(make_dataset("train", 20 if debug else None), tok, TAG_NAMES)
    synth_val = SroieChunks(make_dataset("val", 8 if debug else None), tok, TAG_NAMES)
    if debug:  # tiny run that only checks nothing crashes
        sroie_train = Subset(sroie_train, range(20))
        sroie_val = Subset(sroie_val, range(8))
    print("chunks | sroie train", len(sroie_train), "| synth train", len(synth_train),
          "| sroie val", len(sroie_val), "| synth val", len(synth_val))

    torch.manual_seed(SEED)
    model = build_model(device)
    loader = DataLoader(ConcatDataset([sroie_train, synth_train]), batch_size=BATCH, shuffle=True)
    epochs = 1 if debug else EPOCHS
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    history, best = [], -1.0
    for epoch in range(epochs):
        model.train()
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f}")

        real, synth = evaluate(model, sroie_val, device), evaluate(model, synth_val, device)
        print(f"--- epoch {epoch}: SROIE val F1 {f1(real):.4f} | synth val F1 {f1(synth):.4f} "
              f"| synth ORDER_ID F1 {f1(synth, 'ORDER_ID'):.4f}")
        history.append({"epoch": epoch, "sroie_val": real, "synth_val": synth})
        (out / "history.json").write_text(json.dumps(history))
        # Checkpoint is chosen on SROIE validation only, the same rule as stage 1a
        if f1(real) > best:
            best = f1(real)
            torch.save(model.state_dict(), out / "best_model.pt")
            print("    saved new best")
    print("done. best SROIE val F1", round(best, 4))


def test(out, tok, device):
    result_path = out / "test_metrics.json"
    if result_path.exists():
        sys.exit("test sets already scored: do not re-run")
    model = build_model(device)
    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device))
    real = evaluate(model, sroie_chunks("test", tok), device)
    synth = evaluate(model, SroieChunks(make_dataset("test"), tok, TAG_NAMES), device)
    result = {
        "model": "SROIE + synthetic, checkpoint chosen on SROIE val",
        "sroie_test": real,
        "synthetic_test_unseen_names": synth,
        "stage1a_sroie_test_f1": STAGE1A_SROIE_F1,
    }
    result_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("saved", result_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "test"])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    # Debug output goes to its own folder so it can never be mistaken for a real run
    out = args.out_dir / "debug" if args.debug else args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "train" and not args.debug and (out / "test_metrics.json").exists():
        sys.exit("this folder already has test results: use a new OUT_DIR")
    tok = AutoTokenizer.from_pretrained(BASE, add_prefix_space=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.phase == "train":
        train(out, tok, device, args.debug)
    else:
        test(out, tok, device)


if __name__ == "__main__":
    main()