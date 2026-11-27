"""Fine-tune google/mt5-small for Indonesian -> Javanese NMT and evaluate SacreBLEU."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import Adafactor, AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/mt5-small"
MAX_LENGTH = 64
BEAM_DECODE_KWARGS = {
    "num_beams": 3,
    "repetition_penalty": 1.3,
    "no_repeat_ngram_size": 2,
    "max_new_tokens": MAX_LENGTH,
}


class ParallelDataset(Dataset):
    def __init__(self, csv_path: Path, tokenizer, max_length: int = MAX_LENGTH):
        df = pd.read_csv(csv_path)
        self.inputs = df["input_text"].astype(str).tolist()
        self.targets = df["target_jv"].astype(str).tolist()
        self.sources = df["source_id"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.inputs[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        dec = self.tokenizer(
            text_target=self.targets[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = dec["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": labels,
        }


def evaluate_loss(model, loader: DataLoader, device: torch.device, use_bf16: bool) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch).loss
            total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def evaluate_bleu(
    model,
    tokenizer,
    test_ds: ParallelDataset,
    device: torch.device,
    batch_size: int,
    use_bf16: bool,
) -> tuple[float, list[dict[str, str]]]:
    model.eval()
    preds: list[str] = []
    with torch.no_grad():
        for start in range(0, len(test_ds.inputs), batch_size):
            batch_inputs = test_ds.inputs[start : start + batch_size]
            enc = tokenizer(
                batch_inputs,
                max_length=test_ds.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                gen_ids = model.generate(**enc, **BEAM_DECODE_KWARGS)
            preds.extend(tokenizer.batch_decode(gen_ids, skip_special_tokens=True))

    bleu = sacrebleu.corpus_bleu(preds, [test_ds.targets]).score
    samples = [
        {
            "source_id": test_ds.sources[i],
            "reference_jv": test_ds.targets[i],
            "predicted_jv": preds[i],
        }
        for i in range(min(5, len(preds)))
    ]
    return float(bleu), samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train JawaNMT mT5-small prototype")
    parser.add_argument("--base-model", type=str, default=MODEL_NAME)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("model/jawanmt-mt5-small"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # mT5 overflows in fp16; bf16 is native and numerically stable on RTX 40-series.
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | bf16: {use_bf16} | epochs: {args.epochs}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model).to(device)

    train_ds = ParallelDataset(args.data_dir / "train.csv", tokenizer, args.max_length)
    val_ds = ParallelDataset(args.data_dir / "val.csv", tokenizer, args.max_length)
    test_ds = ParallelDataset(args.data_dir / "test.csv", tokenizer, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    optimizer = Adafactor(
        model.parameters(),
        lr=args.lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = math.inf
    history: list[dict[str, float]] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss = evaluate_loss(model, val_loader, device, use_bf16)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4)})
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)

    # Evaluate best checkpoint on independent test split with SacreBLEU.
    best_model = AutoModelForSeq2SeqLM.from_pretrained(args.output_dir).to(device)
    bleu_score, samples = evaluate_bleu(
        best_model, tokenizer, test_ds, device, args.batch_size, use_bf16
    )
    elapsed = round(time.time() - t0, 1)

    metrics = {
        "base_model": MODEL_NAME,
        "direction": "Indonesia -> Jawa",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "dataset_pairs": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
            "total": len(train_ds) + len(val_ds) + len(test_ds),
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "optimizer": "Adafactor",
            "lr": args.lr,
            "max_length": args.max_length,
            "grad_accum": args.grad_accum,
            "max_grad_norm": 1.0,
            "beam_search": BEAM_DECODE_KWARGS,
        },
        "best_val_loss": round(best_val_loss, 4),
        "sacrebleu": round(bleu_score, 2),
        "training_seconds": elapsed,
        "history": history,
        "test_samples": samples,
    }
    metrics_path = args.output_dir.parent / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone in {elapsed}s | Best val_loss={best_val_loss:.4f} | Test SacreBLEU={bleu_score:.2f}")
    for s in samples[:3]:
        print(f"  ID : {s['source_id']}")
        print(f"  REF: {s['reference_jv']}")
        print(f"  PRD: {s['predicted_jv']}\n")


if __name__ == "__main__":
    main()
