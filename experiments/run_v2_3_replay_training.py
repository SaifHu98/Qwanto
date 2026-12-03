"""
experiments/run_v2_3_replay_training.py — V2.3 Replay Ratio Training Suite
===========================================================================

Trains 4 progressive replay checkpoints on NVIDIA RTX 5070 Ti Laptop GPU:
  - 10% Replay: qwanto_lora_replay_10
  - 20% Replay: qwanto_lora_replay_20
  - 30% Replay: qwanto_lora_replay_30
  - 40% Replay: qwanto_lora_replay_40
(0% Replay baseline is preserved as qwanto_lora_sft_5000)

Total examples are held strictly constant at 5,000 for all configurations.
Saves metrics and adapter weights cleanly without modifying prior checkpoints.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = "HuggingFaceTB/SmolLM-135M"
TRAIN_DIR = ROOT_DIR / "experiments" / "training_data"
CHECKPOINT_DIR = ROOT_DIR / "experiments" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"


class ReplaySFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        prompt = ex["instruction"]
        completion = ex["output"]
        full_text = f"### Instruction:\n{prompt}\n\n### Response:\n{completion}{self.tokenizer.eos_token}"
        tokenized = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def train_replay_checkpoint(ratio_label: str, dataset_file: str, epochs: int = 3, lr: float = 3e-4) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"TRAINING REPLAY CONFIGURATION: [{ratio_label.upper()}] ({dataset_file})")
    print("=" * 80)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset_path = TRAIN_DIR / dataset_file
    with open(dataset_path, "rb") as f:
        dataset_sha256 = hashlib.sha256(f.read()).hexdigest()

    full_ds = ReplaySFTDataset(dataset_path, tokenizer, max_length=256)
    train_size = int(0.9 * len(full_ds))
    val_size = len(full_ds) - train_size
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    print(f"[DATA] Total: {len(full_ds)} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map={"": device}
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_config)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.05), num_training_steps=total_steps)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    loss_history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        # Validation pass
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()
        avg_val_loss = val_loss / len(val_loader)

        loss_history.append({
            "epoch": ep,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4)
        })
        print(f"  Epoch [{ep}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    elapsed = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Save checkpoint
    out_ckpt_dir = CHECKPOINT_DIR / f"qwanto_lora_replay_{ratio_label}"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_ckpt_dir))
    tokenizer.save_pretrained(str(out_ckpt_dir))

    # Compute adapter file hash
    adapter_file = out_ckpt_dir / "adapter_model.safetensors"
    with open(adapter_file, "rb") as f:
        adapter_sha256 = hashlib.sha256(f.read()).hexdigest()

    metrics = {
        "config_label": ratio_label,
        "dataset_file": dataset_file,
        "dataset_sha256": dataset_sha256,
        "checkpoint_dir": str(out_ckpt_dir),
        "adapter_sha256": adapter_sha256,
        "training_time_seconds": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "epochs": epochs,
        "total_steps": total_steps,
        "final_train_loss": loss_history[-1]["train_loss"],
        "final_val_loss": loss_history[-1]["val_loss"],
        "loss_history": loss_history
    }

    metrics_file = RESULTS_DIR / f"training_metrics_replay_{ratio_label}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] Checkpoint: {out_ckpt_dir} (SHA: {adapter_sha256[:12]}...)")
    print(f"[SAVED] Metrics: {metrics_file} in {elapsed:.2f}s (Peak VRAM: {peak_vram_mb:.1f} MB)")

    # Clean up GPU memory
    del model
    del base_model
    torch.cuda.empty_cache()
    return metrics


def main():
    configs = [
        ("10", "sft_replay_10pct.jsonl"),
        ("20", "sft_replay_20pct.jsonl"),
        ("30", "sft_replay_30pct.jsonl"),
        ("40", "sft_replay_40pct.jsonl"),
    ]

    summary = {}
    for label, fname in configs:
        m = train_replay_checkpoint(label, fname, epochs=3, lr=3e-4)
        summary[label] = m

    summary_file = RESULTS_DIR / "v2_3_replay_training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("ALL V2.3 REPLAY CHECKPOINTS TRAINED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()

