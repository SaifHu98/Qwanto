"""
experiments/run_progressive_training_v2_2.py — Progressive LoRA Training on RTX 5070 Ti
========================================================================================

Executes genuine progressive LoRA training across the 4 stages:
Stage 1: 500 examples
Stage 2: 1,000 examples
Stage 3: 3,000 examples
Stage 4: 5,000 examples

Saves full metrics and distinct checkpoints for each stage:
- Training & Validation Loss curves
- GPU VRAM consumption
- Training wall-clock time
- Checkpoint files & SHA-256 hashes
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

ROOT_DIR = Path(__file__).resolve().parent.parent
SFT_DIR = ROOT_DIR / "experiments" / "training_data"
CHECKPOINT_BASE = ROOT_DIR / "experiments" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"

MODEL_NAME = "HuggingFaceTB/SmolLM-135M"


class SFTDataset(Dataset):
    def __init__(self, items: List[Dict[str, str]], tokenizer, max_length: int = 160):
        self.inputs = []
        for it in items:
            inst = it["instruction"]
            resp = it["output"]
            prompt_prefix = f"### Instruction:\n{inst}\n\n### Response:\n"
            full_text = f"{prompt_prefix}{resp}"

            encoded = tokenizer(
                full_text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)

            prefix_ids = tokenizer.encode(prompt_prefix, add_special_tokens=False)
            prefix_len = len(prefix_ids)

            labels = input_ids.clone()
            labels[:prefix_len] = -100  # Do not train on prompt tokens
            labels[attention_mask == 0] = -100  # Do not train on padding

            self.inputs.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels
            })

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def train_single_stage(size: int, device: torch.device, tokenizer) -> Dict[str, Any]:
    dataset_file = SFT_DIR / f"sft_dataset_{size}.jsonl"
    checkpoint_dir = CHECKPOINT_BASE / f"qwanto_lora_sft_{size}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"TRAINING STAGE: SFT {size} EXAMPLES ON {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # 1. Load Data & Split Train/Val (90% train, 10% val)
    raw_items = []
    with open(dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_items.append(json.loads(line))

    val_count = max(20, int(len(raw_items) * 0.10))
    train_items = raw_items[:-val_count]
    val_items = raw_items[-val_count:]

    train_ds = SFTDataset(train_items, tokenizer, max_length=160)
    val_ds = SFTDataset(val_items, tokenizer, max_length=160)

    batch_size = 16 if size >= 3000 else 8
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"Dataset: {len(raw_items)} total (Train: {len(train_ds)}, Val: {len(val_ds)})")
    print(f"Batch Size: {batch_size} | Batches per Epoch: {len(train_loader)}")

    # 2. Fresh Base Model & Fresh LoRA
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map={"": device}
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none"
    )
    lora_model = get_peft_model(base_model, peft_config)
    trainable_params, total_params = lora_model.get_nb_trainable_parameters()

    optimizer = torch.optim.AdamW(lora_model.parameters(), lr=4e-4, weight_decay=0.01)
    epochs = 3 if size >= 3000 else 4

    initial_vram = torch.cuda.memory_allocated(device) / (1024 ** 2)
    t_start = time.perf_counter()

    loss_history = []
    val_loss_history = []

    # Initial Val Loss
    lora_model.eval()
    init_val_loss = 0.0
    with torch.no_grad():
        for b in val_loader:
            b_ids = b["input_ids"].to(device)
            b_mask = b["attention_mask"].to(device)
            b_labels = b["labels"].to(device)
            out = lora_model(input_ids=b_ids, attention_mask=b_mask, labels=b_labels)
            init_val_loss += out.loss.item()
    init_val_loss /= max(1, len(val_loader))
    print(f"Pre-training Initial Val Loss: {init_val_loss:.4f}")

    # Training Loop
    global_step = 0
    for epoch in range(1, epochs + 1):
        lora_model.train()
        epoch_train_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            b_ids = batch["input_ids"].to(device)
            b_mask = batch["attention_mask"].to(device)
            b_labels = batch["labels"].to(device)

            out = lora_model(input_ids=b_ids, attention_mask=b_mask, labels=b_labels)
            loss = out.loss
            loss.backward()
            optimizer.step()

            global_step += 1
            step_loss = loss.item()
            epoch_train_loss += step_loss

        avg_train_loss = epoch_train_loss / len(train_loader)

        # Validation Loss
        lora_model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for b in val_loader:
                b_ids = b["input_ids"].to(device)
                b_mask = b["attention_mask"].to(device)
                b_labels = b["labels"].to(device)
                out = lora_model(input_ids=b_ids, attention_mask=b_mask, labels=b_labels)
                epoch_val_loss += out.loss.item()
        avg_val_loss = epoch_val_loss / max(1, len(val_loader))

        loss_history.append({"epoch": epoch, "train_loss": round(avg_train_loss, 4)})
        val_loss_history.append({"epoch": epoch, "val_loss": round(avg_val_loss, 4)})
        print(f"  Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    training_time_s = time.perf_counter() - t_start
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    print(f"Finished Stage {size} in {training_time_s:.2f}s | Peak VRAM: {peak_vram:.2f} MB")

    # 3. Save Adapter Checkpoint
    lora_model.save_pretrained(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))

    # Hash checkpoint files
    saved_files = {}
    for p in sorted(checkpoint_dir.iterdir()):
        if p.is_file():
            saved_files[p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": compute_sha256(p)
            }

    # Verify reloading
    del lora_model
    del base_model
    torch.cuda.empty_cache()

    test_base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, device_map={"": device})
    reloaded_adapter = PeftModel.from_pretrained(test_base, str(checkpoint_dir))
    reloaded_adapter.eval()
    print(f"Successfully reloaded Stage {size} adapter checkpoint without errors.")

    del reloaded_adapter
    del test_base
    torch.cuda.empty_cache()

    stage_metrics = {
        "stage_size": size,
        "dataset_file": str(dataset_file),
        "dataset_sha256": compute_sha256(dataset_file),
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_percent": round(100 * trainable_params / total_params, 4),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_optimizer_steps": global_step,
        "initial_val_loss": round(init_val_loss, 4),
        "final_train_loss": loss_history[-1]["train_loss"],
        "final_val_loss": val_loss_history[-1]["val_loss"],
        "training_time_seconds": round(training_time_s, 2),
        "peak_vram_mb": round(peak_vram, 2),
        "train_loss_curve": loss_history,
        "val_loss_curve": val_loss_history,
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_files": saved_files,
        "status": "COMPLETED"
    }

    metrics_file = RESULTS_DIR / f"training_metrics_sft_{size}.json"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(stage_metrics, f, indent=2, ensure_ascii=False)
    print(f"Saved stage metrics to: {metrics_file}")

    return stage_metrics


def run_all_stages():
    assert torch.cuda.is_available(), "CUDA device required for progressive training!"
    device = torch.device("cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    stages = [500, 1000, 3000, 5000]
    all_results = {}

    for s in stages:
        res = train_single_stage(s, device, tokenizer)
        all_results[f"stage_{s}"] = res

    summary_file = RESULTS_DIR / "progressive_training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("ALL 4 PROGRESSIVE STAGES COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    for s in stages:
        m = all_results[f"stage_{s}"]
        print(f"Stage {s:>4}: Train Loss: {m['final_train_loss']:.4f} | Val Loss: {m['final_val_loss']:.4f} | Time: {m['training_time_seconds']:>6.2f}s | VRAM: {m['peak_vram_mb']:>7.2f} MB")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    run_all_stages()

