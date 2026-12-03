"""Hash Hugging Face MoE router selections for a deterministic token sequence.

``qwnrun``'s ``PREFILL_IDS n base`` builds token ids ``(base + i*37) % vocab``
and folds every selected expert id, layer-major, into an FNV-1a hash.  This
script runs the same token sequence through the HF model, captures each
router's top-k indices, and computes the identical hash.  Equality means the
native router and expert selection match HF for every layer and token in the
sequence, not merely that the final text happened to be similar.

Usage:
    python experiments/hf_moe_router.py <hf_dir> <out.json> [n] [base]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211
MASK = (1 << 64) - 1


def fnv(selected: list[list[list[int]]]) -> str:
    h = FNV_OFFSET
    for layer in selected:
        for token in layer:
            for expert in token:
                h ^= int(expert) + 1
                h = (h * FNV_PRIME) & MASK
    return f"{h:016x}"


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    model_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    base = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    torch.set_num_threads(16)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=False)
    model.eval()
    vocab = int(model.config.vocab_size)
    tokens = [(base + i * 37) % vocab for i in range(count)]
    captured: list[list[list[int]]] = []
    handles = []

    def make_hook(index):
        def hook(_module, _inputs, output):
            while len(captured) <= index:
                captured.append([])
            selected = output[1] if isinstance(output, tuple) else output
            captured[index] = [[int(x) for x in row]
                               for row in selected.detach().cpu().tolist()]
        return hook

    for index, layer in enumerate(model.model.layers):
        handles.append(layer.block_sparse_moe.router.register_forward_hook(
            make_hook(index)))
    with torch.inference_mode():
        model(input_ids=torch.tensor([tokens], dtype=torch.long), use_cache=False)
    for handle in handles:
        handle.remove()

    if len(captured) != len(model.model.layers):
        raise SystemExit(f"captured {len(captured)} routers, "
                         f"expected {len(model.model.layers)}")
    per_layer = [[len(rows) for rows in layer] for layer in captured]
    width = {len(row) for layer in captured for row in layer}
    doc = {
        "model": str(model_dir),
        "tokens": tokens,
        "layers": len(captured),
        "tokens_per_layer": per_layer[0] if per_layer else [],
        "topk_width": sorted(width),
        "hash": fnv(captured),
        "layer0": captured[0],
    }
    out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("HASH", doc["hash"], "layers", doc["layers"],
          "width", doc["topk_width"], flush=True)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
