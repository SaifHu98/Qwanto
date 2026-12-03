"""Build an independent Hugging Face reference for a causal-LM checkpoint.

The output is consumed by ``experiments/qwn_generic_logits.py`` and contains
the exact token ids, last-position logits, top-k ranking and a greedy
continuation.  Nothing here imports Qwanto code: this is the independent side
of the comparison.

Usage:
    python experiments/hf_generic_reference.py <hf_dir> <out.json> [dtype]
    dtype defaults to bfloat16; use float32 for exact-path conformance fixtures.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
torch.set_num_threads(16)

PROMPTS = {
    "english_raw": "The capital of France is",
    "arabic_raw": "ما هي عاصمة فرنسا؟",
    "english_chat": "What is the capital of France?",
    "arabic_chat": "ما هي عاصمة فرنسا؟",
    "code_raw": "def fibonacci(n):",
}


def chat_ids(tokenizer, prompt: str) -> list[int]:
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    except (ValueError, TypeError):
        return tokenizer.encode(prompt, add_special_tokens=False)
    return tokenizer.encode(text, add_special_tokens=False)


def main() -> None:
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    model_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    dtype_name = sys.argv[3] if len(sys.argv) == 4 else "bfloat16"
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise SystemExit(f"unknown torch dtype {dtype_name!r}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    print("loading model", flush=True)
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, low_cpu_mem_usage=True,
        trust_remote_code=False)
    model.eval()
    print("loaded in", round(time.time() - started, 1), "s", flush=True)
    eos_id = tokenizer.eos_token_id

    cases = []
    for name, prompt in PROMPTS.items():
        ids = (chat_ids(tokenizer, prompt)
               if name.endswith("_chat")
               else tokenizer.encode(prompt, add_special_tokens=False))
        print("FORWARD", name, ids, flush=True)
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[0, -1].float()
        top = torch.topk(logits, 10)
        row = {
            "case": name,
            "prompt": prompt,
            "tokens": ids,
            "top_ids": [int(i) for i in top.indices.tolist()],
            "top_values": [round(float(v), 6) for v in top.values],
            "top_tokens": [tokenizer.decode([int(i)], skip_special_tokens=False)
                           for i in top.indices],
            "logits": [round(float(v), 6) for v in logits],
        }
        print("TOP", name, row["top_ids"], row["top_tokens"],
              row["top_values"], flush=True)
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids, max_new_tokens=16, do_sample=False,
                eos_token_id=eos_id, pad_token_id=tokenizer.pad_token_id or eos_id)
        new_ids = [int(i) for i in generated[0, len(ids):].tolist()]
        row["greedy_ids"] = new_ids
        row["greedy_text"] = tokenizer.decode(new_ids, skip_special_tokens=False)
        print("GREEDY", name, new_ids, repr(row["greedy_text"]), flush=True)
        cases.append(row)

    doc = {
        "model_dir": str(model_dir),
        "architecture": (model.config.architectures or [type(model).__name__])[0],
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "eos_token_id": eos_id,
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
