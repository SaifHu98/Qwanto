import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
root = Path(__file__).resolve().parents[1]
torch.set_num_threads(16)

prompts = {
    "english_raw": "The capital of France is",
    "arabic_question": "ما هي عاصمة فرنسا؟",
    "arabic_chatml": (
        "<|im_start|>user\n"
        "ما هي عاصمة فرنسا؟<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "english_chatml": (
        "<|im_start|>user\n"
        "What is the capital of France?<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
}
tok = AutoTokenizer.from_pretrained(root / "models/Qwen3.5-4B", trust_remote_code=True)
print("loading model", flush=True)
started = time.time()
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    root / "models/Qwen3.5-4B",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
model.eval()
print("loaded in", round(time.time() - started, 1), "s", flush=True)

rows = []
for name, prompt in prompts.items():
    ids = tok.encode(prompt, add_special_tokens=False)
    print("FORWARD", name, ids, flush=True)
    input_ids = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=input_ids, logits_to_keep=1, use_cache=False)
    logits = out.logits[0, -1].float()
    top = torch.topk(logits, 10)
    row = {
        "case": name,
        "prompt": prompt,
        "tokens": ids,
        "top_ids": top.indices.tolist(),
        "top_values": [round(float(v), 6) for v in top.values],
        "top_tokens": [tok.decode([int(i)], skip_special_tokens=False) for i in top.indices],
        "logits": [round(float(value), 6) for value in logits],
    }
    print("TOP", name, row["top_ids"], row["top_tokens"], row["top_values"], flush=True)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=24,
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    new_ids = generated[0, len(ids):].tolist()
    row["greedy_ids"] = new_ids
    row["greedy_text"] = tok.decode(new_ids, skip_special_tokens=False)
    print("GREEDY", name, new_ids, repr(row["greedy_text"]), flush=True)
    rows.append(row)

out_path = root / "experiments/results/qwen35_hf_reference.json"
out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("WROTE", out_path)
