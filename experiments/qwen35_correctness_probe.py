import json
import subprocess
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

PROMPTS = {
    "english_raw": "The capital of France is",
    "arabic_raw": "مرحبا، كيف حالك؟",
    "arabic_question": "ما هي عاصمة فرنسا؟",
    "english_chatml": (
        "<|im_start|>user\n"
        "What is the capital of France?<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "arabic_chatml": (
        "<|im_start|>user\n"
        "ما هي عاصمة فرنسا؟<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
}

root = Path(__file__).resolve().parents[1]
tokenizer = AutoTokenizer.from_pretrained(root / "models/Qwen3.5-4B", trust_remote_code=True)
print("EOS", tokenizer.eos_token_id, "BOS", tokenizer.bos_token_id)
for name, prompt in PROMPTS.items():
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    print("TOK", name, "chars", len(prompt), "ids", ids)
    print("DEC", name, repr(tokenizer.decode(ids, skip_special_tokens=False)))

if "--generate" not in sys.argv:
    raise SystemExit(0)

rows = []
for name, prompt in PROMPTS.items():
    cmd = [
        str(root / "c/qwnrun.exe"),
        str(root / "experiments/results/q35_4b_hf_q8_0.qwn"),
        prompt,
        "32",
        "--backend",
        "cpu",
        "--kv-cache",
        "fp16",
        "--threads",
        "16",
        "--thinking",
        "none",
    ]
    print("RUN", name, flush=True)
    started = time.time()
    done = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="backslashreplace",
        timeout=300,
    )
    row = {
        "case": name,
        "prompt": prompt,
        "prompt_ids_hf": tokenizer.encode(prompt, add_special_tokens=False),
        "rc": done.returncode,
        "elapsed_s": round(time.time() - started, 3),
        "stdout": done.stdout,
        "stderr_tail": done.stderr[-2000:],
    }
    print("RC", done.returncode, "TEXT", repr(done.stdout), flush=True)
    rows.append(row)

out = root / "experiments/results/qwen35_correctness_probe.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("WROTE", out)
