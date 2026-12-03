"""Exact token-id parity between the native tokenizer and Hugging Face.

The runtime's ``TOKENIZE`` serve command frames raw UTF-8 bytes, encodes them
with the tokenizer embedded in the container, and returns the ids.  This
script feeds English, Arabic, Arabic diacritics, combining marks, code and a
ChatML prompt through both tokenizers.

Usage:
    python experiments/qwn_tokenizer_parity.py <out.json>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    ("qwen35_4b_hybrid_q8", "experiments/results/q35_4b_hf_q8_0.qwn",
     "models/Qwen3.5-4B"),
    ("qwen25_0_5b_dense_q8", "experiments/results/qwen25_0_5b_q8_0.qwn",
     "models/Qwen2.5-0.5B-Instruct"),
    ("smollm2_135m_dense_q8", "experiments/results/smollm2_135m_q8_0.qwn",
     "models/SmolLM2-135M-Instruct"),
    ("granite_1b_a400m_moe_q8", "experiments/results/granite_1b_a400m_q8_0.qwn",
     "models/granite-3.0-1b-a400m"),
]

TEXTS = [
    ("english", "The capital of France is"),
    ("arabic", "ما هي عاصمة فرنسا؟"),
    ("arabic_diacritics", "مَرْحَبًا بِكَ"),
    ("combining_marks", "café naïve e\u0301"),
    ("code", "def fibonacci(n):\n    if n <= 1:\n        return n"),
    ("chatml", "<|im_start|>user\nما هي عاصمة فرنسا؟<|im_end|>\n"
               "<|im_start|>assistant\n"),
    ("hamza", "أإآؤئء ٱلْأَرْض"),
    ("multilingual", "English العربية café naïve Ελληνικά Русский "
                    "हिन्दी עברית 日本語 한국어"),
    ("nfc_decomposed", "e\u0301 A\u030A o\u0308\u0301 "
                       "\u1100\u1161\u11A8 \u0915\u093C"),
    ("whitespace", "a\r\n\tb  c\n\n   d\r\n"),
    ("emoji", "🙂🚀👨‍👩‍👧‍👦"),
]


def tokenize(native, text: str) -> list[int]:
    payload = text.encode("utf-8")
    native.stdin.write(f"TOKENIZE {len(payload)}\n".encode())
    native.stdin.write(payload + b"\n")
    native.stdin.flush()
    header = native.stdout.readline()
    if not header.startswith(b"TOKENS "):
        raise RuntimeError(f"bad TOKENIZE response: {header!r}")
    count = int(header.split()[1])
    return [int(native.stdout.readline()) for _ in range(count)]


def run_model(key: str, model_path: Path, hf_dir: Path) -> dict:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=False)
    command = [str(ROOT / "c/qwnrun.exe"), str(model_path), "--serve",
               "--backend", "cpu", "--ctx-size", "512", "--max-tokens", "1",
               "--threads", "16"]
    env = os.environ.copy()
    env["SERVE"] = "1"
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env=env)
    assert process.stdin and process.stdout
    startup = []
    while True:
        line = process.stdout.readline()
        if not line:
            stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
            raise RuntimeError(f"{key}: closed before READY\n{stderr[-2000:]}")
        startup.append(line)
        if b"READY" in line:
            process.stdout.readline()
            break
    cases = []
    for name, text in TEXTS:
        hf_ids = tokenizer.encode(text, add_special_tokens=False)
        native_ids = tokenize(process, text)
        cases.append({
            "case": name,
            "text": text,
            "hf_ids": hf_ids,
            "native_ids": native_ids,
            "match": hf_ids == native_ids,
        })
        print(key, name, "match" if hf_ids == native_ids else "DIFF",
              len(hf_ids), len(native_ids), flush=True)
    process.kill()
    process.wait(timeout=5)
    return {
        "key": key,
        "model": str(model_path),
        "cases": cases,
        "summary": {"cases": len(cases),
                    "exact": sum(1 for case in cases if case["match"])},
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out_path = Path(sys.argv[1])
    rows = []
    for key, model, hf in MODELS:
        model_path = ROOT / model
        hf_dir = ROOT / hf
        if not model_path.is_file() or not hf_dir.is_dir():
            print("SKIP", key, flush=True)
            continue
        rows.append(run_model(key, model_path, hf_dir))
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    for row in rows:
        print("SUMMARY", row["key"], row["summary"], flush=True)


if __name__ == "__main__":
    main()
