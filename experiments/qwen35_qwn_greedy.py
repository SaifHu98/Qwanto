import json
import os
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
root = Path(__file__).resolve().parents[1]
reference = {
    row["case"]: row
    for row in json.loads(
        (root / "experiments/results/qwen35_hf_reference.json").read_text(encoding="utf-8")
    )
}
tokenizer = AutoTokenizer.from_pretrained(root / "models/Qwen3.5-4B", trust_remote_code=True)
backend = sys.argv[1] if len(sys.argv) > 1 else "cpu"
print("BACKEND", backend, flush=True)

cmd = [
    str(root / "c/qwnrun.exe"),
    str(root / "experiments/results/q35_4b_hf_q8_0.qwn"),
    "--serve",
    "--backend",
    backend,
    "--ctx-size",
    "512",
    "--max-tokens",
    "1",
    "--kv-cache",
    "fp16",
    "--threads",
    "16",
]
env = os.environ.copy()
env["SERVE"] = "1"
process = subprocess.Popen(
    cmd,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    text=True,
    encoding="utf-8",
    errors="backslashreplace",
    bufsize=1,
    env=env,
)
assert process.stdin and process.stdout
while True:
    line = process.stdout.readline()
    if not line:
        raise SystemExit("qwnrun closed before READY")
    if "READY" in line:
        stat = process.stdout.readline()
        if stat and not stat.startswith("STAT "):
            raise RuntimeError(f"unexpected post-ready line: {stat!r}")
        break


def readline():
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("qwnrun closed")
    return line.rstrip("\r\n")


def reset():
    process.stdin.write("RESET\n")
    process.stdin.flush()
    if readline() != "RESET":
        raise RuntimeError("bad RESET")


def forward(token):
    process.stdin.write(f"FORWARD {token}\n")
    process.stdin.flush()
    header = readline()
    if not header.startswith("LOGITS "):
        raise RuntimeError(f"bad logits header: {header!r}")
    vocab = int(header.split()[1])
    values = [float(readline()) for _ in range(vocab)]
    return max(range(vocab), key=values.__getitem__), values


rows = []
for name in ("english_raw", "arabic_question", "arabic_chatml", "english_chatml"):
    ref = reference[name]
    prompt_ids = ref["tokens"]
    reset()
    last = None
    for token in prompt_ids:
        _, last = forward(token)
    generated = []
    for _ in range(24):
        assert last is not None
        best = max(range(len(last)), key=last.__getitem__)
        generated.append(best)
        if best == tokenizer.eos_token_id:
            break
        _, last = forward(best)
    text = tokenizer.decode(generated, skip_special_tokens=False)
    rows.append(
        {
            "case": name,
            "prompt": ref["prompt"],
            "prompt_ids": prompt_ids,
            "native_greedy_ids": generated,
            "native_greedy_text_hf_decode": text,
            "hf_greedy_ids": ref["greedy_ids"],
            "hf_greedy_text": ref["greedy_text"],
            "first_id_match": bool(generated and ref["greedy_ids"] and generated[0] == ref["greedy_ids"][0]),
            "prefix_match": sum(1 for a, b in zip(generated, ref["greedy_ids"]) if a == b),
        }
    )
    print("CASE", name, flush=True)
    print("NATIVE_IDS", generated, flush=True)
    print("NATIVE_TEXT", repr(text), flush=True)
    print("HF_IDS", ref["greedy_ids"], flush=True)
    print("HF_TEXT", repr(ref["greedy_text"]), flush=True)

process.kill()
process.wait(timeout=5)
out = root / ("experiments/results/qwen35_qwn_greedy_forward.json" if backend == "cpu"
              else f"experiments/results/qwen35_qwn_greedy_forward_{backend}.json")
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("WROTE", out)
