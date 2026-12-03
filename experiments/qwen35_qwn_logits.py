import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
root = Path(__file__).resolve().parents[1]
reference = json.loads(
    (root / "experiments/results/qwen35_hf_reference.json").read_text(encoding="utf-8")
)

cmd = [
    str(root / "c/qwnrun.exe"),
    str(root / "experiments/results/q35_4b_hf_q8_0.qwn"),
    "--serve",
    "--backend",
    sys.argv[1] if len(sys.argv) > 1 else "cpu",
    "--ctx-size",
    "512",
    "--max-tokens",
    "1",
    "--kv-cache",
    "fp16",
    "--threads",
    "16",
]
print("START", flush=True)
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
# Consume diagnostics until READY.
while True:
    line = process.stdout.readline()
    if not line:
        raise SystemExit("qwnrun closed before READY")
    if "READY" in line:
        print("READY", line.strip(), flush=True)
        ready_stat = process.stdout.readline()
        if ready_stat and not ready_stat.startswith("STAT "):
            raise RuntimeError(f"unexpected post-ready line: {ready_stat!r}")
        print("READY_STAT", ready_stat.strip()[:120], flush=True)
        break


def readline():
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("qwnrun closed")
    return line.rstrip("\r\n")


def reset():
    process.stdin.write("RESET\n")
    process.stdin.flush()
    got = readline()
    if got != "RESET":
        raise RuntimeError(f"bad reset: {got!r}")


rows = []
for case in reference:
    reset()
    logits = None
    for token in case["tokens"]:
        process.stdin.write(f"FORWARD {token}\n")
        process.stdin.flush()
        header = readline()
        if not header.startswith("LOGITS "):
            raise RuntimeError(f"bad header: {header!r}")
        vocab = int(header.split()[1])
        logits = [float(readline()) for _ in range(vocab)]
    assert logits is not None
    ranked = sorted(enumerate(logits), key=lambda pair: pair[1], reverse=True)[:10]
    rows.append(
        {
            "case": case["case"],
            "tokens": case["tokens"],
            "top_ids": [idx for idx, _ in ranked],
            "top_values": [round(value, 6) for _, value in ranked],
            "hf_top_ids": case["top_ids"],
            "hf_top_values": case["top_values"],
            "logits": [round(value, 6) for value in logits],
        }
    )
    print(
        "TOP",
        case["case"],
        [idx for idx, _ in ranked],
        [round(value, 3) for _, value in ranked],
        "HF",
        case["top_ids"],
        flush=True,
    )

process.kill()
process.wait(timeout=5)
out = root / f"experiments/results/qwen35_qwn_logits_{sys.argv[1] if len(sys.argv) > 1 else 'cpu'}.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("WROTE", out)
