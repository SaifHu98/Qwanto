from pathlib import Path
from transformers import AutoTokenizer

root = Path(".").resolve()
tok = AutoTokenizer.from_pretrained(root / "models/Qwen3.5-4B", trust_remote_code=True)
base = (
    "The quick brown fox jumps over the lazy dog. "
    "A reliable inference engine must preserve the exact token sequence and produce "
    "coherent text while reporting prefill and decode time separately. "
)
out = root / "experiments/results/perf_prompts"
out.mkdir(parents=True, exist_ok=True)
for target in (24, 512, 2048, 4096):
    text = base
    ids = tok.encode(text, add_special_tokens=False)
    while len(ids) < target + 64:
        text += base
        ids = tok.encode(text, add_special_tokens=False)
    ids = ids[:target]
    prompt = tok.decode(ids, skip_special_tokens=False)
    actual = tok.encode(prompt, add_special_tokens=False)
    # Keep only prompts whose decoded text round-trips exactly enough for a
    # labelled measurement; otherwise the verifier reports the real count.
    path = out / f"prompt_{target}.txt"
    path.write_text(prompt, encoding="utf-8")
    print(target, "requested", len(ids), "roundtrip", len(actual), "chars", len(prompt), path)
