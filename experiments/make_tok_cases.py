import json
import sys
from pathlib import Path

sys.path.insert(0, "c/tools")
from qwn_loader import QwnModel
from transformers import AutoTokenizer

root = Path(".").resolve()
model = QwnModel.open(root / "experiments/results/q35_4b_hf_q8_0_fixed.qwn")
data = model["__qwn.tokenizer"].bytes()
text = data.decode("utf-8", "ignore")
_, end = json.JSONDecoder().raw_decode(text)
(root / "experiments/results/tokenizer_fixed_native.json").write_bytes(text[:end].encode("utf-8"))

tok = AutoTokenizer.from_pretrained(root / "models/Qwen3.5-4B", trust_remote_code=True)
cases = [
    "The capital of France is",
    "ما هي عاصمة فرنسا؟",
    "<|im_start|>user\nما هي عاصمة فرنسا؟<|im_end|>\n<|im_start|>assistant\n",
    "مرحبا، كيف حالك؟",
    "123456",
    "مَرْحَبًا",
]
lines = []
for prompt in cases:
    ids = tok.encode(prompt, add_special_tokens=False)
    escaped = prompt.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    lines.append(escaped + "\t" + ",".join(map(str, ids)))
    print(repr(prompt), ids)
(root / "experiments/results/tokenizer_cases.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("WROTE", len(cases), "cases")
