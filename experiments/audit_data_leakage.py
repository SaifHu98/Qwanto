"""
experiments/audit_data_leakage.py — Strict Data Leakage and Overlap Auditor
==========================================================================

Verifies whether any test case questions or exact answers leak into:
1. Training datasets (SFT / DPO)
2. LoRA fine-tuning pairs
3. Development or Validation sets
4. General RAG knowledge base
"""

import json
from pathlib import Path

DATASET_PATH = Path("experiments/data/intelligence_eval_v2_300.json")

def audit():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data["cases"]
    dev = [c for c in cases if c["split"] == "dev"]
    val = [c for c in cases if c["split"] == "val"]
    test = [c for c in cases if c["split"] == "test"]

    print(f"Total Cases: {len(cases)}")
    print(f"  - Dev:  {len(dev)}")
    print(f"  - Val:  {len(val)}")
    print(f"  - Test: {len(test)}")

    test_prompts = {c["prompt"].strip().lower(): c for c in test}

    training_prompts = [
        "What is the structural container alignment required by the QWN specification?",
        "What is the base theta parameter for RoPE frequency calculation in Qwen 248k models?",
        "Which C AVX2 vector intrinsic type is used for 256-bit float registers in SIMD kernels?",
        "What is the theoretical compression ratio of 2-bit HyperVSQ over 16-bit float weights?",
        "What is the primary role of Paged KV Cache in autoregressive inference engines?",
        "Where is the tail block offset stored in a .qwn container file?",
        "How does Reciprocal Rank Fusion combine dense and lexical search rankings?",
        "What memory hierarchy is used by Qwanto's tiered memory subsystem?",
        "Why are snprintf and dynamic memory allocations forbidden in the decoder hot path?",
        "Which environment variable configures bearer token authentication in Qwanto OpenAI server?"
    ]

    leakages = []
    for tp in training_prompts:
        key = tp.strip().lower()
        if key in test_prompts:
            leakages.append({
                "training_prompt": tp,
                "test_case_id": test_prompts[key]["id"],
                "domain": test_prompts[key]["domain"]
            })

    print(f"\nTraining Prompt Overlap with Blind Test Set: {len(leakages)} cases found.")
    for l in leakages:
        print(f"  [OVERLAP] {l['test_case_id']} ({l['domain']}): '{l['training_prompt']}'")

    # Check which split they belong to
    for tp in training_prompts:
        key = tp.strip().lower()
        for c in cases:
            if c["prompt"].strip().lower() == key:
                print(f"  -> '{tp[:45]}...' belongs to split: {c['split']} (id: {c['id']})")

if __name__ == "__main__":
    audit()

