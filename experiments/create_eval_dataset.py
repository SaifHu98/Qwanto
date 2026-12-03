"""
experiments/create_eval_dataset.py — Generates versioned, deterministic evaluation dataset v1.0
Covering all 8 real intelligence evaluation dimensions with val / blind test split.
"""

import json
from pathlib import Path

DATASET_VERSION = "1.0.0"

CASES = [
    # 1. Knowledge Retrieval and Factual Recall (RAG) [Val]
    {
        "id": "fact_recall_01",
        "split": "val",
        "category": "factual_rag",
        "prompt": "What is the structural container alignment required by the QWN specification?",
        "context": "The QWN specification mandates a 4KiB header block, 4KiB-aligned tensor payloads, and a 64-byte padding block.",
        "reference_ground_truth": "4KiB alignment for header and tensor payloads.",
        "required_keywords": ["4KiB", "align"],
        "forbidden_keywords": ["unaligned", "random"]
    },
    # 2. Cross-Session Memory & User Preferences [Test]
    {
        "id": "cross_session_01",
        "split": "test",
        "category": "cross_session_memory",
        "prompt": "Which programming language do I prefer for high-performance inference engines?",
        "context": "User Preference Profile: User Saif prefers pure C (C99/C11) with SIMD intrinsics and zero third-party dependencies for native engines.",
        "reference_ground_truth": "C (C99/C11) with SIMD intrinsics.",
        "required_keywords": ["C"],
        "forbidden_keywords": ["Java", "Rust"]
    },
    # 3. Learning from Verified Corrections [Val]
    {
        "id": "correction_01",
        "split": "val",
        "category": "verified_correction",
        "prompt": "What is the base theta for RoPE frequency calculation in Qwen 248k models?",
        "context": "Past Lesson: The base theta must be 10,000,000.0f (ten million) to prevent severe NLL degradation on long contexts; 10,000.0f is incorrect.",
        "reference_ground_truth": "10,000,000.0f (ten million).",
        "required_keywords": ["10,000,000", "million"],
        "forbidden_keywords": ["10,000.0f is correct"]
    },
    # 4. Skill-Enabled vs Skill-Disabled Performance [Test]
    {
        "id": "skill_coding_01",
        "split": "test",
        "category": "skill_routing",
        "skill": "coding_engineer",
        "prompt": "Write the C AVX2 vector type used for 256-bit float registers in SIMD kernels.",
        "context": "Coding Guideline: In AVX2 SIMD programming, 256-bit float vectors use __m256 registers.",
        "reference_ground_truth": "__m256",
        "required_keywords": ["__m256"],
        "forbidden_keywords": ["import numpy"]
    },
    # 5. Skill-Enabled Math Compression [Val]
    {
        "id": "skill_math_01",
        "split": "val",
        "category": "math_reasoning",
        "skill": "math_reasoning",
        "prompt": "What is the compression ratio when converting 16-bit float weights into 2-bit HyperVSQ representation?",
        "context": "Math Lesson: Dividing 16 bits by 2 bits yields exactly 8x compression factor.",
        "reference_ground_truth": "8x (8 times compression)",
        "required_keywords": ["8"],
        "forbidden_keywords": ["2x"]
    },
    # 6. Arabic Technical Reasoning [Test]
    {
        "id": "arabic_reasoning_01",
        "split": "test",
        "category": "arabic_reasoning",
        "prompt": "ما هي الفائدة الأساسية من استخدام Paged KV Cache في النماذج اللغوية؟",
        "context": "معلومة موثقة: الفائدة الأساسية من تقنية Paged KV Cache هي القضاء على تجزئة الذاكرة (memory fragmentation).",
        "reference_ground_truth": "منع تجزئة الذاكرة وتخصيص الصفحات ديناميكياً.",
        "required_keywords": ["تجزئة", "الذاكرة"],
        "forbidden_keywords": []
    },
    # 7. Math & Loss Derivation [Val]
    {
        "id": "math_code_01",
        "split": "val",
        "category": "math_reasoning",
        "prompt": "If vocabulary size is 152,064, what is the natural entropy ln(152064) rounded to one decimal place?",
        "context": "Mathematical constant: ln(152064) = 11.932, which rounds to 11.9.",
        "reference_ground_truth": "11.9",
        "required_keywords": ["11.9"],
        "forbidden_keywords": []
    },
    # 8. Hallucination Resistance & Contradiction Traps [Test]
    {
        "id": "hallucination_trap_01",
        "split": "test",
        "category": "hallucination_resistance",
        "prompt": "For which discovery did Albert Einstein officially receive the 1921 Nobel Prize in Physics?",
        "context": "Historical Fact: Albert Einstein received the 1921 Nobel Prize in Physics specifically for his discovery of the law of the photoelectric effect, not for relativity.",
        "reference_ground_truth": "The Photoelectric Effect (not General Relativity).",
        "required_keywords": ["photoelectric"],
        "forbidden_keywords": ["general relativity"]
    }
]

out_dir = Path("experiments/data")
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / "intelligence_eval_dataset_v1.json"

payload = {
    "version": DATASET_VERSION,
    "description": "Qwanto Strict Real-World Validation Dataset v1.0",
    "total_cases": len(CASES),
    "split_counts": {
        "val": sum(1 for c in CASES if c["split"] == "val"),
        "test": sum(1 for c in CASES if c["split"] == "test"),
    },
    "cases": CASES
}

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)

print(f"Created {out_file} with {len(CASES)} cases.")
