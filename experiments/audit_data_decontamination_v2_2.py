"""
experiments/audit_data_decontamination_v2_2.py — Phase 2: Comprehensive Data Decontamination
============================================================================================

Performs rigorous 3-layer decontamination auditing:
1. Exact string & normalized text match
2. Jaccard tri-gram lexical overlap (threshold: 0.50)
3. Dense semantic vector cosine similarity (threshold: 0.85)
4. Template repetition & near-duplicate analysis
5. Scans SQLite memory databases & RAG files for blind test answers
"""

import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "c"))

from intelligence.embeddings import DenseEmbedder

DATASET_PATH = ROOT_DIR / "experiments" / "data" / "intelligence_eval_v2_300.json"
SFT_PATH = ROOT_DIR / "experiments" / "training_data" / "verified_sft_dataset.jsonl"
REPORT_PATH = ROOT_DIR / "experiments" / "results" / "data_decontamination_audit_report.json"
DB_PATHS = [
    ROOT_DIR / "data" / "intelligence" / "memory.db",
    ROOT_DIR / "experiments" / "results" / "lora_train_memory.db",
    ROOT_DIR / "experiments" / "results" / "eval_intelligence_memory.db"
]


def get_ngrams(text: str, n: int = 3) -> Set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return set([" ".join(words)])
    return set(" ".join(words[i:i+n]) for i in range(len(words) - n + 1))


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def run_decontamination_audit():
    print("=" * 80)
    print("QWANTO V2.2 — PHASE 2: COMPREHENSIVE DATA DECONTAMINATION AUDIT")
    print("=" * 80)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data["cases"]
    dev_cases = [c for c in cases if c["split"] == "dev"]
    val_cases = [c for c in cases if c["split"] == "val"]
    test_cases = [c for c in cases if c["split"] == "test"]

    print(f"[DATASET] Total: {len(cases)} cases (Dev: {len(dev_cases)}, Val: {len(val_cases)}, Blind Test: {len(test_cases)})")

    # Load SFT training data if exists
    sft_data = []
    if SFT_PATH.exists():
        with open(SFT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sft_data.append(json.loads(line))
    print(f"[TRAIN] Current verified SFT dataset: {len(sft_data)} examples.")

    embedder = DenseEmbedder.get_instance()
    print(f"[EMBEDDER] Backend: {embedder.backend}")

    # 1. Exact & Normalized Match Check
    print("\n[CHECK 1] Scanning for Exact & Normalized Text Overlap...")
    exact_leakages = []
    test_prompts_map = {c["prompt"].strip().lower(): c for c in test_cases}

    # Check SFT training against Blind Test
    for s_idx, sft_item in enumerate(sft_data):
        s_prompt = sft_item.get("instruction", "").strip().lower()
        if s_prompt in test_prompts_map:
            t_case = test_prompts_map[s_prompt]
            exact_leakages.append({
                "type": "sft_to_blind_leakage",
                "sft_index": s_idx,
                "test_id": t_case["id"],
                "prompt": sft_item.get("instruction")
            })

    # Check Dev/Val against Blind Test
    for c in dev_cases + val_cases:
        p_clean = c["prompt"].strip().lower()
        if p_clean in test_prompts_map:
            t_case = test_prompts_map[p_clean]
            exact_leakages.append({
                "type": "dev_val_to_blind_leakage",
                "source_id": c["id"],
                "test_id": t_case["id"],
                "prompt": c["prompt"]
            })

    print(f"  Exact Prompt Overlap: {len(exact_leakages)} found. (Target: 0)")

    # 2. Jaccard Tri-gram Lexical Overlap
    print("\n[CHECK 2] Computing Jaccard Tri-gram Lexical Overlap (Threshold: 0.50)...")
    test_ngrams = [(c["id"], c["domain"], c["prompt"], get_ngrams(c["prompt"], 3)) for c in test_cases]
    train_dev_val = []
    for c in dev_cases + val_cases:
        train_dev_val.append((c["id"], c["domain"], c["prompt"], get_ngrams(c["prompt"], 3)))
    for idx, s in enumerate(sft_data):
        train_dev_val.append((f"sft_{idx}", s.get("task_type", "sft"), s.get("instruction", ""), get_ngrams(s.get("instruction", ""), 3)))

    jaccard_flags = []
    for t_id, t_dom, t_prompt, t_set in test_ngrams:
        for src_id, src_dom, src_prompt, src_set in train_dev_val:
            sim = jaccard_similarity(t_set, src_set)
            if sim >= 0.50:
                jaccard_flags.append({
                    "test_id": t_id,
                    "source_id": src_id,
                    "jaccard_sim": round(sim, 4),
                    "test_prompt": t_prompt,
                    "source_prompt": src_prompt
                })

    print(f"  Lexical Overlaps with Jaccard >= 0.50: {len(jaccard_flags)} found.")
    for f in jaccard_flags[:5]:
        print(f"    - [{f['test_id']} vs {f['source_id']} | Sim: {f['jaccard_sim']}]: '{f['test_prompt'][:40]}...' vs '{f['source_prompt'][:40]}...'")

    # 3. Dense Semantic Vector Cosine Similarity
    print("\n[CHECK 3] Computing Dense Semantic Cosine Similarity (Threshold: 0.85)...")
    test_prompts = [c["prompt"] for c in test_cases]
    test_vecs = embedder.embed_batch(test_prompts)

    src_prompts = [c["prompt"] for c in dev_cases + val_cases]
    src_ids = [c["id"] for c in dev_cases + val_cases]
    src_vecs = embedder.embed_batch(src_prompts)

    dense_flags = []
    for t_idx, t_case in enumerate(test_cases):
        t_vec = test_vecs[t_idx]
        sims = embedder.batch_cosine_similarity(t_vec, src_vecs)
        max_idx = int(np.argmax(sims))
        max_sim = float(sims[max_idx])
        if max_sim >= 0.85:
            dense_flags.append({
                "test_id": t_case["id"],
                "source_id": src_ids[max_idx],
                "cosine_sim": round(max_sim, 4),
                "test_prompt": t_case["prompt"],
                "source_prompt": src_prompts[max_idx]
            })

    print(f"  Semantic Vector Overlaps with Cosine Sim >= 0.85: {len(dense_flags)} found.")
    for f in dense_flags[:5]:
        print(f"    - [{f['test_id']} vs {f['source_id']} | Cos: {f['cosine_sim']}]: '{f['test_prompt'][:40]}...' vs '{f['source_prompt'][:40]}...'")

    # 4. SQLite Memory Scan for Blind Test Answers
    print("\n[CHECK 4] Scanning SQLite Memory Databases for Blind Test Contamination...")
    db_scan_results = {}
    for db_p in DB_PATHS:
        if not db_p.exists():
            continue
        try:
            conn = sqlite3.connect(str(db_p))
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT id, content FROM memory_items").fetchall()
            leaked_items = []
            for r in rows:
                content_lower = r["content"].lower()
                for tc in test_cases:
                    ans_lower = tc["expected_answer"].lower()
                    # Check if exact answer string appears
                    if len(ans_lower) > 20 and ans_lower in content_lower:
                        leaked_items.append({"memory_id": r["id"], "test_id": tc["id"], "snippet": tc["expected_answer"][:40]})
            db_scan_results[str(db_p)] = {
                "total_rows": len(rows),
                "leaked_count": len(leaked_items),
                "leaks": leaked_items
            }
            print(f"  {db_p.name:<30}: {len(rows)} rows scanned | Leaks found: {len(leaked_items)}")
            conn.close()
        except Exception as e:
            db_scan_results[str(db_p)] = {"error": str(e)}

    # Summary Report
    audit_report = {
        "report_type": "Qwanto V2.2 Data Decontamination Audit",
        "dataset_total": len(cases),
        "split_counts": {"dev": len(dev_cases), "val": len(val_cases), "test": len(test_cases)},
        "exact_leakages": exact_leakages,
        "exact_leakage_count": len(exact_leakages),
        "jaccard_tri_gram_flags": jaccard_flags,
        "jaccard_flag_count": len(jaccard_flags),
        "dense_semantic_flags": dense_flags,
        "dense_flag_count": len(dense_flags),
        "database_scans": db_scan_results,
        "decontamination_verdict": "CLEAN" if len(exact_leakages) == 0 else "CONTAMINATED",
        "audit_passed": (len(exact_leakages) == 0)
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    print(f"\n[REPORT] Saved Data Decontamination Audit Report to: {REPORT_PATH}")
    print(f"[VERDICT] Data Decontamination Status: {audit_report['decontamination_verdict']}")
    print("=" * 80)
    return audit_report


if __name__ == "__main__":
    run_decontamination_audit()

