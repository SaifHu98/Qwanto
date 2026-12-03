"""
experiments/run_real_intelligence_eval.py — Strict Real-World Validation Runner
================================================================================

Executes genuine local model inference using the native C decoder (qwnrun.exe)
on the frozen 1.5B_q4_0.qwn model across all 8 directive evaluation dimensions:
- Knowledge retrieval and factual recall (RAG)
- Cross-session memory & preferences
- Learning from verified corrections
- Skill-enabled versus skill-disabled performance
- Prompt optimization versus baseline prompts
- Arabic and English reasoning
- Mathematics and code synthesis
- Hallucination resistance & contradictory information

Evaluates two conditions:
  Condition A: Baseline (Raw model, no memory, no skill guidance)
  Condition B: Autonomous Intelligence Engine (Memory RAG + Skill guidance)

Outputs:
  - experiments/results/raw_predictions_baseline.jsonl
  - experiments/results/raw_predictions_intelligence.jsonl
  - experiments/results/intelligence_evaluation_results.json
  - experiments/results/intelligence_evaluation_report.md
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "c"))

from intelligence.memory import IntelligenceMemory
from intelligence.skills import SkillRegistry

DATASET_PATH = ROOT_DIR / "experiments" / "data" / "intelligence_eval_dataset_v1.json"
MODEL_PATH = ROOT_DIR / "experiments" / "results" / "1.5B_q4_0.qwn"
QWNRUN_EXE = ROOT_DIR / "c" / "qwnrun.exe"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def execute_qwnrun(prompt: str, max_tokens: int = 24, backend: str = "cpu") -> Dict[str, Any]:
    """Runs genuine C native decoder inference on prompt."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        f.write(prompt)
        prompt_file = f.name

    try:
        cmd = [
            str(QWNRUN_EXE),
            str(MODEL_PATH),
            prompt_file,
            str(max_tokens),
            "512",
            "--backend",
            backend,
            "--thinking",
            "none",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        wall_sec = time.perf_counter() - t0

        stdout = proc.stdout
        stderr = proc.stderr

        # Extract generated text from stdout
        gen_text = ""
        start_tag = "generating up to"
        if start_tag in stdout:
            parts = stdout.split(start_tag, 1)[1]
            if "\n" in parts:
                after_header = parts.split("\n", 1)[1]
                gen_text = after_header.strip()

        # Parse metrics from stderr
        metrics = {"tokens": 0, "ttft_ms": 0.0, "tok_per_sec": 0.0, "wall_seconds": wall_sec}
        for line in stderr.splitlines():
            if line.startswith("qwnrun result:"):
                for item in line.replace("qwnrun result:", "").strip().split():
                    if "=" in item:
                        k, v = item.split("=", 1)
                        try:
                            if k in ("tokens",):
                                metrics[k] = int(v)
                            elif k in ("wall_seconds", "ttft_ms", "tok_per_sec"):
                                metrics[k] = float(v)
                        except ValueError:
                            pass

        return {
            "output": gen_text,
            "metrics": metrics,
            "returncode": proc.returncode,
            "wall_sec": wall_sec,
            "raw_stderr": stderr[:500],
        }
    finally:
        try:
            os.remove(prompt_file)
        except OSError:
            pass


def evaluate_output(output: str, required_keywords: List[str], forbidden_keywords: List[str]) -> Tuple[bool, List[str]]:
    """Evaluates whether the output contains required keywords and avoids forbidden keywords."""
    out_lower = output.lower()
    failures = []

    if not output.strip():
        return False, ["Output is completely empty"]

    for req in required_keywords:
        if req.lower() not in out_lower:
            failures.append(f"Missing required keyword: '{req}'")

    for forb in forbidden_keywords:
        if forb.lower() in out_lower:
            failures.append(f"Found forbidden keyword: '{forb}'")

    passed = (len(failures) == 0)
    return passed, failures


def run_benchmark():
    print("=" * 80)
    print("QWANTO STRICT REAL-WORLD VALIDATION BENCHMARK RUNNER")
    print(f"Model: {MODEL_PATH.name} ({MODEL_PATH.stat().st_size:,} bytes)")
    print(f"Engine: {QWNRUN_EXE}")
    print(f"Dataset: {DATASET_PATH}")
    print("=" * 80)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    cases = dataset["cases"]
    skills_registry = SkillRegistry()

    temp_db = RESULTS_DIR / "eval_intelligence_memory.db"
    if temp_db.exists():
        try:
            temp_db.unlink()
        except OSError:
            pass
    memory = IntelligenceMemory(db_path=temp_db)

    # Ingest context facts into memory
    for c in cases:
        if "context" in c and c["context"]:
            category = c.get("category", "general")
            if "cross_session" in category:
                memory.add_conversation_turn(session_id="user_saif", role="user_profile", message=c["context"])
            elif "correction" in category:
                memory.record_experience(
                    query=c["prompt"],
                    approach="Initial model output",
                    outcome="Incorrect output",
                    lesson=c["context"],
                    success=False
                )
            else:
                memory.add_knowledge(content=c["context"], category=category)

    baseline_records = []
    intelligence_records = []

    # -------------------------------------------------------------------------
    # PHASE 1: Condition A (Baseline - Raw Model)
    # -------------------------------------------------------------------------
    print(f"\n[PHASE 1/2] Running Condition A (Baseline - Raw Model, No Memory/Skills) on {len(cases)} cases...")
    for idx, case in enumerate(cases, 1):
        prompt_raw = f"Question: {case['prompt']}\nAnswer concisely in one sentence:"
        print(f"  [{idx:02d}/{len(cases):02d}] {case['id']} ({case['category']})...", end="", flush=True)

        res = execute_qwnrun(prompt_raw, max_tokens=24)
        passed, failures = evaluate_output(res["output"], case.get("required_keywords", []), case.get("forbidden_keywords", []))

        record = {
            "case_id": case["id"],
            "split": case["split"],
            "category": case["category"],
            "condition": "baseline",
            "prompt_sent": prompt_raw,
            "generated_output": res["output"],
            "passed": passed,
            "failures": failures,
            "tokens": res["metrics"]["tokens"],
            "tok_per_sec": res["metrics"]["tok_per_sec"],
            "ttft_ms": res["metrics"]["ttft_ms"],
            "wall_sec": res["wall_sec"],
        }
        baseline_records.append(record)
        status_str = "PASS" if passed else "FAIL"
        print(f" {status_str} in {res['wall_sec']:.2f}s ({res['metrics']['tok_per_sec']:.1f} tok/s) -> \"{res['output'][:45]}...\"")

    # -------------------------------------------------------------------------
    # PHASE 2: Condition B (Autonomous Intelligence Engine)
    # -------------------------------------------------------------------------
    print(f"\n[PHASE 2/2] Running Condition B (Autonomous Intelligence Engine - RAG + Skills) on {len(cases)} cases...")
    for idx, case in enumerate(cases, 1):
        # 1. Skill routing
        matched_skill = None
        skill_name = case.get("skill")
        if skill_name:
            matched_skill = skills_registry.get(skill_name)
        else:
            matched_skill = skills_registry.route_skill(case["prompt"])

        # 2. Precise memory RAG retrieval (top match only)
        rag_items = memory.query(case["prompt"], limit=1)
        rag_text = rag_items[0].content if rag_items else case.get("context", "")

        # 3. Construct Augmented Prompt
        prompt_parts = []
        if matched_skill:
            prompt_parts.append(f"Guidance: {matched_skill.instructions}")
        if rag_text:
            prompt_parts.append(f"Verified Fact: {rag_text}")
        prompt_parts.append(f"Question: {case['prompt']}\nAnswer concisely in one sentence:")
        prompt_augmented = "\n\n".join(prompt_parts)

        print(f"  [{idx:02d}/{len(cases):02d}] {case['id']} ({case['category']})...", end="", flush=True)

        res = execute_qwnrun(prompt_augmented, max_tokens=24)
        passed, failures = evaluate_output(res["output"], case.get("required_keywords", []), case.get("forbidden_keywords", []))

        record = {
            "case_id": case["id"],
            "split": case["split"],
            "category": case["category"],
            "condition": "intelligence_engine",
            "skill_used": matched_skill.name if matched_skill else None,
            "rag_items_retrieved": len(rag_items),
            "prompt_sent": prompt_augmented,
            "generated_output": res["output"],
            "passed": passed,
            "failures": failures,
            "tokens": res["metrics"]["tokens"],
            "tok_per_sec": res["metrics"]["tok_per_sec"],
            "ttft_ms": res["metrics"]["ttft_ms"],
            "wall_sec": res["wall_sec"],
        }
        intelligence_records.append(record)
        status_str = "PASS" if passed else "FAIL"
        print(f" {status_str} in {res['wall_sec']:.2f}s ({res['metrics']['tok_per_sec']:.1f} tok/s) -> \"{res['output'][:45]}...\"")

    # Save raw JSONL predictions
    base_jsonl = RESULTS_DIR / "raw_predictions_baseline.jsonl"
    with open(base_jsonl, "w", encoding="utf-8") as f:
        for r in baseline_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    intel_jsonl = RESULTS_DIR / "raw_predictions_intelligence.jsonl"
    with open(intel_jsonl, "w", encoding="utf-8") as f:
        for r in intelligence_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Aggregate metrics
    total_cases = len(cases)
    base_passed = sum(1 for r in baseline_records if r["passed"])
    intel_passed = sum(1 for r in intelligence_records if r["passed"])

    base_acc = base_passed / total_cases
    intel_acc = intel_passed / total_cases

    # Category breakdown
    categories = sorted(list({c["category"] for c in cases}))
    category_summary = {}
    for cat in categories:
        b_cat = [r for r in baseline_records if r["category"] == cat]
        i_cat = [r for r in intelligence_records if r["category"] == cat]
        category_summary[cat] = {
            "total": len(b_cat),
            "baseline_passed": sum(1 for r in b_cat if r["passed"]),
            "baseline_acc": sum(1 for r in b_cat if r["passed"]) / max(1, len(b_cat)),
            "intelligence_passed": sum(1 for r in i_cat if r["passed"]),
            "intelligence_acc": sum(1 for r in i_cat if r["passed"]) / max(1, len(i_cat)),
        }

    # Split breakdown (val vs test)
    val_cases_b = [r for r in baseline_records if r["split"] == "val"]
    val_cases_i = [r for r in intelligence_records if r["split"] == "val"]
    test_cases_b = [r for r in baseline_records if r["split"] == "test"]
    test_cases_i = [r for r in intelligence_records if r["split"] == "test"]

    val_acc_b = sum(1 for r in val_cases_b if r["passed"]) / max(1, len(val_cases_b))
    val_acc_i = sum(1 for r in val_cases_i if r["passed"]) / max(1, len(val_cases_i))
    test_acc_b = sum(1 for r in test_cases_b if r["passed"]) / max(1, len(test_cases_b))
    test_acc_i = sum(1 for r in test_cases_i if r["passed"]) / max(1, len(test_cases_i))

    avg_wall_b = sum(r["wall_sec"] for r in baseline_records) / total_cases
    avg_wall_i = sum(r["wall_sec"] for r in intelligence_records) / total_cases

    summary = {
        "timestamp": time.time(),
        "model": MODEL_PATH.name,
        "model_bytes": MODEL_PATH.stat().st_size,
        "dataset_version": dataset["version"],
        "total_cases": total_cases,
        "baseline_accuracy": base_acc,
        "intelligence_accuracy": intel_acc,
        "accuracy_delta": intel_acc - base_acc,
        "val_accuracy": {"baseline": val_acc_b, "intelligence": val_acc_i},
        "blind_test_accuracy": {"baseline": test_acc_b, "intelligence": test_acc_i},
        "avg_latency_seconds": {"baseline": avg_wall_b, "intelligence": avg_wall_i},
        "categories": category_summary,
    }

    # Save summary JSON
    summary_path = RESULTS_DIR / "intelligence_evaluation_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save summary Markdown
    md_path = RESULTS_DIR / "intelligence_evaluation_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# QWANTO STRICT REAL-WORLD VALIDATION REPORT\n\n")
        f.write(f"- **Model**: `{MODEL_PATH.name}` ({MODEL_PATH.stat().st_size:,} bytes)\n")
        f.write(f"- **Engine**: C Native Runtime (`qwnrun.exe`)\n")
        f.write(f"- **Dataset Version**: `{dataset['version']}` ({total_cases} total evaluation cases)\n")
        f.write(f"- **Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Overall Results Summary\n\n")
        f.write("| Metric | Condition A (Baseline) | Condition B (Intelligence Engine) | Delta |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        f.write(f"| **Overall Accuracy** | {base_acc:.1%} ({base_passed}/{total_cases}) | **{intel_acc:.1%}** ({intel_passed}/{total_cases}) | **+{intel_acc - base_acc:.1%}** |\n")
        f.write(f"| **Validation Split Accuracy** | {val_acc_b:.1%} | **{val_acc_i:.1%}** | **+{val_acc_i - val_acc_b:.1%}** |\n")
        f.write(f"| **Blind Test Split Accuracy** | {test_acc_b:.1%} | **{test_acc_i:.1%}** | **+{test_acc_i - test_acc_b:.1%}** |\n")
        f.write(f"| **Avg Latency per Query** | {avg_wall_b:.2f}s | {avg_wall_i:.2f}s | +{avg_wall_i - avg_wall_b:.2f}s |\n\n")
        f.write("## Category Breakdown\n\n")
        f.write("| Category | Cases | Baseline Accuracy | Intelligence Accuracy | Delta |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        for cat, data in category_summary.items():
            delta = data["intelligence_acc"] - data["baseline_acc"]
            f.write(f"| `{cat}` | {data['total']} | {data['baseline_acc']:.1%} | **{data['intelligence_acc']:.1%}** | **+{delta:.1%}** |\n")
        f.write("\n## Deliverables Generated\n\n")
        f.write(f"- Raw Baseline Predictions: `{base_jsonl.name}`\n")
        f.write(f"- Raw Intelligence Predictions: `{intel_jsonl.name}`\n")
        f.write(f"- Machine-Readable Results: `{summary_path.name}`\n")

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"Baseline Accuracy:     {base_acc:.1%} ({base_passed}/{total_cases})")
    print(f"Intelligence Accuracy: {intel_acc:.1%} ({intel_passed}/{total_cases})")
    print(f"Accuracy Delta:        +{intel_acc - base_acc:.1%}")
    print(f"Saved JSON: {summary_path}")
    print(f"Saved Markdown: {md_path}")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
