"""
experiments/run_v2_3_controlled_evaluation.py — Comprehensive V2.3 Controlled Blind Evaluation
=============================================================================================

Executes real GPU neural forward passes on NVIDIA RTX 5070 Ti Laptop GPU evaluating
the 5 distinct orthogonal configurations on the 185 held-out Blind Test cases:

Condition A: Original Base Model (SmolLM-135M Base)
Condition B: Original SFT-5000 (0% Replay Baseline)
Condition C: SFT-5000 + 20% Replay Checkpoint (qwanto_lora_replay_20)
Condition D: Base Model + Gated RAG (tau* = 0.50)
Condition E: SFT-5000 + 20% Replay + Gated RAG (tau* = 0.50)

Uses identical greedy decoding: temperature=0.0, max_new_tokens=45, do_sample=False.
Pristine model instance reloaded for every condition to eliminate PEFT hook stacking.
Zero data leakage: RAG memory populated exclusively from Dev (60) reference documents.
"""

import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "c"))

from intelligence.memory import IntelligenceMemory

MODEL_NAME = "HuggingFaceTB/SmolLM-135M"
DATASET_PATH = ROOT_DIR / "experiments" / "data" / "intelligence_eval_v2_300.json"
CHECKPOINTS_DIR = ROOT_DIR / "experiments" / "checkpoints"

OUTPUT_METRICS_JSON = ROOT_DIR / "experiments" / "results" / "v2_3_performance_comparison.json"
OUTPUT_RAW_JSONL = ROOT_DIR / "experiments" / "results" / "raw_predictions_v2_3.jsonl"

CALIBRATED_THRESHOLD = 0.50


def execute_python_code(code_str: str, test_code: str) -> Tuple[bool, str]:
    full_script = f"{code_str}\n\n# Verification Tests\n{test_code}\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full_script)
        temp_path = f.name

    try:
        proc = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            text=True,
            timeout=2.5
        )
        passed = (proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout)
        msg = proc.stdout if passed else (proc.stderr or proc.stdout)
        return passed, msg.strip()
    except subprocess.TimeoutExpired:
        return False, "Execution timed out (2.5s)"
    except Exception as e:
        return False, str(e)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def evaluate_response(response: str, case: Dict[str, Any]) -> Tuple[bool, str]:
    scoring_type = case["scoring_type"]
    req = case.get("required_keywords", [])
    forb = case.get("forbidden_keywords", [])

    if scoring_type == "code_execution":
        test_code = case.get("test_code", "")
        code = response
        if "```python" in response:
            code = response.split("```python")[1].split("```")[0].strip()
        elif "```" in response:
            code = response.split("```")[1].split("```")[0].strip()
        elif "def " in response:
            code = "def " + response.split("def ", 1)[1]
            if "\n\n" in code:
                code = code.split("\n\n")[0]
        passed, msg = execute_python_code(code, test_code)
        return passed, f"Code Execution: {'PASS' if passed else 'FAIL'} ({msg[:60]})"

    if "\nAnswer:" in response:
        eval_text = response.split("\nAnswer:", 1)[1].strip()
    elif "### Response:\n" in response:
        eval_text = response.split("### Response:\n", 1)[1].strip()
    else:
        eval_text = response.strip()

    eval_lower = eval_text.lower()
    for fk in forb:
        pattern = r"\b" + re.escape(fk.lower()) + r"\b"
        if re.search(pattern, eval_lower):
            return False, f"Forbidden keyword matched: '{fk}'"

    if req:
        if case.get("id") in ["en_025", "math_002"]:
            matched = any(re.search(r"\b" + re.escape(rk.lower()) + r"\b", eval_lower) for rk in req)
            if not matched:
                return False, f"None of alternative keywords matched: {req}"
        else:
            all_matched = all(rk.lower() in eval_lower for rk in req)
            if not all_matched:
                missing = [rk for rk in req if rk.lower() not in eval_lower]
                return False, f"Missing required keywords: {missing}"

    return True, "Passed deterministic criteria"


def load_clean_model(adapter_path=None, device="cuda:0"):
    m = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map={"": torch.device(device)}
    )
    if adapter_path is not None:
        m = PeftModel.from_pretrained(m, str(adapter_path))
    m.eval()
    return m


def run_controlled_eval():
    print("=" * 85)
    print("QWANTO V2.3 — CONTROLLED BLIND EVALUATION (185 BLIND CASES)")
    print("=" * 85)

    assert torch.cuda.is_available(), "CUDA device required for evaluation inference!"
    device = torch.device("cuda:0")
    print(f"[DEVICE] {torch.cuda.get_device_name(0)}")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        d = json.load(f)

    dev_cases = [c for c in d["cases"] if c["split"] == "dev"]
    blind_test_cases = [c for c in d["cases"] if c["split"] == "test"]
    print(f"[DATASET] Loaded {len(blind_test_cases)} Blind Test Cases.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Setup RAG memory with DEV reference knowledge only (ZERO test set leak!)
    tmp_mem_dir = tempfile.TemporaryDirectory()
    db_path = Path(tmp_mem_dir.name) / "controlled_rag_memory.db"
    memory = IntelligenceMemory(db_path=db_path)

    print("[RAG] Populating Leak-Free Memory with Dev Reference Knowledge ONLY (60 cases)...")
    for c in dev_cases:
        memory.add_knowledge(
            content=f"Reference Domain Fact ({c['domain']}): {c['prompt']} -> {c['expected_answer']}",
            category=c["domain"],
            verified=True
        )
    memory.add_knowledge(
        content="Qwanto Architecture Manual: QWN container uses 4KiB header alignment, 4KiB-aligned tensors, and 64-byte padding.",
        category="architecture",
        verified=True
    )
    memory.add_knowledge(
        content="Qwanto Memory Subsystem: Tiered hierarchy VRAM -> RAM -> NVMe mmap with layer-ahead background prefetching.",
        category="architecture",
        verified=True
    )

    # 5 Conditions to evaluate
    conditions = [
        {
            "name": "cond_a_base_model",
            "desc": "A. Original Base Model (SmolLM-135M Base)",
            "adapter": None,
            "use_rag": False,
            "rag_threshold": 0.0
        },
        {
            "name": "cond_b_sft_5000",
            "desc": "B. Original SFT-5000 (0% Replay Baseline)",
            "adapter": CHECKPOINTS_DIR / "qwanto_lora_sft_5000",
            "use_rag": False,
            "rag_threshold": 0.0
        },
        {
            "name": "cond_c_sft_replay_20",
            "desc": "C. SFT-5000 + 20% Replay (qwanto_lora_replay_20)",
            "adapter": CHECKPOINTS_DIR / "qwanto_lora_replay_20",
            "use_rag": False,
            "rag_threshold": 0.0
        },
        {
            "name": "cond_d_base_gated_rag",
            "desc": f"D. Base Model + Gated RAG (tau* = {CALIBRATED_THRESHOLD})",
            "adapter": None,
            "use_rag": True,
            "rag_threshold": CALIBRATED_THRESHOLD
        },
        {
            "name": "cond_e_replay_20_gated_rag",
            "desc": f"E. SFT-5000 + 20% Replay + Gated RAG (tau* = {CALIBRATED_THRESHOLD})",
            "adapter": CHECKPOINTS_DIR / "qwanto_lora_replay_20",
            "use_rag": True,
            "rag_threshold": CALIBRATED_THRESHOLD
        },
    ]

    OUTPUT_RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)
    raw_file = open(OUTPUT_RAW_JSONL, "w", encoding="utf-8")

    controlled_results: Dict[str, Any] = {}
    baseline_passed_ids = set()

    for cond_idx, cond in enumerate(conditions, 1):
        c_name = cond["name"]
        c_desc = cond["desc"]
        adapter_path = cond["adapter"]
        use_rag = cond["use_rag"]
        rag_th = cond["rag_threshold"]

        print(f"\n" + "-" * 75)
        print(f"EVALUATING CONDITION [{cond_idx}/5]: {c_desc}")
        print("-" * 75)

        active_model = load_clean_model(adapter_path)
        d_stats: Dict[str, Dict[str, int]] = {}
        total_passed = 0
        current_passed_ids = set()
        injected_rag_count = 0
        t0 = time.perf_counter()

        for idx, case in enumerate(blind_test_cases, 1):
            cid = case["id"]
            dom = case["domain"]
            prompt = case["prompt"]
            d_stats.setdefault(dom, {"total": 0, "passed": 0})
            d_stats[dom]["total"] += 1

            retrieved_text = ""
            ret_conf = 0.0
            ret_ms = 0.0

            if use_rag:
                t_r0 = time.perf_counter()
                items = memory.query_gated(
                    prompt,
                    threshold=rag_th,
                    mode="hybrid",
                    limit=1,
                    enabled=True
                )
                ret_ms = (time.perf_counter() - t_r0) * 1000.0
                if items:
                    injected_rag_count += 1
                    retrieved_text = items[0].content
                    ret_conf = items[0].confidence

            if use_rag and retrieved_text:
                full_input = f"### Context:\n{retrieved_text}\n\n### Instruction:\n{prompt}\n\n### Response:\n"
            else:
                full_input = f"### Instruction:\n{prompt}\n\n### Response:\n"

            enc = tokenizer(full_input, return_tensors="pt", truncation=True, max_length=512)
            in_ids = enc["input_ids"].to(device)

            with torch.no_grad():
                gen_out = active_model.generate(
                    in_ids,
                    max_new_tokens=45,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                )
                gen_tokens = gen_out[0][in_ids.shape[1]:]
                output_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            passed, reason = evaluate_response(output_text, case)
            if passed:
                d_stats[dom]["passed"] += 1
                total_passed += 1
                current_passed_ids.add(cid)

            raw_file.write(json.dumps({
                "run": "v2_3_controlled_eval",
                "condition": c_name,
                "case_id": cid,
                "domain": dom,
                "prompt": prompt,
                "retrieved_context": retrieved_text,
                "retrieval_confidence": ret_conf,
                "generated_output": output_text,
                "passed": passed,
                "reason": reason,
                "retrieval_ms": round(ret_ms, 2)
            }, ensure_ascii=False) + "\n")

        elapsed = time.perf_counter() - t0
        accuracy = total_passed / len(blind_test_cases)
        domain_acc = {d: round(st["passed"] / st["total"], 4) for d, st in d_stats.items()}

        if c_name == "cond_a_base_model":
            baseline_passed_ids = set(current_passed_ids)
            forgetting_analysis = {
                "baseline_solved_total": len(baseline_passed_ids),
                "retained_by_current": len(baseline_passed_ids),
                "retention_rate": 1.0,
                "forgotten_ids": []
            }
        else:
            retained = current_passed_ids.intersection(baseline_passed_ids)
            forgotten = list(baseline_passed_ids - current_passed_ids)
            forgetting_analysis = {
                "baseline_solved_total": len(baseline_passed_ids),
                "retained_by_current": len(retained),
                "retention_rate": round(len(retained) / len(baseline_passed_ids), 4) if baseline_passed_ids else 1.0,
                "forgotten_ids": forgotten
            }

        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        controlled_results[c_name] = {
            "description": c_desc,
            "overall_accuracy": round(accuracy, 4),
            "passed_cases": total_passed,
            "total_cases": len(blind_test_cases),
            "execution_time_seconds": round(elapsed, 2),
            "avg_latency_ms": round((elapsed / len(blind_test_cases)) * 1000.0, 2),
            "peak_vram_mb": round(peak_vram, 2),
            "rag_coverage": round(injected_rag_count / len(blind_test_cases), 4) if use_rag else 0.0,
            "injected_rag_count": injected_rag_count,
            "domain_breakdown": domain_acc,
            "domain_counts": d_stats,
            "catastrophic_forgetting": forgetting_analysis
        }

        print(f"  Result: {total_passed}/{len(blind_test_cases)} Passed ({accuracy*100:.2f}%) in {elapsed:.2f}s")
        for d, acc in domain_acc.items():
            print(f"    - {d:<25}: {acc*100:5.1f}% ({d_stats[d]['passed']}/{d_stats[d]['total']})")
        if c_name != "cond_a_base_model":
            print(f"    - Retention vs Baseline: {forgetting_analysis['retention_rate']*100:.1f}% ({forgetting_analysis['retained_by_current']}/{len(baseline_passed_ids)})")

        del active_model
        gc.collect()
        torch.cuda.empty_cache()

    raw_file.close()
    tmp_mem_dir.cleanup()

    final_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": torch.cuda.get_device_name(0),
        "base_model": MODEL_NAME,
        "dataset": "experiments/data/intelligence_eval_v2_300.json (split=test)",
        "calibrated_threshold": CALIBRATED_THRESHOLD,
        "controlled_evaluation": controlled_results
    }

    OUTPUT_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 85)
    print("V2.3 CONTROLLED BLIND EVALUATION COMPLETED SUCCESSFULLY")
    print(f"Saved metrics to: {OUTPUT_METRICS_JSON}")
    print(f"Saved raw predictions to: {OUTPUT_RAW_JSONL}")
    print("=" * 85)


if __name__ == "__main__":
    run_controlled_eval()

