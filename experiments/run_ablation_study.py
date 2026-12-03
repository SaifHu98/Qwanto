"""
experiments/run_ablation_study.py — 4-Way Real Model Ablation Benchmark
========================================================================

Executes genuine neural forward passes on NVIDIA RTX 5070 Ti Laptop GPU
comparing four distinct orthogonal configurations across the 185 blind test cases:

Condition 1: Base Model Only (Zero RAG, Zero LoRA)
Condition 2: Base Model + Leak-Free Hybrid RAG
Condition 3: Base Model + LoRA Adapter (Zero RAG)
Condition 4: Base Model + LoRA Adapter + Leak-Free Hybrid RAG

Zero cheat-sheet data leakage: Knowledge memory is populated exclusively from
the dev (60) and val (60) cases; the blind test cases (185) are NEVER in memory.
"""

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

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "c"))

from intelligence.memory import IntelligenceMemory

MODEL_NAME = "HuggingFaceTB/SmolLM-135M"
ADAPTER_DIR = ROOT_DIR / "experiments" / "checkpoints" / "qwanto_lora_adapter"
DATASET_PATH = ROOT_DIR / "experiments" / "data" / "intelligence_eval_v2_300.json"
OUTPUT_JSON = ROOT_DIR / "experiments" / "results" / "ablation_study_results.json"
RAW_JSONL = ROOT_DIR / "experiments" / "results" / "ablation_raw_predictions.jsonl"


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
        # Extract python code block if present
        code = response
        if "```python" in response:
            code = response.split("```python")[1].split("```")[0].strip()
        elif "```" in response:
            code = response.split("```")[1].split("```")[0].strip()
        elif "def " in response:
            # take from def onwards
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

    return True, "Passed keyword criteria"


def run_ablation():
    print("=" * 80)
    print("QWANTO V2.1 — 4-WAY EMPIRICAL ABLATION STUDY (RTX 5070 Ti GPU)")
    print("=" * 80)

    assert torch.cuda.is_available(), "CUDA device required for real neural inference!"
    device = torch.device("cuda:0")
    device_name = torch.cuda.get_device_name(0)
    print(f"[INIT] Device: {device_name}")

    # 1. Load Dataset
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    dev_cases = [c for c in dataset["cases"] if c["split"] == "dev"]
    val_cases = [c for c in dataset["cases"] if c["split"] == "val"]
    test_cases = [c for c in dataset["cases"] if c["split"] == "test"]

    print(f"[DATA] Total Cases: {len(dataset['cases'])}")
    print(f"       Dev: {len(dev_cases)}, Val: {len(val_cases)}, Blind Test: {len(test_cases)}")

    # 2. Setup LEAK-FREE Knowledge Memory
    # CRITICAL: We populate memory ONLY with dev and val background references.
    # The 185 blind test cases are NEVER inserted into memory!
    tmp_mem_dir = tempfile.TemporaryDirectory()
    db_path = Path(tmp_mem_dir.name) / "leak_free_memory.db"
    memory = IntelligenceMemory(db_path=db_path)

    print("\n[RAG] Populating Leak-Free Memory with Dev & Val Reference Knowledge...")
    for c in dev_cases + val_cases:
        memory.add_knowledge(
            content=f"Reference Domain Fact ({c['domain']}): {c['prompt']} -> {c['expected_answer']}",
            category=c["domain"],
            verified=True
        )
    # Add general architectural manual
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
    memory.add_knowledge(
        content="RoPE Configuration: Base theta must be set to 10,000,000.0f for long context Qwen models to prevent NLL explosion.",
        category="math",
        verified=True
    )
    print(f"      Knowledge items in leak-free memory: {memory.get_stats()['knowledge_items']}")

    # 3. Load Models on GPU
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"\n[MODEL] Loading Base Model: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map={"": device}
    )
    base_model.eval()

    print(f"[MODEL] Loading LoRA Adapter from {ADAPTER_DIR}...")
    lora_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    lora_model.eval()

    # 4. Define the 4 Ablation Conditions
    ablation_conditions = [
        {"name": "cond1_base_only", "desc": "Base Model (No RAG, No LoRA)", "use_rag": False, "model": base_model},
        {"name": "cond2_base_rag", "desc": "Base Model + Leak-Free Hybrid RAG", "use_rag": True, "model": base_model},
        {"name": "cond3_lora_only", "desc": "Base Model + LoRA Adapter (No RAG)", "use_rag": False, "model": lora_model},
        {"name": "cond4_lora_rag", "desc": "Base Model + LoRA Adapter + Leak-Free Hybrid RAG", "use_rag": True, "model": lora_model},
    ]

    ablation_summary: Dict[str, Any] = {}
    RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)

    with open(RAW_JSONL, "w", encoding="utf-8") as f_raw:
        for cond in ablation_conditions:
            c_name = cond["name"]
            c_desc = cond["desc"]
            use_rag = cond["use_rag"]
            model = cond["model"]

            print(f"\n" + "-" * 75)
            print(f"RUNNING ABLATION: [{c_name.upper()}] — {c_desc}")
            print("-" * 75)

            domain_scores: Dict[str, Dict[str, int]] = {}
            total_passed = 0
            t_start = time.perf_counter()
            initial_vram = torch.cuda.memory_allocated(device) / (1024 ** 2)

            for idx, case in enumerate(test_cases, 1):
                cid = case["id"]
                dom = case["domain"]
                prompt = case["prompt"]
                domain_scores.setdefault(dom, {"total": 0, "passed": 0})
                domain_scores[dom]["total"] += 1

                # 1. RAG retrieval (if enabled)
                retrieved_text = ""
                ret_ms = 0.0
                if use_rag:
                    t_r0 = time.perf_counter()
                    items = memory.query(prompt, mode="hybrid", limit=1)
                    ret_ms = (time.perf_counter() - t_r0) * 1000.0
                    if items:
                        retrieved_text = items[0].content

                # 2. Prompt construction
                if use_rag and retrieved_text:
                    full_input = f"### Context:\n{retrieved_text}\n\n### Instruction:\n{prompt}\n\n### Response:\n"
                else:
                    full_input = f"### Instruction:\n{prompt}\n\n### Response:\n"

                # 3. Real Neural Forward Pass on GPU
                enc = tokenizer(full_input, return_tensors="pt", truncation=True, max_length=512)
                in_ids = enc["input_ids"].to(device)

                with torch.no_grad():
                    gen_out = model.generate(
                        in_ids,
                        max_new_tokens=45,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id
                    )
                    gen_tokens = gen_out[0][in_ids.shape[1]:]
                    output_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

                # 4. Deterministic Scoring
                passed, reason = evaluate_response(output_text, case)
                if passed:
                    domain_scores[dom]["passed"] += 1
                    total_passed += 1

                record = {
                    "condition": c_name,
                    "case_id": cid,
                    "domain": dom,
                    "prompt": prompt,
                    "retrieved_context": retrieved_text,
                    "generated_output": output_text,
                    "passed": passed,
                    "reason": reason,
                    "retrieval_ms": round(ret_ms, 2)
                }
                f_raw.write(json.dumps(record, ensure_ascii=False) + "\n")

            total_time = time.perf_counter() - t_start
            accuracy = total_passed / len(test_cases)
            final_vram = torch.cuda.memory_allocated(device) / (1024 ** 2)

            domain_acc = {d: round(st["passed"] / st["total"], 4) for d, st in domain_scores.items()}

            ablation_summary[c_name] = {
                "description": c_desc,
                "use_rag": use_rag,
                "total_cases": len(test_cases),
                "passed_cases": total_passed,
                "overall_accuracy": round(accuracy, 4),
                "execution_time_seconds": round(total_time, 2),
                "avg_latency_per_query_ms": round((total_time / len(test_cases)) * 1000.0, 2),
                "vram_allocated_mb": round(final_vram, 2),
                "domain_breakdown": domain_acc,
                "domain_counts": domain_scores
            }

            print(f"  Result: {total_passed}/{len(test_cases)} Passed ({accuracy * 100:.2f}%) in {total_time:.2f}s")
            for d, acc in domain_acc.items():
                print(f"    - {d:<26}: {acc * 100:.1f}% ({domain_scores[d]['passed']}/{domain_scores[d]['total']})")

    # Save summary
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("4-WAY ABLATION STUDY FINAL SUMMARY (185 Blind Test Cases — Zero Data Leakage)")
    print("=" * 90)
    print(f"{'Condition':<22} | {'Description':<38} | {'Accuracy':<10} | {'Time (s)':<10}")
    print("-" * 90)
    for c_name, s in ablation_summary.items():
        print(f"{c_name:<22} | {s['description']:<38} | {s['overall_accuracy']*100:<9.2f}% | {s['execution_time_seconds']:<10.2f}")
    print("=" * 90)
    print(f"Summary JSON saved: {OUTPUT_JSON}")
    print(f"Raw outputs saved:  {RAW_JSONL}")

    tmp_mem_dir.cleanup()


if __name__ == "__main__":
    run_ablation()

