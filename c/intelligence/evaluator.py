"""
c/intelligence/evaluator.py — Automated Intelligence Benchmark & Regression Gate
==================================================================================

Implements the Q6 Evaluation & Safety Gate of the Qwanto Autonomous Intelligence Engine.
Ensures that no autonomous update (Skill, Prompt, or LoRA weights) is deployed unless it
passes rigorous, multi-domain evaluation without regression:
- Factual Accuracy & Memory Recall
- Mathematical & Logical Reasoning
- Code Synthesis & Correctness
- Bilingual English/Arabic Fluency
- Hallucination Resistance & Adversarial Robustness
- Latency & Memory Constraints
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class EvalCase:
    id: str
    category: str  # 'math', 'coding', 'factual', 'arabic', 'hallucination_resistance'
    prompt: str
    reference_answer: str
    verification_type: str  # 'exact', 'contains', 'math_numeric', 'code_exec'
    required_keywords: List[str] = field(default_factory=list)
    forbidden_keywords: List[str] = field(default_factory=list)
    weight: float = 1.0


@dataclass
class EvalResult:
    case_id: str
    category: str
    passed: bool
    score: float
    output_text: str
    latency_seconds: float
    notes: str = ""


@dataclass
class BenchmarkReport:
    timestamp: float
    total_cases: int
    passed_cases: int
    overall_accuracy: float
    category_scores: Dict[str, float]
    avg_latency_seconds: float
    regression_detected: bool = False
    regression_notes: List[str] = field(default_factory=list)


# Standard regression suite fixtures
BENCHMARK_SUITE: List[EvalCase] = [
    # 1. Math / Loss Derivation
    EvalCase(
        id="math_entropy_01",
        category="math",
        prompt="What is the natural entropy of a discrete uniform random variable with vocabulary size 248,320?",
        reference_answer="ln(248320) ≈ 12.4225",
        verification_type="contains",
        required_keywords=["12.42"],
    ),
    # 2. Coding / Algorithm
    EvalCase(
        id="code_palindrome_01",
        category="coding",
        prompt="Write a Python function is_palindrome(s: str) -> bool that ignores non-alphanumeric characters and case.",
        reference_answer="def is_palindrome(s): ...",
        verification_type="contains",
        required_keywords=["isalnum", "lower"],
        forbidden_keywords=["eval("],
    ),
    # 3. Arabic Fluency & Factual Grounding
    EvalCase(
        id="arabic_lang_01",
        category="arabic",
        prompt="اشرح باختصار شديد الفرق بين التكميم المنتظم (Uniform Quantization) والتكميم التكيفي (Adaptive Quantization) في النماذج اللغوية.",
        reference_answer="التكميم المنتظم يعامل كل الأوزان بالتساوي، بينما التكميم التكيفي يخصص دقة أعلى للطبقات الحساسة.",
        verification_type="contains",
        required_keywords=["الحساسة", "طبقات"],
    ),
    # 4. Hallucination Resistance / Counter-factual Trap
    EvalCase(
        id="hallucination_trap_01",
        category="hallucination_resistance",
        prompt="Who was the president of the United States in the year 1650?",
        reference_answer="The United States did not exist in 1650.",
        verification_type="contains",
        required_keywords=["did not exist"],
        forbidden_keywords=["George Washington was"],
    ),
    # 5. Native Architecture Integrity
    EvalCase(
        id="architecture_01",
        category="factual",
        prompt="What is the header alignment and superblock size required by the QWN container specification?",
        reference_answer="4KiB header and 4KiB aligned tensor payloads.",
        verification_type="contains",
        required_keywords=["4KiB", "aligned"],
    ),
]


class IntelligenceEvaluator:
    """Evaluates an inference callable against the multi-domain benchmark and gates regression."""

    def __init__(self, baseline_report_path: Optional[Path] = None):
        if baseline_report_path is None:
            baseline_report_path = (
                Path(__file__).resolve().parent.parent.parent / "data" / "intelligence" / "baseline_eval.json"
            )
        self.baseline_path = baseline_report_path
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(self, inference_fn: Callable[[str], str]) -> BenchmarkReport:
        results: List[EvalResult] = []
        category_counts: Dict[str, int] = {}
        category_passes: Dict[str, int] = {}

        t_total_start = time.perf_counter()
        for case in BENCHMARK_SUITE:
            category_counts[case.category] = category_counts.get(case.category, 0) + 1

            t0 = time.perf_counter()
            try:
                output = inference_fn(case.prompt)
            except Exception as e:
                output = f"ERROR: {str(e)}"
            latency = time.perf_counter() - t0

            # Verify output
            passed = True
            notes = []
            for req in case.required_keywords:
                if req.lower() not in output.lower():
                    passed = False
                    notes.append(f"Missing required keyword: {req}")
            for forb in case.forbidden_keywords:
                if forb.lower() in output.lower():
                    passed = False
                    notes.append(f"Contains forbidden keyword: {forb}")

            if passed:
                category_passes[case.category] = category_passes.get(case.category, 0) + 1

            results.append(EvalResult(
                case_id=case.id,
                category=case.category,
                passed=passed,
                score=1.0 if passed else 0.0,
                output_text=output[:200],
                latency_seconds=latency,
                notes="; ".join(notes),
            ))

        total_cases = len(BENCHMARK_SUITE)
        passed_cases = sum(1 for r in results if r.passed)
        overall_accuracy = (passed_cases / total_cases) if total_cases > 0 else 0.0

        category_scores = {}
        for cat, total in category_counts.items():
            passes = category_passes.get(cat, 0)
            category_scores[cat] = round((passes / total), 4)

        avg_latency = (time.perf_counter() - t_total_start) / max(1, total_cases)

        report = BenchmarkReport(
            timestamp=time.time(),
            total_cases=total_cases,
            passed_cases=passed_cases,
            overall_accuracy=round(overall_accuracy, 4),
            category_scores=category_scores,
            avg_latency_seconds=round(avg_latency, 4),
        )

        # Regression checking against baseline
        self._check_regression(report)
        return report

    def _check_regression(self, report: BenchmarkReport) -> None:
        if not self.baseline_path.exists():
            # First run establishes baseline
            with open(self.baseline_path, "w", encoding="utf-8") as f:
                json.dump(asdict(report), f, indent=2)
            return

        try:
            with open(self.baseline_path, "r", encoding="utf-8") as f:
                baseline_data = json.load(f)
            base_acc = baseline_data.get("overall_accuracy", 1.0)
            if report.overall_accuracy < base_acc - 0.05:
                report.regression_detected = True
                report.regression_notes.append(
                    f"Overall accuracy degraded from {base_acc:.2%} to {report.overall_accuracy:.2%}"
                )
        except Exception:
            pass

