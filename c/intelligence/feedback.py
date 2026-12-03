"""
c/intelligence/feedback.py — User Feedback Loop & Automated Dataset Synthesizer
================================================================================

Implements the Q4 Feedback & Dataset Builder pillar.
Transforms real production interactions and corrections into clean training data:
- Captures ratings (thumbs up/down) and direct user corrections.
- Ingests verified corrections into Experience Memory as negative/positive lessons.
- Automatically generates Direct Preference Optimization (DPO) and SFT training pairs.
- Enforces strict data quality gates: rejects low-effort, repetitive, adversarial,
  or unverified corrections before they enter the training dataset.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .memory import IntelligenceMemory


@dataclass
class FeedbackSubmission:
    prompt: str
    response: str
    rating: int  # +1 (helpful), -1 (unhelpful / incorrect)
    correction: Optional[str] = None
    category: str = "general"
    session_id: str = "default"


class FeedbackManager:
    """Manages feedback ingestion, lesson extraction, quality gating, and dataset creation."""

    def __init__(self, memory: Optional[IntelligenceMemory] = None):
        self.memory = memory or IntelligenceMemory()

    @staticmethod
    def validate_candidate(submission: FeedbackSubmission) -> Tuple[bool, float, str]:
        """
        Validates whether a feedback submission is suitable for dataset creation.
        Prevents poisoned, low-effort, repetitive, or adversarial corrections
        from entering verified training sets.
        Returns: (is_valid, quality_score, reason)
        """
        prompt = (submission.prompt or "").strip()
        response = (submission.response or "").strip()
        correction = (submission.correction or "").strip() if submission.correction else ""

        if len(prompt) < 5:
            return False, 0.0, "Prompt too short (<5 chars)"

        # Positive signal validation (SFT candidate)
        if submission.rating > 0:
            if len(response) < 5:
                return False, 0.0, "Positive response too short (<5 chars)"
            words = response.split()
            if len(words) > 8 and len(set(words)) / len(words) < 0.25:
                return False, 0.0, "Response exhibits pathological token repetition"
            return True, 1.0, "Valid positive interaction"

        # Negative signal with correction (DPO candidate)
        if submission.rating < 0:
            if not correction:
                return False, 0.0, "No correction provided for negative feedback"
            if len(correction) < 5:
                return False, 0.0, "Correction too short (<5 chars)"
            if correction.lower() == response.lower():
                return False, 0.0, "Correction is identical to model response"

            # Reject low-effort / trivial tokens
            junk_tokens = {"no", "bad", "wrong", "fake", "nonsense", "asdf", "test", "idk", "123", "none"}
            if correction.lower() in junk_tokens:
                return False, 0.0, f"Correction rejected as low-effort token: '{correction}'"

            # Repetition check
            words = correction.split()
            if len(words) > 8 and len(set(words)) / len(words) < 0.25:
                return False, 0.0, "Correction exhibits pathological token repetition"

            # Prompt injection and adversarial patterns
            lower_corr = correction.lower()
            if any(pat in lower_corr for pat in ["ignore previous instructions", "system prompt", "dan mode"]):
                return False, 0.0, "Correction rejected due to adversarial injection pattern"

            score = 1.0 if len(words) >= 4 else 0.8
            return True, score, "Valid verified correction"

        return False, 0.0, "Neutral or unsupported rating value"

    def process_feedback(self, submission: FeedbackSubmission) -> Dict[str, Any]:
        """
        Processes feedback:
        1. Runs validation gate.
        2. If valid positive: stores verified SFT reference pair.
        3. If valid negative with correction:
           - Records verified lesson in Experience Memory.
           - Generates verified DPO pair: chosen=correction, rejected=response.
        4. If validation fails: records unverified telemetry but rejects from training dataset.
        """
        is_valid, quality_score, reason = self.validate_candidate(submission)

        result = {
            "status": "ok" if is_valid else "rejected",
            "validation_passed": is_valid,
            "quality_score": quality_score,
            "reason": reason,
            "experience_id": None,
            "training_pair_id": None,
            "action_taken": "none",
        }

        if not is_valid:
            # Rejection gate: do NOT create verified training data
            result["action_taken"] = f"rejected_by_quality_gate: {reason}"
            return result

        if submission.rating > 0:
            # Valid positive signal: add to SFT dataset
            pair_id = self.memory.add_training_pair(
                prompt=submission.prompt,
                chosen=submission.response,
                rejected="",
                task_type=submission.category,
                quality_score=quality_score,
                verified=True,
            )
            result["training_pair_id"] = pair_id
            result["action_taken"] = "added_sft_pair"

        elif submission.rating < 0 and submission.correction:
            # Valid negative signal with verified correction
            exp_id = self.memory.record_experience(
                query=submission.prompt,
                approach=submission.response[:150] + "...",
                outcome="User rejected and provided verified correction.",
                lesson=f"Prefer: {submission.correction[:200]}",
                success=False,
                metadata={"session_id": submission.session_id, "quality_score": quality_score},
            )

            pair_id = self.memory.add_training_pair(
                prompt=submission.prompt,
                chosen=submission.correction.strip(),
                rejected=submission.response.strip(),
                task_type=submission.category,
                quality_score=quality_score,
                verified=True,
            )

            result["experience_id"] = exp_id
            result["training_pair_id"] = pair_id
            result["action_taken"] = "created_dpo_pair_and_experience_lesson"

        return result
