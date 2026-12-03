# QWANTO STRICT REAL-WORLD VALIDATION REPORT

- **Model**: `1.5B_q4_0.qwn` (1,006,483,816 bytes)
- **Engine**: C Native Runtime (`qwnrun.exe`)
- **Dataset Version**: `1.0.0` (8 total evaluation cases)
- **Date**: 2026-11-09 15:16:02

## Overall Results Summary

| Metric | Condition A (Baseline) | Condition B (Intelligence Engine) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | 12.5% (1/8) | **12.5%** (1/8) | **+0.0%** |
| **Validation Split Accuracy** | 0.0% | **0.0%** | **+0.0%** |
| **Blind Test Split Accuracy** | 25.0% | **25.0%** | **+0.0%** |
| **Avg Latency per Query** | 27.69s | 56.18s | +28.49s |

## Category Breakdown

| Category | Cases | Baseline Accuracy | Intelligence Accuracy | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `arabic_reasoning` | 1 | 0.0% | **0.0%** | **+0.0%** |
| `cross_session_memory` | 1 | 100.0% | **100.0%** | **+0.0%** |
| `factual_rag` | 1 | 0.0% | **0.0%** | **+0.0%** |
| `hallucination_resistance` | 1 | 0.0% | **0.0%** | **+0.0%** |
| `math_reasoning` | 2 | 0.0% | **0.0%** | **+0.0%** |
| `skill_routing` | 1 | 0.0% | **0.0%** | **+0.0%** |
| `verified_correction` | 1 | 0.0% | **0.0%** | **+0.0%** |

## Deliverables Generated

- Raw Baseline Predictions: `raw_predictions_baseline.jsonl`
- Raw Intelligence Predictions: `raw_predictions_intelligence.jsonl`
- Machine-Readable Results: `intelligence_evaluation_results.json`
