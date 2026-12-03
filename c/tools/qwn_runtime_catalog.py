"""Machine-readable architecture capability catalog.

This is deliberately separate from :mod:`qwn_arch_registry`: the registry
answers *what is this checkpoint?*, while the catalog answers *what has
actually been executed and verified?*.  Registration never upgrades an entry
to ``CERTIFIED``; that status requires a real container, an independent
reference and a metrics artifact.

Usage:
    python c/tools/qwn_runtime_catalog.py [--json]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

CERTIFIED = "CERTIFIED"
VERIFIED_COMPONENT = "VERIFIED_COMPONENT"
NOT_CERTIFIED = "NOT_CERTIFIED"
BLOCKED = "BLOCKED"
UNSUPPORTED = "UNSUPPORTED"
STATUSES = {CERTIFIED, VERIFIED_COMPONENT, NOT_CERTIFIED, BLOCKED, UNSUPPORTED}


@dataclass(frozen=True)
class CheckpointEvidence:
    name: str
    artifact: str
    artifact_sha256: str
    source: str
    source_sha256: str
    reference: str
    metrics: str
    top1: str
    greedy: str
    notes: str = ""


@dataclass(frozen=True)
class RuntimeCapability:
    key: str
    family: str
    status: str
    config_parser: str
    tensor_mapping: str
    execution_path: str
    attention: Tuple[str, ...]
    mlp: str
    state: str
    backends: Tuple[Tuple[str, str], ...]
    quantization: Tuple[Tuple[str, str], ...]
    checkpoints: Tuple[CheckpointEvidence, ...] = field(default_factory=tuple)
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"{self.key}: unknown status {self.status!r}")
        if self.status == CERTIFIED:
            if self.execution_path == "none":
                raise ValueError(f"{self.key}: CERTIFIED without an execution path")
            if not self.checkpoints:
                raise ValueError(f"{self.key}: CERTIFIED without a checkpoint")
            for checkpoint in self.checkpoints:
                if not (checkpoint.reference and checkpoint.metrics):
                    raise ValueError(
                        f"{self.key}: CERTIFIED without reference/metrics")
        for backend, claim in self.backends:
            if backend not in {"cpu", "cuda", "vulkan", "metal"}:
                raise ValueError(f"{self.key}: unknown backend {backend!r}")
            if claim.startswith("certified") and self.status != CERTIFIED:
                raise ValueError(
                    f"{self.key}: backend claim on a non-certified entry")

    def to_dict(self) -> dict:
        return asdict(self)


def catalog() -> Tuple[RuntimeCapability, ...]:
    return (
        RuntimeCapability(
            key="dense_llama_layout",
            family="dense",
            status=CERTIFIED,
            config_parser="c/tools/qwn_hf_generic.py:_base_config",
            tensor_mapping="c/tools/qwn_hf_generic.py:DENSE_LAYER_MAP",
            execution_path="c/qwanto_decode.c dense attention + SwiGLU",
            attention=("MHA", "GQA"),
            mlp="SwiGLU",
            state="paged_kv",
            backends=(("cpu", "certified q8_0 logits/greedy"),
                      ("cuda", "certified on the dense path (Qwen2.5 evidence)")),
            quantization=(("q8_0", "certified"),
                          ("q4_0", "conversion supported; not reference-verified"),
                          ("kv_fp16", "certified")),
            checkpoints=(
                CheckpointEvidence(
                    name="SmolLM2-135M-Instruct (LlamaForCausalLM)",
                    artifact="experiments/results/smollm2_135m_q8_0.qwn",
                    artifact_sha256="e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6",
                    source="models/SmolLM2-135M-Instruct",
                    source_sha256="5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
                    reference="experiments/results/smollm2_hf_reference.json",
                    metrics="experiments/results/smollm2_qwn_logits.json",
                    top1="5/5 cases",
                    greedy="3/5 sequences exact; all 5 share the HF prefix",
                    notes="135M model; Arabic chat output is weak by model "
                          "capacity, not by runtime divergence."),
            ),
        ),
        RuntimeCapability(
            key="dense_qwen2",
            family="dense",
            status=CERTIFIED,
            config_parser="c/tools/qwn_hf_generic.py:_base_config",
            tensor_mapping="c/tools/qwn_hf_generic.py:DENSE_LAYER_MAP (QKV biases preserved)",
            execution_path="c/qwanto_decode.c dense attention + SwiGLU",
            attention=("GQA",),
            mlp="SwiGLU",
            state="paged_kv",
            backends=(("cpu", "certified q8_0 logits/greedy"),
                      ("cuda", "certified q8_0 logits/greedy")),
            quantization=(("q8_0", "certified"),
                          ("q4_0", "conversion supported; not reference-verified"),
                          ("kv_fp16", "certified")),
            checkpoints=(
                CheckpointEvidence(
                    name="Qwen2.5-0.5B-Instruct",
                    artifact="experiments/results/qwen25_0_5b_q8_0.qwn",
                    artifact_sha256="388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c",
                    source="models/Qwen2.5-0.5B-Instruct",
                    source_sha256="fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
                    reference="experiments/results/qwen25_hf_reference.json",
                    metrics="experiments/results/qwen25_qwn_logits.json",
                    top1="5/5 cases",
                    greedy="4/5 sequences exact; English raw diverges at token 4",
                    notes="QKV biases and tied embeddings exercised."),
            ),
            notes=("CUDA metrics: experiments/results/qwen25_qwn_logits_cuda.json "
                   "(same top-1/top-5 and cosine as CPU). Telemetry: "
                   "experiments/results/qwen25_cuda_telemetry.json "
                   "(backend=cuda, 342 GPU matmuls, 0 fallbacks). Tokenizer: "
                   "11/11 exact after the full NFC normalizer; no remaining "
                   "decomposed-accent gap.",),
        ),
        RuntimeCapability(
            key="dense_mistral_layout",
            family="dense",
            status=VERIFIED_COMPONENT,
            config_parser="c/tools/qwn_hf_generic.py:_base_config",
            tensor_mapping="c/tools/qwn_hf_generic.py:DENSE_LAYER_MAP",
            execution_path="c/qwanto_decode.c dense attention + SwiGLU (F32 fixture)",
            attention=("GQA",),
            mlp="SwiGLU",
            state="paged_kv",
            backends=(("cpu", "F32 fixture: top-1 5/5; greedy 4/5"),),
            quantization=(("f32", "fixture-verified; Q8 not certified"),),
            checkpoints=(
                CheckpointEvidence(
                    name="tiny-random-MistralForCausalLM (F32 conformance fixture)",
                    artifact="experiments/results/tiny_mistral_f32.qwn",
                    artifact_sha256="7c2283da8ea7f8fcf410dc94f138cb20111809013c9895628e47873e9aa4cc29",
                    source="models/tiny-random-MistralForCausalLM",
                    source_sha256="1689b7db513f9e099819de63952477c22d04a62d852e5566ebcfe8e39a396bfd",
                    reference="experiments/results/tiny_mistral_hf_reference_f32.json",
                    metrics="experiments/results/tiny_mistral_qwn_logits_f32.json",
                    top1="5/5 cases",
                    greedy="4/5 exact; code_raw shares an 11-token prefix",
                    notes="Tiny random HF checkpoint; top-1 conformance only. "
                          "Q8_0 flips top-1 on near-ties and is not certified. "
                          "No production Mistral checkpoint was available."),
            ),
            notes=("The F32 fixture proves the Mistral tensor mapping and GQA "
                   "shape path, not production quality or complete greedy identity."),
        ),
        RuntimeCapability(
            key="hybrid_qwen35_gdn",
            family="hybrid",
            status=CERTIFIED,
            config_parser="c/tools/qwn_hf_qwen35.py:convert",
            tensor_mapping="c/tools/qwn_hf_qwen35.py:LAYER_MAP",
            execution_path="c/qwanto_decode.c full attention + Gated DeltaNet",
            attention=("GQA", "Gated DeltaNet"),
            mlp="SwiGLU",
            state="hybrid paged KV + conv + recurrent state",
            backends=(("cpu", "certified q8_0 logits/greedy"),
                      ("cuda", "certified q8_0 logits/greedy")),
            quantization=(("q8_0", "certified"),
                          ("kv_q8", "measured; not reference-certified"),
                          ("kv_q4", "CPU measured; CUDA unavailable (explicit error)")),
            checkpoints=(
                CheckpointEvidence(
                    name="Qwen3.5-4B (hybrid 24 GDN + 8 attention)",
                    artifact="experiments/results/q35_4b_hf_q8_0.qwn",
                    artifact_sha256="797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a",
                    source="models/Qwen3.5-4B",
                    source_sha256="checkpoint directory (see docs/reports/INFERENCE_CORRECTNESS_REPORT.md)",
                    reference="experiments/results/qwen35_hf_reference.json",
                    metrics="experiments/results/qwen35_logits_metrics.json",
                    top1="4/4 cases",
                    greedy="4/4 sequences, 96/96 token ids",
                    notes="CUDA logits and greedy: 4/4, 96/96 ids, "
                          "byte-identical to CPU; metrics in "
                          "qwen35_logits_metrics_cuda.json. Tokenizer "
                          "11/11 exact after the full NFC normalizer."),
            ),
        ),
        RuntimeCapability(
            key="moe_granite",
            family="moe",
            status=CERTIFIED,
            config_parser="c/tools/qwn_hf_generic.py:_base_config",
            tensor_mapping=("c/tools/qwn_hf_generic.py:_build_granite_moe "
                            "(stacked experts expanded, router kept F32)"),
            execution_path="c/qwanto_decode.c router + top-k + expert dispatch",
            attention=("GQA",),
            mlp="SwiGLU routed experts (top-k)",
            state="paged_kv",
            backends=(("cpu", "certified q8_0 logits/greedy"),
                      ("cuda", "certified q8_0 logits/greedy; F32 router GEMV")),
            quantization=(("q8_0", "certified (router stays F32)"),
                          ("f32_router", "GPU F32 GEMV; no dtype narrowing"),
                          ("q4_0", "conversion supported; not reference-verified")),
            checkpoints=(
                CheckpointEvidence(
                    name="Granite-3.0-1B-A400M (32 experts, top-8)",
                    artifact="experiments/results/granite_1b_a400m_q8_0.qwn",
                    artifact_sha256="50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a",
                    source="models/granite-3.0-1b-a400m",
                    source_sha256="f7ae1cee56a9ea6c5360437b1c0407f8d84816b2cc75470f4e7e5236fa2a07dc",
                    reference="experiments/results/granite_hf_reference.json",
                    metrics="experiments/results/granite_qwn_logits.json",
                    top1="5/5 cases",
                    greedy="5/5 sequences exact",
                    notes="Prefill telemetry: 24 MoE calls, 768 token routes, "
                          "686 expert groups; prefill logits cosine 0.99990."),
            ),
            notes=("Router/top-k/dispatch executed for every MoE layer on "
                   "CPU and CUDA. The F32 router reproduces HF top-k exactly "
                   "on the same native input (0/768 mismatches); the BF16 "
                   "whole-run reference has documented near-ties and seven "
                   "wider-margin rows caused by upstream hidden drift. CUDA "
                   "evidence: 5/5 top-1, 5/5 greedy, 8403 GPU matmuls, 0 CPU "
                   "fallbacks, 0 unsupported projections."),
        ),
        RuntimeCapability(
            key="mamba_ssm",
            family="ssm",
            status=NOT_CERTIFIED,
            config_parser="c/tools/qwn_arch_registry.py:MambaAdapter.build_graph (partial)",
            tensor_mapping="none",
            execution_path="none",
            attention=("selective scan",),
            mlp="SwiGLU",
            state="ssm_state (declared only)",
            backends=(("cpu", "not implemented"),),
            quantization=(("q8_0", "not implemented"),),
            notes=("No Mamba selective-scan kernel and no converted checkpoint. "
                   "GDN is a different recurrence and is not counted here."),
        ),
        RuntimeCapability(
            key="rwkv",
            family="rwkv",
            status=NOT_CERTIFIED,
            config_parser="c/tools/qwn_arch_registry.py:RWKVAdapter.build_graph (partial)",
            tensor_mapping="none",
            execution_path="none",
            attention=("WKV",),
            mlp="SwiGLU",
            state="rwkv_state (declared only)",
            backends=(("cpu", "not implemented"),),
            quantization=(("q8_0", "not implemented"),),
            notes=("Detection exists so RWKV is not misclassified as dense; "
                   "no WKV kernel or checkpoint execution."),
        ),
        RuntimeCapability(
            key="multimodal_vlm",
            family="multimodal",
            status=NOT_CERTIFIED,
            config_parser="c/tools/qwn_arch_registry.py:MultimodalAdapter.build_graph",
            tensor_mapping="none for the vision tower",
            execution_path="none (text-only path certified separately)",
            attention=("vision transformer (not executed)",),
            mlp="vision MLP (not executed)",
            state="image tokens / vision cache (none)",
            backends=(("cpu", "vision path not implemented"),),
            quantization=(("q8_0", "vision path not implemented"),),
            notes=("Qwen3.5 text generations were executed, but the vision "
                   "tower, image preprocessing and multimodal decoding were not."),
        ),
        RuntimeCapability(
            key="embedding_rerank",
            family="embedding",
            status=NOT_CERTIFIED,
            config_parser="c/tools/qwn_arch_registry.py:EmbeddingAdapter.build_graph",
            tensor_mapping="none",
            execution_path="none",
            attention=("bidirectional encoder",),
            mlp="GELU FFN",
            state="no KV cache; pooling head",
            backends=(("cpu", "not implemented"),),
            quantization=(("q8_0", "not implemented"),),
            notes=("No pooling/normalization or classification head; BERT/RoBERTa "
                   "checkpoints are classified but not executable."),
        ),
        RuntimeCapability(
            key="mqa",
            family="dense",
            status=VERIFIED_COMPONENT,
            config_parser="c/tools/qwn_hf_generic.py:_base_config",
            tensor_mapping="c/tools/qwn_hf_generic.py:DENSE_LAYER_MAP",
            execution_path="c/qwanto_decode.c dense attention with kv_heads=1 (F32 fixture)",
            attention=("MQA",),
            mlp="SwiGLU",
            state="paged_kv",
            backends=(("cpu", "F32 fixture: top-1 5/5; greedy 2/5"),),
            quantization=(("f32", "fixture-verified; Q8 not certified"),),
            checkpoints=(
                CheckpointEvidence(
                    name="tiny-random-Mistral-MQA (derived kv_heads=1 fixture)",
                    artifact="experiments/results/tiny_mqa_f32.qwn",
                    artifact_sha256="45fd6ff1c302b12e7914aaab8440aeb292b1f5d3dae097070b82afa2d90df1e8",
                    source="models/tiny-random-Mistral-MQA",
                    source_sha256="1b6b943f7ae8b10ba87402c0475d42688329096827b13438020ea81976481384",
                    reference="experiments/results/tiny_mqa_hf_reference_f32.json",
                    metrics="experiments/results/tiny_mqa_qwn_logits_f32.json",
                    top1="5/5 cases",
                    greedy="2/5 exact; Arabic/code near-ties diverge",
                    notes="Tiny random derived kv_heads=1 fixture; top-1 "
                          "conformance only. No production MQA checkpoint and "
                          "no complete greedy claim."),
            ),
            notes=("MQA is the same GQA arithmetic with one KV head; the fixture "
                   "checks the shape path, not independent production quality."),
        ),
    )


def by_key(key: str) -> RuntimeCapability:
    for entry in catalog():
        if entry.key == key:
            return entry
    raise KeyError(key)


def render_table() -> str:
    lines = ["| Key | Family | Status | Attention | State | CPU |",
             "| --- | --- | --- | --- | --- | --- |"]
    for entry in catalog():
        cpu = next((claim for backend, claim in entry.backends
                    if backend == "cpu"), "")
        lines.append(f"| `{entry.key}` | {entry.family} | {entry.status} | "
                     f"{', '.join(entry.attention)} | {entry.state} | {cpu} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.json:
        print(json.dumps([entry.to_dict() for entry in catalog()],
                         indent=2, ensure_ascii=False))
    else:
        print(render_table())


if __name__ == "__main__":
    main()
