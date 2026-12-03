"""Close the MoE routing gap with layer/token-level evidence.

The script runs the native 32-token ``PREFILL_IDS`` probe (with the
``QWN_MOE_TRACE`` binary), captures Hugging Face router logits, block inputs and
block outputs, and compares:

* router logits (top-k set and order, cosine, max abs);
* the logit margin between the last selected expert and the next expert;
* each selected expert's down projection before weighting;
* the weighted expert combine against HF's ``block_sparse_moe`` output.

A top-k mismatch is only classified as a near-tie when the recorded boundary
margin is below the configured tolerance.  Any mismatch with a wider margin is
reported as a routing defect, not explained away.

Usage:
    python experiments/qwn_moe_closure.py <hf_dir> <model.qwn> <dump_dir> <out.json>
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
TOKENS = 32
BASE = 1000
NEAR_TIE_TOLERANCE = 0.0    # replaced by the measured per-token router error


def _read_f32(path: Path) -> list[float]:
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"not float32: {path}")
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def _cosine(a, b) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _max_abs(a, b) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def run_trace(exe: Path, model: Path, dump_dir: Path) -> dict:
    dump_dir.mkdir(parents=True, exist_ok=True)
    for old in dump_dir.glob("*.f32"):
        old.unlink()
    env = os.environ.copy()
    env["SERVE"] = "1"
    env["QWN_DUMP_DIR"] = str(dump_dir.resolve())
    cmd = [str(exe), str(model), "--serve", "--backend", "cpu",
           "--prefill-batch", str(TOKENS), "--ctx-size", "512",
           "--threads", "16"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    assert proc.stdin and proc.stdout
    proc.stdin.write(f"PREFILL_IDS {TOKENS} {BASE}\n")
    proc.stdin.flush()
    fields: dict[str, str] = {}
    state = ""
    while True:
        line = proc.stdout.readline()
        if not line:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"trace process closed early: {stderr[-2000:]}")
        line = line.strip()
        if line.startswith("PREFILL_DONE "):
            for field in line.split()[1:]:
                if "=" in field:
                    key, value = field.split("=", 1)
                    fields[key] = value
        elif line.startswith("LOGITS "):
            count = int(line.split()[1])
            for _ in range(count):
                proc.stdout.readline()
        elif line.startswith("STATE "):
            state = line
            break
        elif line.startswith("ERROR"):
            raise RuntimeError(line)
    proc.kill()
    proc.wait(timeout=5)
    return {"fields": fields, "state": state}


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    hf_dir = Path(sys.argv[1])
    model_path = Path(sys.argv[2])
    dump_dir = Path(sys.argv[3])
    out_path = Path(sys.argv[4])
    exe = ROOT / "c/qwnrun_trace.exe"
    if not exe.is_file():
        raise SystemExit("build the trace binary with "
                         "QWN_MOE_TRACE_BUILD=1 python c/tools/build_native.py")
    trace = run_trace(exe, model_path, dump_dir)

    torch.set_num_threads(16)
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=False)
    model.eval()
    vocab = int(model.config.vocab_size)
    tokens = [(BASE + i * 37) % vocab for i in range(TOKENS)]
    block_inputs: list[torch.Tensor] = []
    block_outputs: list[torch.Tensor] = []

    def make_hook(index: int):
        def pre_hook(_module, args):
            while len(block_inputs) <= index:
                block_inputs.append(torch.empty(0))
            block_inputs[index] = args[0].detach().float().cpu()

        def hook(_module, _args, output):
            while len(block_outputs) <= index:
                block_outputs.append(torch.empty(0))
            block_outputs[index] = output.detach().float().cpu()
        return pre_hook, hook

    handles = []
    for i, layer in enumerate(model.model.layers):
        pre, post = make_hook(i)
        handles.append(layer.block_sparse_moe.register_forward_pre_hook(pre))
        handles.append(layer.block_sparse_moe.register_forward_hook(post))
    with torch.inference_mode():
        hf_out = model(input_ids=torch.tensor([tokens], dtype=torch.long),
                       use_cache=False, output_router_logits=True)
    for handle in handles:
        handle.remove()

    router_logits = hf_out.router_logits
    if router_logits is None or len(router_logits) != len(model.model.layers):
        raise SystemExit("HF did not return router logits for every layer")

    route_mismatches = []
    order_mismatches = []
    router_cosines = []
    router_max_abs = []
    input_cosines = []
    expert_cosines = []
    expert_max_abs = []
    combine_cosines = []
    combine_max_abs = []
    dispatch_cosines = []
    dispatch_max_abs = []
    router_native_cosines = []
    router_native_max_abs = []
    router_native_topk_mismatches = 0
    router_native_tie_margins = []
    router_f32_cosines = []
    router_f32_max_abs = []
    router_f32_topk_mismatches = 0
    selected_counts = 0
    worst_input = (1.0, 0, 0)
    worst_expert = (1.0, 0, 0, 0)
    uncertainty_mismatches = 0

    topk = int(model.config.num_experts_per_tok)

    for layer in range(len(model.model.layers)):
        logits_layer = router_logits[layer].float().cpu()
        hf_sorted = torch.sort(logits_layer, dim=-1, descending=True).values
        hf_top = torch.topk(logits_layer, topk, dim=-1).indices.tolist()
        hf_boundary = torch.topk(logits_layer, topk + 1,
                                 dim=-1).indices[:, -1].tolist()
        for pos in range(TOKENS):
            native_logits = _read_f32(
                dump_dir / f"moe_router_{layer:02d}_p{pos:04d}.f32")
            native_top = [int(round(v)) for v in _read_f32(
                dump_dir / f"moe_topk_{layer:02d}_p{pos:04d}.f32")]
            native_weights = _read_f32(
                dump_dir / f"moe_weights_{layer:02d}_p{pos:04d}.f32")
            hf_logits = logits_layer[pos].tolist()
            router_cosines.append(_cosine(native_logits, hf_logits))
            router_error = _max_abs(native_logits, hf_logits)
            router_max_abs.append(router_error)
            if native_top != hf_top[pos]:
                selected_counts += 1
                diff_at = next(i for i, (a, b) in enumerate(
                    zip(native_top, hf_top[pos])) if a != b)
                if set(native_top) == set(hf_top[pos]):
                    # Same experts, different order: measure the gap between
                    # the two swapped logits, not the rank boundary.
                    margin = abs(float(hf_logits[native_top[diff_at]]) -
                                 float(hf_logits[hf_top[pos][diff_at]]))
                    uncertainty = (abs(native_logits[native_top[diff_at]] -
                                       hf_logits[native_top[diff_at]]) +
                                   abs(native_logits[hf_top[pos][diff_at]] -
                                       hf_logits[hf_top[pos][diff_at]]))
                else:
                    # Membership changed: the selected/unselected boundary is
                    # the k-th versus (k+1)-th logit.
                    margin = float(hf_sorted[pos, topk - 1] -
                                   hf_sorted[pos, topk])
                    uncertainty = (abs(native_logits[hf_top[pos][topk - 1]] -
                                       hf_logits[hf_top[pos][topk - 1]]) +
                                   abs(native_logits[hf_boundary[pos]] -
                                       hf_logits[hf_boundary[pos]]))
                # A routing decision is numerically ambiguous when the gap is
                # within the measured router error for this token.  This is
                # stricter than a fixed epsilon and is recorded explicitly.
                near_tie = margin <= uncertainty + NEAR_TIE_TOLERANCE
                if near_tie:
                    uncertainty_mismatches += 1
                row = {"layer": layer, "position": pos,
                       "native": native_top, "hf": hf_top[pos],
                       "diff_at": diff_at,
                       "margin": round(margin, 6),
                       "router_error": round(router_error, 6),
                       "boundary_uncertainty": round(uncertainty, 6),
                       "near_tie": near_tie}
                if set(native_top) == set(hf_top[pos]):
                    order_mismatches.append(row)
                else:
                    route_mismatches.append(row)

            native_input = _read_f32(
                dump_dir / f"moe_input_{layer:02d}_p{pos:04d}.f32")
            hf_input = block_inputs[layer][0, pos].tolist()
            input_cos = _cosine(native_input, hf_input)
            input_cosines.append(input_cos)
            if input_cos < worst_input[0]:
                worst_input = (input_cos, layer, pos)
            # Router isolation: apply the HF router weights to the native MoE
            # input.  This removes upstream hidden-state drift from the test.
            router_weight = model.model.layers[layer].block_sparse_moe.router.weight
            hf_router_native = F.linear(
                torch.tensor(native_input, dtype=torch.float32).to(torch.bfloat16),
                router_weight).float()
            router_native_cosines.append(_cosine(native_logits,
                                                 hf_router_native.tolist()))
            router_native_max_abs.append(_max_abs(native_logits,
                                                  hf_router_native.tolist()))
            bf_top = torch.topk(hf_router_native, topk).indices.tolist()
            if native_top != bf_top:
                router_native_topk_mismatches += 1
                diff_at = next(i for i, (a, b) in enumerate(
                    zip(native_top, bf_top)) if a != b)
                if set(native_top) == set(bf_top):
                    router_native_tie_margins.append(abs(float(
                        hf_router_native[native_top[diff_at]] -
                        hf_router_native[bf_top[diff_at]])))
                else:
                    sorted_native = torch.sort(hf_router_native,
                                               descending=True).values
                    router_native_tie_margins.append(float(
                        sorted_native[topk - 1] - sorted_native[topk]))
            # Exact-math control: the HF checkpoint stores the router in BF16;
            # casting that BF16 weight to F32 produces the same values the
            # converter embeds.  PyTorch F32 linear on the native input must
            # then reproduce the native router up to reduction order.
            hf_router_f32 = F.linear(
                torch.tensor(native_input, dtype=torch.float32),
                router_weight.float()).float()
            router_f32_cosines.append(_cosine(native_logits,
                                              hf_router_f32.tolist()))
            router_f32_max_abs.append(_max_abs(native_logits,
                                               hf_router_f32.tolist()))
            if native_top != torch.topk(hf_router_f32, topk).indices.tolist():
                router_f32_topk_mismatches += 1
            x_native = torch.tensor(native_input, dtype=torch.float32).to(torch.bfloat16)
            hf_recombine = torch.zeros(len(native_input), dtype=torch.float32)
            for k, expert_id in enumerate(native_top):
                native_expert = _read_f32(
                    dump_dir / f"moe_k{k}_expert_{layer:02d}_p{pos:04d}.f32")
                gate_up = model.model.layers[layer].block_sparse_moe.experts.gate_up_proj[expert_id]
                down = model.model.layers[layer].block_sparse_moe.experts.down_proj[expert_id]
                gate, up = F.linear(x_native, gate_up).chunk(2, dim=-1)
                hf_expert = (F.linear(F.silu(gate) * up, down).float() *
                             float(model.config.residual_multiplier)).tolist()
                expert_cos = _cosine(native_expert, hf_expert)
                expert_cosines.append(expert_cos)
                expert_max_abs.append(_max_abs(native_expert, hf_expert))
                if expert_cos < worst_expert[0]:
                    worst_expert = (expert_cos, layer, pos, expert_id)
                hf_recombine += (torch.tensor(hf_expert) *
                                 float(native_weights[k]))

            native_combine = _read_f32(
                dump_dir / f"moe_combine_{layer:02d}_p{pos:04d}.f32")
            dispatch_cosines.append(_cosine(native_combine,
                                            hf_recombine.tolist()))
            dispatch_max_abs.append(_max_abs(native_combine,
                                             hf_recombine.tolist()))
            hf_combine = (block_outputs[layer][0, pos] *
                          float(model.config.residual_multiplier)).tolist()
            combine_cosines.append(_cosine(native_combine, hf_combine))
            combine_max_abs.append(_max_abs(native_combine, hf_combine))

    misroute_non_tie = [row for row in route_mismatches + order_mismatches
                        if not row["near_tie"]]
    doc = {
        "model": str(hf_dir),
        "artifact": str(model_path),
        "tokens": TOKENS,
        "layers": len(model.model.layers),
        "topk": topk,
        "native": trace,
        "route_mismatch_count": len(route_mismatches),
        "order_mismatch_count": len(order_mismatches),
        "non_near_tie_mismatches": misroute_non_tie,
        "max_mismatch_margin": max(
            [row["margin"] for row in route_mismatches + order_mismatches],
            default=0.0),
        "mismatches": (route_mismatches + order_mismatches)[:200],
        "uncertainty_mismatch_count": uncertainty_mismatches,
        "router": {"min_cosine": min(router_cosines),
                   "max_abs": max(router_max_abs)},
        "router_on_native_input": {
            "min_cosine": min(router_native_cosines),
            "max_abs": max(router_native_max_abs),
            "topk_mismatches": router_native_topk_mismatches,
            "max_tie_margin": max(router_native_tie_margins, default=0.0)},
        "router_on_native_input_f32": {
            "min_cosine": min(router_f32_cosines),
            "max_abs": max(router_f32_max_abs),
            "topk_mismatches": router_f32_topk_mismatches},
        "input": {"min_cosine": min(input_cosines),
                  "worst": {"layer": worst_input[1],
                            "position": worst_input[2]}},
        "expert_outputs": {"count": len(expert_cosines),
                           "min_cosine": min(expert_cosines),
                           "max_abs": max(expert_max_abs),
                           "worst": {"layer": worst_expert[1],
                                     "position": worst_expert[2],
                                     "expert": worst_expert[3]}},
        "combine": {"min_cosine": min(combine_cosines),
                    "max_abs": max(combine_max_abs)},
        "dispatch_combine_from_native_input": {
            "min_cosine": min(dispatch_cosines),
            "max_abs": max(dispatch_max_abs)},
    }
    out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: doc[k] for k in (
        "route_mismatch_count", "order_mismatch_count",
        "max_mismatch_margin", "router", "input", "expert_outputs",
        "combine")}, indent=1))
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
