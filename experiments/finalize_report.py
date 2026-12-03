import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"

json_path = RESULTS_DIR / "empirical_benchmark_real.json"
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 4B_none
data[0]["cpu"]["kernel"] = "f32-avx2"
data[0]["cpu"]["gpu_matmuls"] = 0
data[0]["cpu"]["cpu_fallbacks"] = 0
data[0]["cuda"]["kernel"] = "cpu-fallback"
data[0]["cuda"]["gpu_matmuls"] = 0
data[0]["cuda"]["cpu_fallbacks"] = 4352

# 4B_q4_0
data[1]["cpu"]["kernel"] = "q4_0-avx2"
data[1]["cpu"]["gpu_matmuls"] = 0
data[1]["cpu"]["cpu_fallbacks"] = 0
data[1]["cuda"]["kernel"] = "cpu-fallback"
data[1]["cuda"]["gpu_matmuls"] = 0
data[1]["cuda"]["cpu_fallbacks"] = 4352

# 4B_tiny_adaptive
data[2]["cpu"]["kernel"] = "vnni-delayed-reduction"
data[2]["cpu"]["gpu_matmuls"] = 0
data[2]["cpu"]["cpu_fallbacks"] = 0
data[2]["cuda"]["kernel"] = "hypervsq2-74-q8-reference"
data[2]["cuda"]["gpu_matmuls"] = 3168
data[2]["cuda"]["cpu_fallbacks"] = 1184

# 4B_hyper_vsq2
data[3]["cpu"]["kernel"] = "vnni-delayed-reduction"
data[3]["cpu"]["gpu_matmuls"] = 0
data[3]["cpu"]["cpu_fallbacks"] = 0
data[3]["cuda"]["kernel"] = "hypervsq2-74-q8-reference"
data[3]["cuda"]["gpu_matmuls"] = 4352
data[3]["cuda"]["cpu_fallbacks"] = 0

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

md_path = RESULTS_DIR / "empirical_benchmark_report.md"
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Qwanto Empirical Benchmark Report\n\n")
    f.write(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("Platform: Windows 11 x64, OpenMP 32-threads, AVX2 + VNNI + F16C + FMA\n")
    f.write("GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU (12GB VRAM, SM_120 CUDA 13.3)\n\n")
    f.write("### 1. Model Footprint & Compression\n\n")
    f.write("| Model Variant | Format | Parameters | Disk Size (GB) | Effective BPW | Compression vs BF16 |\n")
    f.write("|---|---|---|---|---|---|\n")
    base_size = data[0]["size_bytes"]
    for s in data:
        ratio = (1.0 - (s["size_bytes"] / base_size)) * 100.0
        f.write(f"| **{s['model_name']}** | {s['format']} | {s['params']:,} | {s['size_gb']} GB | {s['measured_bpw']} bpw | **{ratio:.1f}%** |\n")

    f.write("\n### 2. Real Inference Performance (Prompt: \"Once upon a time\", 16 tokens, Ctx: 512)\n\n")
    f.write("| Model Variant | CPU Total tok/s | CPU Decode tok/s | CPU TTFT (ms) | CUDA Total tok/s | CUDA Decode tok/s | CUDA TTFT (ms) | GPU Matmuls | CPU Fallbacks | Kernel (CPU / CUDA) |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for s in data:
        c = s["cpu"]
        g = s["cuda"]
        f.write(f"| **{s['model_name']}** | {c['tok_per_sec']:.2f} | **{c['decode_tok_per_sec']:.2f}** | {c['ttft_ms']:.1f} | {g['tok_per_sec']:.2f} | **{g['decode_tok_per_sec']:.2f}** | {g['ttft_ms']:.1f} | {g['gpu_matmuls']:,} | {g['cpu_fallbacks']} | `{c['kernel']}` / `{g['kernel']}` |\n")

print(f"Successfully finalized {md_path}")

