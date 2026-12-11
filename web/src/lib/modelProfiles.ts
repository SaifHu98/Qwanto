import type { DiscoveredModel, HealthResponse, ThinkingLevel } from "@/lib/api"

export interface OptimalModelProfile {
  backend: "auto" | "cuda" | "cpu"
  contextSize: number
  kvCacheMode: "fp16" | "q8" | "turboquant-q4" | "auto"
  speculativeDecoding: boolean
  threads: number
  thinkingLevel: ThinkingLevel
  reason: string
}

export function computeOptimalModelSettings(
  model: DiscoveredModel | undefined,
  health: HealthResponse | null,
  preferredContext?: number,
): OptimalModelProfile {
  const gpus = health?.hwinfo?.gpus ?? 0
  const vramGb = health?.hwinfo?.vram_total_gb ?? 0
  const ramAvailGb = health?.hwinfo?.ram_avail_gb ?? 16
  const cores = health?.hwinfo?.cores ?? 0
  const hasGpu = gpus > 0 && vramGb > 0

  const isGguf = Boolean(model && (model.type === "gguf" || model.type === "gguf_bundle" || model.path.toLowerCase().endsWith(".gguf")))
  const sizeGb = (model?.size_bytes || 0) / (1024 ** 3)
  const modelMaxCtx = model?.hardware_fit?.model_context_size || 0

  if (isGguf) {
    // GGUF via llama-server + tiered orchestrator: Q4_0 KV + Flash Attention saves VRAM
    // so more active layers/MoE experts stay on GPU.
    const defaultCtx = sizeGb >= 20 ? 16384 : 32768
    const targetCtx = preferredContext && preferredContext >= 512 ? preferredContext : defaultCtx
    return {
      backend: "auto",
      contextSize: targetCtx,
      kvCacheMode: hasGpu && (sizeGb >= 8 || targetCtx >= 16384) ? "turboquant-q4" : "fp16",
      speculativeDecoding: false,
      threads: 0,
      thinkingLevel: "none",
      reason: hasGpu
        ? "Tiered CUDA + mmap + Q4 KV + Flash Attention (maximizes GPU expert residency)"
        : `CPU multi-core mmap (${cores || "auto"} physical cores)`,
    }
  }

  // Native .qwn container
  const ceiling = modelMaxCtx > 0 ? modelMaxCtx : 16384
  const baseCtx = preferredContext && preferredContext >= 512 ? Math.min(preferredContext, ceiling) : Math.min(16384, ceiling)
  const fitsVram = hasGpu && (sizeGb === 0 || sizeGb <= Math.max(vramGb - 1.0, vramGb * 0.88))

  if (fitsVram) {
    // CUDA Graph + WMMA Tensor Core prefill: FP16 KV is fastest up to 32K unless VRAM is tight;
    // switch to Q8/Q4 KV automatically for huge contexts (>=65K) or tight VRAM.
    const kvCacheMode: OptimalModelProfile["kvCacheMode"] =
      baseCtx >= 65536 || (vramGb - sizeGb < 2.2 && baseCtx >= 16384)
        ? "q8"
        : "fp16"
    return {
      backend: "cuda",
      contextSize: baseCtx,
      kvCacheMode,
      speculativeDecoding: false,
      threads: 0,
      thinkingLevel: "none",
      reason:
        kvCacheMode === "fp16"
          ? "CUDA GPU-Resident + CUDA Graph + WMMA Tensor Core + FP16 KV"
          : "CUDA GPU-Resident + Compact Q8 KV for extended context",
    }
  }

  // CPU AVX-512 / AVX2 fallback or large RAM-tiered .qwn
  const cpuCtx = Math.min(baseCtx, ramAvailGb < 12 ? 8192 : baseCtx)
  return {
    backend: "cpu",
    contextSize: cpuCtx,
    kvCacheMode: cpuCtx >= 32768 ? "q8" : "fp16",
    speculativeDecoding: false,
    threads: 0,
    thinkingLevel: "none",
    reason: `CPU AVX-512/AVX2 SIMD + Flash GQA + Physical-Core Affinity (${cores || "auto"} cores)`,
  }
}
