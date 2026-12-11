import { describe, expect, it, vi } from "vitest"

import {
  DEFAULT_STUDIO_SETTINGS,
  loadStudioSettings,
  loadWebSessions,
  persistPublicSettings,
  saveStudioSettings,
  saveWebSessions,
  stored,
  type StringStorage,
} from "./storage"
import { computeOptimalModelSettings } from "./modelProfiles"

function memoryStorage(initial: Record<string, string> = {}): StringStorage & { values: Map<string, string> } {
  const values = new Map(Object.entries(initial))
  return {
    values,
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => { values.set(key, value) },
    removeItem: (key) => { values.delete(key) },
  }
}

describe("browser settings persistence", () => {
  it("persists endpoint and model but removes legacy API credentials", () => {
    const storage = memoryStorage({ "qwanto.apiKey": "legacy-secret" })
    persistPublicSettings(storage, "https://localhost/v1", "test-model")
    expect(Object.fromEntries(storage.values)).toEqual({
      "qwanto.baseUrl": "https://localhost/v1",
      "qwanto.model": "test-model",
    })
  })

  it("does not attempt to write an API key", () => {
    const storage = memoryStorage()
    const setItem = vi.spyOn(storage, "setItem")
    persistPublicSettings(storage, "http://localhost/v1", "test-model")
    expect(setItem).not.toHaveBeenCalledWith("qwanto.apiKey", expect.anything())
  })

  it("uses a fallback when storage access is unavailable", () => {
    expect(stored({ getItem: () => { throw new Error("denied") } }, "key", "fallback")).toBe("fallback")
  })

  it("persists studio settings and web conversations across refreshes", () => {
    const storage = memoryStorage()
    const custom = {
      ...DEFAULT_STUDIO_SETTINGS,
      thinkingLevel: "high" as const,
      contextSize: 65536,
      temperature: 0.3,
      kvCacheMode: "q8" as const,
    }
    saveStudioSettings(storage, custom)
    expect(loadStudioSettings(storage)).toEqual(custom)

    saveWebSessions(storage, [
      {
        id: "s1",
        title: "CUDA debugging",
        updatedAt: "2026-12-11T19:00:00Z",
        model: "q35_4b_hf_q8_0.qwn",
        messages: [{ id: "m1", role: "user", content: "Hello" }],
      },
    ], "s1")
    const loaded = loadWebSessions(storage)
    expect(loaded.activeId).toBe("s1")
    expect(loaded.sessions[0].messages[0].content).toBe("Hello")
  })

  it("computes optimal speed profiles for CUDA QWN and GGUF models", () => {
    const hw = {
      status: "running",
      hwinfo: { cores: 16, ram_total_gb: 32, ram_avail_gb: 20, gpus: 1, vram_total_gb: 12, cpu: "Ryzen", gpu: "RTX 5070 Ti" },
    }
    const qwnOpt = computeOptimalModelSettings(
      { name: "q35_4b_hf_q8_0.qwn", path: "q35_4b.qwn", type: "qwn", size_bytes: 4.5 * 1024 ** 3, hardware_fit: { status: "fit", model_context_size: 262144 } },
      hw,
    )
    expect(qwnOpt.backend).toBe("cuda")
    expect(qwnOpt.kvCacheMode).toBe("fp16")

    const ggufOpt = computeOptimalModelSettings(
      { name: "Qwen4-35B.gguf", path: "D:/ABDM/Qwen4-35B.gguf", type: "gguf", size_bytes: 33.5 * 1024 ** 3 },
      hw,
    )
    expect(ggufOpt.backend).toBe("auto")
    expect(ggufOpt.kvCacheMode).toBe("turboquant-q4")
  })
})
