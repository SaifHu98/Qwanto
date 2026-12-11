import { useEffect, useMemo, useState } from "react"
import {
  Activity,
  Brain,
  Check,
  Cpu,
  FolderPlus,
  Gauge,
  HardDrive,
  LoaderCircle,
  Play,
  RefreshCw,
  Search,
  Server,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  X,
  Zap,
} from "lucide-react"
import { computeOptimalModelSettings } from "@/lib/modelProfiles"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import {
  addModelPath,
  getProbeRates,
  getTelemetry,
  verifyModel,
  type DiscoveredModel,
  type HealthResponse,
  type ProbeRates,
  type QwantoConfig,
  type QwnVerificationReport,
  type RuntimeConfig,
  type TelemetryData,
  type ThinkingLevel,
} from "@/lib/api"

export type WebStudioTab = "models" | "generation" | "telemetry"

export interface WebStudioDrawerProps {
  open: boolean
  initialTab?: WebStudioTab
  onClose: () => void
  baseUrl: string
  apiKey: string
  onBaseUrlChange: (value: string) => void
  onApiKeyChange: (value: string) => void
  connected: boolean
  health: HealthResponse | null
  config: QwantoConfig | null
  model: string
  discoveredModels: DiscoveredModel[]
  onRefreshModels: () => Promise<void>
  onLoadModel: (path: string, runtimeOverride?: Partial<RuntimeConfig>) => Promise<void>
  onUnloadModel: () => Promise<void>
  loadingModel: boolean
  thinkingLevel: ThinkingLevel
  onThinkingLevelChange: (level: ThinkingLevel) => void
  systemPrompt: string
  onSystemPromptChange: (value: string) => void
  temperature: number
  onTemperatureChange: (value: number) => void
  topP: number
  onTopPChange: (value: number) => void
  maxTokens: number
  onMaxTokensChange: (value: number) => void
  contextSize: number
  onContextSizeChange: (value: number) => void
  runtimeBackend: "auto" | "cuda" | "cpu"
  onRuntimeBackendChange: (value: "auto" | "cuda" | "cpu") => void
  kvCacheMode: "fp16" | "q8" | "turboquant-q4" | "auto"
  onKvCacheModeChange: (value: "fp16" | "q8" | "turboquant-q4" | "auto") => void
  speculativeDecoding: boolean
  onSpeculativeDecodingChange: (value: boolean) => void
  threads: number
  onThreadsChange: (value: number) => void
  autoOptimizeModels?: boolean
  onAutoOptimizeModelsChange?: (value: boolean) => void
  optimizationReason?: string
  onApplyOptimalNow?: (targetPath?: string) => void
}

const SYSTEM_PRESETS = [
  {
    id: "default",
    label: "Balanced",
    prompt: "",
  },
  {
    id: "engineer",
    label: "Code Architect",
    prompt: "You are a senior systems and software engineer. Provide exact, idiomatic code, cite concrete edge cases, and avoid filler.",
  },
  {
    id: "research",
    label: "Deep Analyst",
    prompt: "Evaluate questions methodically, verify assumptions against supplied files or web sources, and present structured conclusions.",
  },
  {
    id: "concise",
    label: "Concise",
    prompt: "Respond as concisely as possible with direct technical answers and zero unnecessary preamble.",
  },
] as const

function formatBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "—"
  const units = ["B", "KB", "MB", "GB", "TB"]
  let idx = 0
  let value = bytes
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024
    idx += 1
  }
  return `${value.toFixed(value >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`
}

export function WebStudioDrawer(props: WebStudioDrawerProps) {
  const [tab, setTab] = useState<WebStudioTab>(props.initialTab || "models")
  const [modelSearch, setModelSearch] = useState("")
  const [folderInput, setFolderInput] = useState("")
  const [statusMessage, setStatusMessage] = useState("")
  const [verifyReport, setVerifyReport] = useState<QwnVerificationReport | null>(null)
  const [verifyingPath, setVerifyingPath] = useState<string | null>(null)
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null)
  const [probe, setProbe] = useState<ProbeRates | null>(null)
  const [probing, setProbing] = useState(false)

  useEffect(() => {
    if (props.initialTab) setTab(props.initialTab)
  }, [props.initialTab, props.open])

  useEffect(() => {
    if (!props.open || !props.connected || tab !== "telemetry") return
    let active = true
    const load = async () => {
      try {
        const data = await getTelemetry(props.baseUrl, props.apiKey)
        if (active) setTelemetry(data)
      } catch {
        /* connection status handles offline state */
      }
    }
    void load()
    const timer = window.setInterval(() => void load(), 2000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [props.open, props.connected, tab, props.baseUrl, props.apiKey])

  const filteredModels = useMemo(() => {
    const q = modelSearch.trim().toLowerCase()
    return props.discoveredModels.filter((item) => {
      if (!q) return true
      return `${item.name} ${item.format || ""} ${item.quantization || ""} ${item.path}`.toLowerCase().includes(q)
    })
  }, [props.discoveredModels, modelSearch])

  if (!props.open) return null

  const activeEntry = props.discoveredModels.find(
    (item) => item.path === props.model || item.name === props.model,
  )

  const handleAddFolder = async () => {
    const trimmed = folderInput.trim()
    if (!trimmed || !props.connected) return
    setStatusMessage("")
    try {
      await addModelPath(props.baseUrl, trimmed, props.apiKey)
      setFolderInput("")
      await props.onRefreshModels()
      setStatusMessage("Model directory indexed locally.")
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Could not index directory.")
    }
  }

  const handleVerify = async (path: string) => {
    if (!props.connected) return
    setVerifyingPath(path)
    setStatusMessage("")
    try {
      const report = await verifyModel(props.baseUrl, path, props.apiKey)
      setVerifyReport(report)
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Model verification failed.")
    } finally {
      setVerifyingPath(null)
    }
  }

  const handleProbeHardware = async () => {
    if (!props.connected) return
    setProbing(true)
    try {
      const result = await getProbeRates(props.baseUrl, props.apiKey, true)
      setProbe(result)
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Hardware probe failed.")
    } finally {
      setProbing(false)
    }
  }

  const applyLoad = (path: string) => {
    const candidate = props.discoveredModels.find((m) => m.path === path || m.name === path)
    if (props.autoOptimizeModels !== false) {
      const optimal = computeOptimalModelSettings(candidate, props.health)
      props.onRuntimeBackendChange(optimal.backend)
      props.onContextSizeChange(optimal.contextSize)
      props.onKvCacheModeChange(optimal.kvCacheMode)
      props.onSpeculativeDecodingChange(optimal.speculativeDecoding)
      props.onThreadsChange(optimal.threads)
      return props.onLoadModel(path, {
        backend: optimal.backend,
        context_size: optimal.contextSize,
        max_tokens: props.maxTokens,
        kv_cache_mode: optimal.kvCacheMode,
        speculative_decoding: optimal.speculativeDecoding,
        ...(optimal.threads > 0 ? { threads: optimal.threads } : {}),
      })
    }
    return props.onLoadModel(path, {
      backend: props.runtimeBackend,
      context_size: props.contextSize,
      max_tokens: props.maxTokens,
      kv_cache_mode: props.kvCacheMode,
      speculative_decoding: props.speculativeDecoding,
      ...(props.threads > 0 ? { threads: props.threads } : {}),
    })
  }

  return (
    <div className="studio-drawer-backdrop" role="presentation" onClick={props.onClose}>
      <aside
        className="studio-drawer glass-panel-glow"
        role="dialog"
        aria-modal="true"
        aria-label="Studio Control Center"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="studio-drawer-head">
          <div>
            <span className="desktop-eyebrow">QWANTO WEB STUDIO</span>
            <h2>Control Center</h2>
          </div>
          <button type="button" className="icon-button" aria-label="Close Studio Control Center" onClick={props.onClose}>
            <X className="size-4" />
          </button>
        </header>

        <nav className="studio-drawer-tabs" role="tablist" aria-label="Control tabs">
          <button type="button" role="tab" aria-selected={tab === "models"} className={tab === "models" ? "active" : ""} onClick={() => setTab("models")}>
            <HardDrive className="size-3.5" /> <span>Models</span>
          </button>
          <button type="button" role="tab" aria-selected={tab === "generation"} className={tab === "generation" ? "active" : ""} onClick={() => setTab("generation")}>
            <SlidersHorizontal className="size-3.5" /> <span>Settings &amp; Thinking</span>
          </button>
          <button type="button" role="tab" aria-selected={tab === "telemetry"} className={tab === "telemetry" ? "active" : ""} onClick={() => setTab("telemetry")}>
            <Activity className="size-3.5" /> <span>Performance</span>
          </button>
        </nav>

        <div className="studio-drawer-body">
          {tab === "models" && (
            <div className="studio-tab-stack">
              <section className="studio-card active-banner">
                <div className="studio-card-head">
                  <div>
                    <span className="desktop-eyebrow">ACTIVE RUNTIME</span>
                    <strong>{props.config?.model_id || activeEntry?.name || (props.model ? props.model.split(/[/\\]/).pop() : "Standby (no model loaded)")}</strong>
                  </div>
                  <span className={`studio-pill ${props.config?.backend && props.config.backend !== "none" ? "online" : ""}`}>
                    {props.config?.backend || "none"}
                  </span>
                </div>
                <div className="studio-stat-grid">
                  <div><span>Context</span><strong>{(props.config?.ctx_size || props.contextSize).toLocaleString()}</strong></div>
                  <div><span>KV Slots</span><strong>{props.config?.kv_slots ?? 1}</strong></div>
                  <div><span>Format</span><strong>{activeEntry?.format || (props.model.endsWith(".gguf") ? "GGUF" : props.model ? ".qwn" : "—")}</strong></div>
                </div>
                <div className="studio-action-row">
                  <Button size="sm" variant="secondary" onClick={() => void props.onRefreshModels()} disabled={!props.connected}>
                    <RefreshCw className="size-3.5" /> Rescan
                  </Button>
                  {props.model && (
                    <>
                      <Button size="sm" variant="secondary" onClick={() => void handleVerify(activeEntry?.path || props.model)} disabled={!props.connected || Boolean(verifyingPath)}>
                        <ShieldCheck className="size-3.5" /> Verify SHA-256
                      </Button>
                      <Button size="sm" variant="destructive" onClick={() => void props.onUnloadModel()} disabled={!props.connected || props.loadingModel}>
                        <Square className="size-3.5" /> Unload
                      </Button>
                    </>
                  )}
                </div>
              </section>

              <section className="studio-card">
                <div className="studio-card-head">
                  <h3>Load Profile &amp; Acceleration</h3>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => props.onApplyOptimalNow?.(activeEntry?.path || props.model)}
                    title="Auto-configure fastest runtime flags for the selected model and hardware"
                  >
                    <Zap className="size-3.5" /> Auto-Tune Fastest
                  </Button>
                </div>
                {props.onAutoOptimizeModelsChange && (
                  <label className="studio-checkbox-row">
                    <input
                      type="checkbox"
                      checked={props.autoOptimizeModels !== false}
                      onChange={(e) => props.onAutoOptimizeModelsChange?.(e.target.checked)}
                    />
                    <span>
                      <strong>Auto-prepare fastest settings per model</strong>
                      <small>Automatically tunes backend, KV cache, and context fit whenever you load a model</small>
                    </span>
                  </label>
                )}
                {props.optimizationReason && (
                  <div className="studio-probe-strip">
                    <Sparkles className="size-3.5" style={{ color: "#5eead4", flexShrink: 0 }} />
                    <span>{props.optimizationReason}</span>
                  </div>
                )}
                <div className="studio-form-grid">
                  <label>
                    Backend
                    <select value={props.runtimeBackend} onChange={(e) => props.onRuntimeBackendChange(e.target.value as "auto" | "cuda" | "cpu")}>
                      <option value="auto">Auto (CUDA GPU preferred)</option>
                      <option value="cuda">CUDA GPU Resident</option>
                      <option value="cpu">CPU SIMD (AVX-512 / AVX2)</option>
                    </select>
                  </label>
                  <label>
                    Context Window
                    <div className="studio-ctx-picker">
                      <select
                        aria-label="Context window preset"
                        value={[4096, 8192, 16384, 32768, 65536, 131072, 262144].includes(props.contextSize) ? props.contextSize : "custom"}
                        onChange={(e) => {
                          if (e.target.value !== "custom") props.onContextSizeChange(Number(e.target.value))
                        }}
                      >
                        <option value={4096}>4,096 (4K)</option>
                        <option value={8192}>8,192 (8K)</option>
                        <option value={16384}>16,384 (16K)</option>
                        <option value={32768}>32,768 (32K)</option>
                        <option value={65536}>65,536 (64K)</option>
                        <option value={131072}>131,072 (128K)</option>
                        <option value={262144}>262,144 (256K)</option>
                        <option value="custom">Custom ({props.contextSize.toLocaleString()})</option>
                      </select>
                      <Input
                        type="number"
                        aria-label="Custom context size"
                        min={512}
                        max={1048576}
                        step={1024}
                        value={props.contextSize}
                        onChange={(e) => props.onContextSizeChange(Math.max(512, Math.min(1048576, Number(e.target.value) || 4096)))}
                      />
                    </div>
                    {activeEntry?.hardware_fit?.model_context_size ? (
                      <small className="studio-muted-xs">Model ceiling: {activeEntry.hardware_fit.model_context_size.toLocaleString()} tokens</small>
                    ) : (
                      <small className="studio-muted-xs">Limited by model max_position_embeddings &amp; available RAM/VRAM KV cache</small>
                    )}
                  </label>
                  <label>
                    KV Cache Quant
                    <select value={props.kvCacheMode} onChange={(e) => props.onKvCacheModeChange(e.target.value as "fp16" | "q8" | "turboquant-q4" | "auto")}>
                      <option value="fp16">FP16 (exact)</option>
                      <option value="q8">Q8 (2x compact)</option>
                      <option value="turboquant-q4">QWN-Q4-KV (4x compact)</option>
                      <option value="auto">Auto</option>
                    </select>
                  </label>
                  <label>
                    CPU Threads (0 = Auto)
                    <Input type="number" min={0} max={256} value={props.threads} onChange={(e) => props.onThreadsChange(Math.max(0, Math.min(256, Number(e.target.value) || 0)))} />
                  </label>
                </div>
                <label className="studio-checkbox-row">
                  <input type="checkbox" checked={props.speculativeDecoding} onChange={(e) => props.onSpeculativeDecodingChange(e.target.checked)} />
                  <span>
                    <strong>Self-Speculative Decoding</strong>
                    <small>Lossless suffix/MTP multi-token verify on compatible .qwn models</small>
                  </span>
                </label>
              </section>

              <section className="studio-card">
                <div className="studio-card-head">
                  <h3>Local Model Library ({filteredModels.length})</h3>
                  <div className="studio-search-box">
                    <Search className="size-3.5" />
                    <input value={modelSearch} onChange={(e) => setModelSearch(e.target.value)} placeholder="Filter models…" aria-label="Filter models" />
                  </div>
                </div>

                <div className="studio-path-add">
                  <Input value={folderInput} onChange={(e) => setFolderInput(e.target.value)} placeholder="Index local model directory (e.g. D:\Models)" aria-label="Add model directory" />
                  <Button size="sm" variant="secondary" onClick={() => void handleAddFolder()} disabled={!props.connected || !folderInput.trim()}>
                    <FolderPlus className="size-3.5" /> Add
                  </Button>
                </div>

                <div className="studio-model-list">
                  {filteredModels.map((candidate) => {
                    const isQwn = candidate.type === "qwn"
                    const isGguf = candidate.type === "gguf" || candidate.type === "gguf_bundle"
                    const blocked = candidate.qwn_validation?.status === "failed" || candidate.compatibility_state === "blocked"
                    const runnable = !blocked && ((isQwn && candidate.compatibility_state === "compatible") || (isGguf && candidate.gguf_runnable))
                    const isActive = candidate.path === props.model || candidate.name === props.model
                    return (
                      <article className={`studio-model-item ${isActive ? "is-active" : ""}`} key={candidate.path}>
                        <div className="studio-model-info">
                          <div className="studio-model-title">
                            <strong>{candidate.name}</strong>
                            <span className={`studio-badge ${blocked ? "blocked" : runnable ? "ok" : ""}`}>
                              {blocked ? "BLOCKED" : isQwn ? (candidate.qwn_validation?.status || "qwn") : isGguf ? (candidate.gguf_runnable ? "GGUF Ready" : "GGUF Source") : candidate.type}
                            </span>
                          </div>
                          <div className="studio-model-meta">
                            <span>{candidate.quantization || candidate.format || candidate.type}</span>
                            <span>{candidate.size_formatted || formatBytes(candidate.size_bytes)}</span>
                            {candidate.hardware_fit?.status && <span>Fit: {candidate.hardware_fit.status}</span>}
                          </div>
                        </div>
                        <div className="studio-model-btns">
                          {isQwn && (
                            <Button size="sm" variant="ghost" onClick={() => void handleVerify(candidate.path)} disabled={verifyingPath === candidate.path} title="Verify SHA-256">
                              {verifyingPath === candidate.path ? <LoaderCircle className="size-3.5 animate-spin" /> : <ShieldCheck className="size-3.5" />}
                            </Button>
                          )}
                          <Button size="sm" variant={isActive ? "secondary" : "default"} onClick={() => void applyLoad(candidate.path)} disabled={!runnable || props.loadingModel}>
                            {props.loadingModel && !isActive ? <LoaderCircle className="size-3.5 animate-spin" /> : <Play className="size-3" />}
                            <span>{isActive ? "Reload" : "Load"}</span>
                          </Button>
                        </div>
                      </article>
                    )
                  })}
                  {!filteredModels.length && <p className="studio-muted-xs">No models discovered yet. Start a gateway or add a local model folder above.</p>}
                </div>

                {verifyReport && (
                  <div className={`studio-verify-box ${verifyReport.status === "verified" ? "ok" : "warn"}`}>
                    <div className="studio-card-head">
                      <strong>{verifyReport.status === "verified" ? <Check className="size-3.5" /> : <ShieldAlert className="size-3.5" />} {verifyReport.name}</strong>
                      <button type="button" onClick={() => setVerifyReport(null)} aria-label="Dismiss verification report"><X className="size-3" /></button>
                    </div>
                    <p>{verifyReport.qwn_validation?.reason || verifyReport.status}</p>
                    {verifyReport.sha256 && <code>SHA-256: {verifyReport.sha256}</code>}
                  </div>
                )}
              </section>
            </div>
          )}

          {tab === "generation" && (
            <div className="studio-tab-stack">
              <section className="studio-card">
                <div className="studio-card-head">
                  <h3><Brain className="size-4" /> Thinking Mode (Reasoning)</h3>
                  <span className="studio-pill">{props.thinkingLevel}</span>
                </div>
                <p className="studio-muted-xs">Controls native reasoning passes. Partial-layer low truncation remains disabled fail-closed.</p>
                <div className="studio-segmented" role="group" aria-label="Thinking mode">
                  {([
                    ["none", "Off", "Direct fast output"],
                    ["medium", "Medium", "Balanced reasoning"],
                    ["high", "High / Deep", "Full <think> trace"],
                  ] as const).map(([val, label, hint]) => (
                    <button
                      key={val}
                      type="button"
                      className={props.thinkingLevel === val ? "active" : ""}
                      onClick={() => props.onThinkingLevelChange(val)}
                    >
                      <strong>{label}</strong>
                      <small>{hint}</small>
                    </button>
                  ))}
                </div>
              </section>

              <section className="studio-card">
                <div className="studio-card-head">
                  <h3>System Prompt &amp; Persona</h3>
                  <div className="studio-preset-pills">
                    {SYSTEM_PRESETS.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        className={props.systemPrompt === preset.prompt ? "active" : ""}
                        onClick={() => props.onSystemPromptChange(preset.prompt)}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>
                <Textarea
                  value={props.systemPrompt}
                  onChange={(e) => props.onSystemPromptChange(e.target.value)}
                  placeholder="Optional system instruction injected before conversation messages…"
                  rows={3}
                  aria-label="System prompt"
                />
              </section>

              <section className="studio-card">
                <h3>Sampling Parameters</h3>
                <div className="studio-slider-row">
                  <label>
                    <span>Temperature <strong>{props.temperature.toFixed(2)}</strong></span>
                    <input type="range" min="0" max="2" step="0.05" value={props.temperature} onChange={(e) => props.onTemperatureChange(Number(e.target.value))} />
                  </label>
                  <label>
                    <span>Top-P <strong>{props.topP.toFixed(2)}</strong></span>
                    <input type="range" min="0.05" max="1" step="0.05" value={props.topP} onChange={(e) => props.onTopPChange(Number(e.target.value))} />
                  </label>
                </div>
                <div className="studio-form-grid">
                  <label>
                    Max Output Tokens
                    <Input type="number" min={16} max={65536} value={props.maxTokens} onChange={(e) => props.onMaxTokensChange(Math.max(16, Math.min(65536, Number(e.target.value) || 512)))} />
                  </label>
                  <label>
                    Web Search Status
                    <div className="studio-status-inline">
                      <span className={`studio-badge ${props.config?.web_search_enabled ? "ok" : "warn"}`}>
                        {props.config?.web_search_enabled ? "Opt-in Ready" : "Disabled on Gateway"}
                      </span>
                    </div>
                  </label>
                </div>
              </section>

              <section className="studio-card">
                <h3><Server className="size-4" /> Gateway Connection</h3>
                <div className="studio-form-grid">
                  <label>Gateway URL<Input value={props.baseUrl} onChange={(e) => props.onBaseUrlChange(e.target.value)} /></label>
                  <label>Bearer API Key<Input type="password" value={props.apiKey} placeholder="Optional (QWANTO_API_KEY)" onChange={(e) => props.onApiKeyChange(e.target.value)} /></label>
                </div>
              </section>
            </div>
          )}

          {tab === "telemetry" && (
            <div className="studio-tab-stack">
              <section className="studio-card">
                <div className="studio-card-head">
                  <h3><Cpu className="size-4" /> Host Hardware</h3>
                  <Button size="sm" variant="secondary" onClick={() => void handleProbeHardware()} disabled={!props.connected || probing}>
                    {probing ? <LoaderCircle className="size-3.5 animate-spin" /> : <Gauge className="size-3.5" />} Probe DRAM
                  </Button>
                </div>
                <div className="studio-stat-grid">
                  <div><span>CPU</span><strong>{props.health?.hwinfo?.cpu || `${telemetry?.hardware?.cpu_cores ?? "—"} cores`}</strong></div>
                  <div><span>GPU</span><strong>{props.health?.hwinfo?.gpu || telemetry?.hardware?.gpu_names?.[0] || "None / CPU"}</strong></div>
                  <div><span>RAM Free</span><strong>{telemetry?.hardware?.ram_available_gb != null ? `${telemetry.hardware.ram_available_gb.toFixed(1)} GB` : "—"}</strong></div>
                  <div><span>VRAM Total</span><strong>{props.health?.hwinfo?.vram_total_gb ? `${props.health.hwinfo.vram_total_gb.toFixed(1)} GB` : "—"}</strong></div>
                </div>
                {probe && probe.status === "ok" && (
                  <div className="studio-probe-strip">
                    <span>ISA: <strong>{probe.isa || "—"}</strong></span>
                    <span>Q4_0: <strong>{probe.q4_0_gb_s?.toFixed(1) ?? "—"} GB/s</strong></span>
                    <span>Q8_0: <strong>{probe.q8_0_gb_s?.toFixed(1) ?? "—"} GB/s</strong></span>
                    <span>Threads: <strong>{probe.optimal_threads ?? "—"}</strong></span>
                  </div>
                )}
              </section>

              <section className="studio-card">
                <h3>Native Execution Counters</h3>
                <div className="studio-stat-grid">
                  <div><span>Backend</span><strong>{telemetry?.runtime?.backend_actual || telemetry?.active_backend || "—"}</strong></div>
                  <div><span>Kernel</span><strong>{telemetry?.runtime?.kernel || "—"}</strong></div>
                  <div><span>GPU Matmuls</span><strong>{telemetry?.runtime?.gpu_matmul_count ?? "—"}</strong></div>
                  <div><span>CPU Fallbacks</span><strong>{telemetry?.runtime?.cpu_fallback_count ?? "—"}</strong></div>
                  <div><span>Prefix Reused</span><strong>{telemetry?.total_prefix_reused_tokens ?? telemetry?.runtime?.prefix_reused_tokens ?? 0} tok</strong></div>
                  <div><span>Resident VRAM</span><strong>{formatBytes(telemetry?.runtime?.gpu_resident_bytes)}</strong></div>
                  <div><span>Requests</span><strong>{telemetry?.request_count ?? 0}</strong></div>
                  <div><span>Total Generated</span><strong>{telemetry?.total_tokens_generated ?? 0} tok</strong></div>
                </div>
              </section>
            </div>
          )}

          {statusMessage && <div className="studio-status-toast" role="status">{statusMessage}</div>}
        </div>
      </aside>
    </div>
  )
}
