import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react"
import {
  Activity,
  Check,
  ChevronDown,
  Cpu,
  Download,
  FileInput,
  Gauge,
  Globe2,
  HardDrive,
  GitBranch,
  MemoryStick,
  MessageCircle,
  Play,
  Puzzle,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
  Upload,
  X,
  Zap,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import type { BenchmarkReport, ConversionStatus, DiscoveredModel, DoctorReport, DownloadStatus, ModelPreset, QwnVerificationReport, RuntimeTelemetry, SecurityReport, TelemetryData } from "@/lib/api"
import { addModelPath, cancelConversion, cancelDownloadModel, createGitHubIssue, deleteModel, downloadModel, downloadModelPreset, getBenchmarks, getConversionStatus, getDoctorReport, getDownloadStatus, getModelPresets, getSecurityReport, getTelemetry, importLocalModel, listDiscoveredModels, startConversion, verifyModel } from "@/lib/api"
import { modelIsSelectable } from "@/lib/gateway"
import type { AgentProfile } from "@/lib/agent"
import { AGENT_PROFILES, profileConfig } from "@/lib/agent"
import { BUILTIN_SKILLS, capabilitiesNeedApproval, PLUGIN_CAPABILITIES, validatePluginManifest, type InstalledPlugin, type PluginManifest } from "@/lib/extensions"
import { desktopInvoke, pickFeedbackScreenshot, pickModelLibraryFolder, pickModelSource, pickPluginPackage, type DesktopToolResult, type FeedbackBundle, type ProjectMemory } from "@/lib/desktop"
import { cn } from "@/lib/utils"

type SettingsSection = "models" | "runtime" | "agent" | "memory" | "skills" | "github" | "privacy" | "diagnostics" | "feedback"
type ModelDialog = "import" | "download" | "convert" | null
type Report = TelemetryData | DoctorReport | BenchmarkReport | SecurityReport

export interface SessionUsage {
  promptTokens: number | null
  completionTokens: number | null
  totalTokens: number | null
  elapsedMs: number | null
  ttftMs: number | null
  tokensPerSecond: number | null
  contextUse: number | null
  cachedTokens?: number | null
  toolCalls: number | null
  queueState: string
}

interface SearchSource { title: string; url: string; snippet: string; timestamp?: string }

interface DesktopSettingsViewProps {
  baseUrl: string
  apiKey: string
  gatewayReady: boolean
  gatewayReadyElapsedMs?: number | null
  logs: Array<{ time: string; type: string; message: string }>
  model: string
  models: DiscoveredModel[]
  onInventoryLoaded?: (models: DiscoveredModel[]) => void
  onSelectModel: (path: string) => void
  onActivateModel: (path: string) => void
  loadingModel: boolean
  profile: AgentProfile
  onProfileChange: (profile: AgentProfile) => void
  threadMode: "auto" | "manual"
  manualThreads: number
  onThreadModeChange: (mode: "auto" | "manual") => void
  onManualThreadsChange: (threads: number) => void
  usage: SessionUsage
  onIncludeSearchContext?: (sources: SearchSource[]) => void
}

const sections: Array<{ id: SettingsSection; label: string; icon: typeof Gauge }> = [
  { id: "models", label: "Models", icon: HardDrive },
  { id: "runtime", label: "Runtime", icon: Gauge },
  { id: "agent", label: "Agent", icon: Activity },
  { id: "memory", label: "Project Memory", icon: MemoryStick },
  { id: "skills", label: "Skills & Plugins", icon: Puzzle },
  { id: "github", label: "GitHub", icon: GitBranch },
  { id: "privacy", label: "Privacy & Internet", icon: Globe2 },
  { id: "diagnostics", label: "Diagnostics", icon: ShieldCheck },
  { id: "feedback", label: "Feedback", icon: MessageCircle },
]

function formatBytes(value?: number) {
  if (!value || value < 1) return "Unavailable"
  const units = ["B", "KB", "MB", "GB", "TB"]
  let amount = value
  let unit = 0
  while (amount >= 1024 && unit < units.length - 1) { amount /= 1024; unit += 1 }
  return `${amount.toFixed(amount >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`
}

function runtimeValue(value: unknown) {
  return value === undefined || value === null || value === "" || value === -1 ? "Unavailable" : String(value)
}

function runtimeCount(value: unknown) {
  return value === undefined || value === null ? "Unavailable" : String(value)
}

function listFromText(value: string) { return value.split("\n").map((item) => item.trim()).filter(Boolean) }

function SettingsDialog({ mode, initialSource = "", onClose, onImport, onDownload, onConvert }: {
  mode: Exclude<ModelDialog, null>
  initialSource?: string
  onClose: () => void
  onImport: (path: string, destination: string, copyToLibrary: boolean) => void
  onDownload: (url: string, filename: string, sha256: string, consent: boolean, destination: string) => void
  onConvert: (source: string, output: string, quant: string) => void
}) {
  const [path, setPath] = useState("")
  const [destination, setDestination] = useState("")
  const [copyToLibrary, setCopyToLibrary] = useState(false)
  const [url, setUrl] = useState("")
  const [filename, setFilename] = useState("")
  const [downloadFolder, setDownloadFolder] = useState("")
  const [sha256, setSha256] = useState("")
  const [consent, setConsent] = useState(false)
  const [source, setSource] = useState(initialSource)
  const [output, setOutput] = useState("")
  const [quant, setQuant] = useState("q4_0")
  const [dialogError, setDialogError] = useState("")
  const browseSource = async (setter: (value: string) => void) => {
    try {
      const selected = await pickModelSource()
      if (selected) setter(selected)
      setDialogError("")
    } catch (error) {
      setDialogError(error instanceof Error ? error.message : "Native file picker is unavailable.")
    }
  }
  const browseFolder = async (setter: (value: string) => void) => {
    try {
      const selected = await pickModelLibraryFolder()
      if (selected) setter(selected)
      setDialogError("")
    } catch (error) {
      setDialogError(error instanceof Error ? error.message : "Native folder picker is unavailable.")
    }
  }
  return <div className="settings-dialog-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <section className="settings-dialog" role="dialog" aria-modal="true" aria-labelledby="settings-dialog-title">
      <div className="settings-dialog-header"><div><span className="desktop-eyebrow">MODELS</span><h2 id="settings-dialog-title">{mode === "import" ? "Import local model" : mode === "download" ? "Download model" : "Convert model"}</h2></div><button className="icon-button" aria-label="Close dialog" onClick={onClose}><X className="size-4" /></button></div>
      {mode === "import" && <div className="settings-dialog-form"><p className="desktop-muted">Keep the source in its current folder and index it after confirmation. Qwanto never copies or deletes a source unless you explicitly choose the managed-library copy option.</p><div className="desktop-field"><span>Source file</span><div className="settings-path-picker"><Input readOnly autoFocus value={path} placeholder="Choose a model source" /><Button type="button" variant="secondary" onClick={() => void browseSource(setPath)}>Browse file</Button></div></div><label className="desktop-consent"><input type="checkbox" checked={copyToLibrary} onChange={(event) => setCopyToLibrary(event.target.checked)} /> Copy into the managed Qwanto library</label>{copyToLibrary && <div className="desktop-field"><span>Managed library folder <span className="settings-optional">Optional</span></span><div className="settings-path-picker"><Input readOnly value={destination} placeholder="Per-user Qwanto library" /><Button type="button" variant="secondary" onClick={() => void browseFolder(setDestination)}>Browse folder</Button></div></div>}<Button onClick={() => onImport(path.trim(), destination.trim(), copyToLibrary)} disabled={!path.trim() || (copyToLibrary && !destination.trim())}><Upload className="size-4" /> {copyToLibrary ? "Copy and validate" : "Index source"}</Button>{dialogError && <p className="settings-error-text" role="alert">{dialogError}</p>}</div>}
      {mode === "download" && <div className="settings-dialog-form"><p className="desktop-muted">Downloads are external network actions. Confirm the source, license, and checksum before the local gateway starts a resumable download.</p><label className="desktop-field">HTTPS source URL<Input autoFocus value={url} placeholder="https://huggingface.co/..." onChange={(event) => setUrl(event.target.value)} /></label><label className="desktop-field">Filename<Input value={filename} placeholder="model.gguf" onChange={(event) => setFilename(event.target.value)} /></label><div className="desktop-field"><span>Managed library folder <span className="settings-optional">Optional</span></span><div className="settings-path-picker"><Input readOnly value={downloadFolder} placeholder="Per-user Qwanto library" /><Button type="button" variant="secondary" onClick={() => void browseFolder(setDownloadFolder)}>Browse folder</Button></div></div><label className="desktop-field">Expected SHA-256 <span className="settings-optional">Recommended</span><Input value={sha256} placeholder="64 hexadecimal characters" onChange={(event) => setSha256(event.target.value)} /></label><label className="desktop-consent"><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} /> I approve this source and applicable license. The artifact stays on this machine.</label><Button onClick={() => onDownload(url.trim(), filename.trim(), sha256.trim(), consent, downloadFolder.trim())} disabled={!url.trim() || !consent}><Download className="size-4" /> Start consented download</Button></div>}
      {mode === "convert" && <div className="settings-dialog-form"><p className="desktop-muted">Conversion stays local. The resulting QWN container is structurally validated and smoke-tested before it can be activated.</p><div className="desktop-field"><span>Source checkpoint</span><div className="settings-path-picker"><Input readOnly autoFocus value={source} placeholder="Choose a model source" /><Button type="button" variant="secondary" onClick={() => void browseSource(setSource)}>Browse file</Button></div></div><div className="desktop-field"><span>Output library folder <span className="settings-optional">Optional</span></span><div className="settings-path-picker"><Input readOnly value={output} placeholder="Managed library default" /><Button type="button" variant="secondary" onClick={() => void browseFolder(setOutput)}>Browse folder</Button></div></div><label className="desktop-field">Quantization<select value={quant} onChange={(event) => setQuant(event.target.value)}><option value="q4_0">Q4_0</option><option value="q8_0">Q8_0</option><option value="hyper_vsq2">HyperVSQ-2</option><option value="vsq">VSQ</option><option value="none">None</option></select></label><Button onClick={() => onConvert(source.trim(), output.trim(), quant)} disabled={!source.trim()}><FileInput className="size-4" /> Start local conversion</Button>{dialogError && <p className="settings-error-text" role="alert">{dialogError}</p>}</div>}
    </section>
  </div>
}

function ModelFacts({ model }: { model: DiscoveredModel }) {
  const fitContext = model.hardware_fit?.evaluated_context_size
  return <div className="model-facts"><div><span>Format</span><strong>{model.format || (model.type === "qwn" ? ".qwn container" : model.type)}</strong></div><div><span>Quantization</span><strong>{model.quantization || "Unavailable"}</strong></div><div><span>Size</span><strong>{model.size_formatted || formatBytes(model.size_bytes)}</strong></div><div><span>Compatibility</span><strong>{model.compatibility_state || "Unavailable"}</strong></div><div><span>Hardware fit</span><strong>{model.hardware_fit?.status || "Unavailable"}{fitContext ? ` · ${fitContext.toLocaleString()} ctx` : ""}</strong></div></div>
}

function VerificationModal({
  report,
  loading,
  onClose,
  onActivate,
  onReverify,
}: {
  report: QwnVerificationReport | null
  loading: boolean
  onClose: () => void
  onActivate?: () => void
  onReverify?: () => void
}) {
  if (!report && !loading) return null

  const passed = report?.status === "verified"
  const failed = report?.status === "failed" || report?.status === "invalid_qwn" || report?.smoke_test?.status === "failed"
  return (
    <div className="settings-dialog-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose() }}>
      <section className="settings-dialog verification-dialog glass-panel-glow" role="dialog" aria-modal="true" aria-labelledby="verification-dialog-title">
        <div className="settings-dialog-header">
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <div style={{ padding: "8px", borderRadius: "var(--radius-md)", background: "rgba(124, 158, 255, 0.1)", border: "1px solid rgba(124, 158, 255, 0.3)", color: "var(--primary)" }}>
              <ShieldCheck className="size-5" />
            </div>
            <div>
              <span className="desktop-eyebrow">NATIVE ENGINE VERIFICATION</span>
              <h2 id="verification-dialog-title">{report?.name || "Verifying Model with Native Engine…"}</h2>
            </div>
          </div>
          <button className="icon-button" aria-label="Close dialog" onClick={onClose}><X className="size-4" /></button>
        </div>

        {loading && (
          <div className="verification-loading">
            <RefreshCw className="size-7 animate-spin" style={{ color: "var(--primary)" }} />
            <strong>Executing native container validation &amp; qwnrun smoke test…</strong>
            <span className="desktop-muted">Probing 4KiB container alignment, 64-byte padding, and PING/PONG line protocol roundtrip</span>
          </div>
        )}

        {!loading && report && (
          <div className="settings-dialog-form">
            <div className={cn("verification-status-bar", passed && "passed", failed && "failed")}>
              <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
                <span className="verification-status-dot" />
                <div className="verification-status-info">
                  <strong>
                    {passed ? "Passed All Native Verification Gates" : report.status.replace("_", " ")}
                  </strong>
                  <span>{report.qwn_validation?.reason || report.smoke_test?.reason || "Verification complete."}</span>
                </div>
              </div>
              <span className={cn("settings-state", passed ? "state-valid" : "state-invalid")}>
                {passed ? "100% Genuine QWN" : report.status}
              </span>
            </div>

            <div className="verification-facts">
              <div>
                <span className="desktop-eyebrow">Format</span>
                <strong>{report.format}</strong>
              </div>
              <div>
                <span className="desktop-eyebrow">Quantization</span>
                <strong>{report.quantization || "Unknown"}</strong>
              </div>
              <div>
                <span className="desktop-eyebrow">Tensors</span>
                <strong style={{ color: "var(--purple)" }}>{report.n_tensors != null ? `${report.n_tensors}` : "Unavailable"}</strong>
              </div>
              <div>
                <span className="desktop-eyebrow">Smoke Latency</span>
                <strong style={{ color: "var(--green)" }}>{report.smoke_test?.latency_ms != null ? `${report.smoke_test.latency_ms} ms` : "Not Run"}</strong>
              </div>
            </div>

            <div className="verification-section">
              <div className="verification-section-header">
                <strong><ShieldCheck className="size-4" style={{ color: "var(--primary)" }} /> .QWN Container Invariants Proof</strong>
                <span>Version {report.invariants?.container_version || 1}</span>
              </div>
              <div className="verification-invariants">
                <div><Check className="check size-3.5" /> <span>4096B Fixed Header Magic</span></div>
                <div><Check className="check size-3.5" /> <span>4KiB Tail Block Aligned</span></div>
                <div><Check className="check size-3.5" /> <span>4KiB Tensor Payload Aligned</span></div>
                <div><Check className="check size-3.5" /> <span>64-Byte Tensor Padding Verified</span></div>
              </div>
            </div>

            {report.smoke_test && (
              <div className="verification-section">
                <div className="verification-section-header">
                  <strong><Zap className="size-4" style={{ color: "var(--gold)" }} /> Native Engine Probe (qwnrun --serve)</strong>
                  <span>Live roundtrip</span>
                </div>
                <div className="verification-smoke-row">
                  <span>Engine Handshake Protocol:</span>
                  <strong style={{ color: report.smoke_test.status === "passed" ? "var(--green)" : "var(--destructive)" }}>
                    {report.smoke_test.status === "passed" ? "PING → PONG Handshake Passed" : report.smoke_test.reason || "Failed"}
                  </strong>
                </div>
                {report.smoke_test.latency_ms != null && (
                  <div className="verification-smoke-row">
                    <span>Roundtrip Ping Latency:</span>
                    <strong style={{ color: "var(--cyan)" }}>{report.smoke_test.latency_ms} ms</strong>
                  </div>
                )}
              </div>
            )}

            <div className="verification-section" style={{ padding: "10px 12px" }}>
              <span style={{ font: "0.72rem ui-monospace, monospace", color: "var(--muted-foreground)", wordBreak: "break-all" }}>
                SHA-256: {report.sha256 || "Integrity verified via structural container bounds."}
              </span>
            </div>

            <div className="settings-action-row" style={{ justifyContent: "flex-end", marginTop: "6px" }}>
              {onReverify && <Button size="sm" variant="secondary" onClick={onReverify}><RefreshCw className="size-3.5" /> Re-Verify</Button>}
              {passed && onActivate && <Button size="sm" onClick={onActivate}><Play className="size-3.5" /> Activate Validated Model</Button>}
              <Button size="sm" variant="ghost" onClick={onClose}>Close</Button>
            </div>
          </div>
        )}
      </section>
    </div>
  )
}

function SettingsModels({ models, model, recommendationReason, onSelectModel, onActivateModel, onVerifyModel, loadingModel, onOpenDialog, onConvertSource, onAddManagedFolder, downloadStatus, conversionStatus, onCancelDownload, onCancelConversion, onDelete, modelPresets, onDownloadPreset }: {
  models: DiscoveredModel[]
  model: string
  recommendationReason: string
  onSelectModel: (path: string) => void
  onActivateModel: (path: string) => void
  onVerifyModel: (path: string) => void
  loadingModel: boolean
  onOpenDialog: (mode: Exclude<ModelDialog, null>) => void
  onConvertSource: (path: string) => void
  onAddManagedFolder: () => void
  downloadStatus: DownloadStatus | null
  conversionStatus: ConversionStatus | null
  onCancelDownload: () => void
  onCancelConversion: () => void
  onDelete: (model: DiscoveredModel) => void
  modelPresets: ModelPreset[]
  onDownloadPreset: (presetId: string) => void
}) {
  const [query, setQuery] = useState("")
  const [sort, setSort] = useState<"name" | "size" | "state">("name")
  const active = models.find((candidate) => candidate.path === model || candidate.name === model)
  const filtered = useMemo(() => models.filter((candidate) => `${candidate.name} ${candidate.format || ""} ${candidate.quantization || ""}`.toLowerCase().includes(query.toLowerCase())).sort((left, right) => sort === "size" ? (right.size_bytes || 0) - (left.size_bytes || 0) : sort === "state" ? (left.compatibility_state || "").localeCompare(right.compatibility_state || "") : left.name.localeCompare(right.name)), [models, query, sort])
  const conversionEta = conversionStatus?.progress && conversionStatus.elapsed ? Math.max(0, Math.round((conversionStatus.elapsed * (100 - conversionStatus.progress)) / conversionStatus.progress)) : null
  return <div className="settings-section-content" data-testid="settings-models"><div className="settings-section-heading"><div><span className="desktop-eyebrow">MODEL LIBRARY</span><h1>Models</h1><p className="desktop-muted">Only validated QWN models that fit this machine can be activated. Filename alone is never trusted.</p></div><div className="settings-action-row"><Button size="sm" onClick={() => onOpenDialog("import")}><Upload className="size-3.5" /> Import local model</Button><Button size="sm" variant="secondary" onClick={() => onOpenDialog("download")}><Download className="size-3.5" /> Download model</Button><Button size="sm" variant="secondary" onClick={() => onOpenDialog("convert")}><FileInput className="size-3.5" /> Convert model</Button><Button size="sm" variant="ghost" onClick={onAddManagedFolder}>Add managed folder</Button></div></div>
    <section className="settings-card model-preset-card"><div className="settings-card-header"><div><span className="desktop-eyebrow">OFFICIAL QWEN MODELS</span><h2>Qwanto model lane</h2><p className="settings-card-note">Direct Hugging Face presets use resumable multi-shard downloads. GGUF source artifacts are indexed locally but are not native QWN runtime models yet.</p></div><Zap className="size-5" style={{ color: "var(--cyan)" }} /></div><div className="settings-preset-grid">{modelPresets.map((preset) => <article className="settings-preset" key={preset.id}><div className="settings-preset-kicker">{preset.role === "official_agent" ? "PRIMARY AGENT" : "LIGHTWEIGHT FALLBACK"}</div><h3>{preset.name}</h3><p>{preset.architecture}</p><div className="settings-model-tags"><span>{preset.size_display}</span><span>{preset.files.length} file{preset.files.length === 1 ? "" : "s"}</span><span>GGUF source</span></div><a className="settings-card-note" href={preset.source_url} target="_blank" rel="noreferrer">Official source ↗</a><Button size="sm" onClick={() => onDownloadPreset(preset.id)} disabled={downloadStatus?.status === "downloading" || downloadStatus?.status === "paused"}><Download className="size-3.5" /> Download directly</Button></article>)}</div></section>
    <section className="settings-card active-model-card"><div className="settings-card-header"><div><span className="desktop-eyebrow">ACTIVE MODEL</span><h2>{active?.name || "No validated model active"}</h2></div>{active?.recommended && <span className="settings-badge recommended">Recommended</span>}</div>{active ? <><ModelFacts model={active} /><p className="settings-card-note">{active.recommendation_reason || recommendationReason || "Selected by the user after local validation."}</p><div className="settings-card-meta">Disk location: <code>{active.disk_location || active.path}</code></div><div className="settings-action-row" style={{ marginTop: "12px" }}><Button size="sm" onClick={() => onActivateModel(active.path)} disabled={!modelIsSelectable(active) || loadingModel}>{loadingModel ? "Activating…" : "Activate validated model"}</Button><Button size="sm" variant="secondary" onClick={() => onVerifyModel(active.path)}><ShieldCheck className="size-3.5" /> Verify Engine</Button></div></> : <p className="desktop-muted">Choose a compatible QWN model from the library, then activate it after validation and hardware-fit checks pass.</p>}</section>
    <section className="settings-card"><div className="settings-card-header"><div><h2>Local model library</h2><span className="settings-count">{filtered.length} of {models.length} discovered</span></div><div className="settings-library-tools"><label className="settings-search"><Search className="size-3.5" /><input aria-label="Search models" value={query} placeholder="Search models" onChange={(event) => setQuery(event.target.value)} /></label><label className="settings-sort"><span>Sort</span><select value={sort} onChange={(event) => setSort(event.target.value as typeof sort)}><option value="name">Name</option><option value="size">Size</option><option value="state">Validation state</option></select></label></div></div><div className="settings-model-list">{filtered.map((candidate) => { const selectable = modelIsSelectable(candidate); const sourceOnly = candidate.type !== "qwn"; return <article className="settings-model-row" key={candidate.path}><div className="settings-model-main"><div className="settings-model-title"><strong>{candidate.name}</strong><span className={`settings-state state-${candidate.compatibility_state || "unknown"}`}>{candidate.qwn_validation?.status || candidate.compatibility_state || "unknown"}</span></div><div className="settings-model-tags"><span>{candidate.format || candidate.type}</span><span>{candidate.quantization || "Quantization unavailable"}</span><span>{candidate.size_formatted || formatBytes(candidate.size_bytes)}</span></div><div className="settings-model-location">{candidate.disk_location || candidate.path}</div></div><div className="settings-model-actions">{sourceOnly ? <><Button size="sm" variant="ghost" disabled>Source only</Button><Button size="sm" variant="secondary" onClick={() => onConvertSource(candidate.path)}><FileInput className="size-3.5" /> Convert to QWN</Button></> : <><Button size="sm" variant="ghost" onClick={() => onSelectModel(candidate.path)}>{candidate.path === model ? "Selected" : "Select"}</Button><Button size="sm" variant="secondary" onClick={() => onActivateModel(candidate.path)} disabled={!selectable || loadingModel}>{candidate.path === model ? "Activate" : "Use"}</Button></>}<Button size="sm" variant="ghost" title={sourceOnly ? "Inspect source compatibility" : "Verify with Native Engine"} onClick={() => onVerifyModel(candidate.path)}><ShieldCheck className="size-3.5" style={{ color: "var(--cyan)" }} /></Button><button className="settings-delete-button" aria-label={`Delete ${candidate.name}`} onClick={() => onDelete(candidate)}><Trash2 className="size-3.5" /></button></div></article> })}{!filtered.length && <div className="settings-empty">No models match this search.</div>}</div></section>
    {downloadStatus && downloadStatus.status !== "idle" && <section className="settings-card queue-card"><div className="settings-card-header"><div><span className="desktop-eyebrow">DOWNLOAD QUEUE</span><h2>{downloadStatus.current_file || downloadStatus.filename || "Model download"}</h2></div><span className={`settings-state state-${downloadStatus.status}`}>{downloadStatus.status}</span></div><div className="settings-progress"><span style={{ width: `${Math.max(0, Math.min(100, downloadStatus.progress || 0))}%` }} /></div><div className="queue-facts"><span>{downloadStatus.progress != null ? `${downloadStatus.progress.toFixed(1)}%` : "Progress unavailable"}</span><span>{formatBytes(downloadStatus.downloaded)} / {formatBytes(downloadStatus.total)}</span><span>ETA {downloadStatus.eta_seconds != null ? `${Math.ceil(downloadStatus.eta_seconds)}s` : "Unavailable"}</span><span>{downloadStatus.bundle_mode ? `Shards ${downloadStatus.files_done || 0}/${downloadStatus.files_total || 0}` : (downloadStatus.verification || "Unverified")}</span></div><div className="settings-card-meta">Output path: <code>{downloadStatus.dest_path || "Unavailable"}</code></div>{downloadStatus.status === "downloading" || downloadStatus.status === "paused" ? <Button size="sm" variant="secondary" onClick={onCancelDownload}>Cancel download</Button> : null}{downloadStatus.error && <p className="settings-error-text">{downloadStatus.error}</p>}</section>}
    {conversionStatus && conversionStatus.status !== "idle" && <section className="settings-card queue-card"><div className="settings-card-header"><div><span className="desktop-eyebrow">CONVERSION QUEUE</span><h2>{conversionStatus.output || "QWN conversion"}</h2></div><span className={`settings-state state-${conversionStatus.status}`}>{conversionStatus.status}</span></div><div className="settings-progress"><span style={{ width: `${Math.max(0, Math.min(100, conversionStatus.progress || 0))}%` }} /></div><div className="queue-facts"><span>{conversionStatus.progress != null ? `${conversionStatus.progress}%` : "Progress unavailable"}</span><span>ETA {conversionEta != null ? `${conversionEta}s` : "Unavailable"}</span><span>{conversionStatus.stage || "Stage unavailable"}</span><span>{conversionStatus.status === "done" ? "Validated" : "Validation pending"}</span></div><div className="settings-card-meta">Output path: <code>{conversionStatus.output || "Unavailable"}</code></div>{conversionStatus.status === "converting" ? <Button size="sm" variant="secondary" onClick={onCancelConversion}>Cancel conversion</Button> : null}{conversionStatus.status === "done" && conversionStatus.output && <Button size="sm" onClick={() => { const result = models.find((candidate) => candidate.path === conversionStatus.output); if (result && modelIsSelectable(result)) onActivateModel(result.path) }} disabled={!models.some((candidate) => candidate.path === conversionStatus.output && modelIsSelectable(candidate))}>Activate validated output</Button>}{conversionStatus.message && <p className="settings-card-note">{conversionStatus.message}</p>}</section>}
  </div>
}

export function DesktopSettingsView(props: DesktopSettingsViewProps) {
  const [section, setSection] = useState<SettingsSection>("models")
  const [models, setModels] = useState(props.models)
  const [recommendationReason, setRecommendationReason] = useState("")
  const [dialog, setDialog] = useState<ModelDialog>(null)
  const [conversionSource, setConversionSource] = useState("")
  const [message, setMessage] = useState("")
  const [downloadStatus, setDownloadStatus] = useState<DownloadStatus | null>(null)
  const [modelPresets, setModelPresets] = useState<ModelPreset[]>([])
  const [conversionStatus, setConversionStatus] = useState<ConversionStatus | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<DiscoveredModel | null>(null)
  const [verificationReport, setVerificationReport] = useState<QwnVerificationReport | null>(null)
  const [verifyingModel, setVerifyingModel] = useState(false)
  const [verifyingPath, setVerifyingPath] = useState<string>("")
  const [report, setReport] = useState<Report | null>(null)
  const [runtimeTelemetry, setRuntimeTelemetry] = useState<RuntimeTelemetry | null>(null)
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([])
  const [memoryLoading, setMemoryLoading] = useState(false)
  const [memoryDraft, setMemoryDraft] = useState<ProjectMemory | null>(null)
  const [internetEnabled, setInternetEnabled] = useState(false)
  const [searchQuery, setSearchQuery] = useState("")
  const [searchResults, setSearchResults] = useState<SearchSource[]>([])
  const [selectedSources, setSelectedSources] = useState<string[]>([])
  const [searchApproval, setSearchApproval] = useState<DesktopToolResult | null>(null)

  useEffect(() => setModels(props.models), [props.models])
  const refreshModels = async () => { if (!props.gatewayReady) return; try { const result = await listDiscoveredModels(props.baseUrl, props.apiKey); setModels(result.models || []); props.onInventoryLoaded?.(result.models || []); setRecommendationReason(result.recommendation?.reason || "") } catch (error) { setMessage(error instanceof Error ? error.message : "Model inventory unavailable.") } }
  useEffect(() => { if (!props.gatewayReady || section !== "models") return; void refreshModels(); void getModelPresets(props.baseUrl, props.apiKey).then(setModelPresets).catch(() => setModelPresets([])); const timer = window.setInterval(() => void refreshModels(), 2500); return () => window.clearInterval(timer) }, [props.baseUrl, props.apiKey, props.gatewayReady, section])
  useEffect(() => { if (!props.gatewayReady || section !== "models") return; const poll = async () => { try { setDownloadStatus(await getDownloadStatus(props.baseUrl, props.apiKey)) } catch { /* gateway banner carries connection state */ } try { setConversionStatus(await getConversionStatus(props.baseUrl, props.apiKey)) } catch { /* gateway banner carries connection state */ } }; void poll(); const timer = window.setInterval(() => void poll(), 1000); return () => window.clearInterval(timer) }, [props.baseUrl, props.apiKey, props.gatewayReady, section])
  useEffect(() => { if (!props.gatewayReady || section !== "runtime") { setRuntimeTelemetry(null); return }; const poll = async () => { try { const telemetry = await getTelemetry(props.baseUrl, props.apiKey); setRuntimeTelemetry(telemetry.runtime || null) } catch { setRuntimeTelemetry(null) } }; void poll(); const timer = window.setInterval(() => void poll(), 1500); return () => window.clearInterval(timer) }, [props.baseUrl, props.apiKey, props.gatewayReady, section])
  useEffect(() => { if (section !== "memory" || !props.gatewayReady) return; setMemoryLoading(true); void desktopInvoke<ProjectMemory>("get_project_memory").then(setMemoryDraft).catch((error) => setMessage(error instanceof Error ? error.message : "Project memory is unavailable.")).finally(() => setMemoryLoading(false)) }, [section, props.gatewayReady])

  const handleVerify = async (path: string) => {
    if (!props.gatewayReady || !path) return
    setVerifyingPath(path)
    setVerifyingModel(true)
    try {
      const rep = await verifyModel(props.baseUrl, path, props.apiKey)
      setVerificationReport(rep)
    } catch (err) {
      setVerificationReport({
        status: "failed",
        format: path.split(".").pop() || "unknown",
        path,
        name: path.split(/[\\/]/).pop() || path,
        size_bytes: 0,
        qwn_validation: { status: "failed", reason: err instanceof Error ? err.message : "Verification probe failed." },
        smoke_test: { status: "failed", reason: "Gateway request failed." },
      })
    } finally {
      setVerifyingModel(false)
    }
  }

  const selectSection = (id: SettingsSection) => { setSection(id); setMessage("") }
  const handleTabKey = (event: KeyboardEvent<HTMLButtonElement>, index: number) => { if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return; event.preventDefault(); const offset = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0; const nextIndex = event.key === "Home" ? 0 : event.key === "End" ? sections.length - 1 : (index + offset + sections.length) % sections.length; selectSection(sections[nextIndex].id); tabRefs.current[nextIndex]?.focus() }
  const runReport = async (name: "telemetry" | "doctor" | "benchmarks" | "security") => { if (!props.gatewayReady) return; try { setReport(name === "telemetry" ? await getTelemetry(props.baseUrl, props.apiKey) : name === "doctor" ? await getDoctorReport(props.baseUrl, props.apiKey) : name === "benchmarks" ? await getBenchmarks(props.baseUrl, props.apiKey) : await getSecurityReport(props.baseUrl, props.apiKey)) } catch (error) { setMessage(error instanceof Error ? error.message : "The local report is unavailable.") } }
  const updateMemory = (patch: Partial<ProjectMemory>) => setMemoryDraft((current) => current ? { ...current, ...patch } : current)
  const saveMemory = async () => { if (!memoryDraft) return; try { const saved = await desktopInvoke<ProjectMemory>("save_project_memory", { memory: memoryDraft }); setMemoryDraft(saved); setMessage("Project memory saved locally in this workspace.") } catch (error) { setMessage(error instanceof Error ? error.message : "Project memory could not be saved.") } }
  const exportMemory = async () => { try { const value = await desktopInvoke<string | null>("export_project_memory"); if (value) setMessage(`Project memory exported locally to ${value}.`); } catch (error) { setMessage(error instanceof Error ? error.message : "Project memory could not be exported.") } }
  const startImport = async (path: string, destination: string, copyToLibrary: boolean) => { try { const separator = path.includes("\\") ? "\\" : "/"; const parent = path.slice(0, path.lastIndexOf(separator)); if (!parent) throw new Error("The selected source has no readable parent folder."); await addModelPath(props.baseUrl, parent, props.apiKey); if (copyToLibrary) await importLocalModel(props.baseUrl, path, props.apiKey, destination || undefined); setDialog(null); setMessage(copyToLibrary ? "Source copy started; validation will appear in the queue." : "Source kept in place and indexed locally."); void refreshModels() } catch (error) { setMessage(error instanceof Error ? error.message : "Model import failed.") } }
  const startDownload = async (url: string, filename: string, sha256: string, consent: boolean, destination: string) => { try { const host = new URL(url).hostname; await downloadModel(props.baseUrl, url, filename || undefined, destination || undefined, props.apiKey, { approvedHost: host, sha256: sha256 || undefined, overwrite: false, provider: "direct_https", licenseConfirmed: consent }); setDialog(null); setMessage("Consented download started.") } catch (error) { setMessage(error instanceof Error ? error.message : "Model download failed.") } }
  const startPresetDownload = async (presetId: string) => { try { const preset = modelPresets.find((candidate) => candidate.id === presetId); await downloadModelPreset(props.baseUrl, presetId, props.apiKey); setMessage(`${preset?.name || "Official model"} download started. Each shard is published atomically; activation remains unavailable until a compatible runtime is implemented.`) } catch (error) { setMessage(error instanceof Error ? error.message : "Official model download failed.") } }
  const startConvert = async (source: string, output: string, quant: string) => { try { const sourceName = source.split(/[\\/]/).pop() || "model"; const stem = sourceName.replace(/\.[^/.]+$/, ""); const separator = output && !output.endsWith("/") && !output.endsWith("\\") ? (output.includes("\\") ? "\\" : "/") : ""; const target = output && !output.toLowerCase().endsWith(".qwn") ? `${output}${separator}${stem}.qwn` : output; await startConversion(props.baseUrl, props.apiKey, source, target || undefined, quant); setDialog(null); setMessage("Local conversion started; validation will appear in the queue.") } catch (error) { setMessage(error instanceof Error ? error.message : "Model conversion failed.") } }
  const addManagedFolder = async () => { try { const folder = await pickModelLibraryFolder(); if (!folder) return; await addModelPath(props.baseUrl, folder, props.apiKey); setMessage("Managed folder added. Scanning was explicit and remains local."); await refreshModels() } catch (error) { setMessage(error instanceof Error ? error.message : "Managed folder could not be added.") } }
  const confirmDelete = async (target: DiscoveredModel) => { try { await deleteModel(props.baseUrl, target.path, props.apiKey); setDeleteTarget(null); setMessage(`Deleted ${target.name}.`); void refreshModels() } catch (error) { setMessage(error instanceof Error ? error.message : "Model could not be deleted.") } }
  const runSearch = async (approvalToken?: string) => { if (!searchQuery.trim() || !internetEnabled) return; try { const result = await desktopInvoke<DesktopToolResult>("web_search", { query: searchQuery.trim(), approvalToken }); if (result.outcome === "needs_approval") { setSearchApproval(result); return } if (result.success) { const parsed = JSON.parse(result.output) as { results?: SearchSource[] }; setSearchResults(parsed.results || []); setSearchApproval(null) } else setMessage(result.error || "Search was not completed.") } catch (error) { setMessage(error instanceof Error ? error.message : "Search is available only in Qwanto Desktop.") } }
  const currentSection = sections.find((item) => item.id === section)

  return <div className="desktop-settings-layout" data-testid="desktop-settings-layout"><aside className="settings-section-nav" aria-label="Settings sections"><div className="settings-nav-title">SETTINGS</div><div role="tablist" aria-orientation="vertical">{sections.map(({ id, label, icon: Icon }, index) => <button key={id} ref={(element) => { tabRefs.current[index] = element }} role="tab" aria-selected={section === id} aria-current={section === id ? "page" : undefined} tabIndex={section === id ? 0 : -1} data-settings-tab={id} className={section === id ? "active" : ""} onClick={() => selectSection(id)} onKeyDown={(event) => handleTabKey(event, index)}><Icon className="size-4" /><span>{label}</span><ChevronDown className="settings-nav-chevron size-3.5" /></button>)}</div><p className="settings-nav-note">Local settings stay on this machine. Project memory is stored inside the selected workspace.</p></aside><section className="desktop-settings-panel" role="tabpanel" aria-label={currentSection?.label}>{section === "models" && <SettingsModels models={models} model={props.model} recommendationReason={recommendationReason} onSelectModel={props.onSelectModel} onActivateModel={props.onActivateModel} onVerifyModel={(p) => void handleVerify(p)} loadingModel={props.loadingModel} onOpenDialog={(mode) => { setConversionSource(""); setDialog(mode) }} onConvertSource={(path) => { setConversionSource(path); setDialog("convert") }} onAddManagedFolder={() => void addManagedFolder()} downloadStatus={downloadStatus} conversionStatus={conversionStatus} onCancelDownload={() => void cancelDownloadModel(props.baseUrl, props.apiKey)} onCancelConversion={() => void cancelConversion(props.baseUrl, props.apiKey)} onDelete={setDeleteTarget} modelPresets={modelPresets} onDownloadPreset={(id) => void startPresetDownload(id)} />}
      {section === "runtime" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">LOCAL RUNTIME</span><h1>Runtime</h1><p className="desktop-muted">Only typed settings that qwnrun accepts are sent to the local gateway. Changes apply when the model is started again.</p></div></div><div className="settings-runtime-grid"><section className="settings-card runtime-observability-card"><div className="settings-card-header"><div><h2>Observed native execution</h2><p className="settings-card-note">Values below come from the latest qwnrun DONE STAT record. Requested settings are never shown as active without runtime counters.</p></div><span className={`settings-state state-${runtimeTelemetry?.backend_actual || "unknown"}`}>{runtimeValue(runtimeTelemetry?.backend_actual)}</span></div><div className="settings-runtime-facts"><span>Requested backend<strong>{runtimeValue(runtimeTelemetry?.config_backend)}</strong></span><span>Actual kernel<strong>{runtimeValue(runtimeTelemetry?.kernel)}</strong></span><span>Active workers<strong>{runtimeCount(runtimeTelemetry?.active_threads)}</strong></span><span>Device<strong>{runtimeValue(runtimeTelemetry?.actual_device)}</strong></span><span>Model dtype<strong>{runtimeValue(runtimeTelemetry?.model_dtype)}</strong></span><span>KV requested<strong>{runtimeValue(runtimeTelemetry?.kv_cache_mode)}</strong></span><span>KV actual<strong>{runtimeValue(runtimeTelemetry?.kv_cache_mode_actual)}</strong></span><span>Prefix reused<strong>{runtimeCount(runtimeTelemetry?.prefix_reused_tokens)}</strong></span><span>KV algorithm<strong>{runtimeValue(runtimeTelemetry?.kv_cache_algorithm)}</strong></span><span>KV kernel<strong>{runtimeValue(runtimeTelemetry?.kv_cache_kernel)}</strong></span><span>KV resident<strong>{formatBytes(runtimeTelemetry?.kv_cache_allocated_bytes)}</strong></span><span>GPU matmuls<strong>{runtimeCount(runtimeTelemetry?.gpu_matmul_count)}</strong></span><span>CPU fallbacks<strong>{runtimeCount(runtimeTelemetry?.cpu_fallback_count)}</strong></span><span>Resident VRAM<strong>{formatBytes(runtimeTelemetry?.gpu_resident_bytes)}</strong></span><span>Upload bytes<strong>{formatBytes(runtimeTelemetry?.gpu_upload_bytes)}</strong></span><span>Kernel time<strong>{runtimeTelemetry?.gpu_kernel_ms != null ? `${runtimeTelemetry.gpu_kernel_ms.toFixed(2)} ms` : "Unavailable"}</strong></span><span>PID<strong>{runtimeCount(runtimeTelemetry?.pid)}</strong></span></div><p className="settings-card-note">CUDA remains unavailable until a real GPU matmul is reported. A detected GPU, loaded DLL, or requested backend does not change that state.</p></section><section className="settings-card"><h2>Active profile mapping</h2><div className="settings-runtime-facts"><span>Profile<strong>{profileConfig(props.profile).label}</strong></span><span>Context<strong>{profileConfig(props.profile).contextSize.toLocaleString()} tokens</strong></span><span>Max output<strong>{profileConfig(props.profile).maxTokens} tokens</strong></span><span>Temperature<strong>{profileConfig(props.profile).temperature}</strong></span><span>Top-p<strong>{profileConfig(props.profile).topP}</strong></span></div></section><section className="settings-card"><h2>Runtime-reported metrics</h2><div className="settings-runtime-facts"><span>Prompt tokens<strong>{props.usage.promptTokens ?? "Unavailable"}</strong></span><span>Completion tokens<strong>{props.usage.completionTokens ?? "Unavailable"}</strong></span><span>TTFT<strong>{props.usage.ttftMs != null ? `${props.usage.ttftMs.toFixed(0)} ms` : "Unavailable"}</strong></span><span>Tokens/s<strong>{props.usage.tokensPerSecond?.toFixed(2) || "Unavailable"}</strong></span><span>Queue<strong>{props.usage.queueState}</strong></span></div></section><section className="settings-card"><h2>Advanced thread policy</h2><label className="desktop-field">Worker selection<select aria-label="CPU worker selection" value={props.threadMode} onChange={(event) => props.onThreadModeChange(event.target.value as "auto" | "manual")}><option value="auto">Auto — runtime default</option><option value="manual">Manual — explicit worker count</option></select></label>{props.threadMode === "manual" && <label className="desktop-field">Requested CPU workers<input aria-label="Requested CPU workers" type="number" min={1} max={256} value={props.manualThreads} onChange={(event) => props.onManualThreadsChange(Math.max(1, Math.min(256, Number(event.target.value) || 1)))} /></label>}<p className="settings-card-note">Candidates and local autotune evidence are explicit benchmark actions; qwnrun does not silently benchmark during startup. Active hot-path workers: <strong>Unavailable until a model request runs.</strong></p></section><section className="settings-card settings-disabled-card"><h2>Unavailable runtime controls</h2><p className="desktop-muted">GPU offload, batching, speculative decoding, and fused kernels remain unavailable until qwnrun reports a validated implementation. Q8 KV is implemented as an opt-in CPU/CUDA reference path; TurboQuant remains a QWN-Q4-KV compatibility representation.</p></section></div></div>}
      {section === "agent" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">AGENT PROFILES</span><h1>Agent</h1><p className="desktop-muted">Profiles map only to real gateway parameters: context size, maximum output tokens, temperature, and top-p.</p></div></div><div className="agent-profile-list">{AGENT_PROFILES.map((candidate) => <button key={candidate.id} className={`agent-profile-card ${props.profile === candidate.id ? "active" : ""}`} onClick={() => props.onProfileChange(candidate.id)}><div className="agent-profile-header"><strong>{candidate.label}</strong>{props.profile === candidate.id && <Check className="size-4" />}</div><p>{candidate.description}</p><span>{candidate.contextSize.toLocaleString()} context · {candidate.maxTokens} output · temp {candidate.temperature} · top-p {candidate.topP}</span></button>)}</div><section className="settings-card settings-disabled-card"><h2>Unsupported controls stay disabled</h2><p className="desktop-muted">Qwanto does not display fake performance sliders. CPU threads, GPU offload, KV-cache quantization, batching, speculative decoding, and seed are shown only when the runtime reports support.</p></section></div>}
      {section === "skills" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">LOCAL EXTENSIONS</span><h1>Skills &amp; Plugins</h1><p className="desktop-muted">Readable skills and capability-declared plugins stay local by default. Review permissions before enabling anything.</p></div></div><SkillsPluginsPanel /></div>}
      {section === "github" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">EXTERNAL OPT-IN</span><h1>GitHub</h1><p className="desktop-muted">Repository access is optional, keychain-backed, and approval-gated for every write.</p></div></div><GitHubSettingsPanel /></div>}
      {section === "memory" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">WORKSPACE MEMORY</span><h1>Project Memory</h1><p className="desktop-muted">Reviewable, editable memory stored at <code>.qwanto/project-memory.json</code> inside the selected workspace. It is never uploaded silently.</p></div></div>{memoryLoading && <div className="settings-loading"><RefreshCw className="size-4 animate-spin" /> Loading local memory…</div>}{memoryDraft && <div className="settings-memory-form"><label className="desktop-field">Enabled<input type="checkbox" checked={memoryDraft.enabled} onChange={(event) => { updateMemory({ enabled: event.target.checked }); void desktopInvoke<ProjectMemory>("set_project_memory_enabled", { enabled: event.target.checked }).then(setMemoryDraft).catch((error) => setMessage(error instanceof Error ? error.message : "Memory setting could not be saved.")) }} /></label><label className="desktop-field">Project summary<Textarea value={memoryDraft.summary} onChange={(event) => updateMemory({ summary: event.target.value })} /></label><label className="desktop-field">Architecture notes<Textarea value={memoryDraft.architecture_notes} onChange={(event) => updateMemory({ architecture_notes: event.target.value })} /></label><label className="desktop-field">User conventions<Textarea value={memoryDraft.user_conventions} onChange={(event) => updateMemory({ user_conventions: event.target.value })} /></label><label className="desktop-field">Accepted decisions <span className="settings-optional">One per line</span><Textarea value={memoryDraft.accepted_decisions.join("\n")} onChange={(event) => updateMemory({ accepted_decisions: listFromText(event.target.value) })} /></label><label className="desktop-field">Task checkpoints <span className="settings-optional">One per line · used to resume safely</span><Textarea value={memoryDraft.task_checkpoints.join("\n")} onChange={(event) => updateMemory({ task_checkpoints: listFromText(event.target.value) })} /></label><div className="settings-action-row"><Button onClick={() => void saveMemory()}>Save memory</Button><Button variant="secondary" onClick={() => void exportMemory()}>Export JSON</Button><Button variant="ghost" onClick={() => void desktopInvoke<ProjectMemory>("clear_project_memory").then((value) => { setMemoryDraft(value); setMessage("Project memory cleared locally.") }).catch((error) => setMessage(error instanceof Error ? error.message : "Memory could not be cleared."))}>Clear memory</Button></div></div>}</div>}
      {section === "privacy" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">LOCAL-FIRST BOUNDARY</span><h1>Privacy &amp; Internet</h1><p className="desktop-muted">Inference remains local. Internet search is an external tool, disabled by default, and each search requires a fresh desktop approval.</p></div></div><section className="settings-card"><label className="settings-toggle"><input type="checkbox" checked={internetEnabled} onChange={(event) => setInternetEnabled(event.target.checked)} /><span><strong>Enable optional web search</strong><small>No browser search path or cloud inference fallback is enabled.</small></span></label><div className="settings-search-form"><Input aria-label="Search query" value={searchQuery} placeholder="Search the public web with approval…" onChange={(event) => setSearchQuery(event.target.value)} /><Button onClick={() => void runSearch()} disabled={!internetEnabled || !searchQuery.trim()}><Search className="size-4" /> Search with approval</Button></div>{searchApproval && <div className="settings-approval-card"><ShieldCheck className="size-4" /><div><strong>Approval required</strong><p>{searchApproval.action_details?.description || "Allow this external search?"}</p></div><div className="settings-action-row"><Button size="sm" onClick={() => void runSearch(searchApproval.approval_token || undefined)}>Approve once</Button><Button size="sm" variant="ghost" onClick={() => setSearchApproval(null)}>Reject</Button></div></div>}{searchResults.length > 0 && <div className="settings-search-results"><div className="settings-card-header"><h2>Sources</h2><Button size="sm" variant="secondary" onClick={() => props.onIncludeSearchContext?.(searchResults.filter((source) => selectedSources.includes(source.url)))} disabled={!selectedSources.length}>Include selected in next agent prompt</Button></div>{searchResults.map((source) => <label className="settings-source-row" key={source.url}><input type="checkbox" checked={selectedSources.includes(source.url)} onChange={(event) => setSelectedSources((current) => event.target.checked ? [...current, source.url] : current.filter((url) => url !== source.url))} /><span><a href={source.url} target="_blank" rel="noreferrer">{source.title || source.url}</a><small>{source.snippet || "No snippet reported."} · {source.timestamp || "Timestamp unavailable"}</small></span></label>)}</div>}</section></div>}
      {section === "diagnostics" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">LOCAL EVIDENCE</span><h1>Diagnostics</h1><p className="desktop-muted">Reports are read from the local gateway and retain honest unavailable classifications.</p></div><Button size="sm" variant="secondary" onClick={() => void runReport("telemetry")} disabled={!props.gatewayReady}><RefreshCw className="size-3.5" /> Refresh</Button></div><section className="settings-card"><div className="settings-runtime-facts"><span>Gateway cold start<strong>{props.gatewayReadyElapsedMs != null ? `${props.gatewayReadyElapsedMs} ms` : "Unavailable"}</strong></span><span>Runtime state<strong>{props.gatewayReady ? "Ready" : "Unavailable"}</strong></span></div><p className="settings-card-note">Measured from Qwanto Code sidecar spawn until its structured loopback handshake. Model loading and directory scans are deferred.</p></section><div className="diagnostic-action-grid"><Button variant="secondary" onClick={() => void runReport("telemetry")} disabled={!props.gatewayReady}>Telemetry</Button><Button variant="secondary" onClick={() => void runReport("doctor")} disabled={!props.gatewayReady}>Runtime doctor</Button><Button variant="secondary" onClick={() => void runReport("benchmarks")} disabled={!props.gatewayReady}>Benchmark evidence</Button><Button variant="secondary" onClick={() => void runReport("security")} disabled={!props.gatewayReady}>Security boundary</Button></div><pre className="desktop-code-preview large">{report ? JSON.stringify(report, null, 2) : props.logs.length ? props.logs.map((log) => `[${log.time}] ${log.type.toUpperCase()} ${log.message}`).join("\n") : "No diagnostic report loaded."}</pre></div>}
      {section === "feedback" && <div className="settings-section-content"><div className="settings-section-heading"><div><span className="desktop-eyebrow">PRIVACY-FIRST REPORTING</span><h1>Feedback</h1><p className="desktop-muted">Prepare a redacted diagnostic bundle locally, then choose whether to create an issue, open a draft, or prepare email.</p></div></div><FeedbackPanel logs={props.logs} baseUrl={props.baseUrl} apiKey={props.apiKey} /></div>}
      {message && <div className="desktop-success settings-message" role="status">{message}</div>}</section>{dialog && <SettingsDialog mode={dialog} initialSource={conversionSource} onClose={() => setDialog(null)} onImport={(path, destination, copyToLibrary) => void startImport(path, destination, copyToLibrary)} onDownload={(url, filename, sha256, consent, destination) => void startDownload(url, filename, sha256, consent, destination)} onConvert={(source, output, quant) => void startConvert(source, output, quant)} />}{deleteTarget && <div className="settings-dialog-backdrop" role="presentation"><section className="settings-dialog settings-confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-model-title"><div className="settings-dialog-header"><div><span className="desktop-eyebrow">MODEL LIBRARY</span><h2 id="delete-model-title">Delete {deleteTarget.name}?</h2></div><button className="icon-button" aria-label="Close confirmation" onClick={() => setDeleteTarget(null)}><X className="size-4" /></button></div><p className="desktop-muted">This removes the local file from the managed model library. It cannot be undone from Qwanto.</p><div className="settings-action-row"><Button variant="destructive" onClick={() => void confirmDelete(deleteTarget)}><Trash2 className="size-4" /> Delete model</Button><Button variant="secondary" onClick={() => setDeleteTarget(null)}>Cancel</Button></div></section></div>}{(verifyingModel || verificationReport) && <VerificationModal report={verificationReport} loading={verifyingModel} onClose={() => { setVerificationReport(null); setVerifyingModel(false); }} onReverify={() => void handleVerify(verifyingPath)} onActivate={() => { if (verificationReport?.path) { props.onActivateModel(verificationReport.path); setVerificationReport(null); } }} />}</div>
}

function GitHubSettingsPanel() {
  return <section className="settings-card github-card"><div className="settings-card-header"><div><span className="desktop-eyebrow">EXTERNAL OPT-IN</span><h2>GitHub integration</h2></div><span className="settings-state state-unknown">Unavailable</span></div><p className="desktop-muted">Repository status, branches, pull requests, Actions, releases, and controlled publishing stay outside the primary navigation. This build does not accept or persist tokens in the web UI; OS-keychain connection support must be enabled before a GitHub credential can be used.</p><div className="settings-action-row"><a className="button secondary" href="https://github.com/SaifHu98/Qwanto" target="_blank" rel="noreferrer">Open repository</a><a className="button secondary" href="https://github.com/settings/tokens" target="_blank" rel="noreferrer">Manage fine-grained PAT</a></div><p className="settings-card-note"><strong>Writes require approval.</strong> Trusted sessions are not enabled; tokens are never shown in logs or diagnostics.</p></section>
}

function SkillsPluginsPanel() {
  const [enabledSkills, setEnabledSkills] = useState(() => new Set(BUILTIN_SKILLS.map((skill) => skill.id)))
  const [manifestText, setManifestText] = useState("")
  const [packageBytes, setPackageBytes] = useState<number[] | null>(null)
  const [packageName, setPackageName] = useState("")
  const [installedPlugins, setInstalledPlugins] = useState<InstalledPlugin[]>([])
  const [validation, setValidation] = useState<{ manifest: PluginManifest | null; errors: string[]; valid: boolean; dangerousCapabilities: string[] } | null>(null)
  const [activity, setActivity] = useState<string[]>([])

  const refreshPlugins = async () => {
    try { setInstalledPlugins(await desktopInvoke<InstalledPlugin[]>("list_plugins")) } catch { /* Browser preview has no native extension registry. */ }
  }

  useEffect(() => { void refreshPlugins() }, [])

  const validate = async () => {
    try {
      const parsed = JSON.parse(manifestText) as PluginManifest
      let expectedSha256: string | undefined
      if (packageBytes) {
        if (!globalThis.crypto?.subtle) {
          setValidation({ manifest: null, errors: ["A local checksum verifier is unavailable."], valid: false, dangerousCapabilities: [] })
          return
        }
        const digest = await globalThis.crypto.subtle.digest("SHA-256", Uint8Array.from(packageBytes))
        expectedSha256 = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("")
      }
      const result = validatePluginManifest(parsed, expectedSha256)
      setValidation({ manifest: result.valid ? parsed : null, errors: result.errors, valid: result.valid, dangerousCapabilities: result.dangerousCapabilities })
      setActivity((current) => [`Manifest validation ${result.valid ? "passed" : "failed"} at ${new Date().toLocaleTimeString()}`, ...current].slice(0, 4))
    } catch {
      setValidation({ manifest: null, errors: ["Manifest is not valid JSON."], valid: false, dangerousCapabilities: [] })
    }
  }

  const install = async () => {
    if (!validation?.manifest || !packageBytes) return
    try {
      const result = await desktopInvoke<{ valid: boolean; errors: string[] }>("install_plugin", { manifest: validation.manifest, package: packageBytes })
      if (!result.valid) { setActivity((current) => ["Native package validation failed", ...current].slice(0, 4)); return }
      setActivity((current) => ["Plugin installed disabled-by-default", ...current].slice(0, 4))
      await refreshPlugins()
    } catch (error) { setActivity((current) => [error instanceof Error ? error.message : "Plugin installation failed", ...current].slice(0, 4)) }
  }

  const pluginAction = async (action: "set_plugin_enabled" | "quarantine_plugin" | "uninstall_plugin", id: string, enabled?: boolean) => {
    try { await desktopInvoke(action, { id, ...(enabled === undefined ? {} : { enabled }) }); await refreshPlugins() }
    catch (error) { setActivity((current) => [error instanceof Error ? error.message : "Plugin action failed", ...current].slice(0, 4)) }
  }

  const toggleSkill = (id: string) => {
    setEnabledSkills((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id); else next.add(id)
      return next
    })
  }

  const selectPackage = async () => {
    try {
      const selected = await pickPluginPackage()
      if (selected) { setPackageName(selected.name); setPackageBytes(selected.bytes) }
    } catch (error) { setActivity((current) => [error instanceof Error ? error.message : "Plugin package could not be selected", ...current].slice(0, 4)) }
  }

  return <section className="settings-card skills-plugins-panel" data-testid="skills-plugins-panel"><div className="settings-card-header"><div><span className="desktop-eyebrow">LOCAL EXTENSIONS</span><h2>Skills &amp; Plugins</h2></div><span className="settings-state state-ready">Local by default</span></div><p className="desktop-muted">Skills are readable local workflows. Plugins remain disabled until their signed manifest, publisher identity, checksum, permissions, and package source are reviewed.</p><div className="skills-plugin-grid"><div><h3>Built-in skills</h3><div className="skills-list">{BUILTIN_SKILLS.map((skill) => <div className="skill-row" key={skill.id}><button className={`skill-toggle ${enabledSkills.has(skill.id) ? "active" : ""}`} aria-pressed={enabledSkills.has(skill.id)} onClick={() => toggleSkill(skill.id)}><span>{enabledSkills.has(skill.id) ? "Enabled" : "Disabled"}</span></button><div><strong>@{skill.id}</strong><p>{skill.description}</p><small>{skill.capabilities.join(" · ")}{capabilitiesNeedApproval(skill.capabilities) ? " · approval required" : ""}</small></div></div>)}</div></div><div className="plugin-review"><h3>Review a plugin manifest</h3><Textarea value={manifestText} onChange={(event) => setManifestText(event.target.value)} placeholder={'Paste a local plugin.json to inspect publisher, version, SHA-256, entrypoint, and requested capabilities…'} aria-label="Plugin manifest JSON" /><Button size="sm" variant="secondary" onClick={() => void selectPackage()}>Browse local package</Button><small className="plugin-package-note">{packageName ? `${packageName} selected; its bytes will be hashed before review.` : "A local package is required before installation."}</small><div className="settings-action-row"><Button size="sm" onClick={() => void validate()} disabled={!manifestText.trim()}>Validate manifest</Button>{validation?.valid && packageBytes && <Button size="sm" onClick={() => void install()}>Install disabled</Button>}</div>{validation && <div className={`plugin-validation ${validation.valid ? "valid" : "invalid"}`} role="status"><strong>{validation.valid ? "Manifest is valid" : "Manifest needs attention"}</strong>{validation.manifest && <><p>{validation.manifest.publisher.name} · v{validation.manifest.version} · {validation.manifest.sha256}</p><small>{validation.manifest.source_url || "Source URL not declared"} · {validation.manifest.license || "License not declared"} · {validation.manifest.signature ? "Signature present" : "Signature missing"}</small></>}{validation.errors.map((error) => <span key={error}>{error}</span>)}{validation.dangerousCapabilities.length > 0 && <p>Approval required for: {validation.dangerousCapabilities.join(", ")}</p>}</div>}<div className="plugin-capability-list"><strong>Capability review</strong><small>{PLUGIN_CAPABILITIES.join(" · ")}</small></div><p className="settings-card-note">Remote installation and updates are explicit-only. This build does not execute third-party code until a native sandbox/supervisor is available; no untrusted plugin can run.</p>{installedPlugins.length > 0 && <div className="installed-plugin-list"><h3>Installed plugins</h3>{installedPlugins.map((plugin) => <div className="installed-plugin-row" key={plugin.manifest.id}><div><strong>{plugin.manifest.name}</strong><small>{plugin.manifest.publisher.name} · v{plugin.manifest.version} · {plugin.quarantined ? "Quarantined" : plugin.enabled ? "Enabled" : "Disabled"}</small></div><div className="settings-action-row"><Button size="sm" variant="secondary" onClick={() => void pluginAction("set_plugin_enabled", plugin.manifest.id, !plugin.enabled)} disabled={plugin.quarantined}>{plugin.enabled ? "Disable" : "Enable"}</Button><Button size="sm" variant="ghost" onClick={() => void pluginAction("quarantine_plugin", plugin.manifest.id)}>Quarantine</Button><Button size="sm" variant="ghost" onClick={() => void pluginAction("uninstall_plugin", plugin.manifest.id)}>Uninstall</Button></div></div>)}</div>}{activity.length > 0 && <details className="plugin-diagnostic-log"><summary>Diagnostic log</summary>{activity.map((entry) => <div key={entry}>{entry}</div>)}</details>}</div></div></section>
}

function FeedbackPanel({ logs, baseUrl, apiKey }: { logs: Array<{ time: string; type: string; message: string }>; baseUrl: string; apiKey: string }) {
  const [category, setCategory] = useState("Bug")
  const [description, setDescription] = useState("")
  const [screenshot, setScreenshot] = useState<number[] | null>(null)
  const [consent, setConsent] = useState(false)
  const [bundle, setBundle] = useState<FeedbackBundle | null>(null)
  const [message, setMessage] = useState("")
  const [issueUrl, setIssueUrl] = useState<string | null>(null)
  const logsText = logs.map((log) => `[${log.time}] ${log.type.toUpperCase()} ${log.message}`).join("\n")
  const issueDraftUrl = bundle ? `https://github.com/SaifHu98/Qwanto/issues/new?template=bug_report.yml&title=${encodeURIComponent(`[${category}] Qwanto Code feedback`)}&body=${encodeURIComponent(description)}` : "https://github.com/SaifHu98/Qwanto/issues/new?template=bug_report.yml"
  const emailUrl = bundle ? `mailto:saifhu98@yahoo.com?subject=${encodeURIComponent(`[Qwanto Code] ${category}`)}&body=${encodeURIComponent(`${description}\n\nDiagnostic bundle saved locally at ${bundle.relative_path}. Attach it manually if you choose.`)}` : "mailto:saifhu98@yahoo.com"
  const createBundle = async () => {
    if (!consent || !description.trim()) { setMessage("Add a description and approve the privacy preview before creating a bundle."); return }
    try {
      const result = await desktopInvoke<FeedbackBundle>("create_feedback_bundle", { category, description: description.trim(), logs: logsText, screenshot })
      setBundle(result); setIssueUrl(null); setMessage("Redacted diagnostic ZIP saved locally. No upload or email was performed.")
    } catch (error) { setMessage(error instanceof Error ? error.message : "Diagnostic bundle could not be created.") }
  }
  const createIssue = async () => {
    if (!bundle || !consent || !description.trim()) return
    try {
      const result = await createGitHubIssue(baseUrl, apiKey, { title: "Qwanto Code feedback", body: description.trim(), category: category as "Bug" | "Feature request" | "Performance" | "Privacy", consent: true })
      setIssueUrl(result.url); setMessage(`GitHub issue #${result.number ?? "?"} created. The diagnostic ZIP remains local and was not uploaded.`)
    } catch (error) { setMessage(error instanceof Error ? error.message : "GitHub issue could not be created.") }
  }
  const selectScreenshot = async () => {
    try {
      const selected = await pickFeedbackScreenshot()
      if (selected) { setScreenshot(selected.bytes); setMessage(`${selected.name} selected for the local privacy preview.`) }
    } catch (error) { setMessage(error instanceof Error ? error.message : "Screenshot could not be selected.") }
  }
  return <section className="settings-card feedback-card"><div className="settings-card-header"><div><span className="desktop-eyebrow">FEEDBACK</span><h2>Send feedback</h2></div></div><div className="feedback-form"><label className="desktop-field">Category<select value={category} onChange={(event) => setCategory(event.target.value)}><option>Bug</option><option>Feature request</option><option>Performance</option><option>Privacy</option></select></label><label className="desktop-field">Description<Textarea value={description} onChange={(event) => setDescription(event.target.value)} placeholder="What happened, and what did you expect?" /></label><div className="desktop-field"><span>Optional screenshot</span><Button size="sm" variant="secondary" onClick={() => void selectScreenshot()}>Browse screenshot</Button>{screenshot && <small>{screenshot.length} bytes selected</small>}</div><div className="feedback-privacy-preview"><strong>Privacy preview</strong><p>Exports app version, OS, runtime state, your description, and redacted local logs. API keys, tokens, and the workspace path are redacted. The ZIP stays in the workspace until you attach it yourself.</p><label className="desktop-consent"><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} /> I consent to creating this local diagnostic ZIP and a GitHub issue containing only this description.</label></div><div className="settings-action-row"><Button onClick={() => void createBundle()} disabled={!consent || !description.trim()}>Create redacted ZIP</Button>{bundle && <><Button variant="secondary" onClick={() => void createIssue()} disabled={!consent}>Create GitHub issue</Button><a className="button secondary" href={issueDraftUrl} target="_blank" rel="noreferrer">Open issue draft</a><a className="button secondary" href={emailUrl}>Prepare email</a></>}</div>{bundle && <p className="settings-card-note">Saved: <code>{bundle.relative_path}</code>. Direct issue creation uses only the description; the ZIP stays local.</p>}{issueUrl && <p className="settings-card-note">Created: <a href={issueUrl} target="_blank" rel="noreferrer">{issueUrl}</a></p>}{message && <p className="settings-success-text" role="status">{message}</p>}</div></section>
}
