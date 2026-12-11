export type ChatRole = "system" | "user" | "assistant"

export type ThinkingLevel = "none" | "medium" | "high"

export interface WebSearchSource {
  title: string
  url: string
  snippet: string
  timestamp?: string
}

export interface AgentStepRecord {
  id: string
  tool: string
  args: Record<string, unknown>
  status: "running" | "needs_approval" | "done" | "denied" | "error"
  output?: string
  error?: string | null
  approvalToken?: string | null
  diffPreview?: string | null
  commandPreview?: string | null
  description?: string
}

export interface ChatMessage {
  id: string
  role: ChatRole
  content: string
  reasoning?: string
  attachments?: ChatAttachment[]
  sources?: WebSearchSource[]
  agentSteps?: AgentStepRecord[]
  skill?: {
    id: string
    label: string
    capabilities: string[]
  }
}

export interface ChatAttachment {
  id: string
  name: string
  mime: string
  size: number
  relative_path?: string
  kind?: string
  extracted_text?: string
  note?: string
  previewable: boolean
  preview_url?: string
}

interface OpenAIError {
  error?: { message?: string }
}

export interface SchedulerHealth {
  active: boolean | number
  capacity?: number
  queued: number
  max_queue: number
  queue_timeout_seconds: number
  admitted: number
  completed: number
  rejected: number
  timed_out: number
  cancelled: number
}

export interface TiersHealth {
  vram: number
  ram: number
  disk: number
  vram_gb: number
  ram_gb: number
}

export interface HwinfoHealth {
  cores: number
  ram_total_gb: number
  ram_avail_gb: number
  gpus: number
  vram_total_gb: number
  cpu: string
  gpu: string
}

export interface HealthResponse {
  status: string
  gateway?: string
  api_version?: string
  gateway_version?: string
  endpoints?: {
    health: string
    models: string
    config: string
    telemetry: string
  }
  scheduler?: SchedulerHealth
  kv_slots?: number
  tiers?: TiersHealth
  hwinfo?: HwinfoHealth
}

export interface TokenUsage {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  prompt_tokens_details?: {
    cached_tokens?: number
  }
}

export interface StreamChatResult {
  finishReason: string | null
  usage: TokenUsage | null
  requestId: string | null
  queueWaitMs: number | null
  ttftMs: number | null
  tokensPerSecond: number | null
}

export function endpoint(baseUrl: string, path: string) {
  return `${baseUrl.replace(/\/+$/, "")}/${path.replace(/^\/+/, "")}`
}

export function serverEndpoint(baseUrl: string, path: string) {
  return endpoint(baseUrl.replace(/\/v1\/?$/, ""), path)
}

export function isLocalEndpoint(baseUrl: string): boolean {
  try {
    const parsed = new URL(baseUrl)
    return parsed.protocol === "http:" && ["127.0.0.1", "localhost", "[::1]", "::1"].includes(parsed.hostname)
  } catch {
    return false
  }
}

function headers(apiKey: string) {
  return {
    "Content-Type": "application/json",
    ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
  }
}

async function responseError(response: Response) {
  const fallback = `${response.status} ${response.statusText}`
  try {
    const body = (await response.json()) as OpenAIError
    return body.error?.message || fallback
  } catch {
    return fallback
  }
}

export async function listModels(baseUrl: string, apiKey: string, signal?: AbortSignal) {
  const response = await fetch(endpoint(baseUrl, "models"), { headers: headers(apiKey), signal })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { data?: Array<{ id: string }> }
  return (body.data || []).map((model) => model.id)
}

export async function getHealth(baseUrl: string, apiKey = "", signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(serverEndpoint(baseUrl, "health"), { headers: headers(apiKey), signal })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as HealthResponse
}

export function extractSSE(buffer: string) {
  const frames = buffer.split(/\r?\n\r?\n/)
  const rest = frames.pop() || ""
  const data = frames.flatMap((frame) =>
    frame
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart()),
  )
  return { data, rest }
}

export interface StreamChatOptions {
  baseUrl: string
  apiKey: string
  model: string
  messages: ChatMessage[]
  temperature: number
  maxTokens: number
  enableThinking: boolean
  thinkingLevel?: ThinkingLevel
  topP?: number
  cacheSlot?: number
  signal: AbortSignal
  onDelta: (text: string) => void
  onReasoningDelta?: (text: string) => void
}

export async function streamChat(options: StreamChatOptions): Promise<StreamChatResult> {
  const effectiveThinking = options.thinkingLevel
    ? options.thinkingLevel === "high" || (options.thinkingLevel === "medium" && options.enableThinking)
    : options.enableThinking
  const payload: Record<string, unknown> = {
    model: options.model,
    messages: options.messages.map(({ role, content }) => ({ role, content })),
    temperature: options.temperature,
    max_completion_tokens: options.maxTokens,
    enable_thinking: effectiveThinking,
    ...(options.thinkingLevel ? { thinking_level: options.thinkingLevel } : {}),
    ...(options.topP !== undefined ? { top_p: options.topP } : {}),
    ...(options.cacheSlot === undefined ? {} : { cache_slot: options.cacheSlot }),
    stream: true,
    stream_options: { include_usage: true },
  }
  const response = await fetch(endpoint(options.baseUrl, "chat/completions"), {
    method: "POST",
    headers: headers(options.apiKey),
    signal: options.signal,
    body: JSON.stringify(payload),
  })
  if (!response.ok) throw new Error(await responseError(response))
  if (!response.body) throw new Error("The server returned an empty stream.")

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  let finishReason: string | null = null
  let usage: TokenUsage | null = null
  let inlineThinking = false
  let tagCarry = ""

  const routeContentText = (raw: string) => {
    if (!options.onReasoningDelta) {
      options.onDelta(raw)
      return
    }
    let text = tagCarry + raw
    tagCarry = ""
    while (text.length > 0) {
      if (inlineThinking) {
        const endIdx = text.indexOf("</think>")
        if (endIdx >= 0) {
          const slice = text.slice(0, endIdx)
          if (slice) options.onReasoningDelta(slice)
          inlineThinking = false
          text = text.slice(endIdx + 8).replace(/^\n+/, "")
          continue
        }
        const partial = text.lastIndexOf("</")
        if (partial >= 0 && text.length - partial < 8) {
          const head = text.slice(0, partial)
          if (head) options.onReasoningDelta(head)
          tagCarry = text.slice(partial)
          return
        }
        options.onReasoningDelta(text)
        return
      }
      const startIdx = text.indexOf("<think>")
      if (startIdx >= 0) {
        const before = text.slice(0, startIdx)
        if (before) options.onDelta(before)
        inlineThinking = true
        text = text.slice(startIdx + 7).replace(/^\n/, "")
        continue
      }
      const partial = text.lastIndexOf("<")
      if (partial >= 0 && text.length - partial < 7 && "<think>".startsWith(text.slice(partial))) {
        const before = text.slice(0, partial)
        if (before) options.onDelta(before)
        tagCarry = text.slice(partial)
        return
      }
      options.onDelta(text)
      return
    }
  }

  const consume = (data: string) => {
    if (data === "[DONE]") return
    const event = JSON.parse(data) as {
      choices?: Array<{ delta?: { content?: string; reasoning_content?: string }; finish_reason?: string | null }>
      usage?: TokenUsage | null
    }
    const choice = event.choices?.[0]
    const reasoning = choice?.delta?.reasoning_content
    if (reasoning && options.onReasoningDelta) options.onReasoningDelta(reasoning)
    const text = choice?.delta?.content
    if (text) routeContentText(text)
    if (choice?.finish_reason) finishReason = choice.finish_reason
    if (event.usage) usage = event.usage
  }

  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value, { stream: !done })
    const parsed = extractSSE(buffer)
    buffer = parsed.rest
    parsed.data.forEach(consume)
    if (done) break
  }
  if (tagCarry) {
    if (inlineThinking && options.onReasoningDelta) options.onReasoningDelta(tagCarry)
    else options.onDelta(tagCarry)
  }

  const queueWaitHeader = response.headers.get("x-qwanto-queue-wait-ms")
  const parsedQueueWait = queueWaitHeader === null ? null : Number(queueWaitHeader)
  const ttftHeader = response.headers.get("x-qwanto-ttft-ms")
  const speedHeader = response.headers.get("x-qwanto-tok-per-sec")
  const parsedTtft = ttftHeader === null ? null : Number(ttftHeader)
  const parsedSpeed = speedHeader === null ? null : Number(speedHeader)
  return {
    finishReason,
    usage,
    requestId: response.headers.get("x-request-id"),
    queueWaitMs: parsedQueueWait !== null && Number.isFinite(parsedQueueWait) ? parsedQueueWait : null,
    ttftMs: parsedTtft !== null && Number.isFinite(parsedTtft) ? parsedTtft : null,
    tokensPerSecond: parsedSpeed !== null && Number.isFinite(parsedSpeed) ? parsedSpeed : null,
  }
}

export interface QwantoConfig {
  schema_version?: string
  model_id: string | null
  model_path: string
  backend: string
  proxy_url: string | null
  kv_slots: number
  max_tokens: number
  ctx_size?: number
  runtime_config?: RuntimeConfig
  web_search_enabled?: boolean
  attachments_enabled?: boolean
  thinking_levels?: ThinkingLevel[]
  gguf_runtime_available?: boolean
  capabilities: {
    streaming: boolean
    tool_calls: boolean
    structured_output: boolean
    reasoning: boolean
    cancellation: boolean
    model_discovery: boolean
  }
  acquisition?: {
    converter: boolean
    downloader: boolean
    desktop_sidecar: boolean
  }
}

export interface DiscoveredModel {
  name: string
  path: string
  type: "native" | "gguf" | "qwn" | string
  compatibility_state?: string
  gguf_runnable?: boolean
  qwn_validation?: { status: string; reason?: string }
  supported_by_qwnrun?: boolean
  hardware_fit?: { status: string; reason?: string; available_ram_bytes?: number; available_disk_bytes?: number; model_context_size?: number; evaluated_context_size?: number; estimated_kv_cache_bytes?: number; required_ram_bytes?: number }
  quantization?: string
  n_tensors?: number | null
  arch_dims?: number[] | null
  recommended?: boolean
  recommendation_reason?: string
  format?: string
  size_bytes?: number
  size_formatted?: string
  disk_location?: string
  metadata_status?: string
}

export interface ModelPathsResponse {
  schema_version?: string
  models: DiscoveredModel[]
  search_paths: string[]
  recommendation?: {
    model: DiscoveredModel | null
    reason: string
    evidence_source?: string | null
    measured_throughput_tok_s?: number | null
    measured_ttft_ms?: number | null
    selection_basis?: string
  }
}

export interface ResourceLimits {
  cpu: number
  ram: number
  vram: number
  disk: number
}

export interface DownloadStatus {
  status: "idle" | "downloading" | "paused" | "completed" | "error"
  filename: string
  dest_path: string
  url: string
  downloaded: number
  total: number
  speed: number
  progress: number
  error: string | null
  connections: number
  speed_limit: number
  chunks_done: number
  chunks_total: number
  provider?: string
  verification?: "verified" | "unverified" | string
  sha256?: string | null
  speed_bytes_per_sec?: number
  eta_seconds?: number | null
  partial_path?: string
  retry_count?: number
  bundle_id?: string
  bundle_mode?: boolean
  current_file?: string
  files_done?: number
  files_total?: number
}

export interface ModelPreset {
  id: string
  name: string
  role: "official_agent" | "lightweight_fallback" | string
  provider: string
  repository: string
  revision: string
  subfolder: string
  files: string[]
  size_display: string
  architecture: string
  runtime_state: "external_source_only" | string
  source_url: string
}

export interface AcquisitionProvider {
  id: string
  name: string
  network: boolean
  requires_https: boolean
  formats: string[]
  requires_license_confirmation_for_gated?: boolean
}

export async function getQwantoConfig(baseUrl: string, apiKey = ""): Promise<QwantoConfig> {
  const response = await fetch(endpoint(baseUrl, "qwanto/config"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as QwantoConfig
}

export async function listDiscoveredModels(baseUrl: string, apiKey = ""): Promise<ModelPathsResponse> {
  const response = await fetch(endpoint(baseUrl, "qwanto/models"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as ModelPathsResponse
  return body || { models: [], search_paths: [] }
}

export async function getModelPaths(baseUrl: string, apiKey = ""): Promise<string[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/paths"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { paths: string[] }
  return body.paths || []
}

export async function addModelPath(baseUrl: string, path: string, apiKey = ""): Promise<string[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/paths"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ action: "add", path })
  })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { paths: string[] }
  return body.paths || []
}

export async function removeModelPath(baseUrl: string, path: string, apiKey = ""): Promise<string[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/paths"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ action: "remove", path })
  })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { paths: string[] }
  return body.paths || []
}

export interface AccelOptions {
  flashAttention?: boolean
  kvCacheQuant?: string
  speculativeDecoding?: boolean
  draftModelPath?: string
}

export interface RuntimeConfig {
  backend?: "cpu" | "cuda" | "auto"
  gpu_device?: number
  gpu_memory_budget_mb?: number
  threads?: number
  context_size?: number
  max_tokens?: number
  seed?: number
  kv_cache_mode?: "fp16" | "q8" | "turboquant-q4" | "turboquant-paper" | "auto"
  quantization?: "auto" | "q4_0" | "hyper_vsq2" | "fp16" | "fp32"
  kernel?: "auto" | "scalar" | "avx2" | "vnni"
  speculative_decoding?: boolean
  draft_model?: string
  draft_length?: number
  min_acceptance_rate?: number
  adaptive_draft_length?: boolean
  maximum_rollback?: number
  fused_kernel?: boolean
}

export async function loadModel(baseUrl: string, modelPath: string, backend = "auto", backendUrl?: string, apiKey = "", ctxSize?: number, accel?: AccelOptions, runtimeConfig?: RuntimeConfig) {
  const response = await fetch(endpoint(baseUrl, "qwanto/load"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({
      model_path: modelPath, backend, backend_url: backendUrl, ctx_size: ctxSize,
      runtime_config: runtimeConfig || { backend, context_size: ctxSize },
      ...(accel ? {
        flash_attention: accel.flashAttention,
        kv_cache_quant: accel.kvCacheQuant,
        speculative_decoding: accel.speculativeDecoding,
        draft_model_path: accel.draftModelPath || "",
      } : {}),
    })
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; model_id: string; backend: string }
}

export async function downloadModel(baseUrl: string, url: string, filename?: string, destPath?: string, apiKey = "", options?: { approvedHost?: string; allowLocalhostHttp?: boolean; sha256?: string; expectedSize?: number; overwrite?: boolean; provider?: string; path?: string; licenseConfirmed?: boolean }) {
  const response = await fetch(endpoint(baseUrl, "qwanto/download"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({
      url, filename, dest_path: destPath,
      provider: options?.provider,
      path: options?.path,
      license_confirmed: options?.licenseConfirmed,
      allowed_hosts: options?.approvedHost ? [options.approvedHost] : undefined,
      allow_localhost_http: options?.allowLocalhostHttp || undefined,
      sha256: options?.sha256,
      expected_size: options?.expectedSize,
      overwrite: options?.overwrite || undefined,
    })
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; message: string }
}

export async function getModelPresets(baseUrl: string, apiKey = ""): Promise<ModelPreset[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/model-presets"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { presets?: ModelPreset[] }
  return body.presets || []
}

export async function downloadModelPreset(baseUrl: string, presetId: string, apiKey = "", destination?: string) {
  const response = await fetch(endpoint(baseUrl, "qwanto/download/preset"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ preset_id: presetId, dest_path: destination || undefined }),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; preset: ModelPreset; message: string }
}

export async function setResourceLimits(baseUrl: string, resources: ResourceLimits, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/resources"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify(resources)
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; resources: ResourceLimits }
}

export async function getResourceLimits(baseUrl: string, apiKey = ""): Promise<ResourceLimits> {
  const response = await fetch(endpoint(baseUrl, "qwanto/resources"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { resources: ResourceLimits }
  return body.resources || { cpu: 100, ram: 100, vram: 100, disk: 100 }
}

export async function getDownloadStatus(baseUrl: string, apiKey = ""): Promise<DownloadStatus> {
  const response = await fetch(endpoint(baseUrl, "qwanto/download/status"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as DownloadStatus
}

export async function cancelDownloadModel(baseUrl: string, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/download/cancel"), {
    method: "POST",
    headers: headers(apiKey)
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; message: string }
}

export async function pauseDownloadModel(baseUrl: string, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/download/pause"), {
    method: "POST",
    headers: headers(apiKey)
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; message: string }
}

export async function resumeDownloadModel(baseUrl: string, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/download/resume"), {
    method: "POST",
    headers: headers(apiKey)
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; message: string }
}

export async function deleteModel(baseUrl: string, modelPath: string, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/delete"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ path: modelPath })
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; message: string }
}

export async function configDownload(baseUrl: string, connections?: number, speedLimit?: number, apiKey = "") {
  const body: Record<string, number> = {}
  if (connections !== undefined) body.connections = connections
  if (speedLimit !== undefined) body.speed_limit = speedLimit
  const response = await fetch(endpoint(baseUrl, "qwanto/download/config"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify(body)
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; connections: number; speed_limit: number }
}

export interface SystemPreset {
  id: string
  name: string
  system_prompt: string
  temperature: number
  top_p: number
  description: string
}

export interface TelemetryData {
  request_count: number
  total_tokens_generated: number
  total_prefix_reused_tokens?: number
  uptime_seconds: number
  uptime_formatted: string
  active_backend: string
  model_id: string
  model_path: string
  hardware: {
    cpu_cores: number
    ram_available_gb: number
    gpus_detected: number
    gpu_names: string[]
    disk_free_bytes?: number
  }
  recent_requests: Array<Record<string, any>>
  runtime?: RuntimeTelemetry
}

export interface RuntimeTelemetry {
  request_id?: string
  pid?: number
  backend_actual?: string
  config_backend?: string
  actual_device?: number
  kernel?: string
  kernel_requested?: string
  model_dtype?: string
  active_threads?: number
  context_size?: number
  max_tokens?: number
  seed?: number
  kv_cache_mode?: string
  kv_cache_mode_actual?: string
  kv_cache_active?: number
  kv_cache_algorithm?: string
  kv_cache_kernel?: string
  kv_cache_allocated_bytes?: number
  kv_cache_kernel_count?: number
  kv_cache_upload_bytes?: number
  kv_cache_kernel_ms?: number
  kv_cache_transfer_ms?: number
  kv_cache_append_count?: number
  kv_cache_attention_reads?: number
  quantization?: string
  temperature?: number
  top_p?: number
  thinking_mode?: string
  decode_function?: string
  gpu_matmul_count?: number
  cpu_fallback_count?: number
  gpu_kernel_launch_count?: number
  gpu_projection_count?: number
  gpu_upload_count?: number
  gpu_upload_bytes?: number
  gpu_resident_bytes?: number
  unsupported_projection_count?: number
  gpu_kernel_ms?: number
  gpu_transfer_ms?: number
  gpu_sync_ms?: number
  cuda_kernel_type?: string
  cuda_backend_reason?: string
  cuda_dll_sha256?: string
  dispatch_reason?: string
  prefix_reused_tokens?: number
  kv_reset_ms?: number
  speculative_status?: string
  speculative_drafted?: number
  speculative_accepted?: number
}

export interface ProbeRates {
  status: string
  isa?: string
  q8_kernel?: string
  physical_cores?: number
  optimal_threads?: number
  q4_0_gb_s?: number
  q8_0_gb_s?: number
  single_thread_q4_0_gb_s?: number
  est_7b_q4_tok_s?: number
  est_27b_q4_tok_s?: number
  probe_ms?: number
}

export interface DoctorCheck {
  id: string
  status: "pass" | "fail" | "warn" | "skip"
  summary: string
  details?: Record<string, any>
}

export interface DoctorReport {
  checks: DoctorCheck[]
  plan?: any
}

export async function getPresets(baseUrl: string, apiKey = ""): Promise<SystemPreset[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/presets"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { presets: SystemPreset[] }
  return body.presets || []
}

export async function savePreset(baseUrl: string, preset: Partial<SystemPreset>, apiKey = ""): Promise<SystemPreset[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/presets"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify(preset)
  })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { presets: SystemPreset[] }
  return body.presets || []
}

export async function deletePreset(baseUrl: string, id: string, apiKey = ""): Promise<SystemPreset[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/presets/delete"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ id })
  })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { presets: SystemPreset[] }
  return body.presets || []
}

export async function getTelemetry(baseUrl: string, apiKey = ""): Promise<TelemetryData> {
  const response = await fetch(endpoint(baseUrl, "qwanto/telemetry"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as TelemetryData
}

export async function getDoctorReport(baseUrl: string, apiKey = ""): Promise<DoctorReport> {
  const response = await fetch(endpoint(baseUrl, "qwanto/doctor"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as DoctorReport
}

export async function getProbeRates(baseUrl: string, apiKey = "", refresh = false): Promise<ProbeRates> {
  const suffix = refresh ? "qwanto/probe?refresh=1" : "qwanto/probe"
  const response = await fetch(endpoint(baseUrl, suffix), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as ProbeRates
}

export interface BenchmarkMetrics {
  median_tok_s?: number
  p90_tok_s?: number
  p95_tok_s?: number
  peak_rss_mb?: number
  quantization?: string
  context_size?: number
  cache_state?: string
  backend?: string
  gates_passed?: Record<string, boolean>
}

export async function importLocalModel(baseUrl: string, path: string, apiKey = "", destination?: string) {
  return downloadModel(baseUrl, "", undefined, destination, apiKey, { provider: "local_file", path })
}

export async function unloadModel(baseUrl: string, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/unload"), {
    method: "POST",
    headers: headers(apiKey),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; model_id: string | null; backend: string }
}

export async function getAcquisitionProviders(baseUrl: string, apiKey = ""): Promise<AcquisitionProvider[]> {
  const response = await fetch(endpoint(baseUrl, "qwanto/providers"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { providers?: AcquisitionProvider[] }
  return body.providers || []
}

export type BenchmarkClassification =
  | "MEASURED"
  | "UNAVAILABLE"
  | "INVALID"
  | "TEST_FIXTURE"
  | "EXPERIMENTAL"
  | "PROJECTED"

export interface BenchmarkEvidence {
  schema_version?: string
  benchmark_id?: string
  timestamp_utc?: string
  evidence_classification: BenchmarkClassification
  error_reason?: string | null
  host_environment?: Record<string, unknown>
  runtime_metadata?: Record<string, unknown>
  model_metadata?: Record<string, unknown>
  benchmark_parameters?: Record<string, unknown>
  execution_evidence?: Record<string, unknown>
  measured_evidence?: {
    generated_tokens?: number
    wall_seconds?: number
    tok_per_sec?: number
    ttft_ms?: number | null
  } | null
  unavailable_metrics?: Record<string, string>
}

export interface BenchmarkReport {
  baseline?: BenchmarkMetrics | null
  candidate?: BenchmarkMetrics | null
  classification?: BenchmarkClassification
  source?: string | null
  evidence?: BenchmarkEvidence | null
  message?: string | null
}

export async function getBenchmarks(baseUrl: string, apiKey = ""): Promise<BenchmarkReport> {
  const response = await fetch(endpoint(baseUrl, "qwanto/benchmarks"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as BenchmarkReport
}

export interface SecurityReport {
  api_key_protected: boolean
  constant_time_auth: boolean
  cors_wildcard: boolean
  cors_allowed_origins: string[]
  security_headers_active: boolean
  path_traversal_protection: boolean
  max_request_body_bytes: number
  tls_proxy_supported: boolean
}

export async function getSecurityReport(baseUrl: string, apiKey = ""): Promise<SecurityReport> {
  const response = await fetch(endpoint(baseUrl, "qwanto/security"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as SecurityReport
}

export interface ConversionStatus {
  status: "idle" | "converting" | "done" | "error" | "cancelled"
  source?: string
  output?: string
  quant?: string
  progress: number | null
  message: string
  error?: string | null
  elapsed?: number
  speed_mb_s?: number
  stage?: string
  manifest?: Record<string, unknown> | null
}

export async function startConversion(
  baseUrl: string,
  apiKey = "",
  source: string,
  output?: string,
  quant = "q4_0"
): Promise<{ status: string; output: string; message: string }> {
  const response = await fetch(endpoint(baseUrl, "qwanto/convert"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ source, output, quant })
  })
  if (!response.ok) throw new Error(await responseError(response))
  return await response.json()
}

export async function getConversionStatus(baseUrl: string, apiKey = ""): Promise<ConversionStatus> {
  const response = await fetch(endpoint(baseUrl, "qwanto/convert/status"), { headers: headers(apiKey) })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as ConversionStatus
}

export async function cancelConversion(baseUrl: string, apiKey = "") {
  const response = await fetch(endpoint(baseUrl, "qwanto/convert/cancel"), {
    method: "POST",
    headers: headers(apiKey),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { status: string; message: string }
}

export interface GitHubIssueResult {
  status: "created"
  url: string
  number: number | null
}

export async function createGitHubIssue(
  baseUrl: string,
  apiKey: string,
  issue: { title: string; body: string; category: "Bug" | "Feature request" | "Performance" | "Privacy"; consent: true }
): Promise<GitHubIssueResult> {
  const response = await fetch(endpoint(baseUrl, "qwanto/github/issues"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify(issue),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as GitHubIssueResult
}

export interface QwnVerificationReport {
  status: "verified" | "failed" | "invalid_qwn" | "incompatible_format" | string
  format: string
  path: string
  name: string
  size_bytes: number
  size_formatted?: string
  sha256?: string | null
  qwn_validation: {
    status: "passed" | "failed" | "not_applicable" | string
    reason?: string
  }
  invariants?: {
    header_size_bytes: number
    tail_offset_aligned_4k: boolean
    all_tensors_aligned_4k: boolean
    all_tensors_padded_64b: boolean
    container_version: number
  }
  n_tensors?: number | null
  arch_dims?: number[] | null
  quantization?: string
  smoke_test?: {
    status: "passed" | "failed" | "not_run" | "unavailable" | string
    latency_ms?: number | null
    reason?: string
  }
  supported_by_qwnrun?: boolean
  hardware_fit?: {
    status: string
    reason?: string
    model_context_size?: number
    evaluated_context_size?: number
    estimated_kv_cache_bytes?: number
    required_ram_bytes?: number
  }
}

export async function verifyModel(baseUrl: string, path: string, apiKey = ""): Promise<QwnVerificationReport> {
  const response = await fetch(endpoint(baseUrl, "qwanto/models/verify"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ path }),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as QwnVerificationReport
}

export interface ExtractedAttachmentResult {
  name: string
  bytes: number
  mime: string
  kind: "text" | "code" | "pdf" | "docx" | "image" | "binary" | "empty" | string
  text: string
  note?: string
}

export async function extractAttachment(
  baseUrl: string,
  apiKey: string,
  file: { name: string; mime: string; data_base64: string },
): Promise<ExtractedAttachmentResult> {
  const response = await fetch(endpoint(baseUrl, "qwanto/attach"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify(file),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as ExtractedAttachmentResult
}

export async function webSearchQuery(
  baseUrl: string,
  apiKey: string,
  query: string,
  consent = true,
  maxResults = 6,
): Promise<{ query: string; results: WebSearchSource[] }> {
  const response = await fetch(endpoint(baseUrl, "qwanto/search"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ query, consent, max_results: maxResults }),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { query: string; results: WebSearchSource[] }
}

export async function webFetchUrl(
  baseUrl: string,
  apiKey: string,
  url: string,
  consent = true,
): Promise<{ url: string; title?: string; text?: string; json?: unknown; error?: string }> {
  const response = await fetch(endpoint(baseUrl, "qwanto/fetch"), {
    method: "POST",
    headers: headers(apiKey),
    body: JSON.stringify({ url, consent }),
  })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as { url: string; title?: string; text?: string; json?: unknown; error?: string }
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const value = typeof reader.result === "string" ? reader.result : ""
      const idx = value.indexOf(",")
      resolve(idx >= 0 ? value.slice(idx + 1) : value)
    }
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`))
    reader.readAsDataURL(file)
  })
}

