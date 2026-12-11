import { useEffect, useRef, useState } from "react"
import { BrowserChatView } from "@/components/BrowserChatView"
import { DesktopAgentView, type PendingDesktopApproval } from "@/components/DesktopAgentView"
import { DesktopSettingsView, type SessionUsage } from "@/components/DesktopSettingsView"
import type {
  AgentStepRecord,
  ChatAttachment,
  ChatMessage,
  DiscoveredModel,
  HealthResponse,
  QwantoConfig,
  RuntimeConfig,
  ThinkingLevel,
  WebSearchSource,
} from "@/lib/api"
import {
  extractAttachment,
  fileToBase64,
  getHealth,
  getQwantoConfig,
  listDiscoveredModels,
  listModels,
  loadModel,
  streamChat,
  unloadModel,
  webSearchQuery,
} from "@/lib/api"
import { chooseRecommendedModel, classifyGatewayFailure, gatewayStateFromHealth, type GatewayConnectionState } from "@/lib/gateway"
import { desktopInvoke, type AgentSession, type DesktopGatewayStatus, type DesktopToolResult, type ProjectMemory } from "@/lib/desktop"
import {
  loadStudioSettings,
  loadWebSessions,
  persistPublicSettings,
  saveStudioSettings,
  saveWebSessions,
  stored,
  type WebChatSession,
} from "@/lib/storage"
import { computeOptimalModelSettings } from "@/lib/modelProfiles"
import { profileConfig, type AgentProfile } from "@/lib/agent"
import { resolveSkillInvocation } from "@/lib/extensions"
import { buildDesktopSystemPrompt, parseToolCalls, summarizeToolResult } from "@/lib/desktopAgentLoop"

const makeMessage = (
  role: ChatMessage["role"],
  content: string,
  extra?: Pick<ChatMessage, "attachments" | "skill" | "sources" | "reasoning" | "agentSteps">,
): ChatMessage => ({
  id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`,
  role,
  content,
  ...(extra || {}),
})

export function isDesktopShell(): boolean {
  if (typeof window === "undefined") return false
  return window.location.protocol === "tauri:" || window.location.protocol === "asset:" || "__TAURI_INTERNALS__" in window
}

function buildAttachmentPromptBlock(attachments: ChatAttachment[]): string {
  if (!attachments.length) return ""
  const blocks = attachments.map((att) => {
    const header = `--- ${att.name} (${att.kind || att.mime || "file"}, ${att.size} bytes)`
    if (att.extracted_text) return `${header}\n${att.extracted_text}`
    if (att.note) return `${header} — ${att.note}`
    return `${header}\n(binary or non-text attachment)`
  })
  return `\n\n[Attached files]\n${blocks.join("\n\n")}`
}

function buildSourcesPromptBlock(sources: WebSearchSource[]): string {
  if (!sources.length) return ""
  const lines = sources.map((s, idx) => `[${idx + 1}] ${s.title || s.url}\n    URL: ${s.url}\n    ${s.snippet || ""}`)
  return `\n\n[Web search sources]\n${lines.join("\n")}`
}

export default function App() {
  const desktopShell = isDesktopShell()
  const servedByEngine = typeof window !== "undefined" && window.location.port !== "5173" && window.location.protocol.startsWith("http")
  const defaultBase = servedByEngine ? `${window.location.origin}/v1` : "http://127.0.0.1:8000/v1"
  const [baseUrl, setBaseUrl] = useState(() => stored(localStorage, "qwanto.baseUrl", defaultBase))
  const [apiKey, setApiKey] = useState("")
  const [model, setModel] = useState(() => stored(localStorage, "qwanto.model", ""))
  const [models, setModels] = useState<string[]>([])
  const [discoveredModels, setDiscoveredModels] = useState<DiscoveredModel[]>([])
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [config, setConfig] = useState<QwantoConfig | null>(null)
  const [connected, setConnected] = useState(false)
  const [connecting, setConnecting] = useState(false)
  const [gatewayState, setGatewayState] = useState<GatewayConnectionState>("not-running")
  const [gatewayMessage, setGatewayMessage] = useState("Connect to an already-running local gateway.")
  const [desktopGateway, setDesktopGateway] = useState<DesktopGatewayStatus | null>(null)
  const [initialStudio] = useState(() => loadStudioSettings(localStorage))
  const [initialWebStore] = useState(() => loadWebSessions(localStorage))
  const [agentMode, setAgentMode] = useState<"plan" | "agent">(initialStudio.agentMode)
  const [agentProfile, setAgentProfile] = useState<AgentProfile>(initialStudio.agentProfile)
  const [threadMode, setThreadMode] = useState<"auto" | "manual">(initialStudio.threadMode)
  const [manualThreads, setManualThreads] = useState(initialStudio.manualThreads)
  const [thinkingLevel, setThinkingLevel] = useState<ThinkingLevel>(initialStudio.thinkingLevel)
  const [systemPrompt, setSystemPrompt] = useState(initialStudio.systemPrompt)
  const [temperature, setTemperature] = useState(initialStudio.temperature)
  const [topP, setTopP] = useState(initialStudio.topP)
  const [maxTokens, setMaxTokens] = useState(initialStudio.maxTokens)
  const [contextSize, setContextSize] = useState(initialStudio.contextSize)
  const [runtimeBackend, setRuntimeBackend] = useState<"auto" | "cuda" | "cpu">(initialStudio.runtimeBackend)
  const [kvCacheMode, setKvCacheMode] = useState<"fp16" | "q8" | "turboquant-q4" | "auto">(initialStudio.kvCacheMode)
  const [speculativeDecoding, setSpeculativeDecoding] = useState(initialStudio.speculativeDecoding)
  const [threads, setThreads] = useState(initialStudio.threads)
  const [webSearchActive, setWebSearchActive] = useState(initialStudio.webSearchActive)
  const [autoOptimizeModels, setAutoOptimizeModels] = useState(initialStudio.autoOptimizeModels)
  const [optimizationReason, setOptimizationReason] = useState("")
  const [searchingWeb, setSearchingWeb] = useState(false)
  const [browserAttachments, setBrowserAttachments] = useState<ChatAttachment[]>([])
  const [attaching, setAttaching] = useState(false)
  const [webSessions, setWebSessions] = useState<WebChatSession[]>(initialWebStore.sessions)
  const [activeWebSessionId, setActiveWebSessionId] = useState<string>(
    () => initialWebStore.activeId || initialWebStore.sessions[0]?.id || `web-${globalThis.crypto?.randomUUID?.() || Date.now()}`,
  )
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    if (typeof window !== "undefined" && (window.location.protocol === "tauri:" || window.location.protocol === "asset:" || "__TAURI_INTERNALS__" in window)) {
      return []
    }
    const targetId = initialWebStore.activeId || initialWebStore.sessions[0]?.id
    return initialWebStore.sessions.find((s) => s.id === targetId)?.messages || []
  })
  const [draft, setDraft] = useState("")
  const [loading, setLoading] = useState(false)
  const [loadingModel, setLoadingModel] = useState(false)
  const [error, setError] = useState("")
  const [logs, setLogs] = useState<Array<{ time: string; type: "error" | "warn" | "info"; message: string }>>([])
  const [sessionUsage, setSessionUsage] = useState<SessionUsage>({
    promptTokens: null,
    completionTokens: null,
    totalTokens: null,
    elapsedMs: null,
    ttftMs: null,
    tokensPerSecond: null,
    contextUse: null,
    toolCalls: 0,
    queueState: "idle",
  })
  const [searchContext, setSearchContext] = useState("")
  const [desktopSessionId, setDesktopSessionId] = useState(() => `desktop-${globalThis.crypto?.randomUUID?.() || Date.now()}`)
  const [desktopWorkspace, setDesktopWorkspace] = useState("")
  const [desktopFileTree, setDesktopFileTree] = useState<string[]>([])
  const [pendingApproval, setPendingApproval] = useState<PendingDesktopApproval | null>(null)
  const pendingResumeRef = useRef<{
    approval: PendingDesktopApproval
    llmHistory: ChatMessage[]
    assistantMsgId: string
    stepIndex: number
    toolCallsSoFar: number
  } | null>(null)
  const uiShellStartedAt = useRef(performance.now())
  const [uiShellReadyElapsedMs, setUiShellReadyElapsedMs] = useState<number | null>(null)
  const [modelReadyElapsedMs, setModelReadyElapsedMs] = useState<number | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const desktopProbeRef = useRef(false)

  useEffect(() => {
    setUiShellReadyElapsedMs(Math.round(performance.now() - uiShellStartedAt.current))
  }, [])

  const addLog = (type: "error" | "warn" | "info", message: string) => {
    setLogs((current) => [...current.slice(-200), { time: new Date().toLocaleTimeString(), type, message }])
    if (desktopShell && type === "error") {
      void desktopInvoke("record_error", { source: "web", message, context: "Qwanto Code UI" }).catch(() => undefined)
    }
  }

  useEffect(() => {
    persistPublicSettings(localStorage, baseUrl, model)
  }, [baseUrl, model])

  useEffect(() => {
    saveStudioSettings(localStorage, {
      thinkingLevel,
      systemPrompt,
      temperature,
      topP,
      maxTokens,
      contextSize,
      runtimeBackend,
      kvCacheMode,
      speculativeDecoding,
      threads,
      webSearchActive,
      autoOptimizeModels,
      agentMode,
      agentProfile,
      threadMode,
      manualThreads,
    })
  }, [
    thinkingLevel,
    systemPrompt,
    temperature,
    topP,
    maxTokens,
    contextSize,
    runtimeBackend,
    kvCacheMode,
    speculativeDecoding,
    threads,
    webSearchActive,
    autoOptimizeModels,
    agentMode,
    agentProfile,
    threadMode,
    manualThreads,
  ])

  useEffect(() => {
    if (desktopShell) return
    setWebSessions((prev) => {
      const existingIdx = prev.findIndex((s) => s.id === activeWebSessionId)
      if (!messages.length && existingIdx < 0) {
        saveWebSessions(localStorage, prev, activeWebSessionId)
        return prev
      }
      const firstUser = messages.find((m) => m.role === "user")?.content || "New conversation"
      const title = firstUser.slice(0, 44).replace(/\s+/g, " ").trim() || "New conversation"
      const updatedSession: WebChatSession = {
        id: activeWebSessionId,
        title,
        updatedAt: new Date().toISOString(),
        model,
        messages,
      }
      const next =
        existingIdx >= 0
          ? [updatedSession, ...prev.filter((s) => s.id !== activeWebSessionId)]
          : [updatedSession, ...prev]
      saveWebSessions(localStorage, next, activeWebSessionId)
      return next
    })
  }, [messages, activeWebSessionId, model, desktopShell])

  const applyOptimalForModel = (targetPath?: string, inventoryArg?: DiscoveredModel[], healthArg?: HealthResponse | null) => {
    const list = inventoryArg || discoveredModels
    const target = targetPath || model
    const candidate = list.find((m) => m.path === target || m.name === target)
    const optimal = computeOptimalModelSettings(candidate, healthArg ?? health)
    setRuntimeBackend(optimal.backend)
    setContextSize(optimal.contextSize)
    setKvCacheMode(optimal.kvCacheMode)
    setSpeculativeDecoding(optimal.speculativeDecoding)
    setThreads(optimal.threads)
    setOptimizationReason(optimal.reason)
    return optimal
  }

  const refreshModels = async (healthOverride?: HealthResponse | null) => {
    const [availableModels, inventory, cfg] = await Promise.all([
      listModels(baseUrl, apiKey),
      listDiscoveredModels(baseUrl, apiKey),
      getQwantoConfig(baseUrl, apiKey).catch(() => null),
    ])
    setModels(availableModels)
    const invModels = inventory.models || []
    setDiscoveredModels(invModels)
    if (cfg) setConfig(cfg)
    const activePath = cfg?.model_path || ""
    const activeId = cfg?.model_id || ""
    let resolvedModel = model
    if (activePath || activeId) {
      resolvedModel = activePath || activeId
      setModel(resolvedModel)
    } else {
      const choice = chooseRecommendedModel(invModels, model)
      if (choice.model && choice.model.path !== model) {
        resolvedModel = choice.model.path
        setModel(resolvedModel)
      } else if (!choice.model && availableModels.length > 0 && !availableModels.includes(model)) {
        resolvedModel = availableModels[0]
        setModel(resolvedModel)
      } else if (!choice.model && availableModels.length === 0 && model) {
        resolvedModel = ""
        setModel("")
      }
    }
    const candidate = invModels.find((m) => m.path === resolvedModel || m.name === resolvedModel)
    const optimal = computeOptimalModelSettings(candidate, healthOverride ?? health)
    setOptimizationReason(optimal.reason)
    try {
      if (autoOptimizeModels && !localStorage.getItem("qwanto.studioSettings.v1") && resolvedModel) {
        setRuntimeBackend(optimal.backend)
        setContextSize(optimal.contextSize)
        setKvCacheMode(optimal.kvCacheMode)
        setSpeculativeDecoding(optimal.speculativeDecoding)
        setThreads(optimal.threads)
      }
    } catch { /* ignore storage restrictions */ }
  }

  const connect = async (scanModels = false) => {
    setConnecting(true)
    setError("")
    try {
      const healthResult = await getHealth(baseUrl, apiKey)
      const state = gatewayStateFromHealth(healthResult)
      if (state !== "connected" && state !== "model-required") throw new Error("Incompatible Qwanto gateway version.")
      setHealth(healthResult)
      if (scanModels) {
        await refreshModels(healthResult)
      } else {
        const cfg = await getQwantoConfig(baseUrl, apiKey).catch(() => null)
        if (cfg) setConfig(cfg)
      }
      setConnected(true)
      setGatewayState(state)
      setGatewayMessage(
        state === "model-required"
          ? "Gateway ready. Choose a validated local QWN model to start inference."
          : "Local gateway ready.",
      )
    } catch (cause) {
      setConnected(false)
      setHealth(null)
      setConfig(null)
      const state = cause instanceof Error && cause.message.includes("Incompatible") ? "incompatible-version" : classifyGatewayFailure(cause)
      setGatewayState(state)
      const message =
        state === "wrong-server"
          ? "This is a static web server, not the Qwanto gateway."
          : state === "incompatible-version"
            ? "The gateway API version is incompatible."
            : desktopShell
              ? "The local gateway sidecar is not ready yet."
              : "Start Qwanto Code or an existing local gateway, then probe again."
      setGatewayMessage(message)
      setError(cause instanceof Error ? cause.message : "Could not reach the local gateway.")
      addLog("error", `Connect: ${cause instanceof Error ? cause.message : cause}`)
    } finally {
      setConnecting(false)
    }
  }

  useEffect(() => {
    if (!desktopShell) return
    let disposed = false
    const sync = async () => {
      try {
        const status = await desktopInvoke<DesktopGatewayStatus>("get_gateway_status")
        if (disposed) return
        setDesktopGateway(status)
        if (status.api_url) setBaseUrl(`${status.api_url}/v1`)
        if (status.state === "failed") {
          setGatewayState("failed")
          setGatewayMessage(status.error || "The gateway sidecar failed to start.")
        }
      } catch (cause) {
        if (!disposed) {
          setDesktopGateway({
            state: "failed",
            api_url: null,
            port: null,
            error: cause instanceof Error ? cause.message : "Desktop bridge unavailable.",
            sidecar_packaged: false,
          })
          setGatewayState("failed")
          setGatewayMessage("Open this page inside Qwanto Code to start the gateway automatically.")
        }
      }
    }
    void sync()
    const timer = window.setInterval(() => void sync(), 1500)
    return () => {
      disposed = true
      window.clearInterval(timer)
    }
  }, [desktopShell])

  useEffect(() => {
    if (!desktopShell || !desktopGateway?.api_url || desktopProbeRef.current || !baseUrl.startsWith(desktopGateway.api_url)) return
    desktopProbeRef.current = true
    void connect(false)
  }, [desktopShell, desktopGateway?.api_url, baseUrl])

  useEffect(() => {
    if (servedByEngine && !desktopShell) void connect(true)
  }, [servedByEngine, desktopShell])

  const handleLoadModel = async (path: string, runtimeOverride?: Partial<RuntimeConfig>) => {
    if (!connected || !path) return
    setLoadingModel(true)
    setError("")
    const startedAt = performance.now()
    try {
      const profile = profileConfig(agentProfile)
      const runtimeConfig: RuntimeConfig = desktopShell
        ? {
            backend: "auto",
            context_size: profile.contextSize,
            max_tokens: profile.maxTokens,
            kv_cache_mode: "fp16",
            quantization: "auto",
            kernel: "auto",
            seed: 0,
            ...(threadMode === "manual" ? { threads: manualThreads } : {}),
            ...(runtimeOverride || {}),
          }
        : {
            backend: runtimeOverride?.backend || runtimeBackend,
            context_size: runtimeOverride?.context_size || contextSize,
            max_tokens: runtimeOverride?.max_tokens || maxTokens,
            kv_cache_mode: runtimeOverride?.kv_cache_mode || kvCacheMode,
            speculative_decoding: runtimeOverride?.speculative_decoding ?? speculativeDecoding,
            quantization: "auto",
            kernel: "auto",
            seed: 0,
            ...((runtimeOverride?.threads ?? threads) > 0 ? { threads: runtimeOverride?.threads ?? threads } : {}),
          }
      const result = await loadModel(
        baseUrl,
        path,
        "auto",
        undefined,
        apiKey,
        runtimeConfig.context_size,
        undefined,
        runtimeConfig,
      )
      setModel(path || result.model_id)
      await connect(true)
      setModelReadyElapsedMs(Math.round(performance.now() - startedAt))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not start the selected model.")
      addLog("error", `Model start: ${cause instanceof Error ? cause.message : cause}`)
    } finally {
      setLoadingModel(false)
    }
  }

  const handleStopModel = async () => {
    setLoadingModel(true)
    try {
      await unloadModel(baseUrl, apiKey)
      setModel("")
      setModelReadyElapsedMs(null)
      setHealth(null)
      setConfig((prev) => (prev ? { ...prev, model_id: null, model_path: "", backend: "none" } : prev))
      setGatewayState("model-required")
      setGatewayMessage("Gateway ready. Choose a validated local QWN model to start inference.")
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not stop the model.")
    } finally {
      setLoadingModel(false)
    }
  }

  const handleMode = async (mode: "plan" | "agent") => {
    setAgentMode(mode)
    if (!desktopShell) return
    try {
      await desktopInvoke("set_execution_mode", { mode })
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not change agent mode.")
    }
  }

  const handleAddBrowserFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList)
    if (!files.length || !connected) return
    setAttaching(true)
    setError("")
    try {
      const processed: ChatAttachment[] = []
      for (const file of files.slice(0, 6)) {
        const previewable = file.type.startsWith("image/")
        const data_base64 = await fileToBase64(file)
        const extracted = await extractAttachment(baseUrl, apiKey, {
          name: file.name,
          mime: file.type || "application/octet-stream",
          data_base64,
        })
        processed.push({
          id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${file.name}`,
          name: extracted.name || file.name,
          mime: extracted.mime || file.type || "application/octet-stream",
          size: extracted.bytes || file.size,
          kind: extracted.kind,
          extracted_text: extracted.text,
          note: extracted.note,
          previewable,
        })
      }
      setBrowserAttachments((current) => [...current, ...processed])
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Attachment processing failed.")
    } finally {
      setAttaching(false)
    }
  }

  const runLlmStreamStep = async (
    llmMessages: ChatMessage[],
    assistantId: string,
    startedAt: number,
    toolCountSoFar: number,
    overrideOptions?: { temp: number; maxTok: number; topPVal?: number; thinkLvl: ThinkingLevel },
  ): Promise<{ content: string; reasoning: string; cancelled: boolean }> => {
    const controller = new AbortController()
    abortRef.current = controller
    let pendingDelta = ""
    let pendingReasoning = ""
    let fullContent = ""
    let fullReasoning = ""
    let rafId: number | null = null
    let firstTokenAt: number | null = null
    let streamedChunks = 0

    const flushPending = () => {
      rafId = null
      if (!pendingDelta && !pendingReasoning) return
      const chunk = pendingDelta
      const rChunk = pendingReasoning
      pendingDelta = ""
      pendingReasoning = ""
      setMessages((current) =>
        current.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                content: item.content + chunk,
                ...(rChunk ? { reasoning: (item.reasoning || "") + rChunk } : {}),
              }
            : item,
        ),
      )
      if (firstTokenAt !== null) {
        const elapsedSinceFirst = Math.max((performance.now() - firstTokenAt) / 1000, 0.001)
        setSessionUsage((current) => ({
          ...current,
          completionTokens: streamedChunks,
          elapsedMs: performance.now() - startedAt,
          ttftMs: current.ttftMs ?? firstTokenAt! - startedAt,
          tokensPerSecond: streamedChunks / elapsedSinceFirst,
          toolCalls: toolCountSoFar,
          queueState: "streaming",
        }))
      }
    }

    const scheduleFlush = () => {
      if (rafId === null) {
        if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
          rafId = window.requestAnimationFrame(flushPending)
        } else {
          flushPending()
        }
      }
    }

    const opts = overrideOptions || {
      temp: temperature,
      maxTok: maxTokens,
      topPVal: topP,
      thinkLvl: thinkingLevel,
    }

    try {
      const result = await streamChat({
        baseUrl,
        apiKey,
        model,
        messages: llmMessages,
        temperature: opts.temp,
        maxTokens: opts.maxTok,
        topP: opts.topPVal,
        enableThinking: opts.thinkLvl === "high",
        thinkingLevel: opts.thinkLvl,
        signal: controller.signal,
        onDelta: (delta) => {
          if (firstTokenAt === null) firstTokenAt = performance.now()
          streamedChunks += 1
          pendingDelta += delta
          fullContent += delta
          scheduleFlush()
        },
        onReasoningDelta: (rDelta) => {
          if (firstTokenAt === null) firstTokenAt = performance.now()
          streamedChunks += 1
          pendingReasoning += rDelta
          fullReasoning += rDelta
          scheduleFlush()
        },
      })
      if (rafId !== null && typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") {
        window.cancelAnimationFrame(rafId)
      }
      flushPending()
      const elapsedMs = performance.now() - startedAt
      setSessionUsage({
        promptTokens: result.usage?.prompt_tokens ?? null,
        completionTokens: result.usage?.completion_tokens ?? null,
        totalTokens: result.usage?.total_tokens ?? null,
        elapsedMs,
        ttftMs: result.ttftMs,
        tokensPerSecond: result.tokensPerSecond,
        contextUse: contextSize > 0 && result.usage?.total_tokens ? Math.min(1, result.usage.total_tokens / contextSize) : null,
        cachedTokens: result.usage?.prompt_tokens_details?.cached_tokens ?? null,
        toolCalls: toolCountSoFar,
        queueState: result.queueWaitMs != null && result.queueWaitMs > 0 ? `waited ${Math.round(result.queueWaitMs)} ms` : "complete",
      })
      return { content: fullContent, reasoning: fullReasoning, cancelled: false }
    } catch (cause) {
      if (rafId !== null && typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") {
        window.cancelAnimationFrame(rafId)
      }
      flushPending()
      if (controller.signal.aborted) {
        return { content: fullContent, reasoning: fullReasoning, cancelled: true }
      }
      throw cause
    } finally {
      abortRef.current = null
    }
  }

  const continueDesktopAgentLoop = async (
    llmHistory: ChatMessage[],
    assistantId: string,
    startedAt: number,
    stepStart: number,
    toolCallsSoFar: number,
  ) => {
    const profile = profileConfig(agentProfile)
    let currentHistory = [...llmHistory]
    let toolsCount = toolCallsSoFar

    for (let step = stepStart; step < 8; step++) {
      const { content, cancelled } = await runLlmStreamStep(currentHistory, assistantId, startedAt, toolsCount, {
        temp: profile.temperature,
        maxTok: profile.maxTokens,
        topPVal: profile.topP,
        thinkLvl: thinkingLevel,
      })
      if (cancelled) break

      const toolCalls = parseToolCalls(content)
      if (!toolCalls.length || !desktopWorkspace) break

      const observations: string[] = []
      let pausedForApproval = false

      for (const tc of toolCalls) {
        const stepRecordId = globalThis.crypto?.randomUUID?.() || `step-${Date.now()}-${Math.random()}`
        const initialStep: AgentStepRecord = {
          id: stepRecordId,
          tool: tc.name,
          args: tc.args,
          status: "running",
        }
        setMessages((cur) =>
          cur.map((m) => (m.id === assistantId ? { ...m, agentSteps: [...(m.agentSteps || []), initialStep] } : m)),
        )

        let res: DesktopToolResult
        try {
          if (tc.name === "web_search") {
            res = await desktopInvoke<DesktopToolResult>("web_search", {
              query: String(tc.args.query || ""),
            })
          } else {
            res = await desktopInvoke<DesktopToolResult>("execute_agent_tool", {
              sessionId: desktopSessionId,
              toolName: tc.name,
              args: tc.args,
            })
          }
        } catch (err) {
          res = {
            success: false,
            outcome: "error",
            output: "",
            error: err instanceof Error ? err.message : "Desktop tool execution failed.",
            truncated: false,
            approval_token: null,
          }
        }

        if (res.outcome === "needs_approval" && res.approval_token) {
          const approvalPayload: PendingDesktopApproval = {
            messageId: assistantId,
            stepId: stepRecordId,
            toolName: tc.name,
            args: tc.args,
            approvalToken: res.approval_token,
            description: res.action_details?.description || `Approve ${tc.name}`,
            command: res.action_details?.command,
            targetPath: res.action_details?.target_path,
            diffPreview: res.action_details?.diff_preview,
          }
          setMessages((cur) =>
            cur.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    agentSteps: (m.agentSteps || []).map((s) =>
                      s.id === stepRecordId
                        ? {
                            ...s,
                            status: "needs_approval",
                            approvalToken: res.approval_token,
                            description: approvalPayload.description,
                            commandPreview: res.action_details?.command,
                            diffPreview: res.action_details?.diff_preview,
                          }
                        : s,
                    ),
                  }
                : m,
            ),
          )
          const updatedHistory = [...currentHistory, makeMessage("assistant", content)]
          pendingResumeRef.current = {
            approval: approvalPayload,
            llmHistory: updatedHistory,
            assistantMsgId: assistantId,
            stepIndex: step + 1,
            toolCallsSoFar: toolsCount,
          }
          setPendingApproval(approvalPayload)
          pausedForApproval = true
          break
        }

        toolsCount += 1
        setMessages((cur) =>
          cur.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  agentSteps: (m.agentSteps || []).map((s) =>
                    s.id === stepRecordId
                      ? {
                          ...s,
                          status: res.outcome === "denied" ? "denied" : res.success ? "done" : "error",
                          output: res.output,
                          error: res.error,
                        }
                      : s,
                  ),
                }
              : m,
          ),
        )
        observations.push(summarizeToolResult(tc.name, res))
      }

      if (pausedForApproval) break
      currentHistory = [
        ...currentHistory,
        makeMessage("assistant", content),
        makeMessage("user", observations.join("\n\n")),
      ]
    }
  }

  const resolvePendingApproval = async (approved: boolean) => {
    const pending = pendingResumeRef.current
    if (!pending) return
    pendingResumeRef.current = null
    setPendingApproval(null)
    const { approval, llmHistory, assistantMsgId, stepIndex, toolCallsSoFar } = pending

    let obs: string
    if (!approved) {
      setMessages((cur) =>
        cur.map((m) =>
          m.id === assistantMsgId
            ? {
                ...m,
                agentSteps: (m.agentSteps || []).map((s) =>
                  s.id === approval.stepId ? { ...s, status: "denied", error: "Rejected by user." } : s,
                ),
              }
            : m,
        ),
      )
      obs = `[Tool observation: ${approval.toolName} DENIED by user]`
    } else {
      setLoading(true)
      let res: DesktopToolResult
      try {
        if (approval.toolName === "web_search") {
          res = await desktopInvoke<DesktopToolResult>("web_search", {
            query: String(approval.args.query || ""),
            approvalToken: approval.approvalToken,
          })
        } else {
          res = await desktopInvoke<DesktopToolResult>("execute_agent_tool", {
            sessionId: desktopSessionId,
            toolName: approval.toolName,
            args: approval.args,
            approvalToken: approval.approvalToken,
          })
        }
      } catch (err) {
        res = {
          success: false,
          outcome: "error",
          output: "",
          error: err instanceof Error ? err.message : "Approved execution failed.",
          truncated: false,
          approval_token: null,
        }
      }
      setMessages((cur) =>
        cur.map((m) =>
          m.id === assistantMsgId
            ? {
                ...m,
                agentSteps: (m.agentSteps || []).map((s) =>
                  s.id === approval.stepId
                    ? {
                        ...s,
                        status: res.outcome === "denied" ? "denied" : res.success ? "done" : "error",
                        output: res.output,
                        error: res.error,
                      }
                    : s,
                ),
              }
            : m,
        ),
      )
      obs = summarizeToolResult(approval.toolName, res)
    }

    try {
      setLoading(true)
      const nextHistory = [...llmHistory, makeMessage("user", obs)]
      await continueDesktopAgentLoop(nextHistory, assistantMsgId, performance.now(), stepIndex, toolCallsSoFar + (approved ? 1 : 0))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Agent resume failed.")
    } finally {
      setLoading(false)
    }
  }

  const send = async (attachmentsArg: ChatAttachment[] = []) => {
    const activeAttachments = desktopShell ? attachmentsArg : browserAttachments
    const content = draft.trim()
    if ((!content && !activeAttachments.length) || !connected || !model || loading) return

    const invocation = resolveSkillInvocation(content)
    const prompt = invocation?.prompt || content || "Analyze the attached files."
    let fetchedSources: WebSearchSource[] = []

    if (!desktopShell && webSearchActive && content) {
      setSearchingWeb(true)
      try {
        const searchRes = await webSearchQuery(baseUrl, apiKey, content, true, 5)
        fetchedSources = searchRes.results || []
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : "Web search failed.")
      } finally {
        setSearchingWeb(false)
      }
    }

    const userDisplay = makeMessage("user", prompt, {
      attachments: activeAttachments,
      skill: invocation?.skill,
      sources: fetchedSources.length ? fetchedSources : undefined,
    })

    const promptForModel =
      prompt +
      buildAttachmentPromptBlock(activeAttachments) +
      (searchContext ? `\n\n[Approved web sources]\n${searchContext}` : "") +
      buildSourcesPromptBlock(fetchedSources)

    const userModelMsg = makeMessage("user", promptForModel)
    const assistant = makeMessage("assistant", "")
    const historyDisplay = [...messages, userDisplay]
    setMessages([...historyDisplay, assistant])
    setDraft("")
    if (!desktopShell) setBrowserAttachments([])
    setLoading(true)
    const startedAt = performance.now()
    setSessionUsage((current) => ({ ...current, queueState: "queued", toolCalls: 0 }))
    setError("")

    try {
      const priorModelMsgs = messages.map((m) =>
        m.role === "user" && m.attachments?.length ? { ...m, content: m.content + buildAttachmentPromptBlock(m.attachments) } : m,
      )
      let systemPrefixMsgs: ChatMessage[] = []
      if (desktopShell) {
        let projectMemory: ProjectMemory | null = null
        if (desktopWorkspace) {
          projectMemory = await desktopInvoke<ProjectMemory>("get_project_memory").catch(() => null)
        }
        systemPrefixMsgs = [
          makeMessage(
            "system",
            buildDesktopSystemPrompt({
              workspace: desktopWorkspace,
              mode: agentMode,
              fileTree: desktopFileTree,
              projectMemory,
            }),
          ),
        ]
      } else if (systemPrompt.trim()) {
        systemPrefixMsgs = [makeMessage("system", systemPrompt.trim())]
      }

      const llmMessages = [...systemPrefixMsgs, ...priorModelMsgs, userModelMsg]
      if (desktopShell) {
        await continueDesktopAgentLoop(llmMessages, assistant.id, startedAt, 0, 0)
      } else {
        await runLlmStreamStep(llmMessages, assistant.id, startedAt, 0)
      }
      setSearchContext("")
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Generation failed.")
      addLog("error", `Generation: ${cause instanceof Error ? cause.message : cause}`)
      setMessages((current) => current.filter((item) => item.id !== assistant.id || item.content || item.reasoning))
    } finally {
      setLoading(false)
    }
  }

  const clear = () => {
    pendingResumeRef.current = null
    setPendingApproval(null)
    setMessages([])
    if (!desktopShell) {
      setWebSessions((prev) => {
        const filtered = prev.filter((s) => s.id !== activeWebSessionId)
        saveWebSessions(localStorage, filtered, activeWebSessionId)
        return filtered
      })
    }
  }

  const handleNewWebChat = () => {
    const nextId = `web-${globalThis.crypto?.randomUUID?.() || Date.now()}`
    setActiveWebSessionId(nextId)
    setMessages([])
    setDraft("")
    setError("")
  }

  const handleSelectWebChat = (id: string) => {
    const found = webSessions.find((s) => s.id === id)
    if (!found) return
    setActiveWebSessionId(found.id)
    setMessages(found.messages)
    saveWebSessions(localStorage, webSessions, found.id)
  }

  const handleDeleteWebChat = (id: string) => {
    const remaining = webSessions.filter((s) => s.id !== id)
    setWebSessions(remaining)
    if (id === activeWebSessionId) {
      const next = remaining[0]
      if (next) {
        setActiveWebSessionId(next.id)
        setMessages(next.messages)
        saveWebSessions(localStorage, remaining, next.id)
      } else {
        const freshId = `web-${globalThis.crypto?.randomUUID?.() || Date.now()}`
        setActiveWebSessionId(freshId)
        setMessages([])
        saveWebSessions(localStorage, remaining, freshId)
      }
    } else {
      saveWebSessions(localStorage, remaining, activeWebSessionId)
    }
  }

  const resumeSession = (session: AgentSession) => {
    setMessages(
      session.steps
        .filter((step) => step.step_type === "user" || step.step_type === "assistant")
        .map((step) => ({ id: step.id, role: step.step_type as ChatMessage["role"], content: step.content })),
    )
    setModel(session.active_model)
    setAgentMode(session.mode === "agent" ? "agent" : "plan")
  }

  if (desktopShell) {
    return (
      <DesktopAgentView
        gateway={desktopGateway}
        gatewayState={gatewayState}
        gatewayMessage={gatewayMessage}
        connected={connected}
        onProbe={() => void connect(false)}
        model={model}
        models={models}
        discoveredModels={discoveredModels}
        onSelectModel={setModel}
        onLoadModel={(path) => void handleLoadModel(path)}
        onStopModel={() => void handleStopModel()}
        loadingModel={loadingModel}
        mode={agentMode}
        onModeChange={(mode) => void handleMode(mode)}
        profile={agentProfile}
        onProfileChange={setAgentProfile}
        thinkingLevel={thinkingLevel}
        onThinkingLevelChange={setThinkingLevel}
        messages={messages}
        draft={draft}
        onDraftChange={setDraft}
        onSend={(attachments) => void send(attachments)}
        onStopGeneration={() => abortRef.current?.abort()}
        onClear={clear}
        onResumeSession={resumeSession}
        usage={sessionUsage}
        loading={loading}
        error={error}
        uiShellReadyElapsedMs={uiShellReadyElapsedMs}
        modelReadyElapsedMs={modelReadyElapsedMs}
        sessionId={desktopSessionId}
        onSessionIdChange={setDesktopSessionId}
        workspace={desktopWorkspace}
        onWorkspaceChange={(root, tree) => {
          setDesktopWorkspace(root)
          setDesktopFileTree(tree)
        }}
        pendingApproval={pendingApproval}
        onApproveAgentStep={() => void resolvePendingApproval(true)}
        onRejectAgentStep={() => void resolvePendingApproval(false)}
        onRestartGateway={async () => {
          try {
            await desktopInvoke("restart_gateway")
            await connect(false)
          } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Gateway restart failed.")
            addLog("error", `Gateway restart: ${cause instanceof Error ? cause.message : cause}`)
          }
        }}
        settingsContent={
          <DesktopSettingsView
            baseUrl={baseUrl}
            apiKey={apiKey}
            gatewayReady={connected}
            gatewayReadyElapsedMs={desktopGateway?.ready_elapsed_ms}
            logs={logs}
            model={model}
            models={discoveredModels}
            onInventoryLoaded={(inventory) => {
              setDiscoveredModels(inventory)
              setModels(inventory.map((candidate) => candidate.path))
            }}
            onSelectModel={setModel}
            onActivateModel={(path) => void handleLoadModel(path)}
            loadingModel={loadingModel}
            profile={agentProfile}
            onProfileChange={setAgentProfile}
            threadMode={threadMode}
            manualThreads={manualThreads}
            onThreadModeChange={setThreadMode}
            onManualThreadsChange={setManualThreads}
            usage={sessionUsage}
            onIncludeSearchContext={(sources) =>
              setSearchContext(sources.map((source) => `${source.title}\n${source.url}\n${source.snippet}`).join("\n\n"))
            }
          />
        }
      />
    )
  }

  return (
    <BrowserChatView
      baseUrl={baseUrl}
      apiKey={apiKey}
      onBaseUrlChange={setBaseUrl}
      onApiKeyChange={setApiKey}
      model={model}
      models={models}
      discoveredModels={discoveredModels}
      onModelChange={setModel}
      temperature={temperature}
      onTemperatureChange={setTemperature}
      maxTokens={maxTokens}
      onMaxTokensChange={setMaxTokens}
      connected={connected}
      gatewayState={gatewayState}
      gatewayMessage={gatewayMessage}
      onProbe={() => void connect(true)}
      probing={connecting}
      messages={messages}
      draft={draft}
      onDraftChange={setDraft}
      onSend={() => void send()}
      onStop={() => abortRef.current?.abort()}
      onClear={clear}
      usage={sessionUsage}
      loading={loading}
      error={error}
      health={health}
      config={config}
      thinkingLevel={thinkingLevel}
      onThinkingLevelChange={setThinkingLevel}
      systemPrompt={systemPrompt}
      onSystemPromptChange={setSystemPrompt}
      topP={topP}
      onTopPChange={setTopP}
      contextSize={contextSize}
      onContextSizeChange={setContextSize}
      runtimeBackend={runtimeBackend}
      onRuntimeBackendChange={setRuntimeBackend}
      kvCacheMode={kvCacheMode}
      onKvCacheModeChange={setKvCacheMode}
      speculativeDecoding={speculativeDecoding}
      onSpeculativeDecodingChange={setSpeculativeDecoding}
      threads={threads}
      onThreadsChange={setThreads}
      onRefreshModels={refreshModels}
      onLoadModel={handleLoadModel}
      onUnloadModel={handleStopModel}
      loadingModel={loadingModel}
      webSearchActive={webSearchActive}
      onWebSearchActiveChange={setWebSearchActive}
      searchingWeb={searchingWeb}
      attachments={browserAttachments}
      attaching={attaching}
      onAddFiles={(files) => void handleAddBrowserFiles(files)}
      onRemoveAttachment={(id) => setBrowserAttachments((cur) => cur.filter((a) => a.id !== id))}
      autoOptimizeModels={autoOptimizeModels}
      onAutoOptimizeModelsChange={setAutoOptimizeModels}
      optimizationReason={optimizationReason}
      onApplyOptimalNow={(target) => {
        const optimal = applyOptimalForModel(target)
        const targetModel = target || model
        if (connected && targetModel) {
          void handleLoadModel(targetModel, {
            backend: optimal.backend,
            context_size: optimal.contextSize,
            max_tokens: maxTokens,
            kv_cache_mode: optimal.kvCacheMode,
            speculative_decoding: optimal.speculativeDecoding,
          })
        }
      }}
      webSessions={webSessions}
      activeWebSessionId={activeWebSessionId}
      onNewChat={handleNewWebChat}
      onSelectChat={handleSelectWebChat}
      onDeleteChat={handleDeleteWebChat}
    />
  )
}

export function QwantoBrand() {
  return <img className="brand-icon" src="/qwanto-icon.png" alt="Qwanto Code" />
}
