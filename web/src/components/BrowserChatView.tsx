import { useEffect, useRef, useState, type DragEvent } from "react"
import {
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  CircleStop,
  Copy,
  Cpu,
  FileText,
  Globe,
  History,
  LoaderCircle,
  MessageSquare,
  Paperclip,
  Plus,
  RefreshCw,
  Server,
  Settings2,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
  Zap,
} from "lucide-react"
import type { WebChatSession } from "@/lib/storage"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import type {
  ChatAttachment,
  ChatMessage,
  DiscoveredModel,
  HealthResponse,
  QwantoConfig,
  RuntimeConfig,
  ThinkingLevel,
} from "@/lib/api"
import type { GatewayConnectionState } from "@/lib/gateway"
import { GatewayStatusBanner } from "@/components/GatewayStatusBanner"
import { QwantoMark } from "@/components/QwantoMark"
import { MarkdownMessage } from "@/components/MarkdownMessage"
import { WebStudioDrawer, type WebStudioTab } from "@/components/WebStudioDrawer"
import type { SessionUsage } from "@/components/DesktopSettingsView"

interface BrowserChatViewProps {
  baseUrl: string
  apiKey: string
  onBaseUrlChange: (value: string) => void
  onApiKeyChange: (value: string) => void
  model: string
  models: string[]
  discoveredModels: DiscoveredModel[]
  onModelChange: (value: string) => void
  temperature: number
  onTemperatureChange: (value: number) => void
  maxTokens: number
  onMaxTokensChange: (value: number) => void
  connected: boolean
  gatewayState: GatewayConnectionState
  gatewayMessage: string
  onProbe: () => void
  probing: boolean
  messages: ChatMessage[]
  draft: string
  onDraftChange: (value: string) => void
  onSend: () => void
  onStop: () => void
  onClear: () => void
  usage?: SessionUsage
  loading: boolean
  error: string
  // Studio Pro controls (optional for backward compatibility with unit tests)
  health?: HealthResponse | null
  config?: QwantoConfig | null
  thinkingLevel?: ThinkingLevel
  onThinkingLevelChange?: (level: ThinkingLevel) => void
  systemPrompt?: string
  onSystemPromptChange?: (value: string) => void
  topP?: number
  onTopPChange?: (value: number) => void
  contextSize?: number
  onContextSizeChange?: (value: number) => void
  runtimeBackend?: "auto" | "cuda" | "cpu"
  onRuntimeBackendChange?: (value: "auto" | "cuda" | "cpu") => void
  kvCacheMode?: "fp16" | "q8" | "turboquant-q4" | "auto"
  onKvCacheModeChange?: (value: "fp16" | "q8" | "turboquant-q4" | "auto") => void
  speculativeDecoding?: boolean
  onSpeculativeDecodingChange?: (value: boolean) => void
  threads?: number
  onThreadsChange?: (value: number) => void
  onRefreshModels?: () => Promise<void>
  onLoadModel?: (path: string, runtimeOverride?: Partial<RuntimeConfig>) => Promise<void>
  onUnloadModel?: () => Promise<void>
  loadingModel?: boolean
  webSearchActive?: boolean
  onWebSearchActiveChange?: (active: boolean) => void
  searchingWeb?: boolean
  attachments?: ChatAttachment[]
  attaching?: boolean
  onAddFiles?: (files: FileList | File[]) => void
  onRemoveAttachment?: (id: string) => void
  autoOptimizeModels?: boolean
  onAutoOptimizeModelsChange?: (v: boolean) => void
  optimizationReason?: string
  onApplyOptimalNow?: (targetPath?: string) => void
  webSessions?: WebChatSession[]
  activeWebSessionId?: string
  onNewChat?: () => void
  onSelectChat?: (id: string) => void
  onDeleteChat?: (id: string) => void
}

const STARTER_PROMPTS = [
  {
    accent: "teal",
    eyebrow: "GPU-Resident CUDA & SIMD",
    title: "Tiered Memory Streaming",
    description: "Explain how VRAM -> Host RAM -> NVMe mmap prefetching cuts cold starts and tail latency.",
    prompt: "Explain in two crisp sentences how NVMe-to-RAM-to-VRAM tiering accelerates local LLM inference.",
  },
  {
    accent: "cyan",
    eyebrow: "Fail-Closed .qwn Security",
    eyebrowIcon: "shield",
    title: "SHA-256 & KV Cache Fidelity",
    description: "Compare FP16, Q8, and TurboQuant-Q4 KV caching tradeoffs and SHA-256 container checks.",
    prompt: "Compare FP16, Q8, and 4-bit KV caching memory vs perplexity tradeoffs concisely.",
  },
  {
    accent: "purple",
    eyebrow: "OpenAI /v1 + SSE Stream",
    title: "Local Streaming SDK",
    description: "Generate a clean Python OpenAI client snippet for Qwanto SSE chat completions.",
    prompt: "Write a clean 10-line Python script using the OpenAI SDK to stream from http://127.0.0.1:8000/v1.",
  },
] as const

const NEXT_THINKING: Record<ThinkingLevel, ThinkingLevel> = {
  none: "medium",
  medium: "high",
  high: "none",
}

const THINKING_LABEL: Record<ThinkingLevel, string> = {
  none: "Thinking: Off",
  medium: "Thinking: Medium",
  high: "Thinking: Deep",
}

function ThinkingBlock({ reasoning, streaming }: { reasoning: string; streaming: boolean }) {
  const [expanded, setExpanded] = useState(streaming)

  useEffect(() => {
    if (streaming) setExpanded(true)
  }, [streaming])

  return (
    <div className={`qwn-thinking-block ${streaming ? "is-streaming" : ""}`}>
      <button
        type="button"
        className="qwn-thinking-toggle"
        onClick={() => setExpanded((value) => !value)}
        aria-expanded={expanded}
      >
        <Brain className="size-3.5" />
        <span>{streaming ? "Reasoning live…" : `Thinking trace (${reasoning.length.toLocaleString()} chars)`}</span>
        {expanded ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
      </button>
      {expanded && (
        <pre className="qwn-thinking-body">{reasoning}</pre>
      )}
    </div>
  )
}

export function BrowserChatView(props: BrowserChatViewProps) {
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [drawerTab, setDrawerTab] = useState<WebStudioTab>("models")
  const [historyOpen, setHistoryOpen] = useState(false)
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const [draggingFiles, setDraggingFiles] = useState(false)
  const listRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const modelLabel = props.model ? props.model.split(/[/\\]/).pop() || props.model : "No model loaded"
  const usage = props.usage
  const thinkingLevel = props.thinkingLevel ?? "none"
  const attachments = props.attachments ?? []
  const backendBadge = props.config?.backend && props.config.backend !== "none" ? props.config.backend : null

  useEffect(() => {
    const el = listRef.current
    if (!el) return
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    if (distanceFromBottom < 160 || props.loading) {
      el.scrollTop = el.scrollHeight
    }
  }, [props.messages, props.loading])

  const openDrawer = (tab: WebStudioTab) => {
    setDrawerTab(tab)
    setDrawerOpen(true)
  }

  const copyMessage = (id: string, content: string) => {
    void navigator.clipboard?.writeText(content).then(() => {
      setCopiedId(id)
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1600)
    })
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDraggingFiles(false)
    if (!props.connected || !props.onAddFiles) return
    if (event.dataTransfer.files?.length) {
      props.onAddFiles(event.dataTransfer.files)
    }
  }

  const canSend = props.connected && Boolean(props.model) && (Boolean(props.draft.trim()) || attachments.length > 0) && !props.loading && !props.searchingWeb

  return (
    <div className="browser-console-shell" data-testid="browser-chat-shell">
      <header className="browser-console-header">
        <div className="browser-brand">
          <QwantoMark size={38} />
          <div>
            <div className="browser-brand-title">
              <strong>Qwanto</strong>
              <span className="browser-badge-pill">Web Studio</span>
            </div>
            <span>Verifiable tiered-memory chat console · zero filesystem scope</span>
          </div>
        </div>
        <div className="browser-header-actions">
          <button
            type="button"
            className="browser-model-pill interactive"
            title={props.model || "Select or configure model"}
            onClick={() => openDrawer("models")}
          >
            <Cpu className="size-3.5" />
            <span>{modelLabel}</span>
            {backendBadge && <em className="browser-backend-tag">{backendBadge}</em>}
          </button>
          {usage?.tokensPerSecond != null && (
            <button
              type="button"
              className="browser-speed-pill"
              aria-label="Generation speed"
              onClick={() => openDrawer("telemetry")}
            >
              <Zap className="size-3.5" />
              <span>{usage.tokensPerSecond.toFixed(1)} tok/s</span>
            </button>
          )}
          <div className="browser-connection-pill">
            <span className={props.connected ? "connected" : ""} />
            {props.connected ? "Connected" : "Not connected"}
          </div>
          {props.onNewChat && (
            <div className="studio-history-wrap">
              <button
                type="button"
                className={`icon-button studio-history-btn ${historyOpen ? "active" : ""}`}
                aria-label="Chat history"
                aria-expanded={historyOpen}
                title="Saved chats & New chat"
                onClick={() => setHistoryOpen((v) => !v)}
              >
                <History className="size-4" />
                {props.webSessions && props.webSessions.length > 0 && (
                  <span className="studio-history-count">{props.webSessions.length}</span>
                )}
              </button>
              {historyOpen && (
                <div className="studio-history-popover glass-panel-glow" role="menu" aria-label="Saved chats">
                  <div className="studio-history-head">
                    <strong>Conversations</strong>
                    <button
                      type="button"
                      className="studio-new-chat-btn"
                      onClick={() => {
                        props.onNewChat?.()
                        setHistoryOpen(false)
                      }}
                    >
                      <Plus className="size-3.5" /> New chat
                    </button>
                  </div>
                  <div className="studio-history-list">
                    {(props.webSessions || []).map((sess) => (
                      <div key={sess.id} className={`studio-history-item ${sess.id === props.activeWebSessionId ? "is-active" : ""}`}>
                        <button
                          type="button"
                          className="studio-history-select"
                          onClick={() => {
                            props.onSelectChat?.(sess.id)
                            setHistoryOpen(false)
                          }}
                        >
                          <MessageSquare className="size-3.5" />
                          <span>{sess.title}</span>
                          <small>{sess.messages.length} msgs</small>
                        </button>
                        {props.onDeleteChat && (
                          <button
                            type="button"
                            className="studio-history-del"
                            aria-label={`Delete ${sess.title}`}
                            onClick={() => props.onDeleteChat?.(sess.id)}
                          >
                            <Trash2 className="size-3" />
                          </button>
                        )}
                      </div>
                    ))}
                    {(!props.webSessions || !props.webSessions.length) && (
                      <p className="studio-muted-xs" style={{ padding: "8px 6px" }}>Your conversations save automatically in this browser.</p>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
          <button
            type="button"
            className={`icon-button ${drawerOpen ? "active" : ""}`}
            aria-label="Basic settings"
            aria-expanded={drawerOpen}
            onClick={() => (drawerOpen ? setDrawerOpen(false) : openDrawer("generation"))}
          >
            <Settings2 className="size-4" />
          </button>
        </div>
      </header>

      <WebStudioDrawer
        open={drawerOpen}
        initialTab={drawerTab}
        onClose={() => setDrawerOpen(false)}
        baseUrl={props.baseUrl}
        apiKey={props.apiKey}
        onBaseUrlChange={props.onBaseUrlChange}
        onApiKeyChange={props.onApiKeyChange}
        connected={props.connected}
        health={props.health ?? null}
        config={props.config ?? null}
        model={props.model}
        discoveredModels={props.discoveredModels}
        onRefreshModels={props.onRefreshModels ?? (async () => props.onProbe())}
        onLoadModel={
          props.onLoadModel ??
          (async (path) => {
            props.onModelChange(path)
          })
        }
        onUnloadModel={
          props.onUnloadModel ??
          (async () => {
            props.onModelChange("")
          })
        }
        loadingModel={Boolean(props.loadingModel)}
        thinkingLevel={thinkingLevel}
        onThinkingLevelChange={props.onThinkingLevelChange ?? (() => undefined)}
        systemPrompt={props.systemPrompt ?? ""}
        onSystemPromptChange={props.onSystemPromptChange ?? (() => undefined)}
        temperature={props.temperature}
        onTemperatureChange={props.onTemperatureChange}
        topP={props.topP ?? 0.95}
        onTopPChange={props.onTopPChange ?? (() => undefined)}
        maxTokens={props.maxTokens}
        onMaxTokensChange={props.onMaxTokensChange}
        contextSize={props.contextSize ?? 16384}
        onContextSizeChange={props.onContextSizeChange ?? (() => undefined)}
        runtimeBackend={props.runtimeBackend ?? "auto"}
        onRuntimeBackendChange={props.onRuntimeBackendChange ?? (() => undefined)}
        kvCacheMode={props.kvCacheMode ?? "fp16"}
        onKvCacheModeChange={props.onKvCacheModeChange ?? (() => undefined)}
        speculativeDecoding={Boolean(props.speculativeDecoding)}
        onSpeculativeDecodingChange={props.onSpeculativeDecodingChange ?? (() => undefined)}
        threads={props.threads ?? 0}
        onThreadsChange={props.onThreadsChange ?? (() => undefined)}
        autoOptimizeModels={props.autoOptimizeModels}
        onAutoOptimizeModelsChange={props.onAutoOptimizeModelsChange}
        optimizationReason={props.optimizationReason}
        onApplyOptimalNow={props.onApplyOptimalNow}
      />

      <GatewayStatusBanner
        state={props.gatewayState}
        message={props.gatewayMessage || "The browser connects only to an already-running local gateway."}
        onProbe={props.onProbe}
        probing={props.probing}
      />

      <main className="browser-chat-main">
        <section className="browser-chat-card glass-panel-glow">
          {!props.connected && (
            <div className="browser-local-note">
              <strong>Sandboxed browser client</strong>
              <span>This page communicates solely over OpenAI HTTP SSE. It cannot read local directories, execute commands, or bypass gateway integrity checks.</span>
            </div>
          )}

          <div className="browser-message-list" ref={listRef}>
            {props.messages.length ? (
              props.messages.map((message, idx) => {
                const isLastAssistant = message.role === "assistant" && idx === props.messages.length - 1
                const isStreamingThis = Boolean(props.loading && isLastAssistant)
                const isReasoningOnly = isStreamingThis && Boolean(message.reasoning) && !message.content
                return (
                  <article key={message.id} className={`browser-message ${message.role}`}>
                    <div className="browser-msg-avatar">
                      {message.role === "user" ? <span>You</span> : <QwantoMark size={28} glow={false} />}
                    </div>
                    <div className="browser-msg-body">
                      <div className="browser-msg-meta">
                        <strong>{message.role === "user" ? "You" : "Qwanto"}</strong>
                        {message.role === "assistant" && message.content && !isStreamingThis && (
                          <button
                            type="button"
                            className="browser-copy-btn"
                            aria-label="Copy message"
                            onClick={() => copyMessage(message.id, message.content)}
                          >
                            {copiedId === message.id ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
                            <span>{copiedId === message.id ? "Copied" : "Copy"}</span>
                          </button>
                        )}
                      </div>

                      {message.sources && message.sources.length > 0 && (
                        <div className="qwn-citations-row" aria-label="Web search sources">
                          {message.sources.map((src, sIdx) => (
                            <a key={src.url} className="qwn-citation-chip" href={src.url} target="_blank" rel="noreferrer" title={src.snippet || src.url}>
                              <Globe className="size-3" />
                              <span>[{sIdx + 1}] {src.title || src.url}</span>
                            </a>
                          ))}
                        </div>
                      )}

                      {message.attachments && message.attachments.length > 0 && (
                        <div className="qwn-msg-attachments">
                          {message.attachments.map((att) => (
                            <span key={att.id} className="qwn-msg-attachment-chip">
                              <FileText className="size-3" />
                              <span>{att.name}</span>
                              {att.extracted_text ? <small>{att.extracted_text.length.toLocaleString()} chars</small> : att.note ? <small>{att.note}</small> : null}
                            </span>
                          ))}
                        </div>
                      )}

                      {message.role === "assistant" && message.reasoning && (
                        <ThinkingBlock reasoning={message.reasoning} streaming={isReasoningOnly} />
                      )}

                      {message.role === "user" ? (
                        <p>{message.content}</p>
                      ) : message.content ? (
                        <MarkdownMessage content={message.content} streaming={isStreamingThis} />
                      ) : isStreamingThis ? (
                        <div className="browser-thinking-row">
                          <LoaderCircle className="size-4 animate-spin" />
                          <span>{message.reasoning ? "Drafting response…" : props.searchingWeb ? "Searching the web…" : "Generating tokens…"}</span>
                        </div>
                      ) : null}
                    </div>
                  </article>
                )
              })
            ) : (
              <div className="browser-empty">
                <div className="browser-hero-pill">
                  <ShieldCheck className="size-3.5" />
                  <span>Apache-2.0 · Tiered VRAM · RAM · NVMe</span>
                </div>
                <div className="browser-hero-head">
                  <div>
                    <h1>Qwanto Native</h1>
                    <div className="browser-hero-accent-bar" />
                    <p>
                      Verifiable local LLM execution with GPU-resident CUDA, AVX2/VNNI SIMD, fail-closed SHA-256 verification, and zero-copy NVMe tiering.
                    </p>
                  </div>
                  <QwantoMark size={78} className="browser-hero-emblem" />
                </div>

                <div className="browser-starter-grid">
                  {STARTER_PROMPTS.map((item) => (
                    <button
                      key={item.title}
                      type="button"
                      className={`browser-starter-card accent-${item.accent}`}
                      onClick={() => props.onDraftChange(item.prompt)}
                    >
                      <span className="starter-eyebrow">
                        {item.accent === "teal" && <Zap className="size-3.5" />}
                        {item.accent === "cyan" && <ShieldCheck className="size-3.5" />}
                        {item.accent === "purple" && <Server className="size-3.5" />}
                        {item.eyebrow}
                      </span>
                      <strong>{item.title}</strong>
                      <p>{item.description}</p>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {props.error && <div className="browser-error" role="alert">{props.error}</div>}

          <div
            className={`browser-composer ${draggingFiles ? "is-dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDraggingFiles(true)
            }}
            onDragLeave={() => setDraggingFiles(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              hidden
              aria-label="Upload file attachment"
              onChange={(event) => {
                if (event.target.files?.length && props.onAddFiles) {
                  props.onAddFiles(event.target.files)
                  event.target.value = ""
                }
              }}
            />

            {attachments.length > 0 && (
              <div className="chat-attachment-list studio-attach-bar" aria-label="Pending attachments">
                {attachments.map((att) => (
                  <div className="chat-attachment" key={att.id}>
                    {att.previewable && att.preview_url && <img src={att.preview_url} alt="" />}
                    <span>
                      <span>{att.name}</span>
                      <small>{att.extracted_text ? `${att.extracted_text.length.toLocaleString()} chars` : `${att.size} B`}</small>
                    </span>
                    <button type="button" onClick={() => props.onRemoveAttachment?.(att.id)} aria-label={`Remove ${att.name}`}>
                      <X className="size-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <Textarea
              value={props.draft}
              onChange={(event) => props.onDraftChange(event.target.value)}
              placeholder={
                props.connected
                  ? "Ask your local Qwanto runtime… Drop files or use Web Search / Thinking below"
                  : "Connect to a local gateway first…"
              }
              disabled={!props.connected}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault()
                  if (canSend) props.onSend()
                }
              }}
            />

            <div className="browser-composer-tools">
              <div className="browser-tool-pills">
                <button
                  type="button"
                  className="studio-tool-pill"
                  aria-label="Attach files"
                  disabled={!props.connected || Boolean(props.attaching)}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {props.attaching ? <LoaderCircle className="size-3.5 animate-spin" /> : <Paperclip className="size-3.5" />}
                  <span>Attach</span>
                </button>

                <button
                  type="button"
                  className={`studio-tool-pill ${thinkingLevel !== "none" ? "active-teal" : ""}`}
                  aria-label="Toggle thinking mode"
                  onClick={() => props.onThinkingLevelChange?.(NEXT_THINKING[thinkingLevel])}
                >
                  <Brain className="size-3.5" />
                  <span>{THINKING_LABEL[thinkingLevel]}</span>
                </button>

                <button
                  type="button"
                  className={`studio-tool-pill ${props.webSearchActive ? "active-cyan" : ""}`}
                  aria-label="Toggle web search"
                  disabled={!props.connected}
                  onClick={() => props.onWebSearchActiveChange?.(!props.webSearchActive)}
                  title={props.config?.web_search_enabled ? "Ground answers with live public web search" : "Requires gateway --enable-web-search or coli web"}
                >
                  {props.searchingWeb ? <LoaderCircle className="size-3.5 animate-spin" /> : <Globe className="size-3.5" />}
                  <span>{props.webSearchActive ? "Web Search: On" : "Web Search"}</span>
                </button>

                <button
                  type="button"
                  className="studio-tool-pill"
                  aria-label="Open model controls"
                  onClick={() => openDrawer("models")}
                >
                  <Cpu className="size-3.5" />
                  <span>Models</span>
                </button>
              </div>
            </div>

            <div className="browser-composer-footer">
              <div className="browser-footer-left">
                <button type="button" onClick={props.onClear} disabled={!props.messages.length || props.loading}>Clear</button>
                <span>Chat only · no desktop permissions</span>
              </div>
              <div className="browser-footer-telemetry">
                {usage?.ttftMs != null && <span>TTFT <strong>{Math.round(usage.ttftMs)} ms</strong></span>}
                {usage?.cachedTokens != null && usage.cachedTokens > 0 && <span>Cached <strong>{usage.cachedTokens} tok</strong></span>}
                {usage?.completionTokens != null && <span>Tokens <strong>{usage.completionTokens}</strong></span>}
                {usage?.tokensPerSecond != null && <span className="tele-speed"><Sparkles className="size-3" /> <strong>{usage.tokensPerSecond.toFixed(1)} tok/s</strong></span>}
              </div>
              {props.loading ? (
                <Button variant="destructive" size="icon" aria-label="Stop generation" onClick={props.onStop}>
                  <CircleStop className="size-4" />
                </Button>
              ) : (
                <Button size="icon" aria-label="Send message" disabled={!canSend} onClick={props.onSend}>
                  <ArrowUp className="size-4" />
                </Button>
              )}
            </div>
          </div>
        </section>
      </main>

      {!props.connected && (
        <Button className="browser-probe-button" onClick={props.onProbe} disabled={props.probing}>
          <RefreshCw className={`size-4 ${props.probing ? "animate-spin" : ""}`} /> Probe existing gateway
        </Button>
      )}
    </div>
  )
}
