import { useEffect, useRef, useState } from "react"
import { ArrowUp, Check, CircleStop, Copy, Cpu, LoaderCircle, RefreshCw, Server, Settings2, ShieldCheck, Sparkles, Zap } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import type { ChatMessage, DiscoveredModel } from "@/lib/api"
import type { GatewayConnectionState } from "@/lib/gateway"
import { GatewayStatusBanner } from "@/components/GatewayStatusBanner"
import { QwantoMark } from "@/components/QwantoMark"
import { MarkdownMessage } from "@/components/MarkdownMessage"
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
    prompt: "Write a clean 10-line Python script using the OpenAI SDK to stream from http://127.0.0.1:8080/v1.",
  },
] as const

export function BrowserChatView(props: BrowserChatViewProps) {
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const selectableModels = props.discoveredModels.filter((candidate) => candidate.type === "qwn" && candidate.compatibility_state === "compatible")

  const modelLabel = props.model ? props.model.split(/[/\\]/).pop() || props.model : "No model loaded"
  const usage = props.usage

  useEffect(() => {
    const el = listRef.current
    if (!el) return
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    if (distanceFromBottom < 140 || props.loading) {
      el.scrollTop = el.scrollHeight
    }
  }, [props.messages, props.loading])

  const copyMessage = (id: string, content: string) => {
    void navigator.clipboard?.writeText(content).then(() => {
      setCopiedId(id)
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1600)
    })
  }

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
          {props.model && (
            <div className="browser-model-pill" title={props.model}>
              <Cpu className="size-3.5" />
              <span>{modelLabel}</span>
            </div>
          )}
          {usage?.tokensPerSecond != null && (
            <div className="browser-speed-pill" aria-label="Generation speed">
              <Zap className="size-3.5" />
              <span>{usage.tokensPerSecond.toFixed(1)} tok/s</span>
            </div>
          )}
          <div className="browser-connection-pill">
            <span className={props.connected ? "connected" : ""} />
            {props.connected ? "Connected" : "Not connected"}
          </div>
          <button
            className={`icon-button ${settingsOpen ? "active" : ""}`}
            aria-label="Basic settings"
            aria-expanded={settingsOpen}
            onClick={() => setSettingsOpen((value) => !value)}
          >
            <Settings2 className="size-4" />
          </button>
        </div>
      </header>

      {settingsOpen && (
        <section className="browser-settings glass-panel" aria-label="Basic settings">
          <label>Gateway endpoint<Input value={props.baseUrl} onChange={(event) => props.onBaseUrlChange(event.target.value)} /></label>
          <label>API key<Input type="password" value={props.apiKey} placeholder="optional" onChange={(event) => props.onApiKeyChange(event.target.value)} /></label>
          <label>
            Model
            <select value={props.model} onChange={(event) => props.onModelChange(event.target.value)} disabled={!props.connected}>
              <option value="">Choose a local model</option>
              {selectableModels.map((candidate) => <option key={candidate.path} value={candidate.path}>{candidate.name}</option>)}
              {props.models.filter(Boolean).map((candidate) => <option key={candidate} value={candidate}>{candidate}</option>)}
            </select>
          </label>
          <label>
            <span>Temperature · <strong>{props.temperature.toFixed(1)}</strong></span>
            <input type="range" min="0" max="2" step="0.1" value={props.temperature} onChange={(event) => props.onTemperatureChange(Number(event.target.value))} />
          </label>
          <label>Max output tokens<Input type="number" min="1" max="4096" value={props.maxTokens} onChange={(event) => props.onMaxTokensChange(Number(event.target.value))} /></label>
        </section>
      )}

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
                      {message.role === "user" ? (
                        <p>{message.content}</p>
                      ) : message.content ? (
                        <MarkdownMessage content={message.content} streaming={isStreamingThis} />
                      ) : isStreamingThis ? (
                        <div className="browser-thinking-row"><LoaderCircle className="size-4 animate-spin" /> <span>Generating tokens…</span></div>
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

          <div className="browser-composer">
            <Textarea
              value={props.draft}
              onChange={(event) => props.onDraftChange(event.target.value)}
              placeholder={props.connected ? "Ask your local Qwanto runtime… (Enter to send, Shift+Enter for newline)" : "Connect to a local gateway first…"}
              disabled={!props.connected}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault()
                  props.onSend()
                }
              }}
            />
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
                <Button size="icon" aria-label="Send message" disabled={!props.connected || !props.model || !props.draft.trim()} onClick={props.onSend}>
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
