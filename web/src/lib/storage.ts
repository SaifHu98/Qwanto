import type { ChatMessage, ThinkingLevel } from "./api"
import type { AgentProfile } from "./agent"

export interface StringStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

export function stored(storage: Pick<StringStorage, "getItem">, key: string, fallback: string) {
  try { return storage.getItem(key) || fallback } catch { return fallback }
}

export function persistPublicSettings(storage: StringStorage, baseUrl: string, model: string) {
  try {
    storage.setItem("qwanto.baseUrl", baseUrl)
    storage.setItem("qwanto.model", model)
    // API credentials intentionally remain memory-only. Remove values left by
    // older web releases whenever public settings are persisted.
    storage.removeItem("qwanto.apiKey")
  } catch { /* restricted storage mode */ }
}

export interface StudioPersistedSettings {
  thinkingLevel: ThinkingLevel
  systemPrompt: string
  temperature: number
  topP: number
  maxTokens: number
  contextSize: number
  runtimeBackend: "auto" | "cuda" | "cpu"
  kvCacheMode: "fp16" | "q8" | "turboquant-q4" | "auto"
  speculativeDecoding: boolean
  threads: number
  webSearchActive: boolean
  autoOptimizeModels: boolean
  agentMode: "plan" | "agent"
  agentProfile: AgentProfile
  threadMode: "auto" | "manual"
  manualThreads: number
}

export const DEFAULT_STUDIO_SETTINGS: StudioPersistedSettings = {
  thinkingLevel: "none",
  systemPrompt: "",
  temperature: 0.7,
  topP: 0.95,
  maxTokens: 1024,
  contextSize: 16384,
  runtimeBackend: "auto",
  kvCacheMode: "fp16",
  speculativeDecoding: false,
  threads: 0,
  webSearchActive: false,
  autoOptimizeModels: true,
  agentMode: "plan",
  agentProfile: "balanced",
  threadMode: "auto",
  manualThreads: 4,
}

const SETTINGS_KEY = "qwanto.studioSettings.v1"
const WEB_SESSIONS_KEY = "qwanto.webSessions.v1"
const ACTIVE_WEB_SESSION_KEY = "qwanto.activeWebSessionId"
const MAX_STORED_SESSIONS = 25
const MAX_MESSAGES_PER_SESSION = 100

export function loadStudioSettings(storage: Pick<StringStorage, "getItem">): StudioPersistedSettings {
  try {
    const raw = storage.getItem(SETTINGS_KEY)
    if (!raw) return { ...DEFAULT_STUDIO_SETTINGS }
    const parsed = JSON.parse(raw) as Partial<StudioPersistedSettings>
    if (!parsed || typeof parsed !== "object") return { ...DEFAULT_STUDIO_SETTINGS }
    return {
      thinkingLevel: parsed.thinkingLevel === "medium" || parsed.thinkingLevel === "high" ? parsed.thinkingLevel : "none",
      systemPrompt: typeof parsed.systemPrompt === "string" ? parsed.systemPrompt : DEFAULT_STUDIO_SETTINGS.systemPrompt,
      temperature: typeof parsed.temperature === "number" && Number.isFinite(parsed.temperature) ? Math.max(0, Math.min(2, parsed.temperature)) : DEFAULT_STUDIO_SETTINGS.temperature,
      topP: typeof parsed.topP === "number" && Number.isFinite(parsed.topP) ? Math.max(0.05, Math.min(1, parsed.topP)) : DEFAULT_STUDIO_SETTINGS.topP,
      maxTokens: typeof parsed.maxTokens === "number" && Number.isFinite(parsed.maxTokens) ? Math.max(16, Math.min(65536, parsed.maxTokens)) : DEFAULT_STUDIO_SETTINGS.maxTokens,
      contextSize: typeof parsed.contextSize === "number" && Number.isFinite(parsed.contextSize) ? Math.max(512, Math.min(1048576, parsed.contextSize)) : DEFAULT_STUDIO_SETTINGS.contextSize,
      runtimeBackend: parsed.runtimeBackend === "cuda" || parsed.runtimeBackend === "cpu" ? parsed.runtimeBackend : "auto",
      kvCacheMode: parsed.kvCacheMode === "q8" || parsed.kvCacheMode === "turboquant-q4" || parsed.kvCacheMode === "auto" ? parsed.kvCacheMode : "fp16",
      speculativeDecoding: Boolean(parsed.speculativeDecoding),
      threads: typeof parsed.threads === "number" && Number.isFinite(parsed.threads) ? Math.max(0, Math.min(256, Math.floor(parsed.threads))) : 0,
      webSearchActive: Boolean(parsed.webSearchActive),
      autoOptimizeModels: parsed.autoOptimizeModels !== undefined ? Boolean(parsed.autoOptimizeModels) : true,
      agentMode: parsed.agentMode === "agent" ? "agent" : "plan",
      agentProfile: parsed.agentProfile === "fast" || parsed.agentProfile === "deep" ? parsed.agentProfile : "balanced",
      threadMode: parsed.threadMode === "manual" ? "manual" : "auto",
      manualThreads: typeof parsed.manualThreads === "number" && Number.isFinite(parsed.manualThreads) ? Math.max(1, Math.min(256, Math.floor(parsed.manualThreads))) : 4,
    }
  } catch {
    return { ...DEFAULT_STUDIO_SETTINGS }
  }
}

export function saveStudioSettings(storage: Pick<StringStorage, "setItem">, settings: StudioPersistedSettings) {
  try {
    storage.setItem(SETTINGS_KEY, JSON.stringify(settings))
  } catch { /* restricted or quota-full storage mode */ }
}

export interface WebChatSession {
  id: string
  title: string
  updatedAt: string
  model: string
  messages: ChatMessage[]
}

function sanitizeMessagesForStorage(messages: ChatMessage[]): ChatMessage[] {
  return messages.slice(-MAX_MESSAGES_PER_SESSION).map((msg) => ({
    ...msg,
    attachments: msg.attachments?.map((att) => ({
      id: att.id,
      name: att.name,
      mime: att.mime,
      size: att.size,
      kind: att.kind,
      note: att.note,
      relative_path: att.relative_path,
      previewable: false,
      extracted_text: att.extracted_text ? att.extracted_text.slice(0, 16000) : undefined,
    })),
  }))
}

export function loadWebSessions(storage: Pick<StringStorage, "getItem">): { sessions: WebChatSession[]; activeId: string } {
  try {
    const raw = storage.getItem(WEB_SESSIONS_KEY)
    const activeId = storage.getItem(ACTIVE_WEB_SESSION_KEY) || ""
    if (!raw) return { sessions: [], activeId }
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return { sessions: [], activeId }
    const valid = parsed.filter(
      (item): item is WebChatSession =>
        Boolean(item && typeof item === "object" && typeof item.id === "string" && Array.isArray(item.messages)),
    )
    return { sessions: valid.slice(0, MAX_STORED_SESSIONS), activeId }
  } catch {
    return { sessions: [], activeId: "" }
  }
}

export function saveWebSessions(
  storage: Pick<StringStorage, "setItem">,
  sessions: WebChatSession[],
  activeId: string,
) {
  try {
    const compact = sessions.slice(0, MAX_STORED_SESSIONS).map((s) => ({
      ...s,
      messages: sanitizeMessagesForStorage(s.messages),
    }))
    storage.setItem(WEB_SESSIONS_KEY, JSON.stringify(compact))
    storage.setItem(ACTIVE_WEB_SESSION_KEY, activeId)
  } catch { /* quota-full or restricted storage mode */ }
}
