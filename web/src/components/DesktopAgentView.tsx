import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react"
import {
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleStop,
  CornerLeftUp,
  FileCode2,
  FileText,
  Folder,
  FolderOpen,
  GitCompare,
  LoaderCircle,
  MessageSquare,
  Paperclip,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Plus,
  Search,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  Square,
  Terminal,
  Wrench,
  X,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import type { AgentStepRecord, ChatAttachment, ChatMessage, DiscoveredModel, ThinkingLevel } from "@/lib/api"
import type { AgentSession, DesktopGatewayStatus, DesktopToolResult } from "@/lib/desktop"
import { desktopInvoke, pickChatAttachment, pickWorkspaceFolder } from "@/lib/desktop"
import type { GatewayConnectionState } from "@/lib/gateway"
import { cn } from "@/lib/utils"
import { modelIsSelectable } from "@/lib/gateway"
import type { AgentProfile } from "@/lib/agent"
import { capabilitiesNeedApproval, resolveSkillInvocation } from "@/lib/extensions"
import { stripToolCallMarkup } from "@/lib/desktopAgentLoop"
import { QwantoMark } from "./QwantoMark"
import { MarkdownMessage } from "./MarkdownMessage"
import type { SessionUsage } from "./DesktopSettingsView"

type DesktopSection = "project" | "chats" | "files" | "changes" | "settings"
type InspectorTab = "diff" | "approvals" | "output" | "file"

export interface PendingDesktopApproval {
  messageId: string
  stepId: string
  toolName: string
  args: Record<string, unknown>
  approvalToken: string
  description: string
  command?: string | null
  targetPath?: string | null
  diffPreview?: string | null
}

interface DesktopAgentViewProps {
  gateway: DesktopGatewayStatus | null
  gatewayState: GatewayConnectionState
  gatewayMessage: string
  connected: boolean
  onProbe: () => void
  model: string
  models: string[]
  discoveredModels: DiscoveredModel[]
  onSelectModel: (model: string) => void
  onLoadModel: (model: string) => void
  onStopModel: () => void
  loadingModel: boolean
  mode: "plan" | "agent"
  onModeChange: (mode: "plan" | "agent") => void
  profile?: AgentProfile
  onProfileChange?: (profile: AgentProfile) => void
  thinkingLevel?: ThinkingLevel
  onThinkingLevelChange?: (level: ThinkingLevel) => void
  messages: ChatMessage[]
  draft: string
  onDraftChange: (value: string) => void
  onSend: (attachments?: ChatAttachment[]) => void
  onStopGeneration: () => void
  onClear: () => void
  usage?: SessionUsage
  loading: boolean
  error: string
  uiShellReadyElapsedMs?: number | null
  modelReadyElapsedMs?: number | null
  onRestartGateway?: () => void
  onResumeSession?: (session: AgentSession) => void
  settingsContent?: ReactNode
  // Coding agent orchestration callbacks
  sessionId?: string
  onSessionIdChange?: (id: string) => void
  workspace?: string
  onWorkspaceChange?: (root: string, fileTree: string[]) => void
  pendingApproval?: PendingDesktopApproval | null
  onApproveAgentStep?: () => void
  onRejectAgentStep?: () => void
}

function DiffCodeView({ diff }: { diff: string }) {
  if (!diff) {
    return <pre className="desktop-code-preview large">No diff loaded. Open Changes to inspect the working tree.</pre>
  }
  const lines = diff.split("\n")
  return (
    <pre className="desktop-code-preview large qwn-diff-view">
      {lines.map((line, idx) => {
        const cls = line.startsWith("+") && !line.startsWith("+++")
          ? "diff-add"
          : line.startsWith("-") && !line.startsWith("---")
            ? "diff-del"
            : line.startsWith("@@") || line.startsWith("diff ")
              ? "diff-hunk"
              : ""
        return (
          <span key={idx} className={cls ? `diff-line ${cls}` : "diff-line"}>
            {line}
            {"\n"}
          </span>
        )
      })}
    </pre>
  )
}

function AgentStepCard({
  step,
  onApprove,
  onReject,
}: {
  step: AgentStepRecord
  onApprove?: () => void
  onReject?: () => void
}) {
  const [expanded, setExpanded] = useState(step.status === "needs_approval")
  const icon =
    step.tool === "execute_command"
      ? <Terminal className="size-3.5" />
      : step.tool === "read_file" || step.tool === "write_file" || step.tool === "edit_file"
        ? <FileText className="size-3.5" />
        : <Wrench className="size-3.5" />

  const target =
    typeof step.args.path === "string"
      ? step.args.path
      : typeof step.args.program === "string"
        ? `${step.args.program} ${Array.isArray(step.args.args) ? step.args.args.join(" ") : ""}`.trim()
        : typeof step.args.query === "string"
          ? step.args.query
          : ""

  return (
    <div className={`qwn-agent-step status-${step.status}`}>
      <button type="button" className="qwn-agent-step-head" onClick={() => setExpanded((v) => !v)}>
        <span className="qwn-step-title">
          {step.status === "running" ? <LoaderCircle className="size-3.5 animate-spin" /> : icon}
          <strong>{step.tool}</strong>
          {target && <code>{target}</code>}
        </span>
        <span className={`qwn-step-badge status-${step.status}`}>
          {step.status === "needs_approval"
            ? "Approval Required"
            : step.status === "running"
              ? "Running…"
              : step.status === "done"
                ? "Completed"
                : step.status === "denied"
                  ? "Denied"
                  : "Error"}
        </span>
      </button>

      {step.status === "needs_approval" && (
        <div className="qwn-step-approval">
          <p>{step.description || `Approve ${step.tool}?`}</p>
          {step.commandPreview && <code className="qwn-step-cmd">{step.commandPreview}</code>}
          {step.diffPreview && <pre className="qwn-step-diff">{step.diffPreview}</pre>}
          <div className="desktop-approval-actions">
            {onApprove && <Button size="sm" onClick={onApprove}><Check className="size-3.5" /> Approve &amp; Continue</Button>}
            {onReject && <Button size="sm" variant="secondary" onClick={onReject}><X className="size-3.5" /> Reject</Button>}
          </div>
        </div>
      )}

      {expanded && step.status !== "needs_approval" && (step.output || step.error) && (
        <pre className="qwn-step-output">{step.error || step.output}</pre>
      )}
    </div>
  )
}

export function DesktopAgentView(props: DesktopAgentViewProps) {
  const [section, setSection] = useState<DesktopSection>("chats")
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("file")
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [inspectorCollapsed, setInspectorCollapsed] = useState(true)
  const [localWorkspace, setLocalWorkspace] = useState(props.workspace || "")
  const workspace = props.workspace ?? localWorkspace
  const [currentSubdir, setCurrentSubdir] = useState("")
  const [fileOutput, setFileOutput] = useState("")
  const [filePath, setFilePath] = useState("")
  const [fileTree, setFileTree] = useState<string[]>([])
  const [diffOutput, setDiffOutput] = useState("")
  const [commandOutput, setCommandOutput] = useState("")
  const [approval, setApproval] = useState<DesktopToolResult | null>(null)
  const [toolError, setToolError] = useState("")
  const [internalSessionId, setInternalSessionId] = useState(() => `desktop-${crypto.randomUUID?.() || Date.now()}`)
  const sessionId = props.sessionId || internalSessionId
  const [savedSessions, setSavedSessions] = useState<AgentSession[]>([])
  const [attachments, setAttachments] = useState<ChatAttachment[]>([])
  const timelineRef = useRef<HTMLDivElement>(null)

  const selectableModels = useMemo(
    () =>
      props.discoveredModels.filter(
        (candidate) =>
          modelIsSelectable(candidate) ||
          ((candidate.type === "gguf" || candidate.type === "gguf_bundle") && Boolean(candidate.gguf_runnable)),
      ),
    [props.discoveredModels],
  )

  const invokeTool = async (toolName: string, args: Record<string, unknown>, approvalToken?: string) => {
    setToolError("")
    try {
      const result = await desktopInvoke<DesktopToolResult>("execute_agent_tool", {
        sessionId,
        toolName,
        args,
        approvalToken,
      })
      if (result.output) setCommandOutput(result.output)
      return result
    } catch (error) {
      setToolError(error instanceof Error ? error.message : "Desktop tool failed.")
      return null
    }
  }

  const refreshFiles = async (root = workspace, subdir = currentSubdir) => {
    const sep = root.includes("\\") ? "\\" : "/"
    const target = subdir ? `${root}${root.endsWith(sep) ? "" : sep}${subdir}` : root
    const result = await invokeTool("list_directory", target ? { path: target } : {})
    if (result?.success) {
      const list = result.output.split("\n").filter(Boolean)
      setFileTree(list)
      if (!subdir) props.onWorkspaceChange?.(root, list)
    }
    if (result?.error) setToolError(result.error)
  }

  const relativePathForEntry = (name: string) => (currentSubdir ? `${currentSubdir}/${name}` : name)

  const selectFile = async (entry: string) => {
    const isDir = entry.startsWith("[DIR]")
    const name = entry.replace(/^\[(?:DIR|FILE)\]\s+/, "")
    if (isDir) {
      const nextSubdir = relativePathForEntry(name)
      setCurrentSubdir(nextSubdir)
      await refreshFiles(workspace, nextSubdir)
      return
    }
    const rel = relativePathForEntry(name)
    setFilePath(rel)
    const result = await invokeTool("read_file", { path: rel })
    if (result?.success) {
      setFileOutput(result.output)
      setInspectorTab("file")
    } else if (result?.error) setToolError(result.error)
  }

  const navigateUpDir = async () => {
    if (!currentSubdir) return
    const parts = currentSubdir.split("/").filter(Boolean)
    parts.pop()
    const next = parts.join("/")
    setCurrentSubdir(next)
    await refreshFiles(workspace, next)
  }

  const setWorkspaceRoot = async () => {
    try {
      const selected = await pickWorkspaceFolder()
      if (!selected) return
      const canonical = await desktopInvoke<string>("set_workspace_root", { rootPath: selected })
      setLocalWorkspace(canonical)
      setCurrentSubdir("")
      await refreshFiles(canonical, "")
      setSection("chats")
    } catch (error) {
      setToolError(error instanceof Error ? error.message : "Workspace could not be opened.")
    }
  }

  const inspectDiff = async () => {
    const result = await invokeTool("execute_command", {
      program: "git",
      args: ["diff", "--", "."],
      cwd: workspace || undefined,
    })
    if (!result) return
    if (result.outcome === "needs_approval") {
      setApproval(result)
      setInspectorTab("approvals")
      return
    }
    setDiffOutput(result.output)
    setInspectorTab("diff")
  }

  const approveCommand = async () => {
    if (!approval?.approval_token) return
    const result = await invokeTool(
      "execute_command",
      { program: "git", args: ["diff", "--", "."], cwd: workspace || undefined },
      approval.approval_token,
    )
    if (result?.success) {
      setDiffOutput(result.output || "No working-tree changes.")
      setCommandOutput(result.output)
      setApproval(null)
      setInspectorTab("diff")
    } else if (result?.error) setToolError(result.error)
  }

  useEffect(() => {
    if (section === "files" && workspace) void refreshFiles(workspace, currentSubdir)
  }, [section, workspace])

  useEffect(() => {
    if (!workspace) return
    void desktopInvoke<AgentSession[]>("list_agent_sessions")
      .then((sessions) => setSavedSessions(sessions.filter((session) => session.workspace_root === workspace).slice(0, 8)))
      .catch(() => setSavedSessions([]))
  }, [workspace, props.messages.length])

  useEffect(() => {
    if (!workspace || !props.messages.length) return
    const now = new Date().toISOString()
    const firstUser = props.messages.find((m) => m.role === "user")?.content || "Local agent session"
    const title = firstUser.slice(0, 48).replace(/\s+/g, " ").trim() || "Local agent session"
    const session: AgentSession = {
      id: sessionId,
      title,
      created_at: now,
      updated_at: now,
      workspace_root: workspace,
      active_model: props.model,
      mode: props.mode,
      steps: props.messages.map((message) => ({ id: message.id, timestamp: now, step_type: message.role, content: message.content })),
    }
    void desktopInvoke("save_agent_session", { session }).catch(() => undefined)
  }, [workspace, props.messages, props.model, props.mode, sessionId])

  useEffect(() => {
    if (diffOutput || commandOutput || approval || props.pendingApproval || filePath) {
      setInspectorCollapsed(false)
    }
    if (props.pendingApproval) {
      setInspectorTab("approvals")
    }
  }, [approval, props.pendingApproval, commandOutput, diffOutput, filePath])

  useEffect(() => {
    const node = timelineRef.current
    if (!node) return
    node.scrollTop = node.scrollHeight
  }, [props.messages.length])

  const addAttachment = async () => {
    if (!workspace) { setToolError("Open a project before adding an attachment."); return }
    try {
      const stored = await pickChatAttachment()
      if (stored) {
        let extractedText = ""
        if (!stored.mime.startsWith("image/") && stored.relative_path) {
          const readRes = await desktopInvoke<DesktopToolResult>("execute_agent_tool", {
            sessionId,
            toolName: "read_file",
            args: { path: stored.relative_path },
          }).catch(() => null)
          if (readRes?.success && readRes.output) {
            extractedText = readRes.output
          }
        }
        setAttachments((current) => [
          ...current,
          {
            ...stored,
            preview_url: stored.preview_data_url,
            ...(extractedText ? { extracted_text: extractedText, kind: "text" } : {}),
          },
        ])
      }
    } catch (error) {
      setToolError(error instanceof Error ? error.message : "Attachment could not be stored locally.")
    }
  }

  const removeAttachment = (attachment: ChatAttachment) => {
    setAttachments((current) => current.filter((item) => item.id !== attachment.id))
  }

  const sendWithAttachments = () => {
    props.onSend(attachments)
    setAttachments([])
  }

  const startNewSession = () => {
    const nextId = `desktop-${crypto.randomUUID?.() || Date.now()}`
    setInternalSessionId(nextId)
    props.onSessionIdChange?.(nextId)
    props.onClear()
  }

  const activeApprovalForInspector = props.pendingApproval
    ? {
        success: false,
        outcome: "needs_approval",
        output: "",
        error: null,
        truncated: false,
        approval_token: props.pendingApproval.approvalToken,
        action_details: {
          tool_name: props.pendingApproval.toolName,
          description: props.pendingApproval.description,
          target_path: props.pendingApproval.targetPath,
          command: props.pendingApproval.command,
          diff_preview: props.pendingApproval.diffPreview,
        },
      }
    : approval

  return (
    <div className="desktop-agent-shell qwn-studio-shell" data-testid="desktop-agent-shell">
      <aside className={cn("desktop-sidebar qwn-nav-shell", sidebarCollapsed && "is-collapsed")}>
        <div className="desktop-sidebar-head">
          {!sidebarCollapsed && <div className="desktop-wordmark"><QwantoMark size={28} /><span>Qwanto Code</span></div>}
          <button className="icon-button" aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={() => setSidebarCollapsed((value) => !value)}>
            {sidebarCollapsed ? <ChevronRight className="size-4" /> : <ChevronLeft className="size-4" />}
          </button>
        </div>
        {!sidebarCollapsed && (
          <>
            <section className="desktop-project-switcher">
              <span className="desktop-label">PROJECT</span>
              <button className="project-switcher-button" onClick={() => setSection("project")}>
                <FolderOpen className="size-4" /><span>{workspace ? workspace.split(/[\\/]/).pop() : "Choose a project"}</span>
              </button>
            </section>
            <nav className="desktop-primary-nav" aria-label="Desktop Agent" data-testid="desktop-primary-nav">
              {([
                ["project", "Project", FolderOpen],
                ["chats", "Chats", MessageSquare],
                ["files", "Files", FileCode2],
                ["changes", "Changes", GitCompare],
                ["settings", "Settings", Settings2],
              ] as const).map(([id, label, Icon]) => (
                <button key={id} className={cn("desktop-nav-item", section === id && "active")} onClick={() => setSection(id)}>
                  <Icon className="size-4" /><span>{label}</span>
                </button>
              ))}
            </nav>
            <section className="desktop-conversation-list">
              <div className="desktop-section-heading">
                <span>CONVERSATIONS</span>
                <button className="icon-button" aria-label="New conversation" onClick={startNewSession}><Plus className="size-3.5" /></button>
              </div>
              <button className="desktop-conversation active" onClick={() => setSection("chats")}>
                <MessageSquare className="size-3.5" />
                <span>{props.messages.find((m) => m.role === "user")?.content.slice(0, 26) || "New local session"}</span>
              </button>
              {savedSessions
                .filter((s) => s.id !== sessionId)
                .slice(0, 4)
                .map((s) => (
                  <button
                    key={s.id}
                    className="desktop-conversation"
                    onClick={() => {
                      props.onSessionIdChange?.(s.id)
                      props.onResumeSession?.(s)
                      setSection("chats")
                    }}
                    title={s.title}
                  >
                    <MessageSquare className="size-3.5" />
                    <span>{s.title}</span>
                  </button>
                ))}
            </section>
            {workspace && <section className="desktop-file-tree">
              <div className="desktop-section-heading">
                <span>{currentSubdir ? currentSubdir : "FILES"}</span>
                <div style={{ display: "flex", gap: "4px" }}>
                  {currentSubdir && (
                    <button className="icon-button" aria-label="Parent folder" onClick={() => void navigateUpDir()}>
                      <CornerLeftUp className="size-3.5" />
                    </button>
                  )}
                  <button className="icon-button" aria-label="Refresh files" onClick={() => void refreshFiles()}>
                    <Search className="size-3.5" />
                  </button>
                </div>
              </div>
              {fileTree.slice(0, 45).map((entry) => {
                const isDir = entry.startsWith("[DIR]")
                return (
                  <button key={entry} className={cn("desktop-tree-item", isDir && "is-dir")} onClick={() => void selectFile(entry)}>
                    {isDir ? <Folder className="size-3" /> : <FileCode2 className="size-3" />}
                    <span>{entry.replace(/^\[(?:DIR|FILE)\]\s+/, "")}</span>
                  </button>
                )
              })}
              {!fileTree.length && <span className="desktop-muted">Files appear after the project is opened.</span>}
            </section>}
          </>
        )}
      </aside>

      <main className="desktop-main-column">
        <header className="desktop-topbar qwn-command-bar">
          <div className="desktop-topbar-brand"><QwantoMark size={30} /><span><strong>Qwanto Code</strong><small>Local coding agent</small></span></div>
          <div className="desktop-topbar-model"><label className="desktop-label" htmlFor="desktop-model-select">MODEL</label><select id="desktop-model-select" aria-label="Active validated QWN model" value={props.model} onChange={(event) => props.onSelectModel(event.target.value)} disabled={!props.connected}>
            <option value="">No model selected</option>
            {selectableModels.map((candidate) => <option key={candidate.path} value={candidate.path}>{candidate.name}</option>)}
          </select></div>
          <label className="desktop-profile-picker"><span className="desktop-label">PROFILE</span><select value={props.profile || "balanced"} onChange={(event) => props.onProfileChange?.(event.target.value as AgentProfile)}><option value="fast">Fast</option><option value="balanced">Balanced</option><option value="deep">Deep</option></select></label>
          {props.onThinkingLevelChange && (
            <label className="desktop-profile-picker">
              <span className="desktop-label">THINK</span>
              <select aria-label="Desktop thinking mode" value={props.thinkingLevel || "none"} onChange={(e) => props.onThinkingLevelChange?.(e.target.value as ThinkingLevel)}>
                <option value="none">Off</option>
                <option value="medium">Medium</option>
                <option value="high">Deep</option>
              </select>
            </label>
          )}
          <div className="desktop-mode-toggle" role="group" aria-label="Agent mode">
            <button className={props.mode === "plan" ? "active" : ""} onClick={() => props.onModeChange("plan")}>Plan</button>
            <button className={props.mode === "agent" ? "active" : ""} onClick={() => props.onModeChange("agent")}>Agent</button>
          </div>
          <div className={cn("desktop-gateway-state", props.connected && "connected")} role="status"><span />{props.connected ? <><strong>Gateway ready</strong><small>Shell {props.uiShellReadyElapsedMs != null ? `${props.uiShellReadyElapsedMs} ms` : "Unavailable"} · Gateway {props.gateway?.ready_elapsed_ms != null ? `${props.gateway.ready_elapsed_ms} ms` : "Unavailable"}{props.modelReadyElapsedMs != null ? ` · Model ${props.modelReadyElapsedMs} ms` : ""}</small></> : props.gateway?.state === "starting" ? "Starting gateway" : "Gateway unavailable"}</div>
          {props.gatewayState === "connected" && props.model ? <Button size="sm" variant="destructive" onClick={props.onStopModel} disabled={!props.connected}><Square className="size-3" /> Stop</Button> : <Button size="sm" onClick={() => props.onLoadModel(props.model)} disabled={!props.connected || !props.model || props.loadingModel}><Play className="size-3" /> Start</Button>}
          <button className="icon-button" aria-label="Open settings" onClick={() => setSection("settings")}><Settings2 className="size-4" /></button>
        </header>

        {!props.connected && <div className="desktop-gateway-banner"><strong>{props.gateway?.state === "starting" ? "Starting local gateway…" : "Local gateway unavailable"}</strong><span>{props.gatewayMessage || props.gateway?.error || "Qwanto Code is preparing its private loopback service."}</span><Button size="sm" variant="secondary" onClick={() => { setInspectorCollapsed(false); setInspectorTab("output"); setCommandOutput(props.gateway?.error || props.gatewayMessage || "No gateway error recorded.") }}>Open logs</Button><Button size="sm" variant="secondary" onClick={props.onRestartGateway}>Restart gateway</Button><Button size="sm" variant="secondary" onClick={props.onProbe}>Retry</Button></div>}
        {props.error && <div className="desktop-error" role="alert">{props.error}</div>}
        {toolError && <div className="desktop-error" role="alert">{toolError}<button onClick={() => setToolError("")} aria-label="Dismiss"><X className="size-3.5" /></button></div>}

        <div className="desktop-workspace qwn-stage">
          <section className="desktop-center-panel qwn-main-surface">
            {section === "project" && <ProjectPanel workspace={workspace} onOpen={() => void setWorkspaceRoot()} sessions={savedSessions} onResume={(s) => { props.onResumeSession?.(s); setSection("chats") }} />}
            {section === "settings" && <div className="desktop-settings-host">{props.settingsContent}</div>}
            {section === "files" && <FilesPanel entries={fileTree} subdir={currentSubdir} onUp={() => void navigateUpDir()} onSelect={(e) => void selectFile(e)} onRefresh={() => void refreshFiles()} />}
            {section === "changes" && <ChangesPanel diff={diffOutput} onInspect={() => void inspectDiff()} />}
            {section === "chats" && (
              <ChatPanel
                {...props}
                workspace={workspace}
                attachments={attachments}
                onAddAttachment={() => void addAttachment()}
                onRemoveAttachment={removeAttachment}
              />
            )}
          </section>

          {!inspectorCollapsed && <aside className="desktop-inspector qwn-inspector">
            <div className="desktop-inspector-tabs">
              {(["diff", "approvals", "output", "file"] as InspectorTab[]).map((tab) => (
                <button key={tab} className={inspectorTab === tab ? "active" : ""} onClick={() => setInspectorTab(tab)}>
                  {tab === "diff" ? "Diff" : tab === "approvals" ? "Approvals" : tab === "output" ? "Output" : "File"}
                  {tab === "approvals" && activeApprovalForInspector && <span className="inspector-badge-dot" />}
                </button>
              ))}
              <button className="icon-button inspector-collapse-button" aria-label="Hide inspector" onClick={() => setInspectorCollapsed(true)}><PanelRightClose className="size-3.5" /></button>
            </div>
            {inspectorTab === "diff" && <DiffCodeView diff={diffOutput} />}
            {inspectorTab === "approvals" && (
              <ApprovalPanel
                approval={activeApprovalForInspector}
                onApprove={props.pendingApproval ? (props.onApproveAgentStep ?? (() => undefined)) : (() => void approveCommand())}
                onReject={props.pendingApproval ? (props.onRejectAgentStep ?? (() => undefined)) : (() => setApproval(null))}
              />
            )}
            {inspectorTab === "output" && <pre className="desktop-code-preview">{commandOutput || "Command output will appear here."}</pre>}
            {inspectorTab === "file" && (
              <>
                <div className="desktop-file-title">
                  <span>{filePath || "Selected file"}</span>
                  {filePath && (
                    <button
                      type="button"
                      className="qwn-insert-ref"
                      onClick={() => props.onDraftChange(`${props.draft ? props.draft + " " : ""}@${filePath} `)}
                    >
                      @ Insert
                    </button>
                  )}
                </div>
                <pre className="desktop-code-preview">{fileOutput || "Select a file from the project tree."}</pre>
              </>
            )}
          </aside>}
          {inspectorCollapsed && <button className="inspector-show-button" aria-label="Show inspector" onClick={() => setInspectorCollapsed(false)}><PanelRightOpen className="size-4" /></button>}
        </div>

        <Composer
          {...props}
          timelineRef={timelineRef}
          attachments={attachments}
          onAddAttachment={() => void addAttachment()}
          onRemoveAttachment={removeAttachment}
          onSend={sendWithAttachments}
        />
      </main>
    </div>
  )
}

function ProjectPanel({ workspace, onOpen, sessions, onResume }: { workspace: string; onOpen: () => void; sessions: AgentSession[]; onResume?: (session: AgentSession) => void }) {
  return <div className="desktop-panel-content"><div className="desktop-eyebrow">PROJECT</div><h1>Choose a local project</h1><p className="desktop-muted">The desktop agent can inspect and change files only inside this canonical workspace.</p><div className="desktop-project-form"><Button onClick={onOpen}><FolderOpen className="size-4" /> Browse project folder</Button><span className="desktop-muted">Use the native folder picker; arbitrary paths are not accepted here.</span></div>{workspace && <div className="desktop-success"><Check className="size-4" /> Workspace: {workspace}</div>}{workspace && sessions.length > 0 && onResume && <section className="desktop-resume-card"><div><strong>Resume local checkpoint</strong><p className="desktop-muted">Saved locally in the desktop session store. No source is uploaded.</p></div><Button size="sm" variant="secondary" onClick={() => onResume(sessions[0])}>Resume latest</Button></section>}</div>
}

function FilesPanel({ entries, subdir, onUp, onSelect, onRefresh }: { entries: string[]; subdir?: string; onUp?: () => void; onSelect: (entry: string) => void; onRefresh: () => void }) {
  const [query, setQuery] = useState("")
  const visibleEntries = entries.filter((entry) => entry.toLowerCase().includes(query.toLowerCase()))
  return (
    <div className="desktop-panel-content">
      <div className="desktop-panel-heading">
        <div>
          <div className="desktop-eyebrow">FILES {subdir ? `· ${subdir}` : ""}</div>
          <h1>Project files</h1>
        </div>
        <div style={{ display: "flex", gap: "8px" }}>
          {subdir && onUp && <Button size="sm" variant="ghost" onClick={onUp}><CornerLeftUp className="size-3.5" /> Up</Button>}
          <Button size="sm" variant="secondary" onClick={onRefresh}><Search className="size-3.5" /> Refresh</Button>
        </div>
      </div>
      <label className="desktop-file-search"><Search className="size-3.5" /><input aria-label="Search project files" value={query} placeholder="Search files" onChange={(event) => setQuery(event.target.value)} /></label>
      <div className="desktop-file-list">
        {visibleEntries.map((entry) => <button key={entry} onClick={() => onSelect(entry)}>{entry}</button>)}
        {!entries.length && <p className="desktop-muted">Open a project to load its file tree.</p>}
        {entries.length > 0 && !visibleEntries.length && <p className="desktop-muted">No files match this search.</p>}
      </div>
    </div>
  )
}

function ChangesPanel({ diff, onInspect }: { diff: string; onInspect: () => void }) {
  return <div className="desktop-panel-content"><div className="desktop-panel-heading"><div><div className="desktop-eyebrow">CHANGES</div><h1>Working tree</h1></div><Button size="sm" variant="secondary" onClick={onInspect}><GitCompare className="size-3.5" /> Inspect diff</Button></div><DiffCodeView diff={diff} /></div>
}

function ApprovalPanel({ approval, onApprove, onReject }: { approval: DesktopToolResult | null; onApprove: () => void; onReject: () => void }) {
  if (!approval) return <div className="desktop-empty-inspector"><ShieldCheck className="size-5" /><p>No pending approvals.</p><span>Writes and commands pause here until you approve them.</span></div>
  return (
    <div className="desktop-approval-card">
      <ShieldAlert className="size-5" style={{ color: "#fbbf24" }} />
      <h2>Approval required</h2>
      <p>{approval.action_details?.description || "The desktop agent requested a privileged action."}</p>
      {approval.action_details?.target_path && <code>Path: {approval.action_details.target_path}</code>}
      {approval.action_details?.command && <code>{approval.action_details.command}</code>}
      {approval.action_details?.diff_preview && <DiffCodeView diff={approval.action_details.diff_preview} />}
      <div className="desktop-approval-actions">
        <Button size="sm" onClick={onApprove}><Check className="size-3.5" /> Approve</Button>
        <Button size="sm" variant="secondary" onClick={onReject}><X className="size-3.5" /> Reject</Button>
      </div>
    </div>
  )
}

type ChatPanelProps = Omit<DesktopAgentViewProps, "onSend"> & {
  workspace: string
  attachments: ChatAttachment[]
  onAddAttachment: () => void
  onRemoveAttachment: (attachment: ChatAttachment) => void
}

function ChatPanel(props: ChatPanelProps) {
  const usage = props.usage || { promptTokens: null, completionTokens: null, totalTokens: null, elapsedMs: null, ttftMs: null, tokensPerSecond: null, contextUse: null, toolCalls: null, queueState: "idle" }
  const draftSkill = resolveSkillInvocation(props.draft)
  return <div className="desktop-chat-panel qwn-chat-panel">
    <div className="desktop-chat-heading">
      <div>
        <div className="desktop-eyebrow">LOCAL AGENT</div>
        <h1>Build with your machine</h1>
        <p className="desktop-muted">Plan first, then execute only through the approval-gated desktop boundary.</p>
      </div>
      <Button size="sm" variant="ghost" onClick={props.onClear} disabled={!props.messages.length}>Clear</Button>
    </div>
      {!props.messages.length && <section className="qwn-welcome-panel" aria-label="Qwanto Code welcome">
        <div className="qwn-welcome-mark" aria-hidden="true"><QwantoMark size={44} /><span /></div>
        <div className="desktop-eyebrow">VERIFIABLE LOCAL INTELLIGENCE</div>
        <h2>Build at the speed of thought.</h2>
        <p>Qwanto Code turns your local `.qwn` model and workspace into a verifiable engineering studio. Zero cloud uploads.</p>
        <div className="qwn-prompt-grid">
          <button type="button" className="qwn-prompt-teal" onClick={() => props.onDraftChange("Map this project and identify the highest-impact next step.")}><strong>Map the project</strong><span>Understand structure, risks, and momentum.</span></button>
          <button type="button" className="qwn-prompt-cyan" onClick={() => props.onDraftChange("Review the current working tree and suggest a safe implementation plan.")}><strong>Review changes</strong><span>Turn the working tree into a clear plan.</span></button>
          <button type="button" className="qwn-prompt-purple" onClick={() => props.onDraftChange("Find the slowest local runtime path and propose a measured optimization.")}><strong>Find the bottleneck</strong><span>Optimize from evidence, not assumptions.</span></button>
        </div>
      </section>}
      {(!props.connected || !props.model) && <div className="desktop-no-model" role="status">
      <strong>{!props.connected ? "Gateway is getting ready" : "Choose a validated QWN model"}</strong>
      <span>{!props.connected ? "Your workspace is ready. The local gateway will appear here when its loopback handshake completes." : "Open Settings › Models, select a QWN model that passes validation and hardware fit, then press Start."}</span>
    </div>}
    <div className="desktop-session-state">
      <span>{props.mode === "plan" ? "PLAN" : "AGENT"}</span>
      <p>{props.mode === "plan" ? "Read-only planning is active. Approved execution stays off until you switch modes." : "Agent actions stay visible and approval-gated."}</p>
      {props.workspace && <em className="desktop-workspace-badge">{props.workspace.split(/[\\/]/).pop()}</em>}
    </div>
    <div className="desktop-timeline" data-testid="desktop-timeline">
      {props.messages.map((message, idx) => {
        const isStreamingThis = Boolean(props.loading && message.role === "assistant" && idx === props.messages.length - 1)
        const displayContent = message.role === "assistant" ? stripToolCallMarkup(message.content) : message.content
        return (
          <article key={message.id} className={cn("desktop-message", message.role)}>
            <div className={cn("desktop-message-avatar", message.role === "assistant" && "desktop-message-avatar-assistant")}>
              {message.role === "user" ? "You" : <QwantoMark size={24} glow={false} />}
            </div>
            <div className="desktop-message-content">
              <span className="role-label">{message.role === "user" ? "You" : message.role === "assistant" ? "Qwanto Code" : message.role}</span>
              {message.skill && <small className="chat-skill-badge">Active skill: @{message.skill.id} · {message.skill.capabilities.join(", ")}{capabilitiesNeedApproval(message.skill.capabilities) ? " · approval required" : ""}</small>}
              {message.role === "assistant" && message.reasoning && (
                <details className="qwn-thinking-block" open={isStreamingThis && !displayContent}>
                  <summary className="qwn-thinking-toggle">
                    <Brain className="size-3.5" />
                    <span>{isStreamingThis && !displayContent ? "Reasoning live…" : `Thinking trace (${message.reasoning.length.toLocaleString()} chars)`}</span>
                  </summary>
                  <pre className="qwn-thinking-body">{message.reasoning}</pre>
                </details>
              )}
              {message.agentSteps?.map((step) => (
                <AgentStepCard
                  key={step.id}
                  step={step}
                  onApprove={step.status === "needs_approval" ? props.onApproveAgentStep : undefined}
                  onReject={step.status === "needs_approval" ? props.onRejectAgentStep : undefined}
                />
              ))}
              {message.role === "assistant" ? (
                <MarkdownMessage content={displayContent} streaming={isStreamingThis} />
              ) : (
                <p>{displayContent}</p>
              )}
              {message.attachments?.map((attachment) => (
                <span className="chat-attachment-note" key={attachment.id}>
                  Attached: {attachment.name} {attachment.extracted_text ? `(${attachment.extracted_text.length.toLocaleString()} chars included)` : "(local metadata only)"}
                </span>
              ))}
            </div>
          </article>
        )
      })}
    </div>
    {draftSkill && <div className="chat-skill-preview" role="status">
      <strong>Skill preview</strong>
      <span>@{draftSkill.skill.id} · {draftSkill.skill.capabilities.join(", ")}{capabilitiesNeedApproval(draftSkill.skill.capabilities) ? " · approval required" : ""}</span>
    </div>}
    <section className="session-usage-panel" aria-label="Session usage">
      <div><span>Prompt</span><strong>{usage.promptTokens ?? "Unavailable"}</strong></div>
      <div><span>Completion</span><strong>{usage.completionTokens ?? "Unavailable"}</strong></div>
      <div><span>Total</span><strong>{usage.totalTokens ?? "Unavailable"}</strong></div>
      <div><span>Elapsed</span><strong>{usage.elapsedMs != null ? `${Math.round(usage.elapsedMs)} ms` : "Unavailable"}</strong></div>
      <div><span>TTFT</span><strong>{usage.ttftMs != null ? `${Math.round(usage.ttftMs)} ms` : "Unavailable"}</strong></div>
      <div><span>Tokens/s</span><strong>{usage.tokensPerSecond != null ? usage.tokensPerSecond.toFixed(2) : "Unavailable"}</strong></div>
      <div><span>Context</span><strong>{usage.contextUse != null ? `${Math.round(usage.contextUse * 100)}%` : "Unavailable"}</strong></div>
      <div><span>Tools</span><strong>{usage.toolCalls ?? 0}</strong></div>
      <div><span>Queue</span><strong>{usage.queueState}</strong></div>
    </section>
  </div>
}

type ComposerProps = Omit<DesktopAgentViewProps, "onSend"> & {
  timelineRef: React.RefObject<HTMLDivElement>
  attachments: ChatAttachment[]
  onAddAttachment: () => void
  onRemoveAttachment: (attachment: ChatAttachment) => void
  onSend: () => void
}

function Composer(props: ComposerProps) {
  const canSend = props.connected && Boolean(props.model) && Boolean(props.draft.trim()) && !props.loading
  const placeholder = !props.connected
    ? "Connect to a local gateway first…"
    : !props.model
      ? "Activate a validated QWN model first…"
      : "Ask Qwanto Code… (Enter to send, Shift+Enter for newline)"
  const handleKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault()
      if (canSend) props.onSend()
    }
  }
  return (
    <div className="desktop-composer qwn-composer" data-testid="desktop-composer">
      <div className="desktop-composer-inner">
        {props.attachments.length > 0 && (
          <div className="chat-attachment-list" aria-label="Pending attachments">
            {props.attachments.map((attachment) => (
              <div className="chat-attachment" key={attachment.id}>
                {attachment.previewable && attachment.preview_url && <img src={attachment.preview_url} alt="" />}
                <span><span>{attachment.name}</span><small>{attachment.size} bytes</small></span>
                <button onClick={() => props.onRemoveAttachment(attachment)} aria-label={`Remove ${attachment.name}`}><X className="size-3.5" /></button>
              </div>
            ))}
          </div>
        )}
        <div className="desktop-composer-input">
          <button type="button" className="attach-pill" onClick={props.onAddAttachment} aria-label="Attach a file">
            <Paperclip className="size-4" />
          </button>
          <Textarea
            value={props.draft}
            onChange={(event) => props.onDraftChange(event.target.value)}
            placeholder={placeholder}
            disabled={!props.connected}
            onKeyDown={handleKey}
            rows={1}
            aria-label="Message Qwanto Code"
          />
          {props.loading ? (
            <button type="button" className="send-button stop" aria-label="Stop generation" onClick={props.onStopGeneration}>
              <CircleStop className="size-4" />
            </button>
          ) : (
            <button type="button" className="send-button" aria-label="Send message" disabled={!canSend} onClick={props.onSend}>
              <ArrowUp className="size-4" />
            </button>
          )}
        </div>
        <div className="desktop-composer-meta">
          <span className="meta-token">
            {props.usage?.totalTokens != null ? <><strong>{props.usage.totalTokens.toLocaleString()}</strong> tokens</> : <span>Tokens unavailable</span>}
          </span>
          <span className="meta-shortcut">
            <span className="kbd-badge">Enter</span> to send · <span className="kbd-badge">Shift</span>+<span className="kbd-badge">Enter</span> for newline
          </span>
        </div>
      </div>
    </div>
  )
}
