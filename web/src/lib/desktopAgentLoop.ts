import type { DesktopToolResult, ProjectMemory } from "@/lib/desktop"

export interface ParsedToolCall {
  name: string
  args: Record<string, unknown>
}

export const ALLOWED_AGENT_TOOLS = new Set([
  "list_directory",
  "read_file",
  "write_file",
  "edit_file",
  "execute_command",
  "web_search",
])

function normalizeParsedPayload(raw: unknown): ParsedToolCall | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null
  const record = raw as Record<string, unknown>
  const name = typeof record.name === "string" ? record.name.trim() : typeof record.tool === "string" ? record.tool.trim() : ""
  if (!name || !ALLOWED_AGENT_TOOLS.has(name)) return null
  const argsCandidate = record.args ?? record.arguments ?? record.parameters
  const args =
    argsCandidate && typeof argsCandidate === "object" && !Array.isArray(argsCandidate)
      ? (argsCandidate as Record<string, unknown>)
      : {}
  return { name, args }
}

export function parseToolCalls(text: string): ParsedToolCall[] {
  if (!text) return []
  const calls: ParsedToolCall[] = []
  const xmlRe = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi
  let match: RegExpExecArray | null
  while ((match = xmlRe.exec(text)) !== null) {
    try {
      const parsed = normalizeParsedPayload(JSON.parse(match[1]))
      if (parsed) calls.push(parsed)
    } catch {
      /* ignore malformed tool JSON */
    }
  }
  const fenceRe = /```tool_call\s*([\s\S]*?)```/gi
  while ((match = fenceRe.exec(text)) !== null) {
    try {
      const parsed = normalizeParsedPayload(JSON.parse(match[1]))
      if (parsed) calls.push(parsed)
    } catch {
      /* ignore malformed fenced tool JSON */
    }
  }
  return calls
}

export function stripToolCallMarkup(text: string): string {
  if (!text) return ""
  return text
    .replace(/<tool_call>[\s\S]*?<\/tool_call>/gi, "")
    .replace(/```tool_call[\s\S]*?```/gi, "")
    .trim()
}

export function isMutatingTool(name: string): boolean {
  return name === "write_file" || name === "edit_file" || name === "execute_command" || name === "web_search"
}

export function buildDesktopSystemPrompt(options: {
  workspace: string
  mode: "plan" | "agent"
  fileTree: string[]
  projectMemory?: ProjectMemory | null
}): string {
  const { workspace, mode, fileTree, projectMemory } = options
  const lines: string[] = [
    "You are Qwanto Code, a local-first software engineering coding agent.",
  ]
  if (workspace) {
    lines.push(`Active workspace root: ${workspace}`)
    lines.push(
      mode === "plan"
        ? "Execution mode: PLAN (read-only). You may inspect files and directories (`list_directory`, `read_file`), and propose concrete edits, but file writes and commands are blocked until the user switches to Agent mode."
        : "Execution mode: AGENT (approval-gated). Read-only tools run immediately; writes, edits, commands, and web search pause for user cryptographic approval.",
    )
    lines.push(
      "To invoke a workspace tool, emit one block per call:\n" +
        '<tool_call>{"name":"read_file","args":{"path":"relative/path.ts"}}</tool_call>\n' +
        "Available tools:\n" +
        '- list_directory: {"path": "optional/subdir"}\n' +
        '- read_file: {"path": "file/path"}\n' +
        (mode === "agent"
          ? '- write_file: {"path": "file/path", "content": "full file content"}\n' +
            '- edit_file: {"path": "file/path", "old_str": "exact old text", "new_str": "replacement text"}\n' +
            '- execute_command: {"program": "git|python|npm|cargo|...", "args": ["status"]}\n' +
            '- web_search: {"query": "public search query"}\n'
          : "") +
        "Wait for the [Tool observation] message before claiming file contents or command output. Never invent tool results.",
    )
    if (fileTree.length > 0) {
      lines.push(`Top workspace entries:\n${fileTree.slice(0, 40).join("\n")}`)
    }
  } else {
    lines.push("No workspace folder is opened yet. Answer general coding questions concisely or advise the user to open a project in the Project tab.")
  }

  if (projectMemory?.enabled) {
    const memParts = [
      projectMemory.summary && `Summary: ${projectMemory.summary}`,
      projectMemory.architecture_notes && `Architecture: ${projectMemory.architecture_notes}`,
      projectMemory.user_conventions && `Conventions: ${projectMemory.user_conventions}`,
    ].filter(Boolean)
    if (memParts.length) {
      lines.push(`[Project memory]\n${memParts.join("\n")}`)
    }
  }
  return lines.join("\n\n")
}

export function summarizeToolResult(tool: string, result: DesktopToolResult): string {
  const maxChars = 16000
  if (result.outcome === "denied") {
    return `[Tool observation: ${tool} DENIED]\n${result.error || "Action denied by desktop policy."}`
  }
  if (!result.success) {
    return `[Tool observation: ${tool} ERROR]\n${result.error || "Tool failed."}`
  }
  const body = result.output || "(empty output)"
  const clipped = body.length > maxChars ? `${body.slice(0, maxChars)}\n... [TRUNCATED]` : body
  return `[Tool observation: ${tool} OK]\n${clipped}`
}
