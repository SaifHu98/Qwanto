import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { BrowserChatView } from "@/components/BrowserChatView"
import { MarkdownMessage } from "@/components/MarkdownMessage"
import { parseToolCalls, stripToolCallMarkup, buildDesktopSystemPrompt } from "@/lib/desktopAgentLoop"

describe("Web Studio & Markdown UI", () => {
  it("renders markdown headings, inline code, and fenced code blocks cleanly without raw HTML", () => {
    const sample = [
      "### Tiered Streaming",
      "Use `qwnrun` with **CUDA** and `Q8_0` weights:",
      "",
      "```python",
      "print('<script>alert(1)</script>')",
      "```",
    ].join("\n")
    const html = renderToStaticMarkup(<MarkdownMessage content={sample} />)
    expect(html).toContain("Tiered Streaming")
    expect(html).toContain("qwnrun")
    expect(html).toContain("<strong>CUDA</strong>")
    expect(html).toContain("qwn-code-block")
    expect(html).toContain("Copy")
    expect(html).not.toContain("<script>alert(1)</script>")
    expect(html).toContain("&lt;script&gt;alert(1)&lt;/script&gt;")
  })

  it("renders the obsidian-teal browser studio hero, starter cards, and live speed pill cleanly", () => {
    const html = renderToStaticMarkup(
      <BrowserChatView
        baseUrl="http://127.0.0.1:8080/v1"
        apiKey=""
        onBaseUrlChange={() => undefined}
        onApiKeyChange={() => undefined}
        model="q35_4b_hf_q8_0.qwn"
        models={["q35_4b_hf_q8_0.qwn"]}
        discoveredModels={[]}
        onModelChange={() => undefined}
        temperature={0.2}
        onTemperatureChange={() => undefined}
        maxTokens={512}
        onMaxTokensChange={() => undefined}
        connected={true}
        gatewayState="connected"
        gatewayMessage="Local gateway ready."
        onProbe={() => undefined}
        probing={false}
        messages={[]}
        draft=""
        onDraftChange={() => undefined}
        onSend={() => undefined}
        onStop={() => undefined}
        onClear={() => undefined}
        usage={{
          promptTokens: 24,
          completionTokens: 48,
          totalTokens: 72,
          elapsedMs: 700,
          ttftMs: 108,
          tokensPerSecond: 69.1,
          contextUse: null,
          toolCalls: 0,
          queueState: "complete",
        }}
        loading={false}
        error=""
      />,
    )
    expect(html).toContain("Qwanto Native")
    expect(html).toContain("Tiered Memory Streaming")
    expect(html).toContain("SHA-256 &amp; KV Cache Fidelity")
    expect(html).toContain("Local Streaming SDK")
    expect(html).toContain("q35_4b_hf_q8_0.qwn")
    expect(html).toContain("69.1 tok/s")
    expect(html).toContain("108 ms")
    expect(html).toContain("Chat only · no desktop permissions")
  })

  it("renders thinking controls, web search pill, attachments, and reasoning trace", () => {
    const html = renderToStaticMarkup(
      <BrowserChatView
        baseUrl="http://127.0.0.1:8000/v1"
        apiKey=""
        onBaseUrlChange={() => undefined}
        onApiKeyChange={() => undefined}
        model="q35_4b_hf_q8_0.qwn"
        models={["q35_4b_hf_q8_0.qwn"]}
        discoveredModels={[]}
        onModelChange={() => undefined}
        temperature={0.4}
        onTemperatureChange={() => undefined}
        maxTokens={1024}
        onMaxTokensChange={() => undefined}
        connected={true}
        gatewayState="connected"
        gatewayMessage="Local gateway ready."
        onProbe={() => undefined}
        probing={false}
        thinkingLevel="high"
        webSearchActive={true}
        messages={[
          {
            id: "u1",
            role: "user",
            content: "Summarize notes.txt",
            attachments: [{ id: "a1", name: "notes.txt", mime: "text/plain", size: 24, extracted_text: "hello world", previewable: false }],
            sources: [{ title: "Qwanto Docs", url: "https://github.com/SaifHu98/Qwanto", snippet: "Local runtime" }],
          },
          {
            id: "m1",
            role: "assistant",
            reasoning: "Checking notes.txt first.",
            content: "Summary ready.",
          },
        ]}
        draft=""
        onDraftChange={() => undefined}
        onSend={() => undefined}
        onStop={() => undefined}
        onClear={() => undefined}
        loading={false}
        error=""
      />,
    )
    expect(html).toContain("Thinking: Deep")
    expect(html).toContain("Web Search: On")
    expect(html).toContain("Attach")
    expect(html).toContain("notes.txt")
    expect(html).toContain("Qwanto Docs")
    expect(html).toContain("Thinking trace")
    expect(html).toContain("Summary ready.")
  })

  it("parses and strips desktop coding agent tool calls cleanly", () => {
    const raw = 'Checking the file first.\n<tool_call>{"name":"read_file","args":{"path":"src/main.rs"}}</tool_call>'
    const calls = parseToolCalls(raw)
    expect(calls).toEqual([{ name: "read_file", args: { path: "src/main.rs" } }])
    expect(stripToolCallMarkup(raw)).toBe("Checking the file first.")
    const sysPrompt = buildDesktopSystemPrompt({ workspace: "G:/repo", mode: "agent", fileTree: ["[FILE] README.md"] })
    expect(sysPrompt).toContain("Execution mode: AGENT")
    expect(sysPrompt).toContain("edit_file")
  })
})
