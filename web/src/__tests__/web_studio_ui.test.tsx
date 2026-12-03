import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { BrowserChatView } from "@/components/BrowserChatView"
import { MarkdownMessage } from "@/components/MarkdownMessage"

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
})
