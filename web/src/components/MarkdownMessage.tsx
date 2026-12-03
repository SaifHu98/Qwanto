import { Fragment, useState, type ReactNode } from "react"
import { Check, Copy } from "lucide-react"

interface MarkdownMessageProps {
  content: string
  streaming?: boolean
}

type Block =
  | { kind: "code"; lang: string; code: string }
  | { kind: "paragraph"; text: string }
  | { kind: "list"; ordered: boolean; items: string[] }
  | { kind: "heading"; level: number; text: string }

function parseBlocks(src: string): Block[] {
  const lines = src.replace(/\r\n/g, "\n").split("\n")
  const blocks: Block[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const fence = line.match(/^```([a-zA-Z0-9_+-]*)\s*$/)
    if (fence) {
      const lang = fence[1] || "text"
      const codeLines: string[] = []
      i += 1
      while (i < lines.length && !lines[i].startsWith("```")) {
        codeLines.push(lines[i])
        i += 1
      }
      if (i < lines.length && lines[i].startsWith("```")) i += 1
      blocks.push({ kind: "code", lang, code: codeLines.join("\n") })
      continue
    }

    if (!line.trim()) {
      i += 1
      continue
    }

    const heading = line.match(/^(#{1,4})\s+(.+)$/)
    if (heading) {
      blocks.push({ kind: "heading", level: heading[1].length, text: heading[2].trim() })
      i += 1
      continue
    }

    if (/^\s*([-*+]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\.\s+/.test(line)
      const items: string[] = []
      while (i < lines.length && /^\s*([-*+]|\d+\.)\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*(?:[-*+]|\d+\.)\s+/, ""))
        i += 1
      }
      blocks.push({ kind: "list", ordered, items })
      continue
    }

    const paraLines: string[] = [line]
    i += 1
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].startsWith("```") &&
      !/^#{1,4}\s+/.test(lines[i]) &&
      !/^\s*([-*+]|\d+\.)\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i])
      i += 1
    }
    blocks.push({ kind: "paragraph", text: paraLines.join("\n") })
  }

  return blocks
}

function renderInline(text: string): ReactNode[] {
  const parts: ReactNode[] = []
  const tokenRe = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g
  let last = 0
  let match: RegExpExecArray | null
  let key = 0

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > last) {
      parts.push(<Fragment key={`t-${key++}`}>{text.slice(last, match.index)}</Fragment>)
    }
    const tok = match[0]
    if (tok.startsWith("`")) {
      parts.push(<code key={`c-${key++}`} className="qwn-inline-code">{tok.slice(1, -1)}</code>)
    } else if (tok.startsWith("**")) {
      parts.push(<strong key={`b-${key++}`}>{tok.slice(2, -2)}</strong>)
    } else {
      parts.push(<em key={`i-${key++}`}>{tok.slice(1, -1)}</em>)
    }
    last = match.index + tok.length
  }

  if (last < text.length) {
    parts.push(<Fragment key={`e-${key++}`}>{text.slice(last)}</Fragment>)
  }
  return parts
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false)
  const copy = () => {
    void navigator.clipboard?.writeText(code).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    })
  }
  return (
    <div className="qwn-code-block">
      <div className="qwn-code-head">
        <span>{lang}</span>
        <button type="button" onClick={copy} aria-label="Copy code">
          {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <pre><code>{code}</code></pre>
    </div>
  )
}

export function MarkdownMessage({ content, streaming }: MarkdownMessageProps) {
  const blocks = parseBlocks(content)
  if (!blocks.length) {
    return streaming ? <span className="qwn-stream-caret" aria-hidden="true" /> : null
  }
  return (
    <div className="qwn-md">
      {blocks.map((block, idx) => {
        const isLast = idx === blocks.length - 1
        if (block.kind === "code") {
          return <CodeBlock key={idx} lang={block.lang} code={block.code} />
        }
        if (block.kind === "heading") {
          const Tag = block.level === 1 ? "h3" : block.level === 2 ? "h4" : "h5"
          return (
            <Tag key={idx} className="qwn-md-heading">
              {renderInline(block.text)}
              {streaming && isLast && <span className="qwn-stream-caret" aria-hidden="true" />}
            </Tag>
          )
        }
        if (block.kind === "list") {
          const ListTag = block.ordered ? "ol" : "ul"
          return (
            <ListTag key={idx} className="qwn-md-list">
              {block.items.map((item, j) => (
                <li key={j}>
                  {renderInline(item)}
                  {streaming && isLast && j === block.items.length - 1 && (
                    <span className="qwn-stream-caret" aria-hidden="true" />
                  )}
                </li>
              ))}
            </ListTag>
          )
        }
        return (
          <p key={idx}>
            {renderInline(block.text)}
            {streaming && isLast && <span className="qwn-stream-caret" aria-hidden="true" />}
          </p>
        )
      })}
    </div>
  )
}
