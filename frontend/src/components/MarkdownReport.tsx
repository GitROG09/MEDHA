import { useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import { Check, Copy, Download } from "lucide-react";

export function MarkdownReport({ markdown, executionId }: { markdown: string; executionId: string }) {
  const [copied, setCopied] = useState(false);

  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  }

  function downloadAnswer() {
    const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `medha-${executionId}.md`;
    anchor.click();
    URL.revokeObjectURL(url);
  }

  return (
    <article className="report-view">
      <div className="report-toolbar">
        <span className="eyebrow">MEDHA synthesis</span>
        <div className="toolbar-actions">
          <button className="icon-button" onClick={copyAnswer} aria-label={copied ? "Answer copied" : "Copy answer"} title="Copy answer">
            {copied ? <Check size={16} /> : <Copy size={16} />}
          </button>
          <button className="icon-button" onClick={downloadAnswer} aria-label="Download Markdown report" title="Download Markdown report">
            <Download size={16} />
          </button>
        </div>
      </div>
      <div className="markdown-body">
        <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]}>
          {markdown}
        </ReactMarkdown>
      </div>
    </article>
  );
}
