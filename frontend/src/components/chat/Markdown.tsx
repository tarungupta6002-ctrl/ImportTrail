/** Assistant and wiki prose as React elements only: no HTML from a model is ever injected. */
import { useMemo, useState } from 'react';
import type { AnswerCitation } from '../../api/types';
import {
  buildCitationLookup, compactCitationLabel, formatLineRanges, parseInlineSegments, parseMarkdownBlocks,
} from './chatFormatting';

export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to execCommand fallback.
  }
  try {
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}

function SafeInlineText({
  text,
  lookup,
  onCitationClick,
  label = compactCitationLabel,
}: {
  text: string;
  lookup: Map<string, AnswerCitation>;
  onCitationClick: (citation: AnswerCitation) => void;
  label?: (citation: AnswerCitation) => string;
}) {
  const segments = parseInlineSegments(text, lookup);
  return (
    <>
      {segments.map((seg, idx) => {
        if (seg.kind === 'bold') return <strong key={idx}>{seg.value}</strong>;
        if (seg.kind === 'code') return <code key={idx} className="chat-inline-code">{seg.value}</code>;
        if (seg.kind === 'citation') {
          const fullRange = formatLineRanges(seg.citation.start_line, seg.citation.end_line, seg.citation.excerpt_ranges);
          return (
            <button
              key={idx}
              type="button"
              className="chat-cite-pill"
              title={`${seg.citation.path}:${fullRange}`}
              onClick={() => onCitationClick(seg.citation)}
            >
              {label(seg.citation)}
            </button>
          );
        }
        return <span key={idx}>{seg.value}</span>;
      })}
    </>
  );
}

function SafeCodeBlock({ lang, code }: { lang: string; code: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle');
  return (
    <div className="chat-md-codeblock">
      <div className="chat-md-codehead">
        <span>{lang || 'code'}</span>
        <button
          type="button"
          className="code-action-btn"
          onClick={() => {
            void copyText(code).then((ok) => {
              setStatus(ok ? 'copied' : 'failed');
              window.setTimeout(() => setStatus('idle'), 1800);
            });
          }}
        >
          {status === 'copied' ? 'Copied' : status === 'failed' ? 'Copy failed' : 'Copy'}
        </button>
      </div>
      <pre className="chat-md-pre"><code>{code}</code></pre>
    </div>
  );
}

export function SafeMarkdownBody({
  text,
  citations,
  onCitationClick,
  label,
}: {
  text: string;
  citations: AnswerCitation[];
  onCitationClick: (citation: AnswerCitation) => void;
  label?: (citation: AnswerCitation) => string;
}) {
  const lookup = useMemo(() => buildCitationLookup(citations), [citations]);
  const blocks = useMemo(() => parseMarkdownBlocks(text), [text]);
  return (
    <div className="chat-md-body">
      {blocks.map((block, idx) => {
        if (block.kind === 'codeblock') {
          return <SafeCodeBlock key={idx} lang={block.lang} code={block.code} />;
        }
        if (block.kind === 'heading') {
          return (
            <h4 key={idx} className="chat-md-heading">
              <SafeInlineText text={block.text} lookup={lookup} onCitationClick={onCitationClick} label={label} />
            </h4>
          );
        }
        if (block.kind === 'list') {
          const List = block.ordered ? 'ol' : 'ul';
          return (
            <List key={idx} className="chat-md-list" start={block.ordered ? block.start : undefined}>
              {block.items.map((item, liIdx) => (
                <li key={liIdx}>
                  <SafeInlineText text={item} lookup={lookup} onCitationClick={onCitationClick} label={label} />
                </li>
              ))}
            </List>
          );
        }
        return (
          <p key={idx} className="chat-response">
            {block.lines.map((line, lIdx) => (
              <span key={lIdx}>
                {lIdx > 0 && <br />}
                <SafeInlineText text={line} lookup={lookup} onCitationClick={onCitationClick} label={label} />
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
