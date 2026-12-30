/** Assistant and wiki prose as React elements only: no HTML from a model is ever injected. */
import { useMemo, useState } from 'react';
import type { AnswerCitation } from '../../api/types';
import { mergeRanges } from '../wiki/source';
import {
  buildCitationLookup, compactCitationLabel, formatLineRanges, parseInlineSegments, parseMarkdownBlocks,
  type InlineSegment,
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

/** Markers that sit together become one per file, carrying every line range they cited. */
export function joinCitations(segments: InlineSegment[]): InlineSegment[] {
  const out: InlineSegment[] = [];
  let run = new Map<string, number>();
  for (const [position, seg] of segments.entries()) {
    if (seg.kind === 'citation') {
      const at = run.get(seg.citation.path);
      if (at === undefined) {
        run.set(seg.citation.path, out.length);
        out.push(seg);
        continue;
      }
      const kept = (out[at] as Extract<InlineSegment, { kind: 'citation' }>).citation;
      const ranges = mergeRanges([...(kept.excerpt_ranges ?? [[kept.start_line, kept.end_line]]),
        ...(seg.citation.excerpt_ranges ?? [[seg.citation.start_line, seg.citation.end_line]])] as [number, number][]);
      out[at] = { kind: 'citation', raw: seg.raw, citation: {
        ...kept, start_line: ranges[0][0], end_line: ranges.at(-1)![1], excerpt_ranges: ranges } };
    } else if (seg.kind === 'text' && /^[\s,;]*$/.test(seg.value) && segments[position + 1]?.kind === 'citation') {
      continue;
    } else {
      run = new Map();
      out.push(seg);
    }
  }
  return out;
}

function SafeInlineText({
  text,
  lookup,
  onCitationClick,
  label = compactCitationLabel,
  marker,
}: {
  marker?: (citation: AnswerCitation) => string;
  text: string;
  lookup: Map<string, AnswerCitation>;
  onCitationClick: (citation: AnswerCitation) => void;
  label?: (citation: AnswerCitation) => string;
}) {
  const segments = joinCitations(parseInlineSegments(text, lookup));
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
              className={marker ? 'chat-cite-pill cite-marker' : 'chat-cite-pill'}
              title={`${seg.citation.path}:${fullRange}`}
              aria-label={marker ? label(seg.citation) : undefined}
              onClick={() => onCitationClick(seg.citation)}
            >
              {(marker ?? label)(seg.citation)}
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
  marker,
}: {
  /** Short visible text for a citation; the full label stays its accessible name. */
  marker?: (citation: AnswerCitation) => string;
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
              <SafeInlineText text={block.text} lookup={lookup} onCitationClick={onCitationClick} label={label} marker={marker} />
            </h4>
          );
        }
        if (block.kind === 'list') {
          const List = block.ordered ? 'ol' : 'ul';
          return (
            <List key={idx} className="chat-md-list" start={block.ordered ? block.start : undefined}>
              {block.items.map((item, liIdx) => (
                <li key={liIdx}>
                  <SafeInlineText text={item} lookup={lookup} onCitationClick={onCitationClick} label={label} marker={marker} />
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
                <SafeInlineText text={line} lookup={lookup} onCitationClick={onCitationClick} label={label} marker={marker} />
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
