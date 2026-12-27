/** Safe, dependency-free JS/TS syntax highlighter rendered as plain React nodes. */
import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { CheckIcon, CopyIcon, WrapIcon } from './Icons';

const TOKEN = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|`(?:\\[\s\S]|[^`])*`|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:import|export|from|const|let|var|function|return|if|else|for|while|switch|case|break|continue|async|await|try|catch|finally|throw|new|class|extends|implements|interface|type|enum|default|as|in|of|typeof|instanceof|true|false|null|undefined|void|require)\b|\b\d+(?:\.\d+)?\b)/g;

const KEYWORDS = new Set([
  'import', 'export', 'from', 'const', 'let', 'var', 'function', 'return', 'if', 'else',
  'for', 'while', 'switch', 'case', 'break', 'continue', 'async', 'await', 'try', 'catch',
  'finally', 'throw', 'new', 'class', 'extends', 'implements', 'interface', 'type', 'enum',
  'default', 'as', 'in', 'of', 'typeof', 'instanceof', 'true', 'false', 'null', 'undefined',
  'void', 'require',
]);
const COMMENT_LINE_RE = /^\s*(\/\/|\/\*|\*|\*\/)/;

function classify(token: string): string {
  if (token.startsWith('//') || token.startsWith('/*')) return 'tok-comment';
  if (token.startsWith('"') || token.startsWith("'") || token.startsWith('`')) return 'tok-string';
  if (KEYWORDS.has(token)) return 'tok-keyword';
  return 'tok-number';
}

function highlightTokens(code: string): ReactNode[] {
  const parts: ReactNode[] = [];
  let cursor = 0;
  let index = 0;
  for (const match of code.matchAll(TOKEN)) {
    const start = match.index ?? 0;
    if (start > cursor) parts.push(code.slice(cursor, start));
    const token = match[0];
    parts.push(<span key={index} className={classify(token)}>{token}</span>);
    cursor = start + token.length;
    index += 1;
  }
  if (cursor < code.length) parts.push(code.slice(cursor));
  return parts;
}

export interface MatchRegion {
  focusLine: number;
  startLine: number;
  endLine: number;
  count: number;
  nonCommentCount: number;
}

/** Group highlighted source lines into contiguous regions (gap <= 4 lines). */
export function findMatchRegions(
  code: string,
  startLine: number,
  highlightLines: number[] = [],
  gap = 4,
): MatchRegion[] {
  const lines = code.split(/\r?\n/);
  const maxLine = startLine + lines.length - 1;
  const valid = [...new Set(highlightLines.filter((n) => n >= startLine && n <= maxLine))].sort((a, b) => a - b);
  if (valid.length === 0) return [];
  const groups: number[][] = [[valid[0]]];
  for (let i = 1; i < valid.length; i += 1) {
    const cur = groups[groups.length - 1];
    if (valid[i] - cur[cur.length - 1] <= gap) cur.push(valid[i]);
    else groups.push([valid[i]]);
  }
  return groups.map((group) => {
    const nonComment = group.filter((ln) => !COMMENT_LINE_RE.test(lines[ln - startLine] ?? ''));
    const anchor = nonComment.length > 0 ? nonComment[Math.floor(nonComment.length / 2)] : group[0];
    return {
      focusLine: anchor,
      startLine: group[0],
      endLine: group[group.length - 1],
      count: group.length,
      nonCommentCount: nonComment.length,
    };
  });
}

/** Pick the strongest default match region index (honoring preferredFocusLine if given). */
export function bestMatchRegionIndex(regions: MatchRegion[], preferredFocusLine?: number | null): number {
  if (regions.length === 0) return 0;
  if (preferredFocusLine !== null && preferredFocusLine !== undefined) {
    const exact = regions.findIndex((r) => preferredFocusLine >= r.startLine && preferredFocusLine <= r.endLine);
    if (exact >= 0) return exact;
  }
  let bestIdx = 0;
  for (let i = 1; i < regions.length; i += 1) {
    const cur = regions[i];
    const best = regions[bestIdx];
    if (
      cur.nonCommentCount > best.nonCommentCount ||
      (cur.nonCommentCount === best.nonCommentCount && cur.count > best.count)
    ) {
      bestIdx = i;
    }
  }
  return bestIdx;
}

export interface CompactWindow {
  code: string;
  startLine: number;
  endLine: number;
  omittedBefore: number;
  omittedAfter: number;
  totalLines: number;
  isWindowed: boolean;
}

/** Slice a compact surrounding context window centered around the focal line. */
export function selectCompactWindow(
  code: string,
  baseStartLine: number,
  highlightLines: number[] = [],
  maxLines = 14,
  focusLineOverride?: number,
): CompactWindow {
  const lines = code.split(/\r?\n/);
  const totalLines = lines.length;
  const fullEnd = baseStartLine + totalLines - 1;
  if (totalLines <= maxLines) {
    return {
      code,
      startLine: baseStartLine,
      endLine: fullEnd,
      omittedBefore: 0,
      omittedAfter: 0,
      totalLines,
      isWindowed: false,
    };
  }
  let focus = focusLineOverride;
  if (focus === undefined) {
    const regions = findMatchRegions(code, baseStartLine, highlightLines);
    if (regions.length > 0) {
      focus = regions[bestMatchRegionIndex(regions)].focusLine;
    } else {
      focus = baseStartLine + Math.floor(maxLines / 2);
    }
  }
  const focusIdx = Math.max(0, Math.min(totalLines - 1, focus - baseStartLine));
  const half = Math.floor(maxLines / 2);
  let startIdx = Math.max(0, focusIdx - half);
  let endIdx = Math.min(totalLines, startIdx + maxLines);
  if (endIdx - startIdx < maxLines) {
    startIdx = Math.max(0, endIdx - maxLines);
  }
  return {
    code: lines.slice(startIdx, endIdx).join('\n'),
    startLine: baseStartLine + startIdx,
    endLine: baseStartLine + endIdx - 1,
    omittedBefore: startIdx,
    omittedAfter: totalLines - endIdx,
    totalLines,
    isWindowed: true,
  };
}

export function buildExcerptLineNumbers(
  code: string,
  baseStartLine: number,
  excerptRanges?: [number, number][],
): (number | null)[] {
  const lines = code.split(/\r?\n/);
  if (!excerptRanges || excerptRanges.length <= 1) {
    return lines.map((_, idx) => baseStartLine + idx);
  }
  const numbers: (number | null)[] = [];
  const omittedMarker = /^\.\.\. \(L\d+-L\d+ omitted\) \.\.\.$/;
  let rangeIdx = 0;
  let cursor = excerptRanges[0][0];
  for (const line of lines) {
    if (omittedMarker.test(line.trim())) {
      numbers.push(null);
      rangeIdx = Math.min(rangeIdx + 1, excerptRanges.length - 1);
      cursor = excerptRanges[rangeIdx][0];
    } else {
      numbers.push(cursor);
      cursor += 1;
    }
  }
  return numbers;
}

export function CodeSnippet({
  code,
  startLine,
  excerptRanges,
  highlightLines,
  compact = false,
  maxCompactLines = 14,
  focusLine,
  filePath,
  showControls = true,
}: {
  code: string;
  startLine?: number;
  excerptRanges?: [number, number][];
  highlightLines?: number[];
  compact?: boolean;
  maxCompactLines?: number;
  focusLine?: number;
  filePath?: string;
  showControls?: boolean;
}) {
  const preRef = useRef<HTMLPreElement | null>(null);
  const [wrapped, setWrapped] = useState(() =>
    typeof window !== 'undefined' && window.innerWidth <= 760);
  const [copyFeedback, setCopyFeedback] = useState<{ kind: 'code' | 'path'; ok: boolean } | null>(null);
  const base = startLine ?? 1;
  const win = compact
    ? selectCompactWindow(code, base, highlightLines, maxCompactLines, focusLine)
    : null;
  const displayCode = win ? win.code : code;
  const displayBase = win ? win.startLine : base;
  const highlighted = new Set(highlightLines ?? []);
  const lines = displayCode.split(/\r?\n/);
  const lineNumbers = win
    ? lines.map((_, idx) => displayBase + idx)
    : buildExcerptLineNumbers(displayCode, displayBase, excerptRanges);

  useEffect(() => {
    if (!copyFeedback) return;
    const timer = window.setTimeout(() => setCopyFeedback(null), copyFeedback.ok ? 2000 : 5000);
    return () => window.clearTimeout(timer);
  }, [copyFeedback]);

  // Keep the selected match line visible inside the scrollable <pre> when expanded.
  useEffect(() => {
    if (compact || focusLine === undefined) return;
    const pre = preRef.current;
    if (!pre) return;
    const target = pre.querySelector<HTMLElement>(`[data-line="${focusLine}"]`);
    if (!target) return;
    const nextTop = Math.max(0, target.offsetTop - pre.clientHeight / 2 + target.offsetHeight / 2);
    pre.scrollTop = nextTop;
  }, [compact, focusLine, code]);

  async function copyText(kind: 'code' | 'path', value: string) {
    try {
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
        throw new Error('Clipboard unavailable');
      }
      await navigator.clipboard.writeText(value);
      setCopyFeedback({ kind, ok: true });
    } catch {
      setCopyFeedback({ kind, ok: false });
    }
  }

  const endLine = base + code.split(/\r?\n/).length - 1;
  const rangeLabel = excerptRanges && excerptRanges.length > 1
    ? excerptRanges.map(([s, e]) => (s === e ? `L${s}` : `L${s}-L${e}`)).join(', ')
    : `L${base}${endLine > base ? `-L${endLine}` : ''}`;
  const pathCopyValue = filePath
    ? `${filePath}${startLine !== undefined ? `:${rangeLabel}` : ''}`
    : '';
  const hasLineGutter = startLine !== undefined;
  const preClass = ['code-snippet-lines', wrapped ? 'code-wrap' : ''].filter(Boolean).join(' ');

  // Keep line numbers in a sibling gutter outside <code> so copy-paste yields pure source code.
  return (
    <div className="code-snippet-wrap">
      {showControls && (
        <div className="code-snippet-toolbar" role="group" aria-label="Code snippet actions">
          <span className="code-snippet-meta">
            {filePath ? (
              <span className="code-snippet-path" title={pathCopyValue}>{filePath}</span>
            ) : (
              <span>{lines.length} {lines.length === 1 ? 'line' : 'lines'}</span>
            )}
          </span>
          <div className="code-snippet-actions">
            {copyFeedback && !copyFeedback.ok && (
              <span className="code-copy-error" role="status">Copy failed — select manually</span>
            )}
            <button
              type="button"
              className="code-action-btn"
              aria-pressed={wrapped}
              onClick={() => setWrapped((prev) => !prev)}
              title={wrapped ? 'Switch to horizontal scroll' : 'Wrap long lines'}
            >
              <WrapIcon width={13} height={13} />
              <span>{wrapped ? 'Wrapped' : 'Wrap'}</span>
            </button>
            {filePath && (
              <button
                type="button"
                className="code-action-btn"
                onClick={() => void copyText('path', pathCopyValue)}
                aria-label={`Copy path ${pathCopyValue}`}
              >
                {copyFeedback?.kind === 'path' && copyFeedback.ok
                  ? <CheckIcon width={13} height={13} />
                  : <CopyIcon width={13} height={13} />}
                <span>{copyFeedback?.kind === 'path' && copyFeedback.ok ? 'Path copied' : 'Copy path'}</span>
              </button>
            )}
            <button
              type="button"
              className="code-action-btn"
              onClick={() => void copyText('code', code)}
              aria-label="Copy code"
            >
              {copyFeedback?.kind === 'code' && copyFeedback.ok
                ? <CheckIcon width={13} height={13} />
                : <CopyIcon width={13} height={13} />}
              <span>{copyFeedback?.kind === 'code' && copyFeedback.ok ? 'Copied' : 'Copy code'}</span>
            </button>
          </div>
          {copyFeedback?.ok && (
            <span className="sr-only" role="status">
              {copyFeedback.kind === 'path' ? 'File path copied to clipboard.' : 'Code copied to clipboard.'}
            </span>
          )}
        </div>
      )}
      {win && win.omittedBefore > 0 && (
        <div className="code-omitted" aria-label={`${win.omittedBefore} earlier lines hidden`}>
          ⋯ {win.omittedBefore} earlier {win.omittedBefore === 1 ? 'line' : 'lines'} (L{base}–L{displayBase - 1})
        </div>
      )}
      <pre ref={preRef} className={preClass}>
        {hasLineGutter && (
          <span className="code-line-gutter" aria-hidden="true">
            {lines.map((_, idx) => {
              const lineNumber = lineNumbers[idx];
              return (
                <span
                  key={idx}
                  className={lineNumber !== null && highlighted.has(lineNumber) ? 'code-line-no code-line-no-match' : 'code-line-no'}
                >
                  {lineNumber === null ? '⋯' : lineNumber}
                </span>
              );
            })}
          </span>
        )}
        <code>
          {lines.map((line, idx) => {
            const lineNumber = lineNumbers[idx];
            const active = lineNumber !== null && highlighted.has(lineNumber);
            return (
              <span
                key={idx}
                className={active ? 'code-line code-line-match' : 'code-line'}
                data-line={lineNumber ?? undefined}
              >
                {highlightTokens(line)}
                {idx < lines.length - 1 ? '\n' : ''}
              </span>
            );
          })}
        </code>
      </pre>
      {win && win.omittedAfter > 0 && (
        <div className="code-omitted" aria-label={`${win.omittedAfter} more lines hidden`}>
          ⋯ {win.omittedAfter} more {win.omittedAfter === 1 ? 'line' : 'lines'} (L{win.endLine + 1}–L{base + win.totalLines - 1})
        </div>
      )}
    </div>
  );
}
