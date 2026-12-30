/** Pure formatting and safe inline citation/Markdown parsing helpers (zero HTML injection). */
import type { AnswerCitation, ProviderAvailabilityState, RetrievalMode } from '../../api/types';

export const STATE_LABEL: Record<ProviderAvailabilityState, string> = {
  available: 'Available',
  configured: 'Configured (unverified)',
  not_configured: 'Not configured',
  unavailable: 'Unavailable',
  local_only: 'Local setup required',
};

export const RETRIEVAL_LABEL: Record<RetrievalMode, string> = {
  lexical: 'Keyword search (FTS5 · BM25)',
  lexical_graph: 'GraphRAG (keyword + dependencies)',
  browser_hybrid_graph: 'Browser hybrid + GraphRAG',
  hybrid: 'Semantic hybrid search',
  graph: 'Semantic GraphRAG',
  semantic_fusion: 'Semantic + keyword search',
};

export const REASON_LABEL: Record<string, string> = {
  lexical_match: 'Keyword match',
  hybrid_seed: 'Direct match',
  graph_context: 'Connected via imports',
  graph_caller: 'Calls this code',
  graph_callee: 'Called by this code',
  graph_dependency: 'Dependency',
  graph_dependent: 'Dependent',
  graph_test: 'Related test',
  graph_declaration: 'Type declaration',
};

export const ABSTENTION_LABEL: Record<string, string> = {
  no_evidence: 'No matching source code was found in the current index.',
  low_relevance: 'Retrieved matches were not strong enough to support an answer.',
  weak_evidence: 'The matching code may be related but is not enough to support an answer, so nothing was sent to an AI provider.',
  model_abstained: 'The AI model reported that the shared code excerpts do not answer this question.',
  invalid_citations: 'The AI response did not include verifiable citations to the shared excerpts, so it was not shown as verified.',
};

export const CONFIDENCE_LABEL = {
  strong: { title: 'Strong evidence', chip: 'chat-confidence-strong',
    help: 'The server found code that matches your question in both meaning and wording. This rates the code found, not whether an AI answer will be correct, so check the sources.' },
  weak: { title: 'Weak evidence', chip: 'chat-confidence-weak',
    help: 'The server found code that may be related, but not enough to support an answer.' },
  none: { title: 'No evidence', chip: 'chat-confidence-none',
    help: 'The server found no code that it could connect to your question.' },
} as const;

export const SEMANTIC_FALLBACK_LABEL: Record<string, string> = {
  snapshot_mismatch: 'The code index changed after semantic search was loaded, so keyword search was used. Reload semantic search to use it again.',
  no_valid_candidates: 'Semantic search returned nothing usable for this repository, so keyword search was used.',
};

export const ERROR_CODE_FRIENDLY: Record<string, string> = {
  rate_limited: 'The AI provider is temporarily rate-limiting requests. Wait a moment before trying again.',
  auth_error: 'The AI provider rejected server credentials. Check server configuration or choose another provider.',
  timeout: 'The request timed out before the AI provider responded. Try again with a shorter question.',
  provider_unavailable: 'The AI provider returned a gateway error and may or may not have processed this request. Check before retrying to avoid duplicate charges.',
  quota_exceeded: 'Daily usage limit reached for this session or server. Keyword search remains available.',
  context_too_large: 'The selected code excerpts exceeded the provider context limit. Try a narrower question.',
  invalid_response: 'The AI provider returned an unexpected or oversized response.',
  cancelled: 'Request cancelled.',
  retrieval_error: 'Could not read the repository index. Try refreshing the index and retrying.',
};

export function formatLineRanges(start: number, end: number, ranges?: [number, number][]): string {
  if (ranges && ranges.length > 1) {
    return ranges.map(([s, e]) => (s === e ? `L${s}` : `L${s}-L${e}`)).join(', ');
  }
  return start === end ? `L${start}` : `L${start}-L${end}`;
}

export function compactCitationLabel(citation: AnswerCitation): string {
  const base = citation.path.split('/').pop() || citation.path;
  if (citation.excerpt_ranges && citation.excerpt_ranges.length > 1) {
    return `${citation.id} ${base} · ${citation.excerpt_ranges.length} spans`;
  }
  const range = citation.start_line === citation.end_line
    ? `L${citation.start_line}`
    : `L${citation.start_line}-${citation.end_line}`;
  return `${citation.id} ${base}:${range}`;
}

export function friendlyReason(reason: string): string {
  return REASON_LABEL[reason] ?? reason.replace(/_/g, ' ');
}

export function friendlyProviderError(errorCode?: string | null, fallback?: string | null): string {
  if (errorCode && ERROR_CODE_FRIENDLY[errorCode]) {
    return ERROR_CODE_FRIENDLY[errorCode];
  }
  return fallback || 'The AI provider could not complete this request.';
}

export function uniqueCitations(citations: AnswerCitation[]) {
  const unique = new Map<string, AnswerCitation>();
  for (const item of citations) {
    const key = `${item.path}\0${item.start_line}\0${item.end_line}`;
    if (!unique.has(key)) unique.set(key, item);
  }
  return [...unique.values()];
}

export function buildCitationLookup(citations: AnswerCitation[]): Map<string, AnswerCitation> {
  const map = new Map<string, AnswerCitation>();
  for (const item of citations) {
    const exactKey = `${item.path}:${formatLineRanges(item.start_line, item.end_line, item.excerpt_ranges)}`;
    map.set(exactKey, item);
    const spanKey = item.start_line === item.end_line
      ? `${item.path}:L${item.start_line}`
      : `${item.path}:L${item.start_line}-L${item.end_line}`;
    if (!map.has(spanKey)) map.set(spanKey, item);
    map.set(item.id, item);
  }
  return map;
}

export type InlineSegment =
  | { kind: 'text'; value: string }
  | { kind: 'bold'; value: string }
  | { kind: 'code'; value: string }
  | { kind: 'citation'; raw: string; citation: AnswerCitation };

const INLINE_TOKEN_RE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[(?:\\.|[^\]\\\n])+:L[0-9]+(?:[-,\s]+L?[0-9]+)*\]|\[E[1-9][0-9]*\])/g;

/** Safely tokenize one line of assistant prose into pure React segments (never HTML). */
export function parseInlineSegments(
  line: string,
  citationLookup: Map<string, AnswerCitation>,
): InlineSegment[] {
  const segments: InlineSegment[] = [];
  let lastIndex = 0;
  INLINE_TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = INLINE_TOKEN_RE.exec(line)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ kind: 'text', value: line.slice(lastIndex, match.index) });
    }
    const token = match[0];
    if (token.startsWith('`') && token.endsWith('`')) {
      segments.push({ kind: 'code', value: token.slice(1, -1) });
    } else if (token.startsWith('**') && token.endsWith('**')) {
      segments.push({ kind: 'bold', value: token.slice(2, -2) });
    } else if (token.startsWith('[') && token.endsWith(']')) {
      const inner = token.slice(1, -1).replace(/\\([\]\\])/g, '$1');
      const found = citationLookup.get(inner);
      if (found) {
        segments.push({ kind: 'citation', raw: token, citation: found });
      } else {
        segments.push({ kind: 'text', value: token });
      }
    } else {
      segments.push({ kind: 'text', value: token });
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < line.length) {
    segments.push({ kind: 'text', value: line.slice(lastIndex) });
  }
  const merged: InlineSegment[] = [];
  for (const seg of segments) {
    const prev = merged[merged.length - 1];
    if (seg.kind === 'text' && prev?.kind === 'text') {
      prev.value += seg.value;
    } else {
      merged.push(seg);
    }
  }
  return merged;
}

export type BlockNode =
  | { kind: 'paragraph'; lines: string[] }
  | { kind: 'heading'; text: string }
  | { kind: 'list'; items: string[]; ordered?: true; start?: number }
  | { kind: 'codeblock'; lang: string; code: string };

/** Safely parse assistant prose into paragraphs, bullet lists, and fenced code blocks. */
export function parseMarkdownBlocks(text: string): BlockNode[] {
  const lines = text.split(/\r?\n/);
  const blocks: BlockNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^```([A-Za-z0-9_+-]*)\s*$/);
    if (fence) {
      const lang = fence[1] || '';
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push({ kind: 'codeblock', lang, code: codeLines.join('\n') });
      continue;
    }
    if (!line.trim()) {
      i += 1;
      continue;
    }
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (heading) {
      blocks.push({ kind: 'heading', text: heading[1] });
      i += 1;
      continue;
    }
    const number = line.match(/^\s*(\d+)\.\s+/);
    if (number || /^\s*[-*•]\s+/.test(line)) {
      const marker = number ? /^\s*\d+\.\s+/ : /^\s*[-*•]\s+/;
      const items: string[] = [];
      while (i < lines.length && marker.test(lines[i])) {
        items.push(lines[i].replace(marker, ''));
        i += 1;
      }
      blocks.push(number ? { kind: 'list', items, ordered: true, start: Number(number[1]) } : { kind: 'list', items });
      continue;
    }
    const paraLines: string[] = [];
    while (i < lines.length && lines[i].trim() && !lines[i].startsWith('```') && !/^#{1,6}\s/.test(lines[i]) && !/^\s*(?:[-*•]|\d+\.)\s+/.test(lines[i])) {
      paraLines.push(lines[i]);
      i += 1;
    }
    blocks.push({ kind: 'paragraph', lines: paraLines });
  }
  return blocks;
}

export const STARTER_QUESTIONS = [
  'Explain the main entry point and flow',
  'How are errors handled across modules?',
  'What are the core dependencies and helpers?',
] as const;
