import type { MLChunk } from '../api/types';

export const EMBEDDING_INPUT_VERSION = 'input-v2';
export const MODEL_MAX_TOKENS = 512;
// MiniLM-L6-v2 was trained with max_seq_length=256 (positional embeddings support up to 512).
// Default strictly to 250 content tokens (+[CLS]/[SEP] <= 252) so nothing is silently truncated
// and WASM attention stays fast on CPU/mobile.
export const DEFAULT_TARGET_TOKENS = 250;
const MAX_SIG_CHARS = 160;
const MAX_DOC_CHARS = 200;
const MAX_SYMBOLS = 8;

const WORD_OR_PUNCT_RE = /[A-Za-z0-9_]+|[^\sA-Za-z0-9_]/g;
const CAMEL_SPLIT_RE = /([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])/g;
const HIGH_SIGNAL_LINE_RE =
  /\b(?:return|export|async|await|throw|if|else|switch|case|for|while|reduce|map|filter|sort|match|replace|parse|format|compute|calculate|validate|fetch|set|get|delete|append|push)\b|[=+\-*/%]|=>/;

export interface ChunkInputOptions {
  /** Maximum token budget including header and body (clamped to MODEL_MAX_TOKENS). */
  maxTokens?: number;
  /** Optional exact tokenizer counter supplied by the worker's loaded model. */
  countTokens?: (text: string) => number;
}

/**
 * Conservative WordPiece-style token estimator for JS/TS code.
 * Matches MiniLM code tokenization far better than `text.length / 4`, because
 * punctuation and camelCase/snake_case sub-words split into separate tokens.
 */
export function estimateCodeTokens(text: string): number {
  const matches = text.match(WORD_OR_PUNCT_RE);
  if (!matches) return 0;
  let total = 0;
  for (const tok of matches) {
    if (tok.length === 1) {
      total += 1;
      continue;
    }
    const split = tok
      .replace(CAMEL_SPLIT_RE, (_, a, b, c, d) => `${a ?? c} ${b ?? d}`)
      .split(/[_\s]+/)
      .filter(Boolean);
    for (const part of split) {
      // WordPiece splits longer identifiers (~6+ chars) into multiple sub-words.
      total += Math.max(1, Math.ceil(part.length / 6));
    }
  }
  return total;
}

/** Extract concise summary prose from a leading JSDoc block comment, if present. */
export function extractLeadingJsDoc(text: string): string {
  const match = text.match(/^\s*\/\*\*([\s\S]*?)\*\//);
  if (!match) return '';
  const summary: string[] = [];
  for (const raw of match[1].split(/\r?\n/)) {
    const line = raw.replace(/^\s*\*\s?/, '').trim();
    if (!line) {
      if (summary.length) break;
      continue;
    }
    if (line.startsWith('@')) {
      if (summary.length) break;
      continue;
    }
    summary.push(line);
  }
  return summary.join(' ').replace(/\s+/g, ' ').trim().slice(0, MAX_DOC_CHARS);
}

function stripLeadingComments(text: string): string {
  let out = text.replace(/^\s+/, '');
  while (out.startsWith('/*') || out.startsWith('//')) {
    if (out.startsWith('/*')) {
      const end = out.indexOf('*/');
      if (end < 0) break;
      out = out.slice(end + 2).replace(/^\s+/, '');
    } else {
      const nl = out.indexOf('\n');
      if (nl < 0) return '';
      out = out.slice(nl + 1).replace(/^\s+/, '');
    }
  }
  return out;
}

/** Extract a compact declaration signature and any inline body remainder after `{`. */
function extractSignatureWithSpan(chunk: MLChunk): { sig: string; linesConsumed: number; inlineRemainder: string } {
  if (chunk.kind === 'module') return { sig: '', linesConsumed: 0, inlineRemainder: '' };
  const code = stripLeadingComments(chunk.text);
  if (!code) return { sig: '', linesConsumed: 0, inlineRemainder: '' };
  const lines = code.split(/\r?\n/);
  const parts: string[] = [];
  let consumed = 0;
  for (const raw of lines.slice(0, 6)) {
    const line = raw.trim();
    if (!line) break;
    parts.push(line);
    consumed += 1;
    if (line.includes('{') || line.includes('=>') || line.endsWith(';')) break;
    if (parts.join(' ').length >= MAX_SIG_CHARS) break;
  }
  const joined = parts.join(' ').replace(/\s+/g, ' ').trim();
  const brace = joined.indexOf('{');
  let sig = joined;
  let inlineRemainder = '';
  if (brace > 0) {
    sig = joined.slice(0, brace).trim();
    inlineRemainder = joined.slice(brace + 1).trim();
  }
  if (sig.length > MAX_SIG_CHARS) sig = `${sig.slice(0, MAX_SIG_CHARS - 3).trimEnd()}...`;
  return { sig, linesConsumed: consumed, inlineRemainder };
}

/** Extract a compact declaration signature line without altering source text. */
export function extractSignature(chunk: MLChunk): string {
  return extractSignatureWithSpan(chunk).sig;
}

function cleanBodyLines(text: string, skipLeadingLines = 0, inlineRemainder = ''): string[] {
  const withoutHeaderDoc = stripLeadingComments(text);
  const lines = withoutHeaderDoc.split(/\r?\n/).slice(skipLeadingLines);
  const out: string[] = [];
  if (inlineRemainder) {
    out.push(inlineRemainder.length > 180 ? `${inlineRemainder.slice(0, 177)}...` : inlineRemainder);
  }
  for (const raw of lines) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    out.push(trimmed.length > 180 ? `${trimmed.slice(0, 177)}...` : trimmed);
  }
  return out;
}

function pickFromWindow(
  lines: string[],
  budgetTokens: number,
  counter: (s: string) => number,
  fromEnd: boolean,
): string[] {
  if (budgetTokens <= 0 || lines.length === 0) return [];
  const chosen: { idx: number; text: string }[] = [];
  let used = 0;

  if (fromEnd) {
    // Always preserve the ending lines so final return/calculation logic is never dropped.
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      const line = lines[i];
      const cost = counter(line) + 1;
      if (chosen.length > 0 && used + cost > budgetTokens) break;
      chosen.push({ idx: i, text: line });
      used += cost;
    }
    return chosen.reverse().map((x) => x.text);
  }

  // First keep high-signal lines within budget while preserving original source order.
  const ordered = lines.map((text, idx) => ({
    idx,
    text,
    priority: HIGH_SIGNAL_LINE_RE.test(text) ? 0 : 1,
  }));
  const picked = new Set<number>();
  for (const item of ordered) {
    if (item.priority !== 0) continue;
    const cost = counter(item.text) + 1;
    if (picked.size > 0 && used + cost > budgetTokens) continue;
    picked.add(item.idx);
    used += cost;
  }
  for (const item of ordered) {
    if (picked.has(item.idx)) continue;
    const cost = counter(item.text) + 1;
    if (picked.size > 0 && used + cost > budgetTokens) continue;
    picked.add(item.idx);
    used += cost;
  }
  return ordered.filter((x) => picked.has(x.idx)).map((x) => x.text);
}

/**
 * Select beginning, middle, and ending regions of long code bodies deterministically
 * so tail logic (e.g. final return expressions) is never silently discarded.
 */
function buildStructuredBody(
  bodyLines: string[],
  budgetTokens: number,
  counter: (s: string) => number,
): { head: string[]; mid: string[]; tail: string[]; truncated: boolean } {
  if (budgetTokens <= 0 || bodyLines.length === 0) {
    return { head: [], mid: [], tail: [], truncated: bodyLines.length > 0 };
  }
  const full = bodyLines.join('\n');
  if (counter(full) <= budgetTokens) {
    return { head: bodyLines, mid: [], tail: [], truncated: false };
  }
  const n = bodyLines.length;
  if (n <= 4) {
    return {
      head: pickFromWindow(bodyLines.slice(0, Math.ceil(n / 2)), Math.floor(budgetTokens * 0.5), counter, false),
      mid: [],
      tail: pickFromWindow(bodyLines.slice(Math.ceil(n / 2)), Math.floor(budgetTokens * 0.5), counter, true),
      truncated: true,
    };
  }
  const headEnd = Math.max(1, Math.floor(n * 0.35));
  const tailStart = Math.max(headEnd, Math.min(n - 1, Math.floor(n * 0.65)));
  const headBudget = Math.max(12, Math.floor(budgetTokens * 0.35));
  const midBudget = Math.max(0, Math.floor(budgetTokens * 0.25));
  const tailBudget = Math.max(16, budgetTokens - headBudget - midBudget);

  const head = pickFromWindow(bodyLines.slice(0, headEnd), headBudget, counter, false);
  const mid = midBudget >= 8 ? pickFromWindow(bodyLines.slice(headEnd, tailStart), midBudget, counter, false) : [];
  const tail = pickFromWindow(bodyLines.slice(tailStart), tailBudget, counter, true);
  return { head, mid, tail, truncated: true };
}

function assembleInput(headerLines: string[], body: { head: string[]; mid: string[]; tail: string[]; truncated: boolean }): string {
  const sections: string[] = [];
  if (body.head.length) sections.push(body.head.join('\n'));
  if (body.mid.length) sections.push(body.mid.join('\n'));
  if (body.tail.length) sections.push(body.tail.join('\n'));
  const bodyText = body.truncated && sections.length > 1
    ? sections.join('\n...\n')
    : sections.join('\n');
  return bodyText ? `${headerLines.join('\n')}\n${bodyText}` : headerLines.join('\n');
}

/**
 * Build deterministic, tokenizer-aware structured embedding text (`input-v2`).
 * Never mutates `chunk.text`, `start_line`, `end_line`, or citation metadata.
 */
export function chunkInput(chunk: MLChunk, options?: ChunkInputOptions): string {
  const maxTokens = Math.min(
    MODEL_MAX_TOKENS - 2,
    Math.max(64, Math.floor(options?.maxTokens ?? DEFAULT_TARGET_TOKENS)),
  );
  const counter = options?.countTokens ?? estimateCodeTokens;

  const symbol = chunk.name ? `${chunk.kind} ${chunk.name}` : chunk.kind;
  const headerLines: string[] = [
    `file: ${chunk.path}`,
    `symbol: ${symbol}`,
  ];
  const { sig, linesConsumed, inlineRemainder } = extractSignatureWithSpan(chunk);
  if (sig) headerLines.push(`signature: ${sig}`);

  const jsdoc = extractLeadingJsDoc(chunk.text);
  const dtsDoc = (chunk.embed_meta?.doc ?? '').trim().slice(0, MAX_DOC_CHARS);
  const docParts: string[] = [];
  if (jsdoc) docParts.push(jsdoc);
  if (dtsDoc && dtsDoc.toLowerCase() !== jsdoc.toLowerCase()) docParts.push(dtsDoc);
  if (docParts.length) {
    headerLines.push(`doc: ${docParts.join(' | ').slice(0, MAX_DOC_CHARS + 40)}`);
  }

  const calls = (chunk.embed_meta?.calls ?? []).filter(Boolean).slice(0, MAX_SYMBOLS);
  const imports = (chunk.embed_meta?.imports ?? []).filter(Boolean).slice(0, MAX_SYMBOLS);
  // Avoid repeating call/import symbol lists that already appear in the body text;
  // only surface symbols missing from the trimmed body or on empty-body chunks so
  // the 250-token budget stays focused on prose docs and actual implementation logic.
  const bodyTokenSet = new Set((chunk.text.slice(0, 1200).match(/[A-Za-z_$][A-Za-z0-9_$]*/g) ?? []));
  const novelCalls = calls.filter((name) => !bodyTokenSet.has(name.split('.').pop() ?? name));
  const novelImports = imports.filter((name) => !bodyTokenSet.has(name));
  if (novelCalls.length) headerLines.push(`calls: ${novelCalls.join(', ')}`);
  if (novelImports.length) headerLines.push(`imports: ${novelImports.join(', ')}`);

  const headerTokens = counter(headerLines.join('\n'));
  const bodyBudget = Math.max(0, maxTokens - headerTokens - 4);
  const bodyLines = cleanBodyLines(chunk.text, sig ? linesConsumed : 0, sig ? inlineRemainder : '');
  const body = buildStructuredBody(bodyLines, bodyBudget, counter);
  let output = assembleInput(headerLines, body);

  // Hard guard when an exact tokenizer is supplied: trim middle first, then head,
  // preserving header metadata and ending lines inside the model's real token limit.
  while (counter(output) > maxTokens) {
    if (body.mid.length > 0) {
      body.mid.pop();
      body.truncated = true;
    } else if (body.head.length > 1) {
      body.head.pop();
      body.truncated = true;
    } else if (body.tail.length > 1) {
      body.tail.shift();
      body.truncated = true;
    } else if (headerLines.length > 2) {
      headerLines.pop();
    } else {
      output = output.slice(0, Math.max(16, Math.floor(output.length * 0.85)));
      if (output.length <= 16) break;
      continue;
    }
    output = assembleInput(headerLines, body);
  }
  return output;
}

export interface PreparedInput { key: string; input: string; estimatedTokens: number; indices: number[] }

/** Bound attention workspace as well as batch size; never shorten an input. */
export function takeBatch(order: PreparedInput[], start: number, gpu: boolean): PreparedInput[] {
  const maxBatch = gpu ? 16 : 4;
  const budget = (gpu ? 16 : 4) * 512 * 512;
  let end = start + 1;
  while (end < order.length && end - start < maxBatch) {
    const length = order[end].estimatedTokens;
    if ((end - start + 1) * length * length > budget) break;
    end += 1;
  }
  return order.slice(start, end);
}

export function validVector(value: unknown): value is Float32Array {
  return value instanceof Float32Array && value.length === 384 && value.every(Number.isFinite);
}

export async function inputDigest(input: string): Promise<string> {
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(input));
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('');
}
