/** Client-side hybrid RRF ranker combining browser semantic and backend FTS5 hits. */
import type { GraphRankContext, LexicalHit, MatchConfidence, MLChunk, MLSearchResult } from '../api/types';

export type { GraphRankContext };

const MAX_GRAPH_BOOST = 0.030;
const MAX_GRAPH_FANOUT = 5;

function mergeListMaps(a?: Record<string, string[]>, b?: Record<string, string[]>): Record<string, string[]> {
  if (!a && !b) return {};
  const out: Record<string, string[]> = {};
  for (const src of [a, b]) {
    if (!src) continue;
    for (const [key, vals] of Object.entries(src)) {
      const existing = out[key] ?? (out[key] = []);
      for (const v of vals) {
        if (!existing.includes(v)) existing.push(v);
      }
    }
  }
  return out;
}

/** Combine full-index graph summary with per-query graph context safely. */
export function mergeGraphContexts(a?: GraphRankContext | null, b?: GraphRankContext | null): GraphRankContext | undefined {
  if (!a && !b) return undefined;
  return {
    callersByChunk: mergeListMaps(a?.callersByChunk, b?.callersByChunk),
    calleesByChunk: mergeListMaps(a?.calleesByChunk, b?.calleesByChunk),
    testsByImpl: mergeListMaps(a?.testsByImpl, b?.testsByImpl),
    dtsByImpl: mergeListMaps(a?.dtsByImpl, b?.dtsByImpl),
    barrelsByTarget: mergeListMaps(a?.barrelsByTarget, b?.barrelsByTarget),
    fileInDegree: { ...(a?.fileInDegree ?? {}), ...(b?.fileInDegree ?? {}) },
    chunkInDegree: { ...(a?.chunkInDegree ?? {}), ...(b?.chunkInDegree ?? {}) },
  };
}

function hubDamp(degree: number): number {
  return 1 / Math.log2(2 + Math.max(0, degree));
}

function invertListMap(map?: Record<string, string[]>): Record<string, string[]> {
  const rev: Record<string, string[]> = {};
  if (!map) return rev;
  for (const [target, sources] of Object.entries(map)) {
    for (const src of sources) {
      const bucket = rev[src] ?? (rev[src] = []);
      if (!bucket.includes(target)) bucket.push(target);
    }
  }
  return rev;
}

export interface HybridHit {
  chunk: MLChunk;
  score: number;
  semanticScore: number | null;
  lexicalScore: number | null;
  semanticRank: number | null;
  lexicalRank: number | null;
  confidence: MatchConfidence;
  reasons: string[];
  matchedTerms: string[];
  matchedLines: number[];
  focusLine: number | null;
  graph_context: { imports: string[]; dependents: string[] };
}

export interface HybridSearchOutcome {
  hits: HybridHit[];
  bestMatch: HybridHit | null;
  related: HybridHit[];
  mode: 'hybrid' | 'semantic' | 'keyword';
  hasStrongMatch: boolean;
  message: string | null;
}

const TOKEN_RE = /\w+/g;
const CAMEL_RE = /([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])/g;
const STOP_WORDS = new Set([
  'a', 'about', 'an', 'and', 'app', 'application', 'are', 'as', 'at', 'be',
  'been', 'being', 'by', 'can', 'code', 'codebase', 'could', 'did', 'do',
  'does', 'done', 'file', 'files', 'find', 'for', 'from', 'get', 'got',
  'had', 'has', 'have', 'how', 'if', 'implemented', 'in', 'into', 'is', 'it',
  'its', 'make', 'makes', 'me', 'not', 'of', 'on', 'or', 'our', 'repo',
  'repository', 'should', 'show', 'so', 'tell', 'that', 'the', 'these', 'this',
  'those', 'to', 'up', 'us', 'used', 'using', 'was', 'we', 'were', 'what',
  'when', 'where', 'which', 'who', 'why', 'will', 'with', 'work', 'works',
  'would', 'you', 'your',
]);
const TEST_INTENT = new Set(['tests', 'testing', 'spec', 'specs', 'mock', 'mocks', 'fixture', 'fixtures', 'assert', 'vitest', 'pytest', 'jest']);
const TEST_VERB_RE = /\b(?:function|method|helper|matcher|to|can|will|should|would|does|did|do)\s+test\b|\btest\s+(?:whether|if|that|against)\b/i;
const SCRIPT_INTENT = new Set([
  'script', 'scripts', 'seed', 'seeding', 'migration', 'migrate',
  'cli', 'command', 'commands', 'argv', 'args', 'argument', 'arguments',
  'flag', 'flags', 'entrypoint',
]);
const CLASS_INTENT = new Set([
  'class', 'classes', 'constructor', 'hierarchy', 'extends',
  'implements', 'inheritance', 'properties', 'fields', 'overview',
]);
const TYPE_INTENT = new Set([
  'type', 'types', 'typing', 'typings', 'declaration', 'declarations',
  'dts', 'interface', 'interfaces', 'signature', 'signatures', 'overload',
]);
const FRAMEWORK_UI_INTENT = new Set([
  'react', 'hook', 'hooks', 'component', 'components', 'render', 'jsx', 'tsx',
  'page', 'modal', 'button', 'dialog', 'banner', 'header', 'footer', 'drawer', 'panel', 'card',
]);
const USAGE_INTENT_RE = /\b(where\s+(?:is|are)\b.{1,48}\b(?:used|called|referenced|invoked|imported)|who\s+calls|what\s+calls|which\s+(?:files?|components?|routes?|handlers?|endpoints?|functions?|modules?|pages?)\s+(?:call|use|invoke|import|reference)|callers?\s+of|usages?\s+of|references?\s+to|dependents?\s+of|invoked\s+by|called\s+by|api\s+route|endpoint|route\s+handler|http\s+handler)\b/i;
const GENERIC_HANDLER_NAMES = new Set([
  'get', 'post', 'put', 'patch', 'delete', 'head', 'options', 'handler', 'route', 'default', 'index', 'main', 'run',
]);
const RRF_K = 4;

function isUsageIntent(query: string): boolean {
  return USAGE_INTENT_RE.test(query);
}

function isRouteFile(path: string): boolean {
  const low = path.toLowerCase();
  return low.includes('/api/') || low.startsWith('api/') || low.endsWith('/route.ts') || low.endsWith('/route.js') || low.includes('/routes/');
}

function chunkInvokesSymbol(callerText: string, symbolName: string | null): boolean {
  if (!symbolName || symbolName.length < 5) return false;
  const low = symbolName.toLowerCase();
  if (GENERIC_HANDLER_NAMES.has(low)) return false;
  const escaped = symbolName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`\\b${escaped}\\s*\\(`).test(callerText);
}

function stem(word: string): string {
  if (word.length <= 3) return word;
  if (word.endsWith('ies') && word.length > 4) return `${word.slice(0, -3)}y`;
  if (word.endsWith('izer') && word.length > 5) return word.slice(0, -2);
  if (word.endsWith('ator') && word.length > 5) return word.slice(0, -2);
  if (word.endsWith('ing') && word.length > 5) return word.slice(0, -3);
  if (word.endsWith('ed') && word.length > 4) {
    const s = word.slice(0, -2);
    if (s.length > 3 && s[s.length - 1] === s[s.length - 2]) return s.slice(0, -1);
    return s;
  }
  if (word.endsWith('es') && word.length > 4 && 'sxzho'.includes(word[word.length - 3])) return word.slice(0, -2);
  let out = word;
  if (out.endsWith('s') && !out.endsWith('ss') && out.length > 3) out = out.slice(0, -1);
  if (out.endsWith('e') && out.length > 4) return out.slice(0, -1);
  return out;
}

function splitIdentifier(token: string): string[] {
  const spaced = token.replace(CAMEL_RE, (_, a?: string, b?: string, c?: string, d?: string) => `${a || c} ${b || d}`);
  return spaced.replace(/_/g, ' ').split(/\s+/).map((p) => p.toLowerCase()).filter(Boolean);
}

function buildConceptGroups(query: string): { groups: Set<string>[]; labels: string[]; exactIdents: string[]; rawWords: Set<string> } {
  const tokens = query.match(TOKEN_RE) ?? [];
  const rawWords = new Set(tokens.map((t) => t.toLowerCase()));
  const seen = new Set<string>();
  const groups: Set<string>[] = [];
  const labels: string[] = [];
  const exactIdents: string[] = [];

  for (const raw of tokens) {
    const low = raw.toLowerCase();
    if (low.length < 2 || STOP_WORDS.has(low) || seen.has(low)) continue;
    seen.add(low);
    const variants = new Set<string>([low, stem(low)]);
    for (const part of splitIdentifier(raw)) {
      if (part.length >= 2 && !STOP_WORDS.has(part)) {
        variants.add(part);
        variants.add(stem(part));
      }
    }
    groups.push(variants);
    labels.push(low);
    if ((raw.includes('_') || /[a-z0-9][A-Z]/.test(raw)) && raw.length >= 4) {
      exactIdents.push(low);
    }
  }
  return { groups, labels, exactIdents, rawWords };
}

function textTokens(text: string): Set<string> {
  const out = new Set<string>();
  for (const raw of text.match(TOKEN_RE) ?? []) {
    const low = raw.toLowerCase();
    out.add(low);
    out.add(stem(low));
    for (const part of splitIdentifier(raw)) {
      out.add(part);
      out.add(stem(part));
    }
  }
  return out;
}

const COMMENT_LINE_RE = /^\s*(\/\/|\/\*|\*|\*\/)/;
const IMPORT_LINE_RE = /^\s*(import\b|export\s+type\b|type\s+\w+\s*=)/;
const LOGIC_LINE_RE = /\b(return|const|let|var|await|if|else|for|while|switch|new)\b|[+\-*/%]|\.\w+\(/;
const THROW_OR_ERR_RE = /\bthrow\s+new\b|\bnew\s+\w*Error\s*\(|\bconsole\.error\s*\(/;
const DECL_LHS_RE = /^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=/;
const PROP_LHS_RE = /^\s*[A-Za-z_$][\w$.]*\.([A-Za-z_$][\w$]*)\s*=/;
const ARITH_RE = /\bMath\.\w+|\.reduce\s*\(|\.toFixed\s*\(|[+\-*/%]\s*[\w(]/;
const RETURN_RE = /^\s*return\b/;
const TRIVIAL_RETURN_RE = /^\s*return\s*(?:''|""|``|null|undefined|false|0|\[\]|\{\})?\s*(?:as\s+[\w.<>[\]|&\s]+)?;\s*$/;
const TYPE_ASSERTION_RE = /\bas\s+(?:unknown\s+as\s+)?[A-Z_][\w$.<>[\]|&\s,]*(?=[;,)\]}\n]|$)/g;
const GENERIC_TYPE_ARGS_RE = /\b([A-Z_][\w$]*)<[^<>()\n;]+>/g;
const RETURN_TYPE_ANNOT_RE = /(\))\s*:\s*[A-Z_][\w$.<>[\]|&\s,]*(?=\s*(?:\{|=>|$))/g;

function stripTypeNoise(line: string): string {
  // Strip TypeScript type-level noise (`as RendererOutput`, `_Parser<A, B>`, `): ReturnType {`)
  // without touching lowercase HTML/JSX tags like `'<pre><code>'`.
  return line
    .replace(TYPE_ASSERTION_RE, '')
    .replace(GENERIC_TYPE_ARGS_RE, '$1')
    .replace(RETURN_TYPE_ANNOT_RE, '$1');
}
const ERROR_INTENT = new Set([
  'error', 'errors', 'throw', 'thrown', 'exception', 'invalid', 'validate',
  'validation', 'reject', 'rejected', 'fail', 'failed', 'failure', 'mismatch',
]);
const CALC_INTENT = new Set([
  'calculate', 'calculated', 'calculation', 'compute', 'computed', 'total',
  'totals', 'sum', 'amount', 'price', 'discount', 'refund', 'stock', 'count',
  'score', 'rate', 'fee', 'margin', 'cost',
]);

export interface LineRelevance {
  lines: number[];
  focusLine: number | null;
  bestScore: number;
}

/**
 * Score individual source lines by general query-aware relevance:
 * - prefers direct variable/return expressions and multi-concept implementation lines
 * - distinguishes top-level result bindings from intermediate property assignments
 * - credits continuation lines of multi-line assignments (e.g. `const x = Math.max(\n  a - b\n)`)
 * - deprioritizes unrelated throws, error messages, and comments unless query asks for them
 */
export function rankMatchingLines(chunk: MLChunk, query: string, maxLines = 8): LineRelevance {
  const { groups, exactIdents, rawWords } = buildConceptGroups(query);
  if (groups.length === 0) return { lines: [], focusLine: null, bestScore: 0 };
  const wantsError = [...rawWords].some((w) => ERROR_INTENT.has(w));
  const wantsCalc = [...rawWords].some((w) => CALC_INTENT.has(w));
  const lines = chunk.text.split(/\r?\n/);

  // Prefer runtime tokens first; fall back to raw lines if query only matches type annotations.
  const runtimeResult = scoreChunkLines(chunk, lines, groups, exactIdents, wantsError, wantsCalc, true, maxLines);
  if (runtimeResult.lines.length > 0) return runtimeResult;
  return scoreChunkLines(chunk, lines, groups, exactIdents, wantsError, wantsCalc, false, maxLines);
}

function scoreChunkLines(
  chunk: MLChunk,
  lines: string[],
  groups: Set<string>[],
  exactIdents: string[],
  wantsError: boolean,
  wantsCalc: boolean,
  stripTypes: boolean,
  maxLines: number,
): LineRelevance {
  const totalLines = lines.length;
  const effectiveLines = stripTypes ? lines.map((line) => stripTypeNoise(line)) : lines;
  const lineTokenSets = effectiveLines.map((line) => textTokens(line));
  const lineConcepts = lines.map((_, idx) => {
    const toks = lineTokenSets[idx];
    let count = 0;
    for (const group of groups) {
      if ([...group].some((t) => toks.has(t))) count += 1;
    }
    return count;
  });

  const scored: Array<{ line: number; score: number; isComment: boolean; idx: number }> = [];
  for (let i = 0; i < totalLines; i += 1) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed === '{' || trimmed === '}' || trimmed === '});' || trimmed === ');') continue;
    const conceptHits = lineConcepts[i];
    const isComment = COMMENT_LINE_RE.test(rawLine);
    const isImport = IMPORT_LINE_RE.test(rawLine);
    const isThrowOrErr = THROW_OR_ERR_RE.test(rawLine);
    const isTrivialReturn = TRIVIAL_RETURN_RE.test(rawLine);
    const declMatch = DECL_LHS_RE.exec(rawLine);
    const propMatch = PROP_LHS_RE.exec(rawLine);
    const isReturn = RETURN_RE.test(rawLine);

    // Check continuation window for multi-line declarations like `const total = Math.max(\n  ...\n)`.
    let statementConcepts = conceptHits;
    let continuationArith = false;
    let continuationEnd = i;
    if (declMatch && /[([{=,]\s*$/.test(trimmed)) {
      const union = new Set<number>();
      for (let j = i; j < Math.min(totalLines, i + 4); j += 1) {
        const subToks = lineTokenSets[j];
        if (j > i && ARITH_RE.test(lines[j])) continuationArith = true;
        groups.forEach((group, gIdx) => {
          if ([...group].some((t) => subToks.has(t))) union.add(gIdx);
        });
        continuationEnd = j;
        if (lines[j].includes(';')) break;
      }
      statementConcepts = Math.max(conceptHits, union.size);
    }

    if (statementConcepts === 0 && !(wantsError && isThrowOrErr)) continue;

    // Count how many query concepts match the LHS binding name itself.
    let lhsHits = 0;
    const lhsIdent = declMatch?.[1] ?? propMatch?.[1] ?? null;
    if (lhsIdent) {
      const lhsToks = textTokens(lhsIdent);
      for (const group of groups) {
        if ([...group].some((t) => lhsToks.has(t))) lhsHits += 1;
      }
    }

    const lower = effectiveLines[i].toLowerCase();
    const exactHits = exactIdents.filter((ident) => lower.includes(ident)).length;
    const hasLogic = LOGIC_LINE_RE.test(rawLine);
    const hasArith = ARITH_RE.test(rawLine) || continuationArith;
    const isTopDecl = Boolean(declMatch);

    let score =
      statementConcepts * 3.0 +
      exactHits * 4.0 +
      lhsHits * 3.5 +
      (isTopDecl && lhsHits > 0 ? 2.5 : 0) +
      (hasLogic ? 1.5 : 0) +
      (isReturn && conceptHits > 0 && !isTrivialReturn ? 2.0 : 0) +
      (wantsCalc && hasArith && !isThrowOrErr ? 2.2 : 0) +
      (wantsCalc && !isComment && !isThrowOrErr ? 0.35 * (i / Math.max(1, totalLines - 1)) : 0);

    if (isComment) score -= 3.5;
    if (isImport) score -= 2.0;
    if (isTrivialReturn) score -= 3.0;
    if (wantsError) {
      if (isThrowOrErr) score += 3.5;
    } else if (isThrowOrErr) {
      score -= 6.5;
    } else if (/\bError\b|\bInvalid\b|\bToast\b/.test(rawLine) && /['"`]/.test(rawLine)) {
      score -= 2.5;
    }

    scored.push({ line: chunk.start_line + i, score, isComment, idx: i });
    // If a high-value multi-line declaration spans continuation lines, also credit them lightly.
    if (isTopDecl && lhsHits > 0 && continuationEnd > i && !isThrowOrErr && !isComment) {
      for (let j = i + 1; j <= continuationEnd; j += 1) {
        if (lines[j].trim()) {
          scored.push({ line: chunk.start_line + j, score: score - 0.1, isComment: false, idx: j });
        }
      }
    }
  }

  if (scored.length === 0) return { lines: [], focusLine: null, bestScore: 0 };
  const nonComments = scored.filter((item) => !item.isComment);
  const positive = nonComments.filter((item) => item.score > 0);
  const pool = positive.length > 0 ? positive : nonComments.length > 0 ? nonComments : scored;
  // Deduplicate by line keeping highest score per line.
  const bestByLine = new Map<number, number>();
  for (const item of pool) {
    const prev = bestByLine.get(item.line);
    if (prev === undefined || item.score > prev) bestByLine.set(item.line, item.score);
  }
  const rankedLines = [...bestByLine.entries()]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const focusLine = rankedLines[0][0];
  const bestScore = rankedLines[0][1];
  const linesOut = rankedLines
    .slice(0, maxLines)
    .map(([ln]) => ln)
    .sort((a, b) => a - b);
  return { lines: linesOut, focusLine, bestScore };
}

export function findMatchingLines(chunk: MLChunk, query: string, maxLines = 8): number[] {
  return rankMatchingLines(chunk, query, maxLines).lines;
}

function hasTestIntent(query: string, rawWords: Set<string>): boolean {
  if ([...rawWords].some((w) => TEST_INTENT.has(w))) return true;
  if (!rawWords.has('test')) return false;
  return !TEST_VERB_RE.test(query);
}

function isTypeOnlyPath(path: string): boolean {
  const low = path.toLowerCase();
  const base = low.slice(low.lastIndexOf('/') + 1);
  return (
    low.endsWith('.d.ts') ||
    low.endsWith('.d.mts') ||
    low.endsWith('.d.cts') ||
    base === 'types.ts' ||
    base === 'types.tsx' ||
    base === 'interfaces.ts'
  );
}

function roleMultiplier(query: string, path: string, rawWords: Set<string>, text = '', name: string | null = null, usageIntent = false): number {
  const low = path.toLowerCase();
  const wantsTest = hasTestIntent(query, rawWords);
  const wantsScript = [...rawWords].some((w) => SCRIPT_INTENT.has(w));
  const wantsUi = [...rawWords].some((w) => FRAMEWORK_UI_INTENT.has(w));
  const isTest =
    low.includes('.test.') ||
    low.includes('.spec.') ||
    low.startsWith('test/') ||
    low.startsWith('tests/') ||
    low.startsWith('__tests__/') ||
    low.includes('/test/') ||
    low.includes('/tests/') ||
    low.includes('/__tests__/');
  if (isTest && !wantsTest) return 0.60;
  if (isTypeOnlyPath(path) && ![...rawWords].some((w) => TYPE_INTENT.has(w))) return 0.55;
  const isCli = low.startsWith('bin/') || low.includes('/bin/');
  const isScript = isCli || low.startsWith('scripts/') || low.includes('/seed-') || low.startsWith('seed-');
  if (isScript) {
    if (wantsScript) return isCli ? 1.12 : 1.0;
    return 0.66;
  }
  // When asking *how* something works (not where it is used/called or which endpoint handles it),
  // lightly damp generic HTTP route adapter symbols so core implementations remain competitive.
  if (!usageIntent && name && isRouteFile(path) && GENERIC_HANDLER_NAMES.has(name.toLowerCase())) {
    return 0.84;
  }
  // Gently damp thin framework hook wrappers when the query is about core non-UI logic.
  if (
    !wantsUi &&
    !usageIntent &&
    text.length > 0 &&
    text.length < 700 &&
    /\bReact\.use\w+|\buseSyncExternalStore\b/.test(text) &&
    !/\b(forEach|for\s*\(|while\s*\(|\.add\(|\.delete\(|\.set\(|\.emit\(|Object\.assign)\b/.test(text)
  ) {
    return 0.85;
  }
  if (!wantsUi && !usageIntent && (low.includes('/lib/') || low.startsWith('lib/') || low.includes('/graph/') || low.includes('/ml/') || low.includes('/rag/'))) {
    return 1.14;
  }
  return 1.0;
}

/**
 * When the user asks how something works (not where a function is used/called),
 * promote a relevant callee implementation directly ahead of a caller that invokes it.
 * Prefers verified SQLite v3 ``chunk_calls`` edges with hub damping when available.
 */
function promoteCalleesOverCallers(
  list: RankedMeta[],
  usageIntent: boolean,
  graphContext?: GraphRankContext,
): RankedMeta[] {
  if (usageIntent || list.length < 2) return list;
  const calleesMap = graphContext?.calleesByChunk;
  const hasVerifiedCalls = Boolean(calleesMap && Object.keys(calleesMap).length > 0);
  const chunkInDeg = graphContext?.chunkInDegree ?? {};
  const order = [...list];
  const moved = new Set<string>();
  for (let i = 0; i < Math.min(order.length, 6); i += 1) {
    const caller = order[i];
    const callerNameLow = (caller.chunk.name ?? '').toLowerCase();
    const callerIsGenericRoute = isRouteFile(caller.chunk.path) && GENERIC_HANDLER_NAMES.has(callerNameLow);
    const callerCalleeList = hasVerifiedCalls ? calleesMap?.[caller.chunk.id] : undefined;
    const verifiedCallees = callerCalleeList ? new Set(callerCalleeList) : null;
    let bestIdx = -1;
    let bestKey = -1;
    for (let j = i + 1; j < Math.min(order.length, 20); j += 1) {
      const callee = order[j];
      if (moved.has(callee.chunk.id)) continue;
      if (callee.chunk.id === caller.chunk.id || isParentClassOf(caller.chunk, callee.chunk)) continue;
      const callsVerified = verifiedCallees ? verifiedCallees.has(callee.chunk.id) : false;
      const callsRegex = !verifiedCallees && chunkInvokesSymbol(caller.chunk.text, callee.chunk.name);
      if (!callsVerified && !callsRegex) continue;
      // Avoid letting ubiquitous utility hubs (very high in-degree) hijack real callers.
      const inDeg = chunkInDeg[callee.chunk.id] ?? 0;
      const damp = hubDamp(inDeg);
      if (callsVerified && inDeg >= 10 && callee.nameHits === 0 && !callerIsGenericRoute) continue;
      if (callee.coverage < caller.coverage - 0.15) continue;
      if (callee.score < caller.score * 0.50) continue;
      const semAdvantage = (callee.semanticScore ?? 0) - (caller.semanticScore ?? 0);
      const qualifies =
        callerIsGenericRoute ||
        callee.nameHits > caller.nameHits ||
        semAdvantage >= 0.05 ||
        (callee.lexicalRank === 1 && caller.lexicalRank !== 1 && callee.coverage >= caller.coverage - 0.10);
      if (!qualifies) continue;
      const key =
        (callee.nameHits > caller.nameHits ? 4 : 0) +
        (callee.lexicalRank === 1 ? 2 : 0) +
        (semAdvantage >= 0.05 ? 2 : 0) +
        (callsVerified ? 0.5 * damp : 0) +
        callee.coverage * 2 +
        callee.score;
      if (key > bestKey) {
        bestKey = key;
        bestIdx = j;
      }
    }
    if (bestIdx > i) {
      const [callee] = order.splice(bestIdx, 1);
      if (verifiedCallees?.has(callee.chunk.id) && !callee.reasons.some((r) => r.includes('verified call'))) {
        callee.reasons = [...callee.reasons, 'Linked implementation via verified call graph'];
      }
      order.splice(i, 0, callee);
      moved.add(callee.chunk.id);
    }
  }
  return order;
}

type RankedMeta = HybridHit & { nameHits: number; exactHits: number; coverage: number; roleMult: number };

function isParentClassOf(parent: MLChunk, child: MLChunk): boolean {
  return (
    parent.kind === 'class' &&
    child.kind === 'method' &&
    parent.path === child.path &&
    child.start_line >= parent.start_line - 1 &&
    child.start_line <= parent.end_line &&
    child.end_line >= parent.start_line
  );
}

/** Promote a competitive method chunk directly ahead of its enclosing parent class slice. */
function promoteMethodsOverParentClasses(list: RankedMeta[], rawWords: Set<string>): RankedMeta[] {
  if (list.length < 2 || [...rawWords].some((w) => CLASS_INTENT.has(w))) return list;
  const order = [...list];
  const moved = new Set<string>();
  for (let i = 0; i < order.length; i += 1) {
    const parent = order[i];
    if (parent.chunk.kind !== 'class') continue;
    let bestIdx = -1;
    let bestKey = -1;
    for (let j = i + 1; j < Math.min(order.length, i + 12); j += 1) {
      const cand = order[j];
      if (moved.has(cand.chunk.id) || !isParentClassOf(parent.chunk, cand.chunk)) continue;
      const holdsFocus = Boolean(
        parent.focusLine !== null &&
        parent.focusLine >= cand.chunk.start_line &&
        parent.focusLine <= cand.chunk.end_line,
      );
      if (cand.score >= parent.score * 0.72 && (cand.coverage >= parent.coverage - 0.25 || holdsFocus)) {
        const key = (holdsFocus ? 1 : 0) * 10 + cand.coverage * 4 + cand.score;
        if (key > bestKey) {
          bestKey = key;
          bestIdx = j;
        }
      }
    }
    if (bestIdx > i) {
      const [child] = order.splice(bestIdx, 1);
      order.splice(i, 0, child);
      moved.add(child.chunk.id);
    }
  }
  return order;
}

export function rankHybridResults(
  query: string,
  semanticHits: MLSearchResult['hits'],
  lexicalHits: LexicalHit[],
  limit = 10,
  graphContext?: GraphRankContext,
): HybridSearchOutcome {
  const { groups, labels, exactIdents, rawWords } = buildConceptGroups(query);
  const usageIntent = isUsageIntent(query);
  const wantsTest = hasTestIntent(query, rawWords);
  const wantsType = [...rawWords].some((w) => TYPE_INTENT.has(w));
  const mode: HybridSearchOutcome['mode'] =
    semanticHits.length > 0 && lexicalHits.length > 0 ? 'hybrid'
      : semanticHits.length > 0 ? 'semantic'
      : 'keyword';

  const byId = new Map<string, {
    chunk: MLChunk;
    semRank: number | null;
    semScore: number | null;
    lexRank: number | null;
    lexScore: number | null;
    lexConfidence: MatchConfidence | null;
    lexReasons: string[];
    lexTerms: string[];
    lexLines: number[];
    graph_context: { imports: string[]; dependents: string[] };
  }>();

  semanticHits.forEach((hit, idx) => {
    byId.set(hit.chunk.id, {
      chunk: hit.chunk,
      semRank: idx + 1,
      semScore: hit.score,
      lexRank: null,
      lexScore: null,
      lexConfidence: null,
      lexReasons: [],
      lexTerms: [],
      lexLines: [],
      graph_context: hit.graph_context ?? { imports: [], dependents: [] },
    });
  });

  lexicalHits.forEach((hit, idx) => {
    const existing = byId.get(hit.chunk.id);
    if (existing) {
      // Prefer the fuller chunk text if one transport capped it shorter.
      if (hit.chunk.text.length > existing.chunk.text.length) {
        existing.chunk = hit.chunk;
      }
      existing.lexRank = hit.lexical_rank ?? idx + 1;
      existing.lexScore = hit.lexical_score ?? hit.score;
      existing.lexConfidence = hit.confidence ?? null;
      existing.lexReasons = hit.match_reasons ?? [];
      existing.lexTerms = hit.matched_terms ?? [];
      existing.lexLines = hit.matched_lines ?? [];
    } else {
      byId.set(hit.chunk.id, {
        chunk: hit.chunk,
        semRank: null,
        semScore: null,
        lexRank: hit.lexical_rank ?? idx + 1,
        lexScore: hit.lexical_score ?? hit.score,
        lexConfidence: hit.confidence ?? null,
        lexReasons: hit.match_reasons ?? [],
        lexTerms: hit.matched_terms ?? [],
        lexLines: hit.matched_lines ?? [],
        graph_context: { imports: [], dependents: [] },
      });
    }
  });

  const ranked: RankedMeta[] = [];
  // Adaptive, distribution-based source weighting (no query-specific rules):
  // amplify a ranker when its top hit is decisive (sharp score & margin), and
  // preserve sharp keyword hits when semantic evidence is flat or weak.
  const semTop1 = semanticHits[0]?.score ?? 0;
  const semTop2 = semanticHits[1]?.score ?? semTop1;
  const semMargin = Math.max(0, semTop1 - semTop2);
  const semSharp = semTop1 >= 0.45 && semMargin >= 0.04;
  const semDecisive = semTop1 >= 0.50 || semMargin >= 0.08;
  const lexTop1 = lexicalHits[0] ? (lexicalHits[0].lexical_score ?? lexicalHits[0].score) : 0;
  const lexTop2 = lexicalHits[1] ? (lexicalHits[1].lexical_score ?? lexicalHits[1].score) : lexTop1;
  const lexRelMargin = lexTop1 > 0 ? Math.max(0, (lexTop1 - lexTop2) / lexTop1) : 0;

  let semWeight = 1.0;
  let lexWeight = 1.15;
  if (semanticHits.length > 0 && lexicalHits.length > 0) {
    if (semTop1 >= 0.48 && semMargin >= 0.04) {
      semWeight = 1.75;
    } else if (semDecisive) {
      semWeight = 1.55;
    } else if (semSharp) {
      semWeight = 1.3;
    } else if (semTop1 < 0.35 && semMargin < 0.03) {
      semWeight = 0.72;
    }
    if (lexRelMargin >= 0.25 && lexTop1 >= 15) {
      lexWeight = 1.45;
    } else if (lexRelMargin >= 0.12 && lexTop1 >= 18) {
      lexWeight = 1.28;
    }
  }

  const pathsWithDecls = new Set<string>();
  for (const entry of byId.values()) {
    if (entry.chunk.kind !== 'module') pathsWithDecls.add(entry.chunk.path);
  }

  for (const entry of byId.values()) {
    const { chunk } = entry;
    const nameToks = chunk.name ? textTokens(chunk.name) : new Set<string>();
    const pathToks = textTokens(chunk.path);
    const bodyToks = textTokens(chunk.text.slice(0, 4500));
    const allToks = new Set([...nameToks, ...pathToks, ...bodyToks]);

    const matchedLabels: string[] = [];
    let nameHits = 0;
    let pathHits = 0;
    for (let i = 0; i < groups.length; i += 1) {
      const group = groups[i];
      if ([...group].some((t) => allToks.has(t))) {
        matchedLabels.push(labels[i]);
        if ([...group].some((t) => nameToks.has(t))) nameHits += 1;
        if ([...group].some((t) => pathToks.has(t))) pathHits += 1;
      }
    }
    const lowerName = (chunk.name ?? '').toLowerCase();
    const lowerText = chunk.text.slice(0, 4500).toLowerCase();
    const exactHits = exactIdents.filter((ident) => lowerName.includes(ident) || lowerText.includes(ident)).length;

    const coverage = groups.length > 0 ? matchedLabels.length / groups.length : 0;
    // Confidence-aware lexical scaling: prevent weak tail keyword hits (rank >= 5, no symbol match)
    // from receiving a full flat RRF bonus that buries a decisive #1 semantic implementation.
    const lexQuality =
      entry.lexRank === null ? 0
      : entry.lexRank <= 2 ? 1.0
      : entry.lexConfidence === 'strong' ? 0.92
      : entry.lexConfidence === 'moderate' ? (entry.lexRank >= 5 && nameHits === 0 ? 0.55 : 0.78)
      : (entry.lexRank >= 5 && nameHits === 0 ? 0.35 : 0.55);
    const rrf =
      (entry.semRank !== null ? semWeight / (RRF_K + entry.semRank) : 0) +
      (entry.lexRank !== null ? (lexWeight * lexQuality) / (RRF_K + entry.lexRank) : 0);
    // Scale cosine bonus from measured similarity so a large semantic gap (e.g. +0.14)
    // outweighs flat or weak tail rank noise.
    const semCosBonus = entry.semScore !== null ? Math.max(0, entry.semScore - 0.30) * 0.32 : 0;
    const boostScale = 0.35 + 0.65 * coverage;
    const redundantModulePenalty =
      chunk.kind === 'module' && chunk.text.length > 1500 && (pathsWithDecls.has(chunk.path) || chunk.text.length > 2800)
        ? -0.022
        : 0;
    const containerClassPenalty =
      chunk.kind === 'class' && chunk.text.length > 1500
        ? -0.020
        : 0;
    const bonus =
      (0.036 * nameHits + 0.022 * pathHits) * boostScale +
      0.045 * exactHits +
      0.028 * coverage +
      semCosBonus +
      redundantModulePenalty +
      containerClassPenalty;

    const roleMult = roleMultiplier(query, chunk.path, rawWords, chunk.text, chunk.name, usageIntent);
    const score = Math.max(0, (rrf + bonus) * roleMult);

    // Calibrated confidence: only mark strong when evidence is decisive and role-appropriate
    // (damped tests/types/scripts never claim Best Match unless explicitly requested).
    let confidence: MatchConfidence = 'weak';
    const roleEligible = roleMult >= 0.85;
    const isHybridMode = semanticHits.length > 0 && lexicalHits.length > 0;
    const lexFloorMet =
      entry.lexScore === null ||
      entry.lexScore >= 14 ||
      (entry.semScore !== null && entry.semScore >= 0.48);
    const semStrongSingle =
      roleEligible &&
      entry.semRank === 1 && entry.semScore !== null &&
      ((entry.semScore >= 0.48 && coverage >= 0.50) || (entry.semScore >= 0.45 && semMargin >= 0.06 && coverage >= 0.40));
    const semMod = entry.semScore !== null && entry.semScore >= 0.32;
    const strongConsensus =
      roleEligible &&
      score >= 0.38 &&
      lexFloorMet &&
      entry.semRank !== null && entry.lexRank !== null &&
      entry.semRank <= 3 && entry.lexRank <= 3 &&
      (entry.semScore === null || entry.semScore >= 0.36) &&
      coverage >= 0.50 &&
      (
        (entry.semRank === 1 && entry.lexRank === 1) ||
        (entry.semScore !== null && entry.semScore >= 0.40) ||
        (entry.lexRank === 1 && lexRelMargin >= 0.12)
      );
    // In hybrid mode, a keyword-only hit absent from semantic top-20 (or contradicted by weak
    // semantic rank >= 4 / cosine < 0.35) needs decisive lexical dominance to earn Best Match.
    const semDisagrees =
      isHybridMode && (entry.semRank === null || (entry.semRank >= 4 && (entry.semScore ?? 0) < 0.35));
    const strongKeyword =
      roleEligible &&
      entry.lexRank === 1 && entry.lexConfidence === 'strong' &&
      (nameHits >= 1 || exactHits >= 1 || pathHits >= 1) &&
      (semDisagrees
        ? (lexRelMargin >= 0.22 && coverage >= 0.65 && (nameHits >= 1 || exactHits >= 1))
        : (coverage >= 0.55 && (lexRelMargin >= 0.12 || entry.semRank !== null)));
    if (strongConsensus || semStrongSingle || strongKeyword) {
      confidence = 'strong';
    } else if (
      entry.lexConfidence === 'strong' ||
      entry.lexConfidence === 'moderate' ||
      (entry.semRank !== null && entry.lexRank !== null && coverage >= 0.35) ||
      (coverage >= 0.40 && matchedLabels.length >= 2) ||
      (semMod && coverage >= 0.35) ||
      (groups.length === 1 && matchedLabels.length === 1)
    ) {
      confidence = 'moderate';
    }

    const reasons: string[] = [];
    if (entry.semRank !== null && entry.lexRank !== null) {
      reasons.push('Matched both semantic meaning and keyword index');
    } else if (entry.semRank !== null && entry.semScore !== null) {
      reasons.push(`Semantic rank #${entry.semRank} (cosine ${entry.semScore.toFixed(2)})`);
    }
    if (exactHits > 0) reasons.push('Exact identifier match');
    if (chunk.name && nameHits > 0) reasons.push(`Symbol name match: ${chunk.name}`);
    if (pathHits > 0) reasons.push(`File path matches query (${chunk.path})`);
    if (matchedLabels.length > 0 && groups.length > 0) {
      reasons.push(`Covers ${matchedLabels.length}/${groups.length} query concepts: ${matchedLabels.slice(0, 4).join(', ')}`);
    }
    if (reasons.length === 0 && entry.lexReasons.length > 0) {
      reasons.push(...entry.lexReasons.slice(0, 3));
    }

    const lineRel = rankMatchingLines(chunk, query);
    const matchedLines = lineRel.lines.length > 0 ? lineRel.lines : entry.lexLines;
    const focusLine = lineRel.focusLine ?? matchedLines[0] ?? null;
    ranked.push({
      chunk,
      score,
      semanticScore: entry.semScore,
      lexicalScore: entry.lexScore,
      semanticRank: entry.semRank,
      lexicalRank: entry.lexRank,
      confidence,
      reasons,
      matchedTerms: matchedLabels.length > 0 ? matchedLabels : entry.lexTerms,
      matchedLines,
      focusLine,
      graph_context: entry.graph_context,
      nameHits,
      exactHits,
      coverage,
      roleMult,
    });
  }

  ranked.sort((a, b) => b.score - a.score || a.chunk.id.localeCompare(b.chunk.id));

  // Bounded, cycle-safe, hub-damped graph-consensus adjustments over retrieved candidates ONLY.
  // Never double-counts input-v2 embedding metadata (no flat "has call" / "has doc" bonuses).
  const implByTest = invertListMap(graphContext?.testsByImpl);
  const implByDts = invertListMap(graphContext?.dtsByImpl);
  const targetByBarrel = invertListMap(graphContext?.barrelsByTarget);
  if (graphContext) {
    const fileInDeg = graphContext.fileInDegree ?? {};
    const chunkInDeg = graphContext.chunkInDegree ?? {};
    const boostByPath = new Map<string, { delta: number; reason: string }>();
    const boostByChunk = new Map<string, { delta: number; reason: string }>();
    const addPathBoost = (fp: string, delta: number, reason: string) => {
      const prev = boostByPath.get(fp);
      const next = Math.min(MAX_GRAPH_BOOST, (prev?.delta ?? 0) + delta);
      boostByPath.set(fp, { delta: next, reason: prev?.reason ?? reason });
    };
    const addChunkBoost = (cid: string, delta: number, reason: string) => {
      const prev = boostByChunk.get(cid);
      const next = Math.min(MAX_GRAPH_BOOST, (prev?.delta ?? 0) + delta);
      boostByChunk.set(cid, { delta: next, reason: prev?.reason ?? reason });
    };

    const visited = new Set<string>();
    for (const seed of ranked.slice(0, 6)) {
      if (visited.has(seed.chunk.path)) continue;
      visited.add(seed.chunk.path);

      // Test <-> implementation bridging (1-hop, hub-damped).
      if (!wantsTest) {
        for (const impl of (implByTest[seed.chunk.path] ?? []).slice(0, MAX_GRAPH_FANOUT)) {
          addPathBoost(impl, 0.022 * hubDamp(fileInDeg[impl] ?? 0), 'Linked implementation from matching test');
        }
      } else {
        for (const tst of (graphContext.testsByImpl?.[seed.chunk.path] ?? []).slice(0, MAX_GRAPH_FANOUT)) {
          addPathBoost(tst, 0.022 * hubDamp(fileInDeg[tst] ?? 0), 'Linked test for matching implementation');
        }
      }

      // Declaration (.d.ts) -> runtime implementation bridging when not asking for types.
      if (!wantsType) {
        for (const impl of (implByDts[seed.chunk.path] ?? []).slice(0, MAX_GRAPH_FANOUT)) {
          addPathBoost(impl, 0.024 * hubDamp(fileInDeg[impl] ?? 0), 'Runtime implementation linked from declaration');
        }
      }

      // Barrel re-export -> target implementation bridging (cycle-safe, 1-hop).
      if (!usageIntent) {
        for (const tgt of (targetByBarrel[seed.chunk.path] ?? []).slice(0, MAX_GRAPH_FANOUT)) {
          if (tgt !== seed.chunk.path) {
            addPathBoost(tgt, 0.020 * hubDamp(fileInDeg[tgt] ?? 0), 'Target implementation linked via re-export');
          }
        }
      }

      // Verified callee -> caller boost when user explicitly asks for usages/callers.
      if (usageIntent) {
        for (const callerId of (graphContext.callersByChunk?.[seed.chunk.id] ?? []).slice(0, MAX_GRAPH_FANOUT)) {
          addChunkBoost(callerId, 0.024 * hubDamp(chunkInDeg[seed.chunk.id] ?? 0), 'Verified caller of matching symbol');
        }
      }
    }

    if (boostByPath.size > 0 || boostByChunk.size > 0) {
      for (const hit of ranked) {
        // Relevance gate: never boost irrelevant candidates with zero query concept overlap.
        if (hit.coverage <= 0) continue;
        const pBoost = boostByPath.get(hit.chunk.path);
        const cBoost = boostByChunk.get(hit.chunk.id);
        const rawDelta = Math.min(MAX_GRAPH_BOOST, (pBoost?.delta ?? 0) + (cBoost?.delta ?? 0));
        if (rawDelta > 0) {
          const applied = rawDelta * (0.4 + 0.6 * hit.coverage) * hit.roleMult;
          hit.score += applied;
          const note = cBoost?.reason ?? pBoost?.reason;
          if (note && !hit.reasons.includes(note)) hit.reasons.push(note);
        }
      }
      ranked.sort((a, b) => b.score - a.score || a.chunk.id.localeCompare(b.chunk.id));
    }
  }

  // Keep only the highest-ranked slice per (path, name, kind) so split huge functions
  // never crowd out other relevant files.
  const dedupedRaw: RankedMeta[] = [];
  const seenSymbols = new Set<string>();
  for (const hit of ranked) {
    const key = `${hit.chunk.path}\0${hit.chunk.name ?? ''}\0${hit.chunk.kind}`;
    if (seenSymbols.has(key)) continue;
    seenSymbols.add(key);
    dedupedRaw.push(hit);
    if (dedupedRaw.length >= Math.max(limit, 20)) break;
  }
  const methodPromoted = promoteMethodsOverParentClasses(dedupedRaw, rawWords);
  const calleePromoted = promoteCalleesOverCallers(methodPromoted, usageIntent, graphContext);
  const deduped = calleePromoted.slice(0, limit);
  const topMeta = deduped[0] ?? null;
  // Compare #1 against the first distinct sibling that is neither its parent class,
  // caller, test, declaration stub, nor barrel re-export.
  const topTests = new Set(graphContext?.testsByImpl?.[topMeta?.chunk.path ?? ''] ?? []);
  const topDts = new Set(graphContext?.dtsByImpl?.[topMeta?.chunk.path ?? ''] ?? []);
  const topBarrels = new Set(graphContext?.barrelsByTarget?.[topMeta?.chunk.path ?? ''] ?? []);
  const topCallers = new Set(graphContext?.callersByChunk?.[topMeta?.chunk.id ?? ''] ?? []);
  const comparisonMeta = topMeta
    ? deduped.slice(1).find((cand) =>
        !isParentClassOf(cand.chunk, topMeta.chunk) &&
        !(!wantsTest && topTests.has(cand.chunk.path)) &&
        !(!wantsType && topDts.has(cand.chunk.path)) &&
        !(!usageIntent && topBarrels.has(cand.chunk.path)) &&
        !(!usageIntent && (topCallers.has(cand.chunk.id) || chunkInvokesSymbol(cand.chunk.text, topMeta.chunk.name))),
      ) ?? null
    : null;
  // Require a meaningful margin over #2 unless top-1 itself has decisive dual-list consensus
  // (at least one #1 vote or an 8% margin — near-tied #2/#2 candidates abstain cleanly).
  const clearLead = !comparisonMeta || topMeta === null || topMeta.score >= comparisonMeta.score * 1.035;
  const consensusLead = Boolean(
    topMeta && topMeta.roleMult >= 0.85 && topMeta.score >= 0.38 &&
    topMeta.coverage >= 0.50 &&
    topMeta.semanticRank !== null && topMeta.lexicalRank !== null &&
    topMeta.semanticRank <= 3 && topMeta.lexicalRank <= 3 &&
    (
      topMeta.semanticRank === 1 ||
      topMeta.lexicalRank === 1 ||
      !comparisonMeta ||
      topMeta.score >= comparisonMeta.score * 1.08
    ),
  );
  // Do not crown a generic-named handler (e.g. POST/GET) as the definitive Best Match
  // when a higher-ranked keyword hit is a dedicated symbol matching >= 2 query concepts.
  const contestedByDedicatedSymbol = Boolean(
    topMeta && topMeta.nameHits === 0 && topMeta.exactHits === 0 &&
    deduped.slice(1, 5).some((cand) =>
      cand.lexicalRank !== null &&
      cand.lexicalRank < (topMeta.lexicalRank ?? Infinity) &&
      cand.nameHits >= 2 &&
      cand.coverage >= topMeta.coverage - 0.15,
    ),
  );
  const hits: HybridHit[] = deduped.map(({ nameHits: _n, exactHits: _e, coverage: _c, roleMult: _r, ...hit }) => hit);
  const top = hits[0] ?? null;
  const hasStrongMatch = Boolean(
    top && top.confidence === 'strong' && (clearLead || consensusLead) && !contestedByDedicatedSymbol,
  );
  const bestMatch = hasStrongMatch ? top : null;
  const related = bestMatch ? hits.slice(1) : hits;
  const message = hits.length === 0
    ? 'No matching code found.'
    : !hasStrongMatch
    ? 'No strong match found. Try adding an exact function name, file path, or domain keyword.'
    : null;

  return { hits, bestMatch, related, mode, hasStrongMatch, message };
}
