/** Client-side hybrid RRF ranker combining browser semantic and backend FTS5 hits. */
import type { LexicalHit, MatchConfidence, MLChunk, MLSearchResult } from '../api/types';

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
  'been', 'being', 'between', 'by', 'can', 'code', 'codebase', 'could', 'did', 'do',
  'does', 'done', 'file', 'files', 'find', 'for', 'from', 'get', 'got',
  'had', 'has', 'have', 'how', 'implemented', 'in', 'into', 'is', 'it',
  'its', 'make', 'makes', 'me', 'not', 'of', 'on', 'or', 'our', 'repo',
  'repository', 'should', 'show', 'tell', 'that', 'the', 'these', 'this',
  'those', 'to', 'us', 'used', 'using', 'was', 'we', 'were', 'what',
  'when', 'where', 'which', 'who', 'why', 'will', 'with', 'work', 'works',
  'would', 'you', 'your',
]);
const TEST_INTENT = new Set(['test', 'tests', 'testing', 'spec', 'specs', 'mock', 'fixture', 'assert', 'vitest', 'pytest']);
const SCRIPT_INTENT = new Set(['script', 'scripts', 'seed', 'seeding', 'migration', 'migrate', 'cli']);
const RRF_K = 60;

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
  if (out.endsWith('e') && out.length > 5) return out.slice(0, -1);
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

export function findMatchingLines(chunk: MLChunk, query: string, maxLines = 8): number[] {
  const { groups } = buildConceptGroups(query);
  if (groups.length === 0) return [];
  const hits: number[] = [];
  const lines = chunk.text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const lineToks = textTokens(lines[i]);
    if (groups.some((group) => [...group].some((t) => lineToks.has(t)))) {
      hits.push(chunk.start_line + i);
      if (hits.length >= maxLines) break;
    }
  }
  return hits;
}

function roleMultiplier(path: string, rawWords: Set<string>): number {
  const low = path.toLowerCase();
  const wantsTest = [...rawWords].some((w) => TEST_INTENT.has(w));
  const wantsScript = [...rawWords].some((w) => SCRIPT_INTENT.has(w));
  const wantsUi = [...rawWords].some((w) =>
    ['page', 'modal', 'button', 'dialog', 'banner', 'header', 'footer', 'drawer', 'panel', 'card', 'component'].includes(w));
  const isTest = low.includes('.test.') || low.includes('.spec.') || low.startsWith('tests/') || low.includes('/tests/') || low.includes('/__tests__/');
  if (isTest && !wantsTest) return 0.60;
  const isScript = low.startsWith('scripts/') || low.includes('/seed-') || low.startsWith('seed-');
  if (isScript && !wantsScript) return 0.66;
  if (!wantsUi && (low.includes('/lib/') || low.startsWith('lib/') || low.includes('/graph/') || low.includes('/ml/') || low.includes('/rag/'))) {
    return 1.14;
  }
  return 1.0;
}

export function rankHybridResults(
  query: string,
  semanticHits: MLSearchResult['hits'],
  lexicalHits: LexicalHit[],
  limit = 10,
): HybridSearchOutcome {
  const { groups, labels, exactIdents, rawWords } = buildConceptGroups(query);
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

  const ranked: HybridHit[] = [];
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
    const rrf =
      (entry.semRank !== null ? 1.0 / (RRF_K + entry.semRank) : 0) +
      (entry.lexRank !== null ? 1.15 / (RRF_K + entry.lexRank) : 0);
    // Do not add a cliff-edge flat dual-list bonus: RRF already rewards consensus,
    // and a flat bonus lets low-ranked callers crush rank-#1 single-source implementations.
    const boostScale = 0.35 + 0.65 * coverage;
    const bonus =
      (0.004 * nameHits + 0.0028 * pathHits) * boostScale +
      0.005 * exactHits +
      0.0038 * coverage +
      (chunk.kind === 'module' && chunk.text.length > 1500 ? -0.003 : 0);

    const score = Math.max(0, (rrf + bonus) * roleMultiplier(chunk.path, rawWords));

    // Calibrated confidence: require strong dual-list rank consensus OR strong single-source evidence.
    let confidence: MatchConfidence = 'weak';
    const semStrong = entry.semScore !== null && entry.semScore >= 0.45;
    const semMod = entry.semScore !== null && entry.semScore >= 0.30;
    const strongConsensus =
      entry.semRank !== null && entry.lexRank !== null &&
      entry.semRank <= 5 && entry.lexRank <= 5 &&
      coverage >= 0.50;
    if (
      strongConsensus ||
      (entry.lexConfidence === 'strong' && (coverage >= 0.55 || nameHits >= 1 || pathHits >= 1)) ||
      (exactHits >= 1 && coverage >= 0.45) ||
      (semStrong && coverage >= 0.60)
    ) {
      confidence = 'strong';
    } else if (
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

    const matchedLines = entry.lexLines.length > 0 ? entry.lexLines : findMatchingLines(chunk, query);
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
      graph_context: entry.graph_context,
    });
  }

  ranked.sort((a, b) => b.score - a.score || a.chunk.id.localeCompare(b.chunk.id));
  // Keep only the highest-ranked slice per (path, name, kind) so split huge functions
  // never crowd out other relevant files.
  const deduped: HybridHit[] = [];
  const seenSymbols = new Set<string>();
  for (const hit of ranked) {
    const key = `${hit.chunk.path}\0${hit.chunk.name ?? ''}\0${hit.chunk.kind}`;
    if (seenSymbols.has(key)) continue;
    seenSymbols.add(key);
    deduped.push(hit);
    if (deduped.length >= limit) break;
  }
  const hits = deduped;
  const top = hits[0] ?? null;
  const hasStrongMatch = Boolean(top && top.confidence === 'strong');
  const bestMatch = hasStrongMatch ? top : null;
  const related = bestMatch ? hits.slice(1) : hits;
  const message = hits.length === 0
    ? 'No matching code found.'
    : !hasStrongMatch
    ? 'No strong match found. Try adding an exact function name, file path, or domain keyword.'
    : null;

  return { hits, bestMatch, related, mode, hasStrongMatch, message };
}
