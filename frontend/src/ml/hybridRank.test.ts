import { describe, expect, it } from 'vitest';
import { findMatchingLines, rankHybridResults } from './hybridRank';

const healthChunk = {
  id: 'src/api/client.ts:1:function',
  path: 'src/api/client.ts',
  kind: 'function' as const,
  name: 'serverHealth',
  start_line: 7,
  end_line: 11,
  text: [
    'export async function serverHealth(signal?: AbortSignal): Promise<ServerHealth> {',
    "  const response = await fetch('/api/health', { signal });",
    "  if (!response.ok) throw new Error('Backend health check unavailable.');",
    '  return (await response.json()) as ServerHealth;',
    '}',
  ].join('\n'),
};

const unrelatedChunk = {
  id: 'src/pages/About.tsx:1:function',
  path: 'src/pages/About.tsx',
  kind: 'function' as const,
  name: 'AboutPage',
  start_line: 1,
  end_line: 4,
  text: 'export function AboutPage() {\n  return <div>About this tool</div>;\n}',
};

describe('hybridRank', () => {
  it('promotes strong hybrid consensus hit to Best Match with line highlights and reasons', () => {
    const outcome = rankHybridResults(
      'How does the application check server health?',
      [{ chunk: healthChunk, score: 0.72, graph_context: { imports: [], dependents: [] } }],
      [{
        chunk: healthChunk,
        rank: 1,
        score: 0.0164,
        lexical_rank: 1,
        lexical_score: 9.2,
        semantic_rank: null,
        semantic_score: null,
        confidence: 'strong',
      }],
    );
    expect(outcome.mode).toBe('hybrid');
    expect(outcome.hasStrongMatch).toBe(true);
    expect(outcome.bestMatch?.chunk.name).toBe('serverHealth');
    expect(outcome.bestMatch?.reasons.some((r) => r.includes('semantic meaning and keyword'))).toBe(true);
    expect(outcome.bestMatch?.matchedLines).toContain(7);
    expect(outcome.bestMatch?.matchedLines).toContain(8);
  });

  it('refuses to promote unrelated weak matches as Best Match', () => {
    const outcome = rankHybridResults(
      'How are 4K video streams transcoded with FFmpeg?',
      [{ chunk: unrelatedChunk, score: 0.14, graph_context: { imports: [], dependents: [] } }],
      [],
    );
    expect(outcome.hasStrongMatch).toBe(false);
    expect(outcome.bestMatch).toBeNull();
    expect(outcome.message).toMatch(/No strong match found/i);
    expect(outcome.related).toHaveLength(1);
  });

  it('computes accurate 1-based matched line numbers', () => {
    expect(findMatchingLines(healthChunk, 'check server health')).toEqual([7, 8, 9, 10]);
  });

  it('avoids penalizing test files when query explicitly asks for tests', () => {
    const prod = { ...healthChunk, id: 'src/auth.ts:1:function', path: 'src/auth.ts', name: 'authCheck', text: 'export function authCheck() { return true; }' };
    const testFile = { ...healthChunk, id: 'src/auth.test.ts:1:function', path: 'src/auth.test.ts', name: 'authCheckTest', text: 'export function authCheckTest() { /* test authCheck */ return true; }' };
    const outcome = rankHybridResults(
      'Where is the authCheck test?',
      [
        { chunk: prod, score: 0.55, graph_context: { imports: [], dependents: [] } },
        { chunk: testFile, score: 0.58, graph_context: { imports: [], dependents: [] } },
      ],
      [],
    );
    expect(outcome.hits[0].chunk.path).toBe('src/auth.test.ts');
  });
});
