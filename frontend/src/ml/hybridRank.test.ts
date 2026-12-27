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

  it('computes accurate 1-based matched line numbers without counting TS type casts', () => {
    expect(findMatchingLines(healthChunk, 'check server health')).toEqual([7, 8, 9]);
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

  it('prevents a low-ranked dual-list caller from beating a rank-1 library implementation', () => {
    const impl = {
      ...healthChunk,
      id: 'src/lib/wishlist.ts:1:function',
      path: 'src/lib/wishlist.ts',
      name: 'addWishlistItem',
      text: 'export function addWishlistItem(userId: string, productId: string) { return { duplicate: false }; }',
    };
    const caller = {
      ...healthChunk,
      id: 'src/components/wishlist-view.tsx:1:function',
      path: 'src/components/wishlist-view.tsx',
      name: 'WishlistView',
      text: 'export function WishlistView() { return <div>wishlist</div>; }',
    };
    const padSem = Array.from({ length: 12 }, (_, i) => ({
      chunk: { ...caller, id: `pad-s-${i}`, path: `src/pages/p${i}.tsx`, name: `Page${i}`, text: 'return null;' },
      score: 0.4 - i * 0.01,
      graph_context: { imports: [], dependents: [] },
    }));
    const padLex = Array.from({ length: 12 }, (_, i) => ({
      chunk: { ...caller, id: `pad-l-${i}`, path: `src/pages/l${i}.tsx`, name: `Lex${i}`, text: 'return null;' },
      rank: i + 2, score: 0.01, lexical_rank: i + 2, lexical_score: 2, semantic_rank: null, semantic_score: null,
    }));
    const outcome = rankHybridResults(
      'How are duplicate wishlist items prevented?',
      [...padSem, { chunk: caller, score: 0.25, graph_context: { imports: [], dependents: [] } }],
      [
        {
          chunk: impl, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 12,
          semantic_rank: null, semantic_score: null, confidence: 'strong',
        },
        ...padLex,
        {
          chunk: caller, rank: 14, score: 0.01, lexical_rank: 14, lexical_score: 1,
          semantic_rank: null, semantic_score: null, confidence: 'weak',
        },
      ],
    );
    expect(outcome.hits[0].chunk.path).toBe('src/lib/wishlist.ts');
    expect(outcome.bestMatch?.chunk.name).toBe('addWishlistItem');
  });

  it('amplifies decisive semantic matches when keyword misses the true library implementation', () => {
    const target = {
      ...healthChunk,
      id: 'src/lib/catalog.ts:1:function',
      path: 'src/lib/catalog.ts',
      name: 'availableStock',
      text: 'export function availableStock(qty: number, reserved: number) { return Math.max(0, qty - reserved); }',
    };
    const nearby = {
      ...healthChunk,
      id: 'src/lib/inventory.ts:1:function',
      path: 'src/lib/inventory.ts',
      name: 'formatStockLabel',
      text: 'export function formatStockLabel(count: number) { return `${count} left`; }',
    };
    const noise = {
      ...healthChunk,
      id: 'src/components/product-card.tsx:1:function',
      path: 'src/components/product-card.tsx',
      name: 'ProductCard',
      text: 'export function ProductCard() { return <div>product stock</div>; }',
    };
    const outcome = rankHybridResults(
      'How is available product stock calculated?',
      [
        { chunk: target, score: 0.54, graph_context: { imports: [], dependents: [] } },
        { chunk: nearby, score: 0.36, graph_context: { imports: [], dependents: [] } },
      ],
      [
        {
          chunk: noise, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 14,
          semantic_rank: null, semantic_score: null, confidence: 'moderate',
        },
      ],
    );
    expect(outcome.hits[0].chunk.path).toBe('src/lib/catalog.ts');
    expect(outcome.bestMatch?.chunk.name).toBe('availableStock');
  });

  it('does not promote weak flat dual-list agreement as Best Match', () => {
    const weakCaller = {
      ...healthChunk,
      id: 'src/components/CartView.tsx:1:function',
      path: 'src/components/CartView.tsx',
      name: 'handleAddItem',
      text: 'export function handleAddItem() { return addCartItem(); }',
    };
    const other = {
      ...healthChunk,
      id: 'src/components/ItemCard.tsx:1:function',
      path: 'src/components/ItemCard.tsx',
      name: 'ItemCard',
      text: 'export function ItemCard() { return <div>item</div>; }',
    };
    const outcome = rankHybridResults(
      'How is a product added to the shopping cart?',
      [
        { chunk: weakCaller, score: 0.36, graph_context: { imports: [], dependents: [] } },
        { chunk: other, score: 0.34, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: other, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 26, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: { ...other, id: 'pad:2', path: 'src/components/Other.tsx', name: 'Other' }, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 25, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: weakCaller, rank: 3, score: 0.018, lexical_rank: 3, lexical_score: 24, semantic_rank: null, semantic_score: null, confidence: 'strong' },
      ],
    );
    expect(outcome.hits[0].chunk.path).toBe('src/components/CartView.tsx');
    expect(outcome.hasStrongMatch).toBe(false);
    expect(outcome.bestMatch).toBeNull();
  });

  it('refuses to crown a generic handler over a higher-BM25 dedicated symbol', () => {
    const route = {
      ...healthChunk,
      id: 'src/app/api/deadline/route.ts:1:function',
      path: 'src/app/api/deadline/route.ts',
      name: 'POST',
      text: 'export async function POST() { /* compute return dispute deadline */ return computeReturnDeadline(); }',
    };
    const fn = {
      ...healthChunk,
      id: 'src/lib/date-utils.ts:1:function',
      path: 'src/lib/date-utils.ts',
      name: 'computeReturnDisputeDeadline',
      text: 'export function computeReturnDisputeDeadline(d: Date) { return d; }',
    };
    const outcome = rankHybridResults(
      'How are return dispute deadlines computed?',
      [
        { chunk: route, score: 0.51, graph_context: { imports: [], dependents: [] } },
        { chunk: { ...fn, id: 'other:1', path: 'src/lib/other.ts', name: 'helper' }, score: 0.39, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: fn, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 34, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: route, rank: 2, score: 0.018, lexical_rank: 2, lexical_score: 32, semantic_rank: null, semantic_score: null, confidence: 'strong' },
      ],
    );
    expect(outcome.hasStrongMatch).toBe(false);
    expect(outcome.bestMatch).toBeNull();
    expect(outcome.hits.some((h) => h.chunk.name === 'computeReturnDisputeDeadline')).toBe(true);
  });

  it('prioritizes implementation lines over comment-only lines in findMatchingLines', () => {
    const chunk = {
      ...healthChunk,
      start_line: 10,
      end_line: 15,
      text: [
        'export function checkout(items: number[]) {',
        '  // checkout totals comment',
        '  const subtotal = items.reduce((a, b) => a + b, 0);',
        '  const checkoutTotal = subtotal * 1.18;',
        '  return checkoutTotal;',
        '}',
      ].join('\n'),
    };
    const matched = findMatchingLines(chunk, 'calculate checkout totals');
    expect(matched).toContain(13);
    expect(matched).toContain(14);
    expect(matched).not.toContain(11);
  });

  it('prefers final calculation expressions over intermediate assignments and unrelated throws, while promoting throws for error queries', () => {
    const chunk = {
      ...healthChunk,
      start_line: 1,
      end_line: 12,
      text: [
        'export function computeOrderSummary(subtotal: number, discount: number, fee: number, coupon: string) {',
        '  group.subtotal = subtotal;',
        '  if (!coupon) {',
        "    throw new OrderCalculationError('Invalid coupon supplied');",
        '  }',
        '  const finalTotalAmount = Math.max(',
        '    0,',
        '    Number((subtotal - discount + fee).toFixed(2)),',
        '  );',
        '  return finalTotalAmount;',
        '}',
      ].join('\n'),
    };
    const calcOutcome = rankHybridResults(
      'How are order totals calculated?',
      [{ chunk, score: 0.7, graph_context: { imports: [], dependents: [] } }],
      [],
    );
    expect(calcOutcome.hits[0].focusLine).toBeGreaterThanOrEqual(6);
    expect(calcOutcome.hits[0].focusLine).toBeLessThanOrEqual(10);
    expect(calcOutcome.hits[0].matchedLines).not.toContain(4);

    const errOutcome = rankHybridResults(
      'What validation error is thrown for an invalid coupon?',
      [{ chunk, score: 0.7, graph_context: { imports: [], dependents: [] } }],
      [],
    );
    expect(errOutcome.hits[0].focusLine).toBe(4);
    expect(errOutcome.hits[0].matchedLines).toContain(4);
  });

  it('prefers focused method over enclosing parent class slice unless query asks about class structure', () => {
    const parentClass = {
      id: 'src/Renderer.ts:1:class',
      path: 'src/Renderer.ts',
      kind: 'class' as const,
      name: '_Renderer',
      start_line: 10,
      end_line: 40,
      text: [
        'export class _Renderer<ParserOutput = string, RendererOutput = string> {',
        '  space() {',
        "    return '' as RendererOutput;",
        '  }',
        '  code(text: string): RendererOutput {',
        "    return '<pre><code>' + text + '</code></pre>' as RendererOutput;",
        '  }',
        '}',
      ].join('\n'),
    };
    const methodCode = {
      id: 'src/Renderer.ts:100:method',
      path: 'src/Renderer.ts',
      kind: 'method' as const,
      name: 'code',
      start_line: 14,
      end_line: 17,
      text: [
        '  code(text: string): RendererOutput {',
        "    return '<pre><code>' + text + '</code></pre>' as RendererOutput;",
        '  }',
      ].join('\n'),
    };
    const outcome = rankHybridResults(
      'How does the default renderer output fenced code blocks as HTML?',
      [
        { chunk: parentClass, score: 0.56, graph_context: { imports: [], dependents: [] } },
        { chunk: methodCode, score: 0.44, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: methodCode, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 26, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: parentClass, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 25, semantic_rank: null, semantic_score: null, confidence: 'strong' },
      ],
    );
    expect(outcome.hits[0].chunk.kind).toBe('method');
    expect(outcome.hits[0].chunk.name).toBe('code');

    // Class-overview query should still allow the parent class ahead of a single method.
    const classOutcome = rankHybridResults(
      'What properties does the _Renderer class have?',
      [
        { chunk: parentClass, score: 0.58, graph_context: { imports: [], dependents: [] } },
        { chunk: methodCode, score: 0.40, graph_context: { imports: [], dependents: [] } },
      ],
      [],
    );
    expect(classOutcome.hits[0].chunk.kind).toBe('class');
  });

  it('ignores TS return-type assertions and generic type args when ranking answer lines, with type-only fallback', () => {
    const chunk = {
      id: 'src/Renderer.ts:58:class',
      path: 'src/Renderer.ts',
      kind: 'class' as const,
      name: '_Renderer',
      start_line: 58,
      end_line: 66,
      text: [
        'export class _Renderer<ParserOutput = string, RendererOutput = string> {',
        '  space() {',
        "    return '' as RendererOutput;",
        '  }',
        '  code(text: string): RendererOutput {',
        "    return '<pre><code>' + escapeHtml(text) + '</code></pre>' as RendererOutput;",
        '  }',
        '}',
      ].join('\n'),
    };
    const res = rankHybridResults(
      'How does the renderer output escaped HTML blocks?',
      [{ chunk, score: 0.65, graph_context: { imports: [], dependents: [] } }],
      [],
    );
    expect(res.hits[0].focusLine).toBe(63);
    expect(res.hits[0].matchedLines).not.toContain(60);

    // Type-only query still falls back gracefully and matches the declaration line.
    const typeRes = rankHybridResults(
      'Where is RendererOutput used?',
      [{ chunk, score: 0.65, graph_context: { imports: [], dependents: [] } }],
      [],
    );
    expect(typeRes.hits[0].matchedLines.length).toBeGreaterThan(0);
  });

  it('damps .d.ts declaration files and thin React hook wrappers for core implementation queries', () => {
    const dtsChunk = {
      id: 'non-secure/index.d.ts:1:module',
      path: 'non-secure/index.d.ts',
      kind: 'module' as const,
      name: null,
      start_line: 1,
      end_line: 5,
      text: '/** Generate non-secure random ID using Math.random */\nexport declare function nanoid(size?: number): string;',
    };
    const implChunk = {
      id: 'non-secure/index.js:1:function',
      path: 'non-secure/index.js',
      kind: 'function' as const,
      name: 'nanoid',
      start_line: 1,
      end_line: 6,
      text: 'export function nanoid(size = 21) {\n  let id = "";\n  while (size--) id += alphabet[(Math.random() * 64) | 0];\n  return id;\n}',
    };
    const dtsOutcome = rankHybridResults(
      'How does the non-secure generator create IDs using Math.random?',
      [
        { chunk: dtsChunk, score: 0.52, graph_context: { imports: [], dependents: [] } },
        { chunk: implChunk, score: 0.48, graph_context: { imports: [], dependents: [] } },
      ],
      [],
    );
    expect(dtsOutcome.hits[0].chunk.path).toBe('non-secure/index.js');

    const hookCaller = {
      id: 'src/react.ts:1:function',
      path: 'src/react.ts',
      kind: 'function' as const,
      name: 'useStore',
      start_line: 1,
      end_line: 8,
      text: 'export function useStore(api, selector) {\n  return React.useSyncExternalStore(api.subscribe, () => selector(api.getState()));\n}',
    };
    const storeImpl = {
      id: 'src/vanilla.ts:1:function',
      path: 'src/vanilla.ts',
      kind: 'function' as const,
      name: 'setState',
      start_line: 1,
      end_line: 8,
      text: 'const setState = (partial) => {\n  state = Object.assign({}, state, partial);\n  subscribers.forEach((listener) => listener(state));\n};',
    };
    const callerOutcome = rankHybridResults(
      'How does a store notify subscribers when state changes?',
      [
        { chunk: hookCaller, score: 0.42, graph_context: { imports: [], dependents: [] } },
        { chunk: storeImpl, score: 0.41, graph_context: { imports: [], dependents: [] } },
      ],
      [],
    );
    expect(callerOutcome.hits[0].chunk.path).toBe('src/vanilla.ts');
  });

  it('promotes the called implementation for how-questions while preserving callers for usage-questions', () => {
    const routeCaller = {
      id: 'src/app/api/webhook/route.ts:1:function',
      path: 'src/app/api/webhook/route.ts',
      kind: 'function' as const,
      name: 'POST',
      start_line: 1,
      end_line: 12,
      text: [
        'export async function POST(req: Request) {',
        '  const payload = await req.text();',
        '  const sig = req.headers.get("x-signature") ?? "";',
        '  if (!verifyWebhookSignature(payload, sig)) return new Response("bad", { status: 400 });',
        '  return new Response("ok");',
        '}',
      ].join('\n'),
    };
    const verifierImpl = {
      id: 'src/lib/webhook.ts:1:function',
      path: 'src/lib/webhook.ts',
      kind: 'function' as const,
      name: 'verifyWebhookSignature',
      start_line: 1,
      end_line: 6,
      text: [
        'export function verifyWebhookSignature(payload: string, sig: string): boolean {',
        '  return timingSafeEqual(hmac(payload), sig);',
        '}',
      ].join('\n'),
    };
    const howOutcome = rankHybridResults(
      'How are payment webhook signatures verified?',
      [
        { chunk: routeCaller, score: 0.62, graph_context: { imports: [], dependents: [] } },
        { chunk: verifierImpl, score: 0.54, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: routeCaller, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 28, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: verifierImpl, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 26, semantic_rank: null, semantic_score: null, confidence: 'strong' },
      ],
    );
    expect(howOutcome.hits[0].chunk.path).toBe('src/lib/webhook.ts');
    expect(howOutcome.hits[0].chunk.name).toBe('verifyWebhookSignature');

    const usageOutcome = rankHybridResults(
      'Where is verifyWebhookSignature used?',
      [
        { chunk: routeCaller, score: 0.58, graph_context: { imports: [], dependents: [] } },
        { chunk: verifierImpl, score: 0.55, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: routeCaller, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 25, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: verifierImpl, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 24, semantic_rank: null, semantic_score: null, confidence: 'strong' },
      ],
    );
    expect(usageOutcome.hits[0].chunk.path).toBe('src/app/api/webhook/route.ts');
    expect(usageOutcome.hits[0].chunk.name).toBe('POST');
  });

  it('prevents a weak tail keyword hit from burying a decisive #1 semantic implementation', () => {
    const semWinner = {
      id: 'src/lib/inventory.ts:1:function',
      path: 'src/lib/inventory.ts',
      kind: 'function' as const,
      name: 'availableStock',
      start_line: 1,
      end_line: 4,
      text: 'export function availableStock(qty: number, reserved: number) { return Math.max(0, qty - reserved); }',
    };
    const tailNoise = {
      id: 'src/lib/scoring.ts:1:function',
      path: 'src/lib/scoring.ts',
      kind: 'function' as const,
      name: 'calculateScore',
      start_line: 1,
      end_line: 6,
      text: 'export function calculateScore(offer: { stock: number }) { if (offer.stock <= 0) return 0; return 10; }',
    };
    const padLex = Array.from({ length: 5 }, (_, i) => ({
      chunk: { ...tailNoise, id: `pad-l-${i}`, path: `src/lib/p${i}.ts`, name: `other${i}`, text: 'return 0;' },
      rank: i + 1, score: 0.015, lexical_rank: i + 1, lexical_score: 12 - i, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const,
    }));
    const outcome = rankHybridResults(
      'How is available product stock calculated?',
      [
        { chunk: semWinner, score: 0.511, graph_context: { imports: [], dependents: [] } },
        { chunk: tailNoise, score: 0.370, graph_context: { imports: [], dependents: [] } },
      ],
      [
        ...padLex,
        { chunk: tailNoise, rank: 6, score: 0.01, lexical_rank: 6, lexical_score: 6, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const },
      ],
    );
    expect(outcome.hits[0].chunk.path).toBe('src/lib/inventory.ts');
    expect(outcome.hits[0].chunk.name).toBe('availableStock');
  });

  it('damps singular test/ directories on verb "test" and damps type-only files vs implementations', () => {
    const impl = {
      ...healthChunk,
      id: 'lib/picomatch.js:1:function',
      path: 'lib/picomatch.js',
      name: 'picomatch',
      text: 'function picomatch(glob, options) { return isMatch(glob, options); }',
    };
    const testHit = {
      ...healthChunk,
      id: 'test/api.scan.js:1:module',
      path: 'test/api.scan.js',
      name: null,
      text: 'assert(picomatch.scan("a/b").isGlob); // test whether path matches glob',
    };
    const matchRes = rankHybridResults(
      'How does the matcher function test whether a file path matches a glob?',
      [
        { chunk: testHit, score: 0.44, graph_context: { imports: [], dependents: [] } },
        { chunk: impl, score: 0.42, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: impl, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 18, semantic_rank: null, semantic_score: null, confidence: 'strong' as const },
        { chunk: testHit, rank: 2, score: 0.015, lexical_rank: 2, lexical_score: 16, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const },
      ],
    );
    expect(matchRes.hits[0].chunk.path).toBe('lib/picomatch.js');

    const mergeImpl = {
      ...healthChunk,
      id: 'lib/merge-configs.ts:1:function',
      path: 'lib/merge-configs.ts',
      name: 'mergeConfigs',
      text: 'export function mergeConfigs(base, ext) { return { ...base, ...ext }; }',
    };
    const typesOnly = {
      ...healthChunk,
      id: 'lib/types.ts:1:module',
      path: 'lib/types.ts',
      name: null,
      text: 'export interface Config { mergeConfigs?: boolean; rules?: string[]; }',
    };
    const typeRes = rankHybridResults(
      'How are custom configuration objects merged with default rules?',
      [
        { chunk: typesOnly, score: 0.46, graph_context: { imports: [], dependents: [] } },
        { chunk: mergeImpl, score: 0.45, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: mergeImpl, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 16, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const },
        { chunk: typesOnly, rank: 2, score: 0.015, lexical_rank: 2, lexical_score: 15, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const },
      ],
    );
    expect(typeRes.hits[0].chunk.path).toBe('lib/merge-configs.ts');
  });

  it('blocks Best Match badges on damped test/type files while allowing explicit test/type queries', () => {
    const testChunk = {
      ...healthChunk,
      id: 'task/index.test.ts:1:function',
      path: 'task/index.test.ts',
      name: 'taskA',
      text: 'function taskA() { /* async tasks tracked so callers await all pending */ }',
    };
    const implChunk = {
      ...healthChunk,
      id: 'task/index.js:1:function',
      path: 'task/index.js',
      name: 'allTasks',
      text: 'export function allTasks() { return Promise.all(tasks); }',
    };
    const blockedTest = rankHybridResults(
      'How are async tasks tracked so callers can await all pending work?',
      [
        { chunk: testChunk, score: 0.4799, graph_context: { imports: [], dependents: [] } },
        { chunk: implChunk, score: 0.3945, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: testChunk, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 12.1, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const },
        { chunk: implChunk, rank: 2, score: 0.015, lexical_rank: 2, lexical_score: 10.3, semantic_rank: null, semantic_score: null, confidence: 'weak' as const },
      ],
    );
    expect(blockedTest.bestMatch).toBeNull();

    const dtsChunk = {
      ...healthChunk,
      id: 'deep-map/path.d.ts:1:module',
      path: 'deep-map/path.d.ts',
      name: null,
      text: '/** Read and update nested dot-separated object paths immutably */ export function getPath(o, p);',
    };
    const blockedDts = rankHybridResults(
      'Where are nested dot-separated object paths read and updated immutably?',
      [{ chunk: dtsChunk, score: 0.4094, graph_context: { imports: [], dependents: [] } }],
      [{ chunk: dtsChunk, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 7.0, semantic_rank: null, semantic_score: null, confidence: 'moderate' as const }],
    );
    expect(blockedDts.bestMatch).toBeNull();

    const explicitType = rankHybridResults(
      'Where are the path.d.ts types declared?',
      [{ chunk: dtsChunk, score: 0.56, graph_context: { imports: [], dependents: [] } }],
      [{ chunk: dtsChunk, rank: 1, score: 0.016, lexical_rank: 1, lexical_score: 22.0, semantic_rank: null, semantic_score: null, confidence: 'strong' as const }],
    );
    expect(explicitType.bestMatch?.chunk.path).toBe('deep-map/path.d.ts');

    // Stop-word consistency: "between" is preserved for matching identifier lines.
    const betweenChunk = {
      ...healthChunk,
      id: 'plugin/isBetween/index.js:1:method',
      path: 'plugin/isBetween/index.js',
      name: 'isBetween',
      start_line: 1,
      end_line: 3,
      text: 'c.prototype.isBetween = function (a, b) {\n  return this.isAfter(a) && this.isBefore(b);\n};',
    };
    const lines = findMatchingLines(betweenChunk, 'Determine if a date falls between bounds');
    expect(lines).toEqual([1]);
  });

  it('uses verified v3 graph relationships with intent preservation and hub damping', () => {
    const caller = {
      id: 'caller:1',
      path: 'src/api/orders.ts',
      kind: 'function' as const,
      name: 'handleOrder',
      start_line: 1,
      end_line: 10,
      text: 'export function handleOrder(cart: Cart) { return computeInvoice(cart); }',
    };
    const callee = {
      id: 'callee:1',
      path: 'src/lib/invoice.ts',
      kind: 'function' as const,
      name: 'computeInvoice',
      start_line: 1,
      end_line: 12,
      text: 'export function computeInvoice(cart: Cart) { return cart.items.length * 10; }',
    };
    const graph = {
      callersByChunk: { 'callee:1': ['caller:1'] },
      calleesByChunk: { 'caller:1': ['callee:1'] },
      testsByImpl: { 'src/lib/invoice.ts': ['src/lib/invoice.test.ts'] },
      dtsByImpl: { 'src/lib/invoice.ts': ['src/lib/invoice.d.ts'] },
      barrelsByTarget: { 'src/lib/invoice.ts': ['src/lib/index.ts'] },
      chunkInDegree: { 'callee:1': 1 },
      fileInDegree: { 'src/lib/invoice.ts': 1 },
    };

    // How-it-works intent promotes verified callee ahead of caller.
    const howOutcome = rankHybridResults(
      'How is the invoice computed from cart items?',
      [
        { chunk: caller, score: 0.44, graph_context: { imports: [], dependents: [] } },
        { chunk: callee, score: 0.40, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: callee, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 22, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: caller, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 18, semantic_rank: null, semantic_score: null, confidence: 'moderate' },
      ],
      10,
      graph,
    );
    expect(howOutcome.hits[0].chunk.id).toBe('callee:1');

    // Usage intent ("who calls...") preserves and boosts the verified caller.
    const usageOutcome = rankHybridResults(
      'Who calls computeInvoice?',
      [
        { chunk: caller, score: 0.45, graph_context: { imports: [], dependents: [] } },
        { chunk: callee, score: 0.42, graph_context: { imports: [], dependents: [] } },
      ],
      [],
      10,
      graph,
    );
    expect(usageOutcome.hits[0].chunk.id).toBe('caller:1');
    expect(usageOutcome.hits[0].reasons.some((r) => r.includes('Verified caller'))).toBe(true);

    // High in-degree hub should NOT be falsely promoted ahead of a caller with stronger relevance.
    const hubGraph = { ...graph, chunkInDegree: { 'callee:1': 25 } };
    const hubOutcome = rankHybridResults(
      'How does handleOrder process an order?',
      [
        { chunk: caller, score: 0.56, graph_context: { imports: [], dependents: [] } },
        { chunk: { ...callee, name: 'format' }, score: 0.36, graph_context: { imports: [], dependents: [] } },
      ],
      [],
      10,
      hubGraph,
    );
    expect(hubOutcome.hits[0].chunk.id).toBe('caller:1');

    // Test-to-implementation bridging promotes runtime impl when test is not requested.
    const testChunk = {
      id: 'test:1',
      path: 'src/lib/invoice.test.ts',
      kind: 'function' as const,
      name: 'invoiceTest',
      start_line: 1,
      end_line: 5,
      text: 'it("computes invoice", () => expect(computeInvoice(cart)).toBe(10));',
    };
    const bridged = rankHybridResults(
      'Where is the invoice calculation implemented?',
      [
        { chunk: testChunk, score: 0.50, graph_context: { imports: [], dependents: [] } },
        { chunk: callee, score: 0.42, graph_context: { imports: [], dependents: [] } },
      ],
      [],
      10,
      graph,
    );
    expect(bridged.hits[0].chunk.path).toBe('src/lib/invoice.ts');
  });

  it('abstains from Best Match on keyword-only hybrid misses and near-tied rank #2/#2 hits', () => {
    const a = {
      id: 'a:1', path: 'src/alpha.ts', kind: 'function' as const, name: 'alphaHandler',
      start_line: 1, end_line: 5, text: 'export function alphaHandler(x: number) { return x + 1; }',
    };
    const b = {
      id: 'b:1', path: 'src/beta.ts', kind: 'function' as const, name: 'betaHandler',
      start_line: 1, end_line: 5, text: 'export function betaHandler(x: number) { return x + 2; }',
    };
    const c = {
      id: 'c:1', path: 'src/gamma.ts', kind: 'function' as const, name: 'gammaHandler',
      start_line: 1, end_line: 5, text: 'export function gammaHandler(x: number) { return x + 3; }',
    };
    // Keyword-only hit absent from semantic top-20 with modest margin should abstain.
    const kwOnly = rankHybridResults(
      'How does handler transform input value?',
      [{ chunk: b, score: 0.35, graph_context: { imports: [], dependents: [] } }],
      [
        { chunk: a, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 16, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: b, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 14, semantic_rank: null, semantic_score: null, confidence: 'moderate' },
      ],
    );
    expect(kwOnly.bestMatch).toBeNull();

    // Near-tied #2/#2 consensus without a #1 vote or 8% lead should abstain.
    const tied = rankHybridResults(
      'handler transform value',
      [
        { chunk: b, score: 0.43, graph_context: { imports: [], dependents: [] } },
        { chunk: a, score: 0.42, graph_context: { imports: [], dependents: [] } },
        { chunk: c, score: 0.41, graph_context: { imports: [], dependents: [] } },
      ],
      [
        { chunk: c, rank: 1, score: 0.02, lexical_rank: 1, lexical_score: 20, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: a, rank: 2, score: 0.019, lexical_rank: 2, lexical_score: 19, semantic_rank: null, semantic_score: null, confidence: 'strong' },
        { chunk: b, rank: 3, score: 0.018, lexical_rank: 3, lexical_score: 18, semantic_rank: null, semantic_score: null, confidence: 'moderate' },
      ],
    );
    expect(tied.bestMatch).toBeNull();
  });
});
