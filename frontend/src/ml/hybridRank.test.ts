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
});
