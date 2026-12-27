import { describe, expect, it } from 'vitest';
import {
  DEFAULT_TARGET_TOKENS,
  EMBEDDING_INPUT_VERSION,
  chunkInput,
  estimateCodeTokens,
  extractLeadingJsDoc,
  extractSignature,
  takeBatch,
  validVector,
  type PreparedInput,
} from './embeddingPlan';

const baseChunk = {
  id: '1',
  path: 'src/lib/checkout.ts',
  name: 'calculateTotal',
  kind: 'function' as const,
  start_line: 10,
  end_line: 120,
  text: [
    '/** Computes final order total with tax and shipping. */',
    'export function calculateTotal(items: Item[], coupon?: string): number {',
    ...Array.from({ length: 45 }, (_, i) => `  const step${i} = items[${i} % items.length].price * (1 + ${i});`),
    '  const middleDiscount = applyPromo(coupon);',
    ...Array.from({ length: 35 }, (_, i) => `  const tailCalc${i} = step${i} - middleDiscount;`),
    '  const finalPayableAmount = Math.max(0, tailCalc34 + shippingFee);',
    '  return finalPayableAmount;',
    '}',
  ].join('\n'),
  embed_meta: {
    doc: 'Returns final payable amount in smallest currency unit.',
    calls: ['applyPromo', 'externalTaxCalc'],
    imports: ['Item', 'currencyTable'],
  },
};

describe('embedding input-v2 and scheduling', () => {
  it('builds structured deterministic metadata without mutating source text', () => {
    const origText = baseChunk.text;
    const out = chunkInput(baseChunk);
    expect(EMBEDDING_INPUT_VERSION).toBe('input-v2');
    expect(out).toContain('file: src/lib/checkout.ts');
    expect(out).toContain('symbol: function calculateTotal');
    expect(out).toContain('signature: export function calculateTotal(items: Item[], coupon?: string): number');
    // Signature line must not be duplicated verbatim as the first body line.
    expect(out.split('export function calculateTotal(').length - 1).toBe(1);
    expect(out).toContain('doc: Computes final order total with tax and shipping. | Returns final payable amount in smallest currency unit.');
    // Only symbols absent from the body head (first 1,200 chars) are added.
    expect(out).toContain('calls: applyPromo, externalTaxCalc');
    expect(out).toContain('imports: currencyTable');
    // Original display text and line metadata must never be mutated.
    expect(baseChunk.text).toBe(origText);
    expect(baseChunk.start_line).toBe(10);
    expect(baseChunk.end_line).toBe(120);
  });

  it('preserves beginning, middle, and ending sections of long functions', () => {
    const out = chunkInput(baseChunk, { maxTokens: 220 });
    expect(out).toContain('const step0 =');
    expect(out).toContain('...');
    expect(out).toContain('const finalPayableAmount =');
    expect(out).toContain('return finalPayableAmount;');
    expect(estimateCodeTokens(out)).toBeLessThanOrEqual(220);
  });

  it('enforces real tokenizer limit by trimming middle before ending lines', () => {
    const strictCounter = (s: string) => s.split(/\s+/).filter(Boolean).length;
    const out = chunkInput(baseChunk, { maxTokens: 90, countTokens: strictCounter });
    expect(strictCounter(out)).toBeLessThanOrEqual(90);
    expect(out).toContain('file: src/lib/checkout.ts');
    expect(out).toContain('symbol: function calculateTotal');
    expect(out).toContain('return finalPayableAmount;');
  });

  it('extracts JSDoc summaries and signatures cleanly and handles unnamed modules', () => {
    expect(extractLeadingJsDoc('/**\n * Parses URLs.\n * @param input raw string\n */\nexport function f() {}')).toBe('Parses URLs.');
    expect(extractSignature({ ...baseChunk, kind: 'module', name: null })).toBe('');
    const modOut = chunkInput({ ...baseChunk, kind: 'module', name: null, text: 'export const x = 1;', embed_meta: undefined });
    expect(modOut).toContain('symbol: module\n');
    expect(modOut).not.toContain('calls:');
    // Single-line brace body must NOT be dropped when signature is extracted.
    const oneLine = chunkInput({ ...baseChunk, name: 'add', text: 'export function add(a, b) { return a + b; }', embed_meta: undefined });
    expect(oneLine).toContain('signature: export function add(a, b)');
    expect(oneLine).toContain('return a + b; }');
    expect(DEFAULT_TARGET_TOKENS).toBe(250);
  });

  it('changes embedding input digest when embed_meta changes', () => {
    const a = chunkInput(baseChunk);
    const b = chunkInput({ ...baseChunk, embed_meta: { ...baseChunk.embed_meta, doc: 'Updated verified declaration doc.' } });
    const c = chunkInput({ ...baseChunk, embed_meta: { ...baseChunk.embed_meta, calls: ['otherHelper'] } });
    expect(a).not.toBe(b);
    expect(a).not.toBe(c);
  });

  it('bounds attention workspace and covers every input exactly once', () => {
    const order: PreparedInput[] = Array.from({ length: 35 }, (_, i) => ({
      key: String(i),
      input: String(i),
      indices: [i],
      estimatedTokens: i < 16 ? 32 : 512,
    }));
    const seen: PreparedInput[] = [];
    for (let i = 0; i < order.length;) {
      const batch = takeBatch(order, i, false);
      expect(batch.length).toBeLessThanOrEqual(4);
      seen.push(...batch);
      i += batch.length;
    }
    expect(seen).toEqual(order);
  });

  it('rejects corrupt cached vectors', () => {
    expect(validVector(new Float32Array(384).fill(0.1))).toBe(true);
    expect(validVector(new Float32Array(383))).toBe(false);
    expect(validVector(new Float32Array(384).fill(NaN))).toBe(false);
    expect(validVector(Array(384).fill(1))).toBe(false);
  });
});
