import { describe, expect, it } from 'vitest';
import { chunkInput, takeBatch, validVector, type PreparedInput } from './embeddingPlan';

const chunk = { id: '1', path: 'src/a.ts', name: 'alpha', kind: 'function' as const, start_line: 1, end_line: 2, text: 'x'.repeat(1200) };

describe('embedding inputs and scheduling', () => {
  it('preserves the exact historical model input without changing display text', () => {
    expect(chunkInput(chunk)).toBe(`src/a.ts\nfunction alpha\n${'x'.repeat(900)}`);
    expect(chunk.text.length).toBe(1200);
    expect(chunkInput({ ...chunk, name: null })).toContain('\nfunction\n');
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
