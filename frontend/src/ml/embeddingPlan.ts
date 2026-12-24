import type { MLChunk } from '../api/types';

// Changing this format requires a cache schema bump. Keep the original model input.
export function chunkInput(chunk: MLChunk): string {
  const symbol = chunk.name ? `${chunk.kind} ${chunk.name}` : chunk.kind;
  return `${chunk.path}\n${symbol}\n${chunk.text.slice(0, 900)}`;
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
