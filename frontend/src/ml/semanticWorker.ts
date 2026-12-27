/** Browser-local MiniLM inference. Only public model assets leave this worker. */
import type { MLChunk } from '../api/types';
import type { Tensor } from '@huggingface/transformers';
import type * as TransformersRuntime from '@huggingface/transformers';
import {
  DEFAULT_TARGET_TOKENS,
  EMBEDDING_INPUT_VERSION,
  chunkInput,
  estimateCodeTokens,
  inputDigest,
  takeBatch,
  validVector,
  type PreparedInput,
} from './embeddingPlan';
import { clearVectorCache, readVectorCache, writeVectorCache } from './vectorCache';

export const BROWSER_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const BROWSER_MODEL_COMMIT = '751bff37182d3f1213fa05d7196b954e230abad9';
export const BROWSER_MODEL_DTYPE = 'q8';
const ETA_MIN_EMBEDDED = 12;
const ETA_MIN_ELAPSED_MS = 2500;
type Backend = 'wasm' | 'webgpu';
type FeatureExtractor = ((input: string | string[], options: { pooling: 'mean'; normalize: boolean }) => Promise<Tensor>) & {
  tokenizer?: (text: string, options?: { truncation?: boolean }) => { input_ids?: { dims?: number[]; data?: unknown } };
  dispose: () => Promise<void>;
};
type Request = { id: number } & (
  | { type: 'load'; backend?: 'auto' | Backend | 'webgpu-fp32' }
  | { type: 'index'; root: string; chunks: MLChunk[]; persistent?: boolean }
  | { type: 'search'; root: string; query: string; limit: number }
  | { type: 'cancel' | 'clear' | 'invalidate' | 'unload' }
);
let extractor: FeatureExtractor | null = null;
let runtime: typeof TransformersRuntime;
let backend: Backend = 'wasm';
let dtype: 'q8' | 'fp16' | 'fp32' = 'q8';
let fallbackReason: string | null = null;
let indexedRoot: string | null = null;
let indexedChunks: MLChunk[] = [];
let indexedVectors: Float32Array[] = [];
let cacheIdentity = '';
let vectors = new Map<string, Float32Array>();
const queryVectors = new Map<string, Float32Array>();
let epoch = 0;
let queue: Promise<void> = Promise.resolve();
const post = (id: number, data: Record<string, unknown>) => self.postMessage({ id, ...data });
const yieldWorker = () => new Promise<void>(resolve => setTimeout(resolve, 0));
function check(token: number) { if (token !== epoch) throw new Error('Browser indexing cancelled.'); }

async function ensureModel(id: number, preferred: 'auto' | Backend | 'webgpu-fp32' = 'wasm') {
  if (extractor) return extractor;
  runtime = await import('@huggingface/transformers');
  runtime.env.allowLocalModels = false;
  const wasm = runtime.env.backends.onnx.wasm;
  if (wasm) wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const create = async (device: Backend, precision: 'q8' | 'fp16' | 'fp32') => {
    const model = await runtime.pipeline('feature-extraction', BROWSER_MODEL_ID, {
      revision: BROWSER_MODEL_COMMIT, dtype: precision, device,
      progress_callback: info => post(id, { type: 'progress', ...info }),
    }) as unknown as FeatureExtractor;
    try {
      // Capability presence alone does not prove the pinned graph can execute.
      const warm = await model('warmup', { pooling: 'mean', normalize: true });
      warm.dispose();
      return model;
    } catch (error) { await model.dispose(); throw error; }
  };
  if (preferred !== 'wasm' && 'gpu' in navigator) {
    try { dtype = preferred === 'webgpu-fp32' ? 'fp32' : 'fp16'; extractor = await create('webgpu', dtype); backend = 'webgpu'; }
    catch (error) { fallbackReason = `WebGPU unavailable for this model: ${error instanceof Error ? error.message : String(error)}`; }
  }
  if (!extractor) { extractor = await create('wasm', 'q8'); backend = 'wasm'; dtype = 'q8'; }
  return extractor;
}

async function infer(model: FeatureExtractor, batch: PreparedInput[]): Promise<Float32Array[]> {
  const inputs = batch.map(item => item.input);
  const output = await model(inputs.length === 1 ? inputs[0] : inputs, { pooling: 'mean', normalize: true });
  try {
    const data = output.data as Float32Array;
    return batch.map((_, index) => Float32Array.from(data.subarray(index * 384, (index + 1) * 384)));
  } finally { output.dispose(); }
}

function cosine(a: Float32Array, b: Float32Array) {
  let dot = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; aa += a[i] ** 2; bb += b[i] ** 2; }
  return aa && bb ? dot / (Math.sqrt(aa) * Math.sqrt(bb)) : 0;
}

function estimateEtaMs(remainingUnique: number, embeddedUnique: number, elapsedMs: number): number | null {
  if (remainingUnique <= 0) return 0;
  // Wait for enough completed batches so fixed warmup overhead doesn't produce wild ETA spikes.
  if (embeddedUnique < ETA_MIN_EMBEDDED || elapsedMs < ETA_MIN_ELAPSED_MS) return null;
  return Math.round((elapsedMs / embeddedUnique) * remainingUnique);
}

function makeTokenCounter(model: FeatureExtractor): ((text: string) => number) | undefined {
  const tok = model.tokenizer;
  if (typeof tok !== 'function') return undefined;
  return (text: string) => {
    try {
      const encoded = tok(text, { truncation: false });
      const dims = encoded?.input_ids?.dims;
      if (Array.isArray(dims) && dims.length >= 2 && Number.isFinite(dims[1])) {
        return Math.max(0, Number(dims[1]) - 2);
      }
      if (Array.isArray(encoded?.input_ids)) {
        return Math.max(0, encoded.input_ids.length - 2);
      }
    } catch {
      // Fall back to deterministic code estimator if tokenizer throws.
    }
    return estimateCodeTokens(text);
  };
}

async function handle(message: Request, token: number): Promise<void> {
  const { id } = message;
  if (message.type === 'load') {
    await ensureModel(id, message.backend);
    post(id, { type: 'ready', model: BROWSER_MODEL_ID, dtype, backend, fallbackReason });
  } else if (message.type === 'index') {
    check(token);
    const model = await ensureModel(id);
    check(token);
    const started = performance.now();
    const countTokens = makeTokenCounter(model);
    const identity = await inputDigest(
      `${message.root}\n${BROWSER_MODEL_ID}\n${BROWSER_MODEL_COMMIT}\n${dtype}\n${backend}\n${EMBEDDING_INPUT_VERSION}\n${DEFAULT_TARGET_TOKENS}`,
    );
    if (identity !== cacheIdentity) { vectors.clear(); cacheIdentity = identity; }
    let cacheWarning: string | null = null;
    if (message.persistent) {
      try {
        const snapshot = await readVectorCache(identity);
        for (const [key, value] of snapshot?.entries.slice(-5000) ?? []) if (validVector(value)) vectors.set(key, value);
      } catch { cacheWarning = 'Persistent cache unavailable; using browser memory only.'; }
    }
    check(token);
    const result: Float32Array[] = new Array(message.chunks.length);
    const pending = new Map<string, PreparedInput>();
    const retained = new Map<string, Float32Array>();
    let done = 0, reused = 0, embedded = 0;
    for (let i = 0; i < message.chunks.length; i++) {
      const input = chunkInput(message.chunks[i], { maxTokens: DEFAULT_TARGET_TOKENS, countTokens });
      const key = await inputDigest(input);
      check(token);
      const cached = vectors.get(key);
      if (cached) { result[i] = cached; retained.set(key, cached); done++; reused++; }
      else if (pending.has(key)) pending.get(key)!.indices.push(i);
      else {
        const est = countTokens ? countTokens(input) : estimateCodeTokens(input);
        pending.set(key, { key, indices: [i], input, estimatedTokens: Math.max(1, est + 2) });
      }
      if (i % 32 === 0) await yieldWorker();
    }
    const order = [...pending.values()].sort((a, b) => a.input.length - b.input.length || a.indices[0] - b.indices[0]);
    const totalUnique = order.length;
    const inferenceStarted = performance.now();
    const progress = () => post(id, {
      type: 'index_progress', done, total: result.length, reused, embedded, backend, cacheWarning,
      elapsedMs: performance.now() - started,
      etaMs: estimateEtaMs(totalUnique - embedded, embedded, performance.now() - inferenceStarted),
      vectorBytes: retained.size * 384 * 4,
    });
    progress();
    for (let start = 0; start < order.length;) {
      check(token);
      const batch = takeBatch(order, start, backend === 'webgpu');
      let encoded: Float32Array[];
      try { encoded = await infer(model, batch); }
      catch (error) {
        if (backend !== 'webgpu') throw error;
        await model.dispose(); extractor = null; queryVectors.clear();
        fallbackReason = 'WebGPU inference failed; restarted indexing on WASM.';
        await ensureModel(id, 'wasm');
        // Restart with backend-specific cache identity, never mix GPU and CPU vectors.
        return handle(message, token);
      }
      check(token);
      for (let j = 0; j < batch.length; j++) {
        if (!validVector(encoded[j])) throw new Error('Invalid browser embedding output.');
        retained.set(batch[j].key, encoded[j]);
        for (const index of batch[j].indices) result[index] = encoded[j];
        done += batch[j].indices.length;
        embedded++;
      }
      start += batch.length;
      progress();
      await yieldWorker();
    }
    check(token);
    vectors = retained;
    if (message.persistent) {
      try { await writeVectorCache({ identity, entries: [...vectors] }); }
      catch { cacheWarning = 'Could not save embeddings; using browser memory only.'; }
    }
    check(token);
    indexedRoot = message.root; indexedChunks = message.chunks; indexedVectors = result;
    progress();
    post(id, { type: 'indexed', root: message.root, count: result.length, backend, dtype, reused, embedded, elapsedMs: performance.now() - started, cacheWarning });
  } else if (message.type === 'search') {
    check(token);
    if (!extractor || indexedRoot !== message.root || !indexedChunks.length) throw new Error('No browser embeddings cached for this repository yet.');
    let query = queryVectors.get(message.query);
    if (!query) {
      const tensor = await extractor(message.query, { pooling: 'mean', normalize: true });
      check(token);
      query = Float32Array.from(tensor.data as Float32Array); tensor.dispose();
      if (queryVectors.size >= 32) queryVectors.delete(queryVectors.keys().next().value!);
      queryVectors.set(message.query, query);
    }
    check(token);
    const queryVector = query;
    const hits = indexedChunks.map((chunk, i) => ({ chunk, score: cosine(queryVector, indexedVectors[i]), graph_context: { imports: [], dependents: [] } }));
    hits.sort((a, b) => b.score - a.score || a.chunk.id.localeCompare(b.chunk.id));
    post(id, { type: 'results', hits: hits.slice(0, message.limit) });
  } else {
    indexedRoot = null; indexedChunks = []; indexedVectors = [];
    if (message.type === 'clear' || message.type === 'unload') { vectors.clear(); queryVectors.clear(); cacheIdentity = ''; }
    if (message.type === 'clear') await clearVectorCache();
    if (message.type === 'unload') { await extractor?.dispose(); extractor = null; }
    post(id, { type: message.type === 'unload' ? 'unloaded' : 'cleared' });
  }
}

self.onmessage = (event: MessageEvent<Request>) => {
  const message = event.data;
  if (['cancel', 'clear', 'invalidate', 'unload'].includes(message.type)) epoch++;
  const token = epoch;
  // ONNX sessions cannot safely run overlapping inference calls.
  queue = queue.then(() => handle(message, token)).catch(error => {
    post(message.id, { type: 'error', message: error instanceof Error ? error.message : 'Browser semantic worker failed.' });
  });
};
