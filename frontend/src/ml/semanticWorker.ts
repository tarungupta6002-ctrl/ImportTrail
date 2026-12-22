/** Web Worker running batched quantized browser-side embeddings via Transformers.js. */
import type { MLChunk } from '../api/types';

export const BROWSER_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const BROWSER_MODEL_COMMIT = '751bff37182d3f1213fa05d7196b954e230abad9';
export const BROWSER_MODEL_DTYPE = 'q8';
const BATCH_SIZE = 4;

type ProgressPayload = {
  status?: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
};

type FeatureExtractor = (
  input: string | string[],
  options?: { pooling?: 'mean'; normalize?: boolean },
) => Promise<{ data: Float32Array; dims: number[] }>;

type WorkerRequest =
  | { id: number; type: 'load' }
  | { id: number; type: 'index'; root: string; chunks: MLChunk[] }
  | { id: number; type: 'search'; root: string; query: string; limit: number }
  | { id: number; type: 'cancel' }
  | { id: number; type: 'clear' }
  | { id: number; type: 'unload' };

let extractor: FeatureExtractor | null = null;
let indexedRoot: string | null = null;
let indexedChunks: MLChunk[] = [];
let indexedVectors: Float32Array[] = [];
let activeCancelToken = 0;

function cosine(left: Float32Array, right: Float32Array): number {
  let dot = 0;
  let ln = 0;
  let rn = 0;
  const len = Math.min(left.length, right.length);
  for (let i = 0; i < len; i += 1) {
    dot += left[i] * right[i];
    ln += left[i] * left[i];
    rn += right[i] * right[i];
  }
  const denom = Math.sqrt(ln) * Math.sqrt(rn);
  return denom > 0 ? dot / denom : 0;
}

function toVector(tensor: { data: Float32Array; dims: number[] }): Float32Array {
  return Float32Array.from(tensor.data);
}

function splitBatch(tensor: { data: Float32Array; dims: number[] }, count: number): Float32Array[] {
  if (count === 1) return [Float32Array.from(tensor.data)];
  const dim = tensor.dims.length >= 2 ? tensor.dims[tensor.dims.length - 1] : Math.floor(tensor.data.length / count);
  const vectors: Float32Array[] = [];
  for (let i = 0; i < count; i += 1) {
    vectors.push(Float32Array.from(tensor.data.subarray(i * dim, (i + 1) * dim)));
  }
  return vectors;
}

function chunkInput(chunk: MLChunk): string {
  const symbol = chunk.name ? `${chunk.kind} ${chunk.name}` : chunk.kind;
  // all-MiniLM-L6-v2 truncates at 256 tokens (~900 chars); avoid wasting WASM CPU past that limit.
  return `${chunk.path}\n${symbol}\n${chunk.text.slice(0, 900)}`;
}

async function ensureModel(requestId: number): Promise<FeatureExtractor> {
  if (extractor) return extractor;
  const transformers = await import('@huggingface/transformers');
  // Never probe local filesystem paths inside the browser bundle.
  transformers.env.allowLocalModels = false;
  const created = await transformers.pipeline('feature-extraction', BROWSER_MODEL_ID, {
    revision: BROWSER_MODEL_COMMIT,
    dtype: BROWSER_MODEL_DTYPE,
    progress_callback: (info: ProgressPayload) => {
      self.postMessage({
        id: requestId,
        type: 'progress',
        status: info.status ?? 'loading',
        file: info.file ?? '',
        progress: typeof info.progress === 'number' ? info.progress : null,
        loaded: typeof info.loaded === 'number' ? info.loaded : null,
        total: typeof info.total === 'number' ? info.total : null,
      });
    },
  });
  extractor = created as unknown as FeatureExtractor;
  return extractor;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const message = event.data;
  try {
    if (message.type === 'cancel') {
      activeCancelToken += 1;
      self.postMessage({ id: message.id, type: 'cancelled' });
      return;
    }
    if (message.type === 'load') {
      await ensureModel(message.id);
      self.postMessage({ id: message.id, type: 'ready', model: BROWSER_MODEL_ID, dtype: BROWSER_MODEL_DTYPE });
      return;
    }
    if (message.type === 'clear') {
      activeCancelToken += 1;
      indexedRoot = null;
      indexedChunks = [];
      indexedVectors = [];
      self.postMessage({ id: message.id, type: 'cleared' });
      return;
    }
    if (message.type === 'unload') {
      activeCancelToken += 1;
      indexedRoot = null;
      indexedChunks = [];
      indexedVectors = [];
      const old = extractor as (FeatureExtractor & { dispose?: () => Promise<void> }) | null;
      extractor = null;
      if (old && typeof old.dispose === 'function') {
        await old.dispose();
      }
      self.postMessage({ id: message.id, type: 'unloaded' });
      return;
    }
    if (message.type === 'index') {
      const token = activeCancelToken;
      const model = await ensureModel(message.id);
      if (token !== activeCancelToken) {
        self.postMessage({ id: message.id, type: 'error', message: 'Browser indexing cancelled.' });
        return;
      }
      const chunks = message.chunks;
      // Sort by input length before batching so short chunks are never padded to 256 tokens.
      const order = chunks
        .map((chunk, origIdx) => ({ origIdx, input: chunkInput(chunk) }))
        .sort((a, b) => a.input.length - b.input.length);
      const vectors: Float32Array[] = new Array(chunks.length);
      let done = 0;
      for (let start = 0; start < order.length; start += BATCH_SIZE) {
        if (token !== activeCancelToken) {
          self.postMessage({ id: message.id, type: 'error', message: 'Browser indexing cancelled.' });
          return;
        }
        const batch = order.slice(start, start + BATCH_SIZE);
        const inputs = batch.map((item) => item.input);
        const output = await model(inputs.length === 1 ? inputs[0] : inputs, { pooling: 'mean', normalize: true });
        const batchVectors = splitBatch(output, inputs.length);
        for (let j = 0; j < batch.length; j += 1) {
          vectors[batch[j].origIdx] = batchVectors[j];
        }
        done = Math.min(order.length, start + batch.length);
        self.postMessage({
          id: message.id,
          type: 'index_progress',
          done,
          total: chunks.length,
        });
      }
      if (token !== activeCancelToken) {
        self.postMessage({ id: message.id, type: 'error', message: 'Browser indexing cancelled.' });
        return;
      }
      indexedRoot = message.root;
      indexedChunks = chunks;
      indexedVectors = vectors;
      self.postMessage({
        id: message.id,
        type: 'indexed',
        root: message.root,
        count: chunks.length,
      });
      return;
    }
    if (message.type === 'search') {
      if (!extractor) {
        throw new Error('Browser semantic model is not loaded yet.');
      }
      if (indexedRoot !== message.root || indexedChunks.length === 0) {
        throw new Error('No browser embeddings cached for this repository yet.');
      }
      const queryVec = toVector(await extractor(message.query, { pooling: 'mean', normalize: true }));
      const scored = indexedChunks.map((chunk, idx) => ({
        chunk,
        score: cosine(queryVec, indexedVectors[idx]),
        graph_context: { imports: [] as string[], dependents: [] as string[] },
      }));
      scored.sort((a, b) => b.score - a.score || a.chunk.id.localeCompare(b.chunk.id));
      self.postMessage({
        id: message.id,
        type: 'results',
        hits: scored.slice(0, message.limit),
      });
    }
  } catch (error) {
    self.postMessage({
      id: message.id,
      type: 'error',
      message: error instanceof Error ? error.message : 'Browser semantic worker failed.',
    });
  }
};
