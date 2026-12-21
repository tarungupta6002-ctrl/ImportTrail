/** Web Worker running quantized browser-side embeddings via Transformers.js. */
import type { MLChunk } from '../api/types';

export const BROWSER_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const BROWSER_MODEL_COMMIT = '751bff37182d3f1213fa05d7196b954e230abad9';
export const BROWSER_MODEL_DTYPE = 'q8';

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
  | { id: number; type: 'clear' }
  | { id: number; type: 'unload' };

let extractor: FeatureExtractor | null = null;
let indexedRoot: string | null = null;
let indexedChunks: MLChunk[] = [];
let indexedVectors: Float32Array[] = [];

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
    if (message.type === 'load') {
      await ensureModel(message.id);
      self.postMessage({ id: message.id, type: 'ready', model: BROWSER_MODEL_ID, dtype: BROWSER_MODEL_DTYPE });
      return;
    }
    if (message.type === 'clear') {
      indexedRoot = null;
      indexedChunks = [];
      indexedVectors = [];
      self.postMessage({ id: message.id, type: 'cleared' });
      return;
    }
    if (message.type === 'unload') {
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
      const model = await ensureModel(message.id);
      const chunks = message.chunks;
      const vectors: Float32Array[] = [];
      for (let i = 0; i < chunks.length; i += 1) {
        const chunk = chunks[i];
        const input = `${chunk.path}\n${chunk.name ?? chunk.kind}\n${chunk.text.slice(0, 1800)}`;
        const output = await model(input, { pooling: 'mean', normalize: true });
        vectors.push(toVector(output));
        if (i === chunks.length - 1 || i % 4 === 0) {
          self.postMessage({
            id: message.id,
            type: 'index_progress',
            done: i + 1,
            total: chunks.length,
          });
        }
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
