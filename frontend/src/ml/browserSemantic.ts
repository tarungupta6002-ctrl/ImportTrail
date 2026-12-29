/** Typed browser-local semantic search client backed by a lazy Web Worker. */
import type { MLChunk, MLSearchResult } from '../api/types';

export const BROWSER_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const BROWSER_MODEL_COMMIT = '751bff37182d3f1213fa05d7196b954e230abad9';
export const BROWSER_MODEL_REVISION = `q8 WASM / fp16 WebGPU @${BROWSER_MODEL_COMMIT.slice(0, 12)} (Apache-2.0)`;
export const BROWSER_MODEL_ESTIMATED_MB = '~28 MB WASM / ~51 MB WebGPU';

export interface BrowserProgress {
  status: string;
  file: string;
  progress: number | null;
  loaded: number | null;
  total: number | null;
}

export interface BrowserIndexProgress {
  done: number;
  total: number;
  elapsedMs?: number;
  etaMs?: number | null;
  reused?: number;
  embedded?: number;
  vectorBytes?: number;
  backend?: string;
  cacheWarning?: string | null;
}

export function browserSemanticSupported(): boolean {
  return typeof Worker !== 'undefined' && typeof WebAssembly !== 'undefined';
}

/** Explain a load or indexing failure in plain words; keyword search keeps working either way. */
export function describeBrowserModelError(cause: unknown): string {
  const message = cause instanceof Error ? cause.message : '';
  if (/out of memory|allocation failed|bad_alloc|could not allocate|memory access out of bounds/i.test(message)) {
    return 'This device ran out of memory while preparing semantic search. Close other tabs and retry, or continue with keyword search.';
  }
  if (/failed to fetch|networkerror|network error|load failed|err_internet/i.test(message)) {
    return 'The search model could not be downloaded. Check your connection and retry, or continue with keyword search.';
  }
  return message || 'Browser semantic model failed to load.';
}

export class BrowserSemanticEngine {
  private worker: Worker | null = null;
  private nextId = 1;
  private dtype = 'q8';
  private pending = new Map<number, {
    resolve: (value: unknown) => void;
    reject: (error: Error) => void;
    onProgress?: (event: BrowserProgress) => void;
    onIndexProgress?: (event: BrowserIndexProgress) => void;
  }>();

  private ensureWorker(): Worker {
    if (!browserSemanticSupported()) {
      throw new Error('This browser does not support Web Workers and WebAssembly.');
    }
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./semanticWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const data = event.data;
      const id = Number(data.id);
      const entry = this.pending.get(id);
      if (!entry) return;
      if (data.type === 'progress') {
        entry.onProgress?.({
          status: String(data.status ?? 'loading'),
          file: String(data.file ?? ''),
          progress: typeof data.progress === 'number' ? data.progress : null,
          loaded: typeof data.loaded === 'number' ? data.loaded : null,
          total: typeof data.total === 'number' ? data.total : null,
        });
        return;
      }
      if (data.type === 'index_progress') {
        entry.onIndexProgress?.({
          done: Number(data.done ?? 0),
          total: Number(data.total ?? 0),
          elapsedMs: Number(data.elapsedMs ?? 0),
          etaMs: typeof data.etaMs === 'number' ? data.etaMs : null,
          reused: Number(data.reused ?? 0),
          embedded: Number(data.embedded ?? 0),
          vectorBytes: Number(data.vectorBytes ?? 0),
          backend: String(data.backend ?? 'wasm'),
          cacheWarning: typeof data.cacheWarning === 'string' ? data.cacheWarning : null,
        });
        return;
      }
      this.pending.delete(id);
      if (data.type === 'error') {
        entry.reject(new Error(String(data.message ?? 'Browser semantic error.')));
      } else {
        entry.resolve(data);
      }
    };
    worker.onerror = (event) => {
      const err = new Error(event.message || 'Browser semantic worker failed.');
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
      worker.terminate();
      if (this.worker === worker) this.worker = null;
    };
    this.worker = worker;
    return worker;
  }

  private call(
    payload: Record<string, unknown>,
    callbacks?: {
      onProgress?: (event: BrowserProgress) => void;
      onIndexProgress?: (event: BrowserIndexProgress) => void;
    },
  ): Promise<Record<string, unknown>> {
    const worker = this.ensureWorker();
    const id = this.nextId;
    this.nextId += 1;
    return new Promise((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
        onProgress: callbacks?.onProgress,
        onIndexProgress: callbacks?.onIndexProgress,
      });
      worker.postMessage({ ...payload, id });
    });
  }

  async loadModel(onProgress?: (event: BrowserProgress) => void, backend: 'auto' | 'wasm' | 'webgpu' | 'webgpu-fp32' = 'wasm'): Promise<Record<string, unknown>> {
    const result = await this.call({ type: 'load', backend }, { onProgress });
    this.dtype = String(result.dtype ?? 'q8');
    return result;
  }

  async indexChunks(
    root: string,
    chunks: MLChunk[],
    onIndexProgress?: (event: BrowserIndexProgress) => void,
    onProgress?: (event: BrowserProgress) => void,
    persistent = false,
  ): Promise<number> {
    const data = await this.call(
      { type: 'index', root, chunks, persistent },
      { onProgress, onIndexProgress },
    );
    this.dtype = String(data.dtype ?? this.dtype);
    return Number(data.count ?? 0);
  }

  async search(root: string, query: string, limit = 10): Promise<MLSearchResult> {
    const data = await this.call({ type: 'search', root, query, limit });
    return {
      query,
      model: BROWSER_MODEL_ID,
      revision: `${this.dtype}-onnx@${BROWSER_MODEL_COMMIT.slice(0, 12)} (Apache-2.0)`,
      hits: (data.hits as MLSearchResult['hits']) ?? [],
      stale_files: [],
    };
  }

  async cancel(): Promise<void> {
    const worker = this.worker;
    if (!worker) return;
    // Terminate immediately so a blocking ONNX WASM batch stops at once and releases RAM.
    this.worker = null;
    for (const entry of this.pending.values()) {
      entry.reject(new Error('Browser semantic operation cancelled.'));
    }
    this.pending.clear();
    worker.terminate();
  }

  async invalidate(): Promise<void> {
    if (this.worker) await this.call({ type: 'invalidate' });
  }

  async clear(): Promise<void> {
    await this.call({ type: 'clear' });
  }

  async unload(): Promise<void> {
    const worker = this.worker;
    if (!worker) return;
    this.worker = null;
    for (const entry of this.pending.values()) {
      entry.reject(new Error('Browser semantic worker was unloaded.'));
    }
    this.pending.clear();
    try {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 400);
        const onMsg = (event: MessageEvent<Record<string, unknown>>) => {
          if (event.data?.type === 'unloaded' || event.data?.type === 'error') {
            clearTimeout(timer);
            worker.removeEventListener('message', onMsg);
            resolve();
          }
        };
        worker.addEventListener('message', onMsg);
        worker.postMessage({ id: -1, type: 'unload' });
      });
    } finally {
      worker.terminate();
    }
  }
}
