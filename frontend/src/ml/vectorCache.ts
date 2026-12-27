/** One bounded, opt-in vector snapshot. No source text or paths are persisted. */
export const VECTOR_CACHE_DB = 'importtrail-browser-vectors-v1';
export interface VectorSnapshot { identity: string; entries: [string, Float32Array][] }

async function database(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(VECTOR_CACHE_DB, 1);
    let settled = false;
    const fail = (error: unknown) => { settled = true; clearTimeout(timer); reject(error); };
    const timer = setTimeout(() => fail(new Error('Browser vector cache timed out.')), 3000);
    request.onupgradeneeded = () => request.result.createObjectStore('vectors');
    request.onsuccess = () => { clearTimeout(timer); if (settled) request.result.close(); else { settled = true; resolve(request.result); } };
    request.onerror = () => fail(request.error);
    request.onblocked = () => fail(new Error('Browser vector cache is blocked.'));
  });
}

async function transaction<T>(mode: IDBTransactionMode, action: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await database();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction('vectors', mode);
      const request = action(tx.objectStore('vectors'));
      tx.oncomplete = () => resolve(request.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error ?? new Error('Browser vector cache transaction aborted.'));
    });
  } finally { db.close(); }
}

export async function readVectorCache(identity: string): Promise<VectorSnapshot | null> {
  const value = await transaction('readonly', store => store.get('latest')) as VectorSnapshot | undefined;
  return value?.identity === identity && Array.isArray(value.entries) ? value : null;
}
export async function writeVectorCache(snapshot: VectorSnapshot): Promise<void> {
  // A single repository, at most 5,000 x 384 floats (~7.5 MiB plus keys).
  await transaction('readwrite', store => store.put({ ...snapshot, entries: snapshot.entries.slice(-5000) }, 'latest'));
}
export async function clearVectorCache(): Promise<void> {
  await transaction('readwrite', store => store.clear());
}
