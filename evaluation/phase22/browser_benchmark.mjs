/** Run against a local Vite server and a Chrome/Edge remote debugging instance.
 * No source or vectors are uploaded. Only the pinned public model is downloaded.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { parseArgs } from 'node:util';
const { values } = parseArgs({ options: {
  fixture: { type: 'string', default: 'evaluation/phase22/corpus.json.gz' },
  output: { type: 'string', default: 'evaluation/phase22/result.json' },
  url: { type: 'string', default: 'http://127.0.0.1:5173/' },
  debug: { type: 'string', default: 'http://127.0.0.1:9222' },
  backend: { type: 'string', default: 'auto' },
  repeat: { type: 'boolean', default: false },
} });
if (!['auto', 'wasm', 'webgpu', 'webgpu-fp32'].includes(values.backend)) throw Error('Unsupported backend');
const bytes = readFileSync(values.fixture);
const fixture = JSON.parse(gunzipSync(bytes));
const tabs = await (await fetch(`${values.debug}/json/list`)).json();
const tab = tabs.find(item => item.type === 'page');
if (!tab) throw Error('Open one blank page in the dedicated benchmark browser.');
const socket = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
let nextId = 1;
const pending = new Map();
socket.onmessage = ({ data }) => {
  const response = JSON.parse(data);
  const item = pending.get(response.id);
  if (item) { pending.delete(response.id); response.error ? item.reject(response.error) : item.resolve(response.result); }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++; pending.set(id, { resolve, reject }); socket.send(JSON.stringify({ id, method, params }));
});
const evaluate = async expression => {
  const response = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (response.exceptionDetails) throw Error(JSON.stringify(response.exceptionDetails));
  return response.result.value;
};
try {
  await send('Page.navigate', { url: values.url });
  await new Promise(resolve => setTimeout(resolve, 2000));
  await evaluate(`window.benchFixture=${JSON.stringify(fixture)};window.benchOptions=${JSON.stringify(values)}`);
  const result = await evaluate(`(async () => {
    const { BrowserSemanticEngine } = await import('/src/ml/browserSemantic.ts');
    const { rankHybridResults } = await import('/src/ml/hybridRank.ts');
    const result = { userAgent: navigator.userAgent, cores: navigator.hardwareConcurrency,
      deviceMemory: navigator.deviceMemory, isolated: crossOriginIsolated, repos: {} };
    for (const [repo, data] of Object.entries(window.benchFixture.repos)) {
      const engine = new BrowserSemanticEngine();
      const start = performance.now();
      const model = await engine.loadModel(undefined, window.benchOptions.backend);
      const loaded = performance.now();
      let progress;
      await engine.indexChunks(repo, data.payload.chunks, p => {
        progress = p; document.title = repo + ' ' + p.done + '/' + p.total;
      });
      const indexed = performance.now();
      const rows = [];
      for (const query of window.benchFixture.queries.filter(q => q.repo === repo)) {
        // Preserve the historical benchmark's top-30 candidate pool; UI uses 20.
        const semantic = await engine.search(repo, query.query, 30);
        const outcome = rankHybridResults(query.query, semantic.hits, data.lexical[query.id].hits, 10);
        const expected = query.expected_paths ?? [];
        const rank = outcome.hits.findIndex(hit => expected.includes(hit.chunk.path));
        rows.push({ id: query.id, split: query.split, expected, rank: rank < 0 ? null : rank + 1,
          best: outcome.bestMatch?.chunk.path ?? null,
          top: outcome.hits.slice(0, 3).map(hit => ({ path: hit.chunk.path, name: hit.chunk.name,
            focusLine: hit.focusLine, matchedLines: hit.matchedLines })) });
      }
      let repeatMs = null, repeatProgress = null;
      if (window.benchOptions.repeat) {
        const repeatStart = performance.now();
        await engine.indexChunks(repo, data.payload.chunks, p => { repeatProgress = p; });
        repeatMs = performance.now() - repeatStart;
      }
      result.repos[repo] = { chunks: data.payload.chunks.length, model, loadMs: loaded - start,
        indexMs: indexed - loaded, repeatMs, repeatProgress, progress,
        heap: performance.memory ? { used: performance.memory.usedJSHeapSize, total: performance.memory.totalJSHeapSize } : null,
        rows };
      await engine.unload();
    }
    return result;
  })()`);
  result.fixtureSha256 = createHash('sha256').update(bytes).digest('hex');
  result.requestedBackend = values.backend;
  writeFileSync(values.output, JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(Object.fromEntries(Object.entries(result.repos).map(([name, r]) => [name,
    { chunks: r.chunks, loadMs: r.loadMs, indexMs: r.indexMs, repeatMs: r.repeatMs, backend: r.model?.backend }])) , null, 2));
} finally { socket.close(); }
