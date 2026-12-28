// Measure the product's semantic worker in headless Chromium, using local files only (Windows).
// node browser_bench.mjs CHUNKS.json MODELS_DIR CHROME_EXE WORK_DIR ISOLATED(0|1) [PORT]
// CHUNKS.json comes from export_chunks.py. ISOLATED=1 sends COOP/COEP, which enables WASM threads.
import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import http from 'node:http';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [chunkFile, models, chromePath, work, isolated = '1', port = '8841'] = process.argv.slice(2);
const frontend = fileURLToPath(new URL('../../frontend/', import.meta.url));
const dist = resolve(work, 'worker');
const profile = resolve(work, `profile-${port}`);
mkdirSync(profile, { recursive: true });

// Same worker source as production, with model and WASM requests redirected to this server.
const { rolldown } = await import(pathToFileURL(join(frontend, 'node_modules/rolldown/dist/index.mjs')));
const bundle = await rolldown({
  input: join(frontend, 'src/ml/semanticWorker.ts'), platform: 'browser',
  plugins: [{ name: 'local-assets', transform(code, id) {
    if (!id.replaceAll('\\', '/').endsWith('semanticWorker.ts')) return null;
    const original = 'runtime.env.allowLocalModels = false;';
    if (!code.includes(original)) throw Error('worker source changed; update the redirect');
    return code.replace(original, `${original}
      runtime.env.remoteHost = self.location.origin + '/';
      runtime.env.remotePathTemplate = 'models/{model}/';
      runtime.env.backends.onnx.wasm.wasmPaths = self.location.origin + '/ort/';`);
  } }],
});
await bundle.write({ dir: dist, format: 'esm' });

const types = { js: 'text/javascript', mjs: 'text/javascript', wasm: 'application/wasm', json: 'application/json' };
const server = http.createServer((request, response) => {
  const url = decodeURIComponent(request.url.split('?')[0]);
  const headers = { 'Content-Type': types[url.split('.').pop()] ?? 'application/octet-stream', 'Cache-Control': 'no-store' };
  if (isolated === '1') {
    headers['Cross-Origin-Opener-Policy'] = 'same-origin';
    headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
  }
  if (url === '/') {
    response.writeHead(200, { ...headers, 'Content-Type': 'text/html' });
    return response.end('<title>bench</title>');
  }
  const file = url.startsWith('/models/') ? join(models, url.slice(8))
    : url.startsWith('/ort/') ? join(frontend, 'node_modules/onnxruntime-web/dist', url.slice(5))
      : url === '/fixture.json' ? chunkFile : join(dist, url);
  if (url.includes('..') || !existsSync(file)) return response.writeHead(404, headers).end();
  response.writeHead(200, headers);
  return response.end(readFileSync(file));
}).listen(Number(port), '127.0.0.1');

const chrome = spawn(chromePath, ['--headless=new', `--user-data-dir=${profile}`,
  `--remote-debugging-port=${Number(port) + 1000}`, '--no-first-run', '--disable-background-networking',
  '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1', 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(done => setTimeout(done, ms));
const peakMiB = () => Math.max(...execFileSync('powershell', ['-NoProfile', '-Command',
  `Get-CimInstance Win32_Process -Filter "name='chrome.exe'" | Where-Object {$_.CommandLine -like '*profile-${port}*' -and $_.CommandLine -like '*--type=renderer*'} | ForEach-Object {$_.PeakWorkingSetSize}`,
]).toString().trim().split(/\r?\n/).map(Number)) / 1024;

try {
  let tab;
  for (let i = 0; i < 60 && !tab; i++) {
    await sleep(500);
    try {
      tab = (await (await fetch(`http://127.0.0.1:${Number(port) + 1000}/json/list`)).json())
        .find(target => target.type === 'page');
    } catch { /* Chromium is still starting. */ }
  }
  if (!tab) throw Error('Chromium did not start');
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise(done => { socket.onopen = done; });
  const pending = new Map();
  let next = 1;
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    pending.get(message.id)?.(message);
    pending.delete(message.id);
  };
  const send = (method, params) => new Promise(done => {
    pending.set(next, done);
    socket.send(JSON.stringify({ id: next++, method, params }));
  });
  const evaluate = async expression => {
    const { result, error } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (error || result.exceptionDetails) throw Error(JSON.stringify(error ?? result.exceptionDetails).slice(0, 600));
    return result.result.value;
  };
  await send('Page.navigate', { url: `http://127.0.0.1:${port}/` });
  await sleep(800);
  await evaluate(`(async () => {
    window.fixture = await (await fetch('/fixture.json')).json();
    window.start = () => {
      window.worker = new Worker('/semanticWorker.js', { type: 'module' });
      window.id = 1; window.waiting = new Map();
      worker.onmessage = ({ data }) => {
        if (['progress', 'index_progress'].includes(data.type)) return;
        waiting.get(data.id)?.(data); waiting.delete(data.id);
      };
    };
    window.ask = data => new Promise((ok, fail) => {
      const key = id++;
      waiting.set(key, reply => reply.type === 'error' ? fail(Error(JSON.stringify(reply))) : ok(reply));
      worker.postMessage({ ...data, id: key });
    });
    start();
  })()`);
  const timed = body => evaluate(`(async () => { const t = performance.now(); const r = ${body}; return { ms: Math.round(performance.now() - t), count: r.count, embedded: r.embedded }; })()`);
  const load = "await ask({ type: 'load', backend: 'wasm' })";
  const index = "await ask({ type: 'index', root: 'r', chunks: fixture.chunks, persistent: true })";
  const report = { isolated: await evaluate('crossOriginIsolated') };
  report.load_ms = (await timed(load)).ms;
  report.index = await timed(index);
  report.query_ms = await evaluate(`(async () => {
    const out = [];
    for (const query of fixture.questions.slice(0, 20)) {
      const t = performance.now();
      await ask({ type: 'search', root: 'r', query, limit: 20 });
      out.push(performance.now() - t);
    }
    out.sort((a, b) => a - b);
    return { p50: out[out.length >> 1], max: out.at(-1) };
  })()`);
  report.renderer_peak_mib = Math.round(peakMiB());
  await evaluate('worker.terminate(); start(); 1');
  report.warm_load_ms = (await timed(load)).ms;
  report.warm_index = await timed(index);
  console.log(JSON.stringify(report));
} finally {
  chrome.kill();
  server.close();
  server.closeAllConnections();
}
process.exit(0);
