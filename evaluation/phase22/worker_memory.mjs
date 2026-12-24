/** Snapshot the dedicated worker heap through CDP; this is not process/GPU peak RSS. */
import { writeFileSync } from 'node:fs';
const [debug = 'http://127.0.0.1:9222', output] = process.argv.slice(2);
const version = await (await fetch(debug + '/json/version')).json();
const socket = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
let next = 0; const pending = new Map();
socket.onmessage = ({ data }) => { const message = JSON.parse(data); const item = pending.get(message.id);
  if (item) { pending.delete(message.id); message.error ? item.reject(message.error) : item.resolve(message.result); } };
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  const id = ++next;
  const timer = setTimeout(() => { pending.delete(id); reject(new Error('Timed out: ' + method)); }, 5000);
  pending.set(id, { resolve: value => { clearTimeout(timer); resolve(value); }, reject: error => { clearTimeout(timer); reject(error); } });
  socket.send(JSON.stringify({ id, method, params, sessionId }));
});
try {
  const { targetInfos } = await send('Target.getTargets');
  const snapshots = [];
  for (const target of targetInfos.filter(target => target.type === 'worker')) {
    const { sessionId } = await send('Target.attachToTarget', { targetId: target.targetId, flatten: true });
    try { snapshots.push({ type: target.type, heap: await send('Runtime.getHeapUsage', {}, sessionId) }); }
    catch (error) { snapshots.push({ type: target.type, unavailable: String(error) }); }
    finally { await send('Target.detachFromTarget', { sessionId }); }
  }
  const result = { browser: version.Browser, snapshots };
  if (output) writeFileSync(output, JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result, null, 2));
} finally { socket.close(); }
