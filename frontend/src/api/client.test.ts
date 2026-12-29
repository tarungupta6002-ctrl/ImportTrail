import { afterEach, expect, it, vi } from 'vitest';
import { analyzeImpact, analyzeRepository, importGitHub, lexicalAsk, lexicalAskStream, lexicalPreview, refreshGitHub, ragAsk, ragIndex, ragSearch, ragStatus } from './client';
import { impactReport, report } from '../test/fixture';

afterEach(() => vi.unstubAllGlobals());

it('posts the repository path and returns server analysis', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => report });
  vi.stubGlobal('fetch', fetchMock);

  await expect(analyzeRepository('C:\\sample')).resolves.toEqual(report);
  expect(fetchMock).toHaveBeenCalledWith('/api/analyze', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ path: 'C:\\sample' }),
  }));
});

it('shows a useful backend validation error', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: false, status: 422, json: async () => ({ detail: 'Repository path must be absolute' }),
  }));

  await expect(analyzeRepository('relative')).rejects.toThrow('Repository path must be absolute');
});

it('reports an unreachable backend', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')));
  await expect(analyzeRepository('C:\\sample')).rejects.toThrow('Could not reach the ImportTrail backend');
});

it('posts a root-relative file to the impact endpoint', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => impactReport });
  vi.stubGlobal('fetch', fetchMock);

  await expect(analyzeImpact('C:\\sample', 'a.ts')).resolves.toEqual(impactReport);
  expect(fetchMock).toHaveBeenCalledWith('/api/impact', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ path: 'C:\\sample', file: 'a.ts' }),
  }));
});

it('reports an impact request for a file outside the scan', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: false, status: 404, json: async () => ({ detail: 'Changed file is not a scanned source file' }),
  }));

  await expect(analyzeImpact('C:\\sample', 'missing.ts')).rejects.toThrow('not a scanned source file');
});

it('posts repository-scoped RAG requests and explicit consent', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ indexed: true }) });
  vi.stubGlobal('fetch', fetchMock);
  await ragStatus('C:\\repo');
  await ragIndex('C:\\repo');
  await ragSearch('C:\\repo', 'imports', true);
  await ragAsk('C:\\repo', 'imports', 'gemini', 'model',
    [{ role: 'user', content: 'earlier' }], true);
  expect(fetchMock.mock.calls.map((call) => call[0])).toEqual([
    '/api/rag/status', '/api/rag/index', '/api/rag/search', '/api/rag/chat',
  ]);
  expect(JSON.parse(fetchMock.mock.calls[3][1].body)).toEqual({
    path: 'C:\\repo', question: 'imports', provider: 'gemini', model: 'model',
    history: [{ role: 'user', content: 'earlier' }], consent_remote_source: true, graph: true,
  });
});

it('shows GitHub retry dates in local time for import and refresh', async () => {
  const date = new Date(Date.now() + 120_000);
  const detail = 'GitHub API rate limit reached.';
  const headers = new Headers({ 'Retry-After': date.toUTCString() });
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: false, status: 429, headers, json: async () => ({ detail }),
  }));
  const expected = date.toLocaleString(undefined, {
    month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
    second: '2-digit', timeZoneName: 'short',
  });
  await expect(importGitHub('https://github.com/example/demo')).rejects.toThrow(expected);
  await expect(refreshGitHub('gh:demo')).rejects.toThrow(expected);
  headers.set('Retry-After', 'invalid');
  await expect(refreshGitHub('gh:demo')).rejects.toThrow(detail);
});

function makeSseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

it('streams metadata-only SSE stages/progress across split chunks and returns complete answer', async () => {
  const answer = {
    question: 'How does parse work?',
    status: 'answered',
    answer: 'Uses parser [lib/parse.js:L1-L5].',
    citations: [],
    provider: 'gemini',
    model: 'gemini-3.1-flash-lite',
    retrieval: 'lexical_graph',
    evidence_count: 1,
    stale_files: [],
    message: null,
  };
  const fetchMock = vi.fn().mockResolvedValue(makeSseResponse([
    'event: stage\r\ndata: {"stage":"retrieving_graph","elapsed_ms":12,"evidence_count":2}\r\n\r\n',
    'event: progress\ndata: {"chars_received":120,',
    '"elapsed_ms":340}\n\n',
    `event: complete\ndata: ${JSON.stringify(answer)}\n\n`,
  ]));
  vi.stubGlobal('fetch', fetchMock);
  const stages: string[] = [];
  const chars: number[] = [];

  const result = await lexicalAskStream(
    'gh:demo', 'How does parse work?', 'gemini', 'gemini-3.1-flash-lite', [], true, 6,
    { graph: true, expectedSnapshotId: 'snap-1', expectedEvidenceDigest: 'ev-1', expectedConsentDigest: 'cs-1' },
    {
      onStage: (e) => stages.push(e.stage),
      onProgress: (e) => chars.push(e.chars_received),
    },
  );
  expect(result).toEqual(answer);
  expect(stages).toEqual(['retrieving_graph']);
  expect(chars).toEqual([120]);
  expect(fetchMock).toHaveBeenCalledWith('/api/lexical/chat/stream', expect.objectContaining({ method: 'POST' }));
});

it('falls back once to POST /api/lexical/chat on HTTP 404/405 only', async () => {
  const answer = {
    question: 'q', status: 'answered', answer: 'ok', citations: [],
    provider: 'ollama', model: 'm', retrieval: 'lexical_graph',
    evidence_count: 1, stale_files: [], message: null,
  };
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(new Response('Not found', { status: 404 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(answer), { status: 200 }));
  vi.stubGlobal('fetch', fetchMock);

  await expect(lexicalAskStream('C:\\repo', 'q', 'ollama', 'm', [], false)).resolves.toEqual(answer);
  expect(fetchMock.mock.calls.map((c) => c[0])).toEqual(['/api/lexical/chat/stream', '/api/lexical/chat']);
});

it('surfaces SSE error events as ApiError and never auto-retries truncated streams', async () => {
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(makeSseResponse([
      'event: error\ndata: {"status":409,"error_code":"consent_mismatch","message":"Preview expired"}\n\n',
    ]))
    .mockResolvedValueOnce(makeSseResponse([
      'event: stage\ndata: {"stage":"calling_provider","elapsed_ms":100}\n\n',
    ]));
  vi.stubGlobal('fetch', fetchMock);

  await expect(lexicalAskStream('gh:demo', 'q', 'gemini', 'm', [], true))
    .rejects.toEqual(expect.objectContaining({ name: 'ApiError', status: 409, message: 'Preview expired' }));

  await expect(lexicalAskStream('gh:demo', 'q', 'gemini', 'm', [], true))
    .rejects.toThrow(/Not retried automatically/i);
  // Strictly 1 call for each invocation — zero automatic retries!
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it('sends semantic candidates only when they are supplied', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) });
  vi.stubGlobal('fetch', fetchMock);
  const semantic = { snapshotId: 'index-1', candidates: [{ id: 'a', score: 0.5 }] };
  await lexicalPreview({ path: '/r', question: 'q' });
  await lexicalAsk('/r', 'q', 'gemini', 'm', [], true, 6, {});
  await lexicalPreview({ path: '/r', question: 'q', semantic });
  await lexicalAsk('/r', 'q', 'gemini', 'm', [], true, 6, { semantic });
  await lexicalAskStream('/r', 'q', 'gemini', 'm', [], true, 6, { semantic }).catch(() => undefined);
  const bodies = fetchMock.mock.calls.map((call) => JSON.parse(call[1].body));
  const sent = { snapshot_id: 'index-1', candidates: [{ chunk_id: 'a', score: 0.5 }] };
  expect(bodies.map((body) => body.semantic)).toEqual([undefined, undefined, sent, sent, sent]);
});
