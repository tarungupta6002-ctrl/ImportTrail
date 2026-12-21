import { afterEach, expect, it, vi } from 'vitest';
import { analyzeImpact, analyzeRepository, importGitHub, refreshGitHub, ragAsk, ragIndex, ragSearch, ragStatus } from './client';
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
  await expect(refreshGitHub('gh:demo')).rejects.toThrow(new Error(detail));
});
