import { afterEach, expect, it, vi } from 'vitest';
import { analyzeImpact, analyzeRepository } from './client';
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
  await expect(analyzeRepository('C:\\sample')).rejects.toThrow('Could not reach the local backend');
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
