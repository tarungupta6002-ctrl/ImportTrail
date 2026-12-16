import { afterEach, expect, it, vi } from 'vitest';
import { analyzeRepository } from './client';
import { report } from '../test/fixture';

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
