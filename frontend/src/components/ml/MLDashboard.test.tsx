import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { MLDashboard } from './MLDashboard';

const api = vi.hoisted(() => ({
  mlStatus: vi.fn(), mlIndex: vi.fn(), mlSearch: vi.fn(), mlSimilar: vi.fn(),
  mlClusters: vi.fn(), mlAnomalies: vi.fn(), githubSource: vi.fn(),
}));
vi.mock('../../api/client', () => api);
const chunk = { id: 'a:1', path: 'src/a.ts', kind: 'function' as const, name: 'alpha',
  start_line: 2, end_line: 4, text: 'function alpha() { return 1; }' };
const other = { ...chunk, id: 'b:1', path: 'src/b.ts', name: 'beta', text: 'function beta() { return 2; }' };
const status = { indexed: true, file_count: 2, chunk_count: 2,
  configuration_stale: false, model: 'fixture-code', revision: 'rev-1', ml_extra_installed: true };

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset();
  api.mlStatus.mockResolvedValue(status);
  api.mlIndex.mockResolvedValue(status);
  api.mlSearch.mockResolvedValue({ query: 'alpha', model: 'fixture-code', revision: 'rev-1',
    hits: [{ chunk, score: 0.91, graph_context: { imports: ['src/b.ts'], dependents: [] } }],
    stale_files: [] });
  api.mlSimilar.mockResolvedValue({ model: 'fixture-code', revision: 'rev-1', threshold: 0.8,
    pairs: [{ left: chunk, right: other, score: 0.87, exact_text: false }],
    warning: 'Similarity does not prove functional equivalence.', stale_files: [] });
  api.mlClusters.mockResolvedValue({ model: 'fixture-code', revision: 'rev-1',
    clusters: [{ id: 0, chunk_ids: ['a:1', 'b:1'], representative_id: 'a:1' }],
    chunks: { 'a:1': chunk, 'b:1': other }, silhouette: null, stale_files: [] });
  api.mlAnomalies.mockResolvedValue({ experimental: true,
    anomalies: [{ chunk_id: 'a:1', path: 'src/a.ts', metric: 'branches', value: 12, threshold: 10 }],
    chunks: { 'a:1': chunk } });
  api.githubSource.mockReturnValue('https://github.com/example/demo/blob/abc/src/a.ts#L2-L4');
});

it('runs all four interactive views with actual API result shapes', async () => {
  const user = userEvent.setup();
  const select = vi.fn();
  render(<MLDashboard root={String.raw`C:\repo`} onSelectFile={select} />);
  await screen.findByText(/2 indexed files/);
  await user.type(screen.getByLabelText('Semantic query'), 'alpha');
  await user.click(screen.getByRole('button', { name: 'Search code' }));
  expect(await screen.findByText(/cosine 0.910/)).toBeInTheDocument();
  expect(api.mlSearch).toHaveBeenCalledWith(String.raw`C:\repo`, 'alpha', 'fixture-code', 'rev-1');
  await user.click(screen.getByRole('button', { name: 'Show in graph' }));
  expect(select).toHaveBeenCalledWith('src/a.ts');

  await user.click(screen.getByRole('tab', { name: 'Similar code' }));
  await user.click(screen.getByRole('button', { name: 'Find pairs' }));
  expect(await screen.findByText(/does not prove functional equivalence/)).toBeInTheDocument();
  expect(screen.getAllByText((_, el) => el?.tagName === 'CODE' && el.textContent === 'function beta() { return 2; }')[0]).toBeInTheDocument();

  await user.click(screen.getByRole('tab', { name: 'Clusters' }));
  await user.click(screen.getByRole('button', { name: 'Group code' }));
  expect(await screen.findByText(/Group 1/)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: /beta/ }));
  expect(screen.getAllByText((_, el) => el?.tagName === 'CODE' && el.textContent === 'function beta() { return 2; }')[0]).toBeInTheDocument();

  await user.click(screen.getByRole('tab', { name: 'Anomalies' }));
  await user.click(screen.getByRole('button', { name: 'Measure code' }));
  expect(await screen.findByText(/branches: 12/)).toBeInTheDocument();
  expect(screen.getByText(/not defect findings/)).toBeInTheDocument();
});

it('shows pinned GitHub source references and a missing-model error', async () => {
  api.mlIndex.mockRejectedValue(new Error('Unable to load model from the local cache'));
  const user = userEvent.setup();
  render(<MLDashboard root="gh:demo" onSelectFile={vi.fn()}
    github={{ repository_id: 'gh:demo', owner: 'example', repo: 'demo',
      commit: 'a'.repeat(40), requested_ref: 'main', file_count: 2,
      source_url: 'https://github.com/example/demo' }} />);
  await screen.findByText(/2 indexed files/);
  await user.type(screen.getByLabelText('Semantic query'), 'alpha');
  await user.click(screen.getByRole('button', { name: 'Search code' }));
  expect(await screen.findByRole('link', { name: /src\/a.ts:L2-L4/ })).toHaveAttribute('href',
    'https://github.com/example/demo/blob/abc/src/a.ts#L2-L4');
  await user.click(screen.getByRole('button', { name: 'Refresh index' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('local cache');
});

it('ignores a stale initial status response after a model operation completes', async () => {
  let resolveInitial!: (value: typeof status) => void;
  const customStatus = { ...status, model: 'custom-code', revision: 'rev-2', file_count: 5 };
  api.mlStatus
    .mockReturnValueOnce(new Promise((resolve) => { resolveInitial = resolve; }))
    .mockResolvedValueOnce(customStatus);
  const user = userEvent.setup();
  render(<MLDashboard root={String.raw`C:\repo`} onSelectFile={vi.fn()} />);

  await user.type(screen.getByLabelText('ML model'), 'custom-code');
  await user.type(screen.getByLabelText('ML revision'), 'rev-2');
  await user.click(screen.getByRole('button', { name: 'Check model' }));
  expect(await screen.findByText(/5 indexed files/)).toBeInTheDocument();

  resolveInitial(status);
  await Promise.resolve();
  expect(screen.getByLabelText('ML model')).toHaveValue('custom-code');
  expect(screen.getByLabelText('ML revision')).toHaveValue('rev-2');
  expect(screen.getByText(/5 indexed files/)).toBeInTheDocument();
});

it('still accepts initial status if an earlier manual status check fails', async () => {
  let resolveInitial!: (value: typeof status) => void;
  api.mlStatus
    .mockReturnValueOnce(new Promise((resolve) => { resolveInitial = resolve; }))
    .mockRejectedValueOnce(new Error('Check failed'));
  const user = userEvent.setup();
  render(<MLDashboard root={String.raw`C:\repo`} onSelectFile={vi.fn()} />);

  await user.click(screen.getByRole('button', { name: 'Check model' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Check failed');

  resolveInitial(status);
  expect(await screen.findByText(/2 indexed files/)).toBeInTheDocument();
  expect(screen.getByLabelText('ML model')).toHaveValue('fixture-code');
});

it('disables model-backed views in hosted mode while keeping anomalies available', async () => {
  api.mlStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture-code', revision: 'rev-1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Embedding search and code indexing are not enabled on this hosted server.',
  });
  const user = userEvent.setup();
  render(<MLDashboard root="gh:demo" serverMode="hosted" onSelectFile={vi.fn()} />);
  expect(await screen.findByText(/Index is empty/)).toBeInTheDocument();
  expect(screen.getByText(/not enabled on this hosted server/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Index code' })).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Search code' })).toBeDisabled();
  await user.click(screen.getByRole('tab', { name: 'Anomalies' }));
  expect(screen.getByRole('button', { name: 'Measure code' })).toBeEnabled();
  await user.click(screen.getByRole('button', { name: 'Measure code' }));
  expect(await screen.findByText(/branches: 12/)).toBeInTheDocument();
});
