import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { MLDashboard } from './MLDashboard';

const api = vi.hoisted(() => ({
  mlStatus: vi.fn(), mlIndex: vi.fn(), mlSearch: vi.fn(), mlSimilar: vi.fn(),
  mlClusters: vi.fn(), mlAnomalies: vi.fn(), githubSource: vi.fn(),
  lexicalStatus: vi.fn(), lexicalIndex: vi.fn(),
  mlLexicalSimilar: vi.fn(), mlLexicalClusters: vi.fn(), mlLexicalChunks: vi.fn(),
}));
const browserEngineMock = vi.hoisted(() => ({
  loadModel: vi.fn().mockResolvedValue({ backend: 'wasm' }),
  indexChunks: vi.fn().mockImplementation(async (_root: string, chunks: unknown[]) => chunks.length),
  search: vi.fn().mockResolvedValue({ query: 'q', model: 'mock', revision: 'r', hits: [], stale_files: [] }),
  cancel: vi.fn().mockResolvedValue(undefined),
  unload: vi.fn().mockResolvedValue(undefined),
  clear: vi.fn().mockResolvedValue(undefined),
  invalidate: vi.fn().mockResolvedValue(undefined),
}));
vi.mock('../../api/client', () => api);
vi.mock('../../ml/browserSemantic', async (importOriginal) => {
  const actual = await importOriginal() as Record<string, unknown>;
  return {
    ...actual,
    browserSemanticSupported: () => true,
    BrowserSemanticEngine: class {
      loadModel = browserEngineMock.loadModel;
      indexChunks = browserEngineMock.indexChunks;
      search = browserEngineMock.search;
      cancel = browserEngineMock.cancel;
      unload = browserEngineMock.unload;
      clear = browserEngineMock.clear;
      invalidate = browserEngineMock.invalidate;
    },
  };
});
const chunk = { id: 'a:1', path: 'src/a.ts', kind: 'function' as const, name: 'alpha',
  start_line: 2, end_line: 4, text: 'function alpha() { return 1; }' };
const other = { ...chunk, id: 'b:1', path: 'src/b.ts', name: 'beta', text: 'function beta() { return 2; }' };
const status = { indexed: true, file_count: 2, chunk_count: 2,
  configuration_stale: false, model: 'fixture-code', revision: 'rev-1', ml_extra_installed: true };

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset();
  api.lexicalStatus.mockResolvedValue({
    indexed: false, state: 'missing', mode: 'lexical', lexical_ready: true,
    file_count: 0, chunk_count: 0, configuration_stale: false,
  });
  api.lexicalIndex.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 2, configuration_stale: false,
  });
  api.mlLexicalSimilar.mockResolvedValue({
    model: 'lexical-tfidf', revision: 'sparse-1', mode: 'lexical_tfidf', threshold: 0.25,
    pairs: [{ left: chunk, right: other, score: 0.62, exact_text: false }],
    warning: 'Lexical TF-IDF similarity reflects shared identifiers and tokens, not semantic or functional equivalence.',
    stale_files: [],
  });
  api.mlLexicalClusters.mockResolvedValue({
    model: 'lexical-tfidf', revision: 'sparse-1', mode: 'lexical_tfidf',
    clusters: [{ id: 0, label: 'alpha · beta', top_terms: ['alpha', 'beta'], chunk_ids: ['a:1', 'b:1'], representative_id: 'a:1' }],
    chunks: { 'a:1': chunk, 'b:1': other }, silhouette: null, insufficient_data: false, message: null, stale_files: [],
  });
  api.mlLexicalChunks.mockResolvedValue({ chunks: [chunk, other], stale_files: [], truncated: false, total_available: 2 });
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
  expect(screen.getByText(/not confirmed bugs/)).toBeInTheDocument();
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

it('enables lexical similarity, clustering, anomalies, and optional browser semantic search in hosted mode', async () => {
  api.mlStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture-code', revision: 'rev-1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Semantic embedding search is not enabled on this hosted server. Keyword search (FTS5 · BM25) and syntax anomalies are available.',
  });
  const user = userEvent.setup();
  render(<MLDashboard root="gh:demo" serverMode="hosted" onSelectFile={vi.fn()} />);
  expect(await screen.findByText(/No keyword index yet/)).toBeInTheDocument();
  expect(screen.getByText(/Ready without server models/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Find pairs' })).toBeDisabled();
  expect(screen.getByText(/Index required before running Similar code/i)).toBeInTheDocument();
  expect(screen.getAllByRole('button', { name: 'Index repository' })).toHaveLength(1);
  expect(document.querySelector('abbr.ml-tip')).toBeNull();

  // Build keyword index -> unlocks Similar code & Clusters immediately without server ML.
  await user.click(screen.getByRole('button', { name: 'Index repository' }));
  expect(api.lexicalIndex).toHaveBeenCalledWith('gh:demo');
  expect(await screen.findByText(/2 indexed files.*FTS5 · BM25/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Find pairs' })).toBeEnabled();
  await user.click(screen.getByRole('button', { name: 'Find pairs' }));
  expect(api.mlLexicalSimilar).toHaveBeenCalledWith('gh:demo', 0.25, 30);
  expect(await screen.findByText(/Lexical similarity \(TF-IDF\)/)).toBeInTheDocument();
  expect(screen.getByText(/0.620/)).toBeInTheDocument();

  // Lexical clusters display meaningful centroid labels.
  await user.click(screen.getByRole('tab', { name: 'Clusters' }));
  await user.click(screen.getByRole('button', { name: 'Group code' }));
  expect(api.mlLexicalClusters).toHaveBeenCalledWith('gh:demo', 3);
  expect(await screen.findByText(/alpha · beta/)).toBeInTheDocument();

  // Semantic search tab requires explicit user download (never auto-downloads),
  // and cleanly explains fallback when Web Workers are unavailable (e.g., jsdom).
  await user.click(screen.getByRole('tab', { name: 'Semantic search' }));
  expect(screen.getByText(/Xenova\/all-MiniLM-L6-v2/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /Download & load model/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Search code' })).toBeDisabled();

  // Anomalies always work without any index or model.
  await user.click(screen.getByRole('tab', { name: 'Anomalies' }));
  expect(screen.getByRole('button', { name: 'Measure code' })).toBeEnabled();
  await user.click(screen.getByRole('button', { name: 'Measure code' }));
  expect(await screen.findByText(/branches: 12/)).toBeInTheDocument();
});

it('renders anomaly details, metric filter chips, and pagination for large lists', async () => {
  const many = Array.from({ length: 30 }, (_, idx) => ({
    chunk_id: `src/f${idx}.ts:1:function`,
    path: `src/f${idx}.ts`,
    metric: idx < 28 ? 'lines' : 'nesting',
    value: idx < 28 ? 100 + idx : 5,
    threshold: idx < 28 ? 80 : 4,
    name: `fn${idx}`,
    kind: 'function',
    start_line: 1,
    end_line: idx < 28 ? 100 + idx : 20,
    reason: `function 'fn${idx}' exceeded threshold.`,
    suggestion: 'Consider splitting helper functions.',
  }));
  const chunkMap = Object.fromEntries(
    many.map((item) => [item.chunk_id, {
      id: item.chunk_id, path: item.path, kind: 'function' as const,
      name: item.name, start_line: item.start_line, end_line: item.end_line, text: 'function x() {}',
    }]),
  );
  api.mlAnomalies.mockResolvedValue({
    experimental: true,
    anomalies: many,
    chunks: chunkMap,
    summary: { total: 30, by_metric: { lines: 28, nesting: 2 }, files_analyzed: 30, declarations_measured: 60 },
  });
  const user = userEvent.setup();
  render(<MLDashboard root="gh:demo" serverMode="hosted" onSelectFile={vi.fn()} />);
  await user.click(screen.getByRole('tab', { name: 'Anomalies' }));
  await user.click(screen.getByRole('button', { name: 'Measure code' }));

  expect(await screen.findByText(/30 review hints · 60 declarations across 30 files/)).toBeInTheDocument();
  expect(screen.getByText(/Showing 1–25 of 30/)).toBeInTheDocument();
  expect(screen.getByText('fn0')).toBeInTheDocument();
  expect(screen.queryByText('fn27')).not.toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Next' }));
  expect(screen.getByText(/Showing 26–30 of 30/)).toBeInTheDocument();
  expect(screen.getByText('fn27')).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: /nesting 2/i }));
  expect(screen.getByText('fn28')).toBeInTheDocument();
  expect(screen.queryByText('fn0')).not.toBeInTheDocument();
});

it('clears previous search results immediately, shows loading skeleton, and ignores stale responses', async () => {
  let resolveSlow!: (value: unknown) => void;
  api.mlSearch
    .mockResolvedValueOnce({
      query: 'first', model: 'fixture-code', revision: 'rev-1',
      hits: [{ chunk, score: 0.91, graph_context: { imports: [], dependents: [] } }],
      stale_files: [],
    })
    .mockImplementationOnce(() => new Promise((resolve) => { resolveSlow = resolve; }));

  const user = userEvent.setup();
  const { rerender } = render(<MLDashboard root={String.raw`C:\repo`} onSelectFile={vi.fn()} />);
  await screen.findByText(/2 indexed files/);

  await user.type(screen.getByLabelText('Semantic query'), 'first');
  await user.click(screen.getByRole('button', { name: 'Search code' }));
  expect(await screen.findByText(/cosine 0.910/)).toBeInTheDocument();

  // Start a second search -> prior result vanishes immediately and skeleton appears.
  const input = screen.getByLabelText('Semantic query');
  await user.clear(input);
  await user.type(input, 'second');
  await user.click(screen.getByRole('button', { name: 'Search code' }));
  expect(screen.queryByText(/cosine 0.910/)).not.toBeInTheDocument();
  expect(screen.getByRole('status', { name: 'Searching code…' })).toBeInTheDocument();

  // Switch repository while slow request is still in flight -> stale response must be ignored!
  rerender(<MLDashboard root={String.raw`C:\other-repo`} onSelectFile={vi.fn()} />);
  resolveSlow({
    query: 'second', model: 'fixture-code', revision: 'rev-1',
    hits: [{ chunk: other, score: 0.77, graph_context: { imports: [], dependents: [] } }],
    stale_files: [],
  });
  await Promise.resolve();
  expect(screen.queryByText(/cosine 0.770/)).not.toBeInTheDocument();
});

it('keeps advanced browser settings collapsed by default in hosted search', async () => {
  api.mlStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture-code', revision: 'rev-1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted mode.',
  });
  const user = userEvent.setup();
  const { container } = render(<MLDashboard root="gh:demo" serverMode="hosted" onSelectFile={vi.fn()} />);
  await user.click(screen.getByRole('tab', { name: 'Semantic search' }));
  expect(screen.getByLabelText('Semantic query')).toBeInTheDocument();
  const advanced = container.querySelector('details.ml-advanced');
  expect(advanced).toBeInTheDocument();
  expect(advanced).not.toHaveAttribute('open');
});

it('loads paginated lexical chunks across multiple pages and rejects mid-pagination snapshot changes', async () => {
  browserEngineMock.indexChunks.mockClear();
  api.mlStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture-code', revision: 'rev-1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted mode.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 2, configuration_stale: false,
  });
  api.mlLexicalChunks
    .mockResolvedValueOnce({
      chunks: [chunk], stale_files: [], truncated: true, has_more: true,
      offset: 0, next_offset: 1, snapshot_id: 'snap-1', total_available: 2,
      directories_covered: 1, directories_total: 1,
      graph_summary: { fileInDegree: { 'src/a.ts': 1 } },
    })
    .mockResolvedValueOnce({
      chunks: [chunk, other], stale_files: [], truncated: false, has_more: false,
      offset: 1, next_offset: null, snapshot_id: 'snap-1', total_available: 2,
      directories_covered: 1, directories_total: 1,
    });

  const user = userEvent.setup();
  render(<MLDashboard root="gh:paged" serverMode="hosted" onSelectFile={vi.fn()} />);
  await screen.findByText(/2 indexed files/);
  await user.click(screen.getByRole('tab', { name: 'Semantic search' }));
  await user.click(screen.getByRole('button', { name: /Download & load model/i }));

  expect(await screen.findByText(/2\/2 chunks/i)).toBeInTheDocument();
  expect(api.mlLexicalChunks).toHaveBeenNthCalledWith(1, 'gh:paged', 2000, 0, true, expect.any(AbortSignal));
  expect(api.mlLexicalChunks).toHaveBeenNthCalledWith(2, 'gh:paged', 2000, 1, false, expect.any(AbortSignal));
  expect(browserEngineMock.indexChunks).toHaveBeenCalledTimes(1);
  // Defensive deduplication kept exact 2 unique chunks (chunk + other).
  expect((browserEngineMock.indexChunks.mock.calls[0][1] as unknown[]).length).toBe(2);

  // Verify repositories exceeding 2,000 eligible chunks paginate past the per-page limit.
  const pageA = Array.from({ length: 2000 }, (_, i) => ({ ...chunk, id: `p0:${i}`, start_line: i + 1, end_line: i + 1 }));
  const pageB = Array.from({ length: 400 }, (_, i) => ({ ...other, id: `p1:${i}`, start_line: i + 1, end_line: i + 1 }));
  api.mlLexicalChunks.mockReset();
  browserEngineMock.indexChunks.mockClear();
  api.mlLexicalChunks
    .mockResolvedValueOnce({
      chunks: pageA, stale_files: [], truncated: true, has_more: true,
      offset: 0, next_offset: 2000, snapshot_id: 'snap-big', total_available: 2400,
    })
    .mockResolvedValueOnce({
      chunks: pageB, stale_files: [], truncated: false, has_more: false,
      offset: 2000, next_offset: null, snapshot_id: 'snap-big', total_available: 2400,
    });
  await user.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(await screen.findByText(/2400\/2400 chunks/i)).toBeInTheDocument();
  expect((browserEngineMock.indexChunks.mock.calls[0][1] as unknown[]).length).toBe(2400);

  // Now simulate snapshot_id changing mid-pagination -> must surface retry error cleanly.
  api.mlLexicalChunks.mockReset();
  api.mlLexicalChunks
    .mockResolvedValueOnce({
      chunks: [chunk], stale_files: [], truncated: true, has_more: true,
      offset: 0, next_offset: 1, snapshot_id: 'snap-A', total_available: 2,
    })
    .mockResolvedValueOnce({
      chunks: [other], stale_files: [], truncated: false, has_more: false,
      offset: 1, next_offset: null, snapshot_id: 'snap-B', total_available: 2,
    });
  await user.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(await screen.findByText(/keyword index changed while loading chunks/i)).toBeInTheDocument();
});

it('publishes load progress, the index version and failures without loading on its own', async () => {
  api.lexicalStatus.mockResolvedValue({ indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 1, chunk_count: 3, configuration_stale: false });
  api.mlLexicalChunks.mockResolvedValue({ chunks: [chunk, other], stale_files: [], truncated: false, has_more: false,
    next_offset: null, snapshot_id: 'page-version', index_snapshot_id: 'index-version', total_available: 2 });
  let finishDownload = (_info: { backend: string }) => {};
  browserEngineMock.loadModel.mockReset().mockImplementation((onProgress: (event: object) => void) => {
    onProgress({ file: 'model.onnx', progress: 43 });
    return new Promise((resolve) => { finishDownload = resolve; });
  });
  browserEngineMock.indexChunks.mockReset().mockResolvedValue(2);
  const onChange = vi.fn();
  render(<MLDashboard root="gh:share" serverMode="hosted" onSelectFile={vi.fn()} onBrowserSemanticChange={onChange} />);
  await screen.findByText(/1 indexed files/);
  expect(browserEngineMock.loadModel).not.toHaveBeenCalled();
  expect(onChange.mock.lastCall![0]).toMatchObject({ ready: false, phase: 'idle', engine: null });

  await act(async () => { onChange.mock.lastCall![0].load(); });
  expect(onChange.mock.lastCall![0]).toMatchObject({ ready: false, phase: 'downloading', progress: 40 });
  await act(async () => { finishDownload({ backend: 'wasm' }); });
  await vi.waitFor(() => expect(onChange.mock.lastCall![0]).toMatchObject({
    ready: true, phase: 'ready', count: 2, total: 2, snapshotId: 'index-version' }));
  browserEngineMock.loadModel.mockRejectedValue(new RangeError('WebAssembly.Memory(): could not allocate memory'));
  await act(async () => { onChange.mock.lastCall![0].load(); });
  await vi.waitFor(() => expect(onChange.mock.lastCall![0]).toMatchObject({
    ready: false, engine: null, phase: 'error', error: expect.stringContaining('ran out of memory') }));
});
