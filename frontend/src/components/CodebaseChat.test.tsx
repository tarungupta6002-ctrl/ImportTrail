import { act, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { CodebaseChat } from './CodebaseChat';

const api = vi.hoisted(() => ({
  ApiError: class ApiError extends Error {
    status: number;
    constructor(message: string, status: number) {
      super(message);
      this.name = 'ApiError';
      this.status = status;
    }
  },
  lexicalStatus: vi.fn(), lexicalIndex: vi.fn(), lexicalSearch: vi.fn(),
  lexicalChatConfig: vi.fn(), lexicalPreview: vi.fn(), lexicalAsk: vi.fn(),
  lexicalAskStream: (...args: unknown[]) => api.lexicalAsk(...args.slice(0, 8)),
  ragStatus: vi.fn(), providerStatus: vi.fn(), providerDetails: vi.fn(), ragIndex: vi.fn(),
  ragSearch: vi.fn(), ragAsk: vi.fn(), githubSource: vi.fn(),
}));
vi.mock('../api/client', () => api);
const ROOT = String.raw`C:\repo`;

const MOCK_PREVIEW = {
  question: 'How does server health work?',
  status: 'ready',
  retrieval: 'lexical_graph',
  direction: 'dependencies',
  effective_query: 'How does server health work?',
  snapshot_id: 'snap-11112222',
  evidence_digest: 'evdig-aaaa1111',
  consent_digest: 'csdig-bbbb2222',
  evidence: [{
    id: 'E1',
    data_trust: 'untrusted_repository_code',
    path: 'src/api/client.ts',
    symbol_name: 'serverHealth',
    symbol_kind: 'function',
    start_line: 6,
    end_line: 10,
    excerpt_ranges: [[6, 10]],
    code: 'export async function serverHealth() {\n  return fetch(\'/api/health\');\n}',
    reason: 'hybrid_seed',
    dependency_path: ['src/api/client.ts'],
    graph_evidence: [{
      from_path: 'src/RootApp.tsx',
      to_path: 'src/api/client.ts',
      direction: 'dependency',
      dependency_source: 'src/RootApp.tsx',
      dependency_target: 'src/api/client.ts',
      line: 3,
      specifier: './api/client',
      kind: 'import',
    }],
    call_edges: [{ via_symbol: 'fetch', line: 7, resolution: 'external' }],
  }],
  evidence_count: 1,
  hints_accepted: 0,
  hints_rejected: 0,
  stale_files: [],
  input_tokens_estimate: 142,
  abstention_reason: null,
  message: null,
};

beforeEach(() => {
  for (const [key, value] of Object.entries(api)) {
    if (key !== 'ApiError' && typeof (value as { mockReset?: () => void }).mockReset === 'function') {
      (value as { mockReset: () => void }).mockReset();
    }
  }
  api.lexicalPreview.mockResolvedValue(MOCK_PREVIEW);
  api.lexicalStatus.mockResolvedValue({
    indexed: false, state: 'missing', mode: 'lexical', lexical_ready: true,
    file_count: 0, chunk_count: 0, configuration_stale: false,
  });
  api.lexicalIndex.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 4, configuration_stale: false,
  });
  api.lexicalSearch.mockResolvedValue({
    query: 'serverHealth', mode: 'lexical', stale_files: [], configuration_stale: false, missing_embeddings: 0,
    hits: [{
      chunk: { id: 'lex-1', path: 'src/api/client.ts', kind: 'function', name: 'serverHealth',
        start_line: 6, end_line: 10, text: 'export async function serverHealth() {}' },
      rank: 1, score: 1 / 61, lexical_rank: 1, lexical_score: 4.25,
      semantic_rank: null, semantic_score: null,
    }],
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: false, enabled: true,
    providers: [
      { id: 'ollama', state: 'available', models: [], remote: false, requires_allowlist: false },
      { id: 'gemini', state: 'not_configured', models: [], remote: true, requires_allowlist: false },
      { id: 'openai', state: 'configured', models: [], remote: true, requires_allowlist: false },
      { id: 'groq', state: 'not_configured', models: [], remote: true, requires_allowlist: false },
      { id: 'openrouter', state: 'not_configured', models: [], remote: true, requires_allowlist: false },
    ],
    limits: {
      session_daily: 0, ip_daily: 0, global_daily: 0, max_concurrent: 16,
      timeout_seconds: 60, max_question_chars: 4096, max_context_chars: 12000,
      max_history_turns: 20, max_output_chars: 16000,
    },
  });
  api.lexicalAsk.mockResolvedValue({
    question: 'How does server health work?', status: 'answered',
    answer: 'Checks /api/health [src/api/client.ts:L6-L10].',
    citations: [{ id: 'E1', path: 'src/api/client.ts', start_line: 6, end_line: 10,
      chunk_id: 'lex-1', reason: 'lexical_match', graph_evidence: [] }],
    provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'lexical',
    evidence_count: 1, stale_files: [], message: null,
  });
  api.ragStatus.mockResolvedValue({ indexed: true, state: 'ready', file_count: 1, chunk_count: 1,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: true, model_cached: true, model_ready: true, availability_reason: null });
  api.providerStatus.mockResolvedValue({ ollama: true, gemini: false, openai: true,
    groq: false, openrouter: false });
  api.providerDetails.mockResolvedValue({
    ollama: { configured: true, available: true, state: 'available' },
    gemini: { configured: false, available: false, state: 'not_configured' },
    openai: { configured: true, available: null, state: 'configured' },
    groq: { configured: false, available: false, state: 'not_configured' },
    openrouter: { configured: false, available: false, state: 'not_configured' },
  });
  api.ragIndex.mockResolvedValue({ added: 1 });
  api.ragSearch.mockResolvedValue({ query: 'main', stale_files: [], configuration_stale: false,
    hits: [{ chunk: { id: 'one', path: 'a.ts', start_line: 1, end_line: 2, text: 'main' },
      rank: 1, score: 1, reason: 'graph_context',
      evidence: [{ dependency_source: 'b.ts', dependency_target: 'a.ts', line: 1,
        specifier: './a', direction: 'dependency', from_path: 'b.ts', to_path: 'a.ts', kind: 'import' }] }] });
  api.ragAsk.mockResolvedValue({ question: 'main', status: 'answered', answer: 'Found [a.ts:L1-L2]',
    citations: [{ id: 'E1', path: 'a.ts', start_line: 1, end_line: 2, chunk_id: 'one',
      reason: 'graph_context', graph_evidence: [] }], provider: 'ollama', model: 'local',
    retrieval: 'graph', evidence_count: 1, stale_files: [], message: null });
  api.githubSource.mockImplementation((_snapshot, path, start, end) =>
    `https://github.com/example/demo/blob/${'b'.repeat(40)}/${path}#L${start}-L${end}`);
});

it('links GitHub citations to the selected commit and line range', async () => {
  const user = userEvent.setup();
  render(<CodebaseChat root="gh:demo" sourceFiles={['a.ts']} onSelectFile={vi.fn()}
    github={{ repository_id: 'gh:demo', owner: 'example', repo: 'demo', commit: 'b'.repeat(40),
      requested_ref: 'main', file_count: 1, source_url: 'https://github.com/example/demo' }} />);
  await screen.findByText(/1 indexed files/);
  await user.type(await screen.findByLabelText('Chat model'), 'local');
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(await screen.findByRole('link', { name: 'E1 ↗' })).toHaveAttribute('href',
    `https://github.com/example/demo/blob/${'b'.repeat(40)}/a.ts#L1-L2`);
});

it('searches real returned chunks and opens source details', async () => {
  const onSelectFile = vi.fn();
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={onSelectFile} />);
  await screen.findByText(/1 indexed files/);
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Search' }));
  expect(api.ragSearch).toHaveBeenCalledWith(ROOT, 'main');
  await user.click(await screen.findByRole('button', { name: 'a.ts:L1-L2' }));
  expect(onSelectFile).toHaveBeenCalledWith('a.ts');
  expect(screen.getByText(/b.ts:1 → a.ts/)).toBeInTheDocument();
});

it('groups overlapping search result spans from the same file', async () => {
  api.ragSearch.mockResolvedValue({
    query: 'main', stale_files: [], configuration_stale: false,
    hits: [
      { chunk: { id: 'one', path: 'a.ts', start_line: 1, end_line: 5, text: 'one' },
        rank: 1, score: 1, reason: 'hybrid_seed', evidence: [] },
      { chunk: { id: 'two', path: 'a.ts', start_line: 3, end_line: 8, text: 'two' },
        rank: 2, score: 0.9, reason: 'graph_context', evidence: [] },
    ],
  });
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Search' }));
  expect(await screen.findByRole('button', { name: 'a.ts:L1-L8' })).toBeInTheDocument();
  expect(screen.getByText(/2 overlapping spans/)).toBeInTheDocument();
});

it('keeps indexed search available when provider discovery fails', async () => {
  api.providerDetails.mockRejectedValue(new Error('Provider status unavailable.'));
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  expect(await screen.findByText(/1 indexed files/)).toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent('Provider status unavailable.');
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Search' }));
  expect(api.ragSearch).toHaveBeenCalledWith(ROOT, 'main');
});

it('does not replace a refreshed index with a late initial status', async () => {
  let resolveInitial!: (value: object) => void;
  api.ragStatus.mockReturnValueOnce(new Promise((done) => { resolveInitial = done; }))
    .mockResolvedValueOnce({ indexed: true, state: 'ready', file_count: 2, chunk_count: 3,
      configuration_stale: false, model: 'fixture', revision: 'r1',
      model_ready: true, availability_reason: null });
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  expect(screen.getByRole('button', { name: 'Index repository' })).toBeDisabled();
  await act(async () => {
    resolveInitial({ indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
      configuration_stale: false, model: 'fixture', revision: 'r1',
      model_ready: true, availability_reason: null });
  });
  expect(await screen.findByText(/No index yet/)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Index repository' }));
  expect(await screen.findByText(/2 indexed files/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Search' })).toBeEnabled();
});

it('recovers index status after indexing fails', async () => {
  api.ragStatus
    .mockResolvedValueOnce({ indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
      configuration_stale: false, model: 'fixture', revision: 'r1',
      model_ready: true, availability_reason: null })
    .mockResolvedValueOnce({ indexed: true, state: 'ready', file_count: 1, chunk_count: 2,
      configuration_stale: false, model: 'fixture', revision: 'r1',
      model_ready: true, availability_reason: null });
  api.ragIndex.mockRejectedValue(new Error('Indexing failed.'));
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/No index yet/);
  await user.click(screen.getByRole('button', { name: 'Index repository' }));
  expect(await screen.findByText(/1 indexed files/)).toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent('Indexing failed.');
  expect(screen.getByRole('button', { name: 'Search' })).toBeEnabled();
});

it('enables keyword search in hosted mode while keeping semantic and AI chat disabled', async () => {
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: false,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: false },
      { id: 'gemini', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'openai', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'groq', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'openrouter', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
    ],
    limits: {
      session_daily: 10, ip_daily: 20, global_daily: 200, max_concurrent: 4,
      timeout_seconds: 25, max_question_chars: 1000, max_context_chars: 8000,
      max_history_turns: 6, max_output_chars: 4000,
    },
  });
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Semantic embedding search is not enabled on this hosted server. Keyword search (FTS5 · BM25) and syntax anomalies are available.',
  });
  api.providerDetails.mockResolvedValue({
    ollama: { configured: false, available: false, state: 'local_only' },
    gemini: { configured: false, available: false, state: 'not_configured' },
    openai: { configured: false, available: false, state: 'not_configured' },
    groq: { configured: false, available: false, state: 'not_configured' },
    openrouter: { configured: false, available: false, state: 'not_configured' },
  });
  const user = userEvent.setup();
  render(<CodebaseChat root="gh:demo" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted"
    github={{ repository_id: 'gh:demo', owner: 'example', repo: 'demo', commit: 'b'.repeat(40),
      requested_ref: 'main', file_count: 1, source_url: 'https://github.com/example/demo' }} />);
  expect(await screen.findByText(/No keyword index yet/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Index repository' })).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Search' })).toBeDisabled();
  // Keyword search hides AI provider, model, consent, and Ask AI controls completely!
  expect(screen.queryByLabelText('Provider')).not.toBeInTheDocument();
  expect(screen.queryByLabelText('Chat model')).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Ask AI' })).not.toBeInTheDocument();

  // Index and search using FTS5/BM25 keyword mode without any ML model or API key.
  await user.click(screen.getByRole('button', { name: 'Index repository' }));
  expect(api.lexicalIndex).toHaveBeenCalledWith('gh:demo');
  expect(await screen.findByText(/2 indexed files · 4 chunks/)).toBeInTheDocument();
  await user.type(screen.getByLabelText('Codebase question'), 'serverHealth');
  await user.click(screen.getByRole('button', { name: 'Search' }));
  expect(api.lexicalSearch).toHaveBeenCalledWith('gh:demo', 'serverHealth', 10, expect.any(AbortSignal));
  expect(await screen.findByText(/score 4\.25/)).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'src/api/client.ts:L6-L10 ↗' })).toHaveAttribute(
    'href',
    `https://github.com/example/demo/blob/${'b'.repeat(40)}/src/api/client.ts#L6-L10`,
  );
  expect(screen.getByText((_, node) =>
    node?.tagName === 'CODE' && Boolean(node.textContent?.includes('export async function serverHealth'))
  )).toBeInTheDocument();

  // AI chat tab shows provider, model, and accurate availability gating.
  await user.click(screen.getByRole('tab', { name: /^AI chat$/i }));
  expect(await screen.findByText(/Semantic embedding search is not enabled on this hosted server/)).toBeInTheDocument();
  expect(screen.getByText(/No hosted AI chat provider and model allowlist are currently configured/)).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Search' })).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Ask AI' })).toBeDisabled();
  expect(screen.getByRole('option', { name: /ollama.*Local setup required/i })).toBeDisabled();
  expect(screen.getByRole('option', { name: /gemini.*Not configured/i })).toBeDisabled();
});

it('supports hosted lexical AI chat with preview, digest consent, citations, and retry', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted semantic search disabled.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 1, chunk_count: 2, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: false },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
      { id: 'openai', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'groq', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'openrouter', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
    ],
    limits: {
      session_daily: 10, ip_daily: 20, global_daily: 200, max_concurrent: 4,
      timeout_seconds: 25, max_question_chars: 1000, max_context_chars: 8000,
      max_history_turns: 6, max_output_chars: 4000,
    },
  });
  api.lexicalAsk
    .mockRejectedValueOnce(new Error('Temporary provider error'))
    .mockResolvedValueOnce({
      question: 'How does server health work?', status: 'answered',
      answer: 'Checks /api/health [src/api/client.ts:L6-L10].',
      citations: [{ id: 'E1', path: 'src/api/client.ts', start_line: 6, end_line: 10,
        chunk_id: 'lex-1', reason: 'hybrid_seed', symbol_name: 'serverHealth',
        graph_evidence: MOCK_PREVIEW.evidence[0].graph_evidence }],
      provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'lexical_graph',
      evidence_count: 1, stale_files: [], message: null, input_tokens_estimate: 142,
    });
  const onSelectFile = vi.fn();
  const user = userEvent.setup();
  render(<CodebaseChat root="gh:demo" sourceFiles={['src/api/client.ts']} onSelectFile={onSelectFile} serverMode="hosted"
    github={{ repository_id: 'gh:demo', owner: 'example', repo: 'demo', commit: 'b'.repeat(40),
      requested_ref: 'main', file_count: 1, source_url: 'https://github.com/example/demo' }} />);
  expect(await screen.findByText(/1 indexed files · 2 chunks/)).toBeInTheDocument();
  await user.click(screen.getByRole('tab', { name: /^AI chat$/i }));
  expect(screen.getByText(/gemini · gemini-2\.0-flash/i)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: /Settings/i }));
  expect(await screen.findByRole('option', { name: 'gemini-2.0-flash' })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: /Settings/i }));
  await user.type(screen.getByLabelText('Codebase question'), 'How does server health work?');

  // Preview first -> zero LLM call, shows exact redacted excerpt + token estimate.
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  expect(api.lexicalPreview).toHaveBeenCalledTimes(1);
  expect(api.lexicalAsk).not.toHaveBeenCalled();
  expect(await screen.findByText('Review what will be shared')).toBeInTheDocument();
  expect(screen.getByText(/~142 input tokens/)).toBeInTheDocument();
  expect(screen.getByText('serverHealth')).toBeInTheDocument();
  const sendBtn = screen.getByRole('button', { name: 'Send question to AI' });
  expect(sendBtn).toBeDisabled();

  // Grant consent -> first call fails -> Retry triggers fresh preview + consent.
  await user.click(screen.getByRole('checkbox', { name: /I confirm sending/i }));
  expect(sendBtn).toBeEnabled();
  await user.click(sendBtn);
  expect(await screen.findByText('Temporary provider error')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Retry question' })).toBeInTheDocument();

  // Wait for preview state to reset after failure -> Retry asks with fresh consent.
  await user.click(screen.getByRole('checkbox', { name: /I confirm sending/i }));
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));
  expect(await screen.findByText(/AI answer · GraphRAG \(keyword \+ dependencies\)/i)).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'E1 ↗' })).toHaveAttribute(
    'href',
    `https://github.com/example/demo/blob/${'b'.repeat(40)}/src/api/client.ts#L6-L10`,
  );
  // Expandable citation excerpt works from retained preview snapshot (no extra API call).
  await user.click(screen.getByRole('button', { name: 'View excerpt' }));
  expect(screen.getByText((_, node) =>
    node?.tagName === 'CODE' && Boolean(node.textContent?.includes("return fetch('/api/health')"))
  )).toBeInTheDocument();
  expect(api.lexicalAsk).toHaveBeenLastCalledWith(
    'gh:demo', 'How does server health work?', 'gemini', 'gemini-2.0-flash', [], true, 6,
    expect.objectContaining({
      graph: true,
      expectedSnapshotId: 'snap-11112222',
      expectedEvidenceDigest: 'evdig-aaaa1111',
      expectedConsentDigest: 'csdig-bbbb2222',
    }),
  );
  // Show in graph button selects the cited file.
  await user.click(screen.getByRole('button', { name: 'Show in graph' }));
  expect(onSelectFile).toHaveBeenCalledWith('src/api/client.ts');
});

it('clears conversation history, preview, answers, and remote consent when repository changes', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'empty', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted semantic search disabled.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 1, chunk_count: 2, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: false },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
      { id: 'openai', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'groq', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
      { id: 'openrouter', state: 'not_configured', models: [], remote: true, requires_allowlist: true },
    ],
    limits: {
      session_daily: 10, ip_daily: 20, global_daily: 200, max_concurrent: 4,
      timeout_seconds: 25, max_question_chars: 1000, max_context_chars: 8000,
      max_history_turns: 6, max_output_chars: 4000,
    },
  });
  const user = userEvent.setup();
  const { rerender } = render(
    <CodebaseChat root="gh:repo-a" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />,
  );
  expect(await screen.findByText(/1 indexed files · 2 chunks/)).toBeInTheDocument();
  await user.click(screen.getByRole('tab', { name: /^AI chat$/i }));
  await user.type(screen.getByLabelText('Codebase question'), 'How does server health work?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  await screen.findByText('Review what will be shared');
  await user.click(screen.getByRole('checkbox', { name: /I confirm sending/i }));
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));
  expect(await screen.findByText(/Checks \/api\/health/)).toBeInTheDocument();

  // Switching repository clears previous answers, history, and preview/consent.
  rerender(
    <CodebaseChat root="gh:repo-b" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />,
  );
  expect(await screen.findByText(/1 indexed files · 2 chunks/)).toBeInTheDocument();
  await user.click(screen.getByRole('tab', { name: /^AI chat$/i }));
  expect(screen.queryByText(/Checks \/api\/health/)).not.toBeInTheDocument();
  expect(screen.queryByLabelText('Evidence preview')).not.toBeInTheDocument();
  expect(screen.getByLabelText('Conversation history count')).toHaveTextContent('0/6');
});

it('requires remote consent, supports follow-up history and reset', async () => {
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.selectOptions(await screen.findByLabelText('Provider'), 'openai');
  await user.type(screen.getByLabelText('Chat model'), 'remote-model');
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(screen.getByRole('alert')).toHaveTextContent('Confirm source sharing');
  expect(api.ragAsk).not.toHaveBeenCalled();
  await user.click(screen.getByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(await screen.findByRole('button', { name: 'E1' })).toBeInTheDocument();
  expect(api.ragAsk).toHaveBeenCalledWith(ROOT, 'main', 'openai', 'remote-model', [], true);
  await user.click(screen.getByRole('checkbox'));
  await user.type(screen.getByLabelText('Codebase question'), 'follow-up');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(api.ragAsk).toHaveBeenLastCalledWith(ROOT, 'follow-up', 'openai', 'remote-model',
    [{ role: 'user', content: 'main' }, { role: 'assistant', content: 'Found [a.ts:L1-L2]' }], true);
  await user.click(screen.getByRole('button', { name: 'Reset conversation' }));
  expect(screen.queryByRole('button', { name: 'E1' })).not.toBeInTheDocument();
});

it('shows one clickable source citation for duplicate source spans', async () => {
  api.ragAsk.mockResolvedValue({ question: 'main', status: 'answered', answer: 'Same source [a.ts:L1-L2]',
    citations: [
      { id: 'E1', path: 'a.ts', start_line: 1, end_line: 2, chunk_id: 'one', reason: 'hybrid_seed', graph_evidence: [] },
      { id: 'E2', path: 'a.ts', start_line: 1, end_line: 2, chunk_id: 'two', reason: 'graph_context', graph_evidence: [] },
    ], provider: 'ollama', model: 'local', retrieval: 'graph', evidence_count: 2, stale_files: [], message: null });
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.type(await screen.findByLabelText('Chat model'), 'local');
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(await screen.findByRole('button', { name: 'E1' })).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'E2' })).not.toBeInTheDocument();
});

it('shows stale index and provider failure without inventing an answer', async () => {
  api.ragStatus.mockResolvedValue({ indexed: true, file_count: 1, chunk_count: 1,
    configuration_stale: true, model: 'fixture', revision: 'r1' });
  api.ragAsk.mockResolvedValue({ question: 'main', status: 'provider_error', answer: '',
    citations: [], provider: 'ollama', model: 'local', retrieval: 'graph',
    evidence_count: 1, stale_files: ['a.ts'], message: 'LLM service is unavailable' });
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  expect(await screen.findByText(/Model or parser changed/)).toBeInTheDocument();
  await user.type(await screen.findByLabelText('Chat model'), 'local');
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(await screen.findByText('LLM service is unavailable')).toBeInTheDocument();
  expect(screen.getByText('Stale files: a.ts')).toBeInTheDocument();
});

it('keeps oversized answers out of follow-up history', async () => {
  api.ragAsk.mockResolvedValue({ question: 'first', status: 'answered',
    answer: 'A'.repeat(4097), citations: [], provider: 'ollama', model: 'local',
    retrieval: 'graph', evidence_count: 1, stale_files: [], message: null });
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.type(await screen.findByLabelText('Chat model'), 'local');
  await user.type(screen.getByLabelText('Codebase question'), 'first');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  await screen.findByText('A'.repeat(4097));
  await user.type(screen.getByLabelText('Codebase question'), 'follow-up');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(api.ragAsk).toHaveBeenLastCalledWith(ROOT, 'follow-up', 'ollama', 'local', [], false);
});

it('blocks reset and question edits while a request is pending', async () => {
  let resolve!: (value: object) => void;
  api.ragAsk.mockReturnValue(new Promise((done) => { resolve = done; }));
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.type(await screen.findByLabelText('Chat model'), 'local');
  await user.type(screen.getByLabelText('Codebase question'), 'first');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(screen.getByRole('button', { name: 'Reset conversation' })).toBeDisabled();
  expect(screen.getByLabelText('Codebase question')).toBeDisabled();
  resolve({ question: 'first', status: 'answered', answer: 'Found [a.ts:L1-L2]',
    citations: [], provider: 'ollama', model: 'local', retrieval: 'graph',
    evidence_count: 1, stale_files: [], message: null });
  expect(await screen.findByText('Found [a.ts:L1-L2]')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Reset conversation' })).toBeEnabled();
});

it('clears previous keyword results immediately, shows skeleton, and ignores stale responses on repo switch', async () => {
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 1, chunk_count: 2, configuration_stale: false,
  });
  let resolveSecond!: (value: object) => void;
  api.lexicalSearch
    .mockResolvedValueOnce({
      query: 'first', mode: 'lexical', stale_files: [], configuration_stale: false, missing_embeddings: 0,
      hits: [{
        chunk: { id: 'lex-1', path: 'src/api/client.ts', kind: 'function', name: 'serverHealth',
          start_line: 6, end_line: 10, text: 'export async function serverHealth() {}' },
        rank: 1, score: 1 / 61, lexical_rank: 1, lexical_score: 4.25,
        semantic_rank: null, semantic_score: null,
      }],
    })
    .mockImplementationOnce(() => new Promise((resolve) => { resolveSecond = resolve; }));

  const user = userEvent.setup();
  const { rerender } = render(
    <CodebaseChat root="gh:repo-a" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />,
  );
  expect(await screen.findByText(/1 indexed files · 2 chunks/)).toBeInTheDocument();
  const input = screen.getByLabelText('Codebase question');
  await user.type(input, 'first');
  await user.click(screen.getByRole('button', { name: 'Search' }));
  expect(await screen.findByText(/score 4\.25/)).toBeInTheDocument();

  // Start second search -> old hit disappears immediately and skeleton renders.
  await user.clear(input);
  await user.type(input, 'second');
  await user.click(screen.getByRole('button', { name: 'Search' }));
  expect(screen.queryByText(/score 4\.25/)).not.toBeInTheDocument();
  expect(screen.getByRole('status', { name: 'Searching repository…' })).toBeInTheDocument();

  // Switch repository before second search completes -> stale response must be ignored!
  rerender(
    <CodebaseChat root="gh:repo-b" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />,
  );
  resolveSecond({
    query: 'second', mode: 'lexical', stale_files: [], configuration_stale: false, missing_embeddings: 0,
    hits: [{
      chunk: { id: 'lex-stale', path: 'src/api/client.ts', kind: 'function', name: 'staleResult',
        start_line: 1, end_line: 3, text: 'export function staleResult() {}' },
      rank: 1, score: 1 / 61, lexical_rank: 1, lexical_score: 9.99,
      semantic_rank: null, semantic_score: null,
    }],
  });
  await Promise.resolve();
  expect(screen.queryByText(/staleResult/)).not.toBeInTheDocument();
  expect(screen.queryByText(/score 9\.99/)).not.toBeInTheDocument();
});

it('indexes and refreshes via lexical API on the AI chat tab in hosted mode (never ragIndex)', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: false, state: 'missing', mode: 'lexical', lexical_ready: true,
    file_count: 0, chunk_count: 0, configuration_stale: false,
  });
  api.lexicalIndex.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });

  const user = userEvent.setup();
  render(<CodebaseChat root="gh:hosted" sourceFiles={['a.ts']} onSelectFile={vi.fn()} serverMode="hosted" />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await user.click(await screen.findByRole('button', { name: 'Index repository' }));
  expect(api.lexicalIndex).toHaveBeenCalledWith('gh:hosted');
  expect(api.ragIndex).not.toHaveBeenCalled();

  await user.click(await screen.findByRole('button', { name: 'Refresh index' }));
  expect(api.lexicalIndex).toHaveBeenCalledTimes(2);
  expect(api.ragIndex).not.toHaveBeenCalled();
});

it('guides re-consent after preview when retrying a failed remote ask and clears stale model on provider switch', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: true },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
      { id: 'groq', state: 'configured', models: [], remote: true, requires_allowlist: true },
    ],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 },
  });
  api.lexicalAsk
    .mockRejectedValueOnce(new Error('Upstream timeout'))
    .mockResolvedValueOnce({
      question: 'Where is health?', status: 'answered', answer: 'In client.ts [src/api/client.ts:L6-L10]',
      citations: [{ id: 'E1', path: 'src/api/client.ts', start_line: 6, end_line: 10,
        chunk_id: 'lex-1', reason: 'hybrid_seed', graph_evidence: [] }],
      provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'lexical_graph',
      evidence_count: 1, stale_files: [], message: null,
    });

  const user = userEvent.setup();
  render(<CodebaseChat root="gh:hosted" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await screen.findByText(/2 indexed files/);
  await user.click(screen.getByRole('button', { name: /Settings/i }));
  expect(screen.getByLabelText('Chat model')).toHaveValue('gemini-2.0-flash');

  // Switch provider to groq (no models configured) -> stale gemini model must be cleared!
  await user.selectOptions(screen.getByLabelText('Provider'), 'groq');
  expect(screen.getByLabelText('Chat model')).toHaveValue('');
  await user.selectOptions(screen.getByLabelText('Provider'), 'gemini');
  expect(screen.getByLabelText('Chat model')).toHaveValue('gemini-2.0-flash');

  // Preview -> consent -> fail -> consent resets and Retry asks for fresh consent.
  await user.type(screen.getByLabelText('Codebase question'), 'Where is health?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  await screen.findByText('Review what will be shared');
  const consentBox = screen.getByRole('checkbox', { name: /I confirm sending/i });
  await user.click(consentBox);
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Upstream timeout');
  expect(consentBox).not.toBeChecked();

  await user.click(screen.getByRole('button', { name: 'Retry question' }));
  expect(api.lexicalAsk).toHaveBeenCalledTimes(1);
  expect(consentBox).toHaveFocus();
  expect(screen.getByRole('alert')).toHaveTextContent('Please re-confirm source sharing');

  await user.click(consentBox);
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));
  expect(await screen.findByText(/In client\.ts/)).toBeInTheDocument();
  expect(api.lexicalAsk).toHaveBeenCalledTimes(2);
  expect(api.lexicalAsk.mock.calls[1][5]).toBe(true);
});

it('handles HTTP 409 by clearing consent and automatically refreshing preview', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: true },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
    ],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 },
  });
  api.lexicalPreview
    .mockResolvedValueOnce(MOCK_PREVIEW)
    .mockResolvedValueOnce({
      ...MOCK_PREVIEW,
      snapshot_id: 'snap-refreshed-2',
      evidence_digest: 'evdig-refreshed-2',
      consent_digest: 'csdig-refreshed-2',
      input_tokens_estimate: 168,
    });
  api.lexicalAsk.mockRejectedValueOnce(new api.ApiError('Evidence changed since preview', 409));

  const user = userEvent.setup();
  render(<CodebaseChat root="gh:hosted" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await screen.findByText(/2 indexed files/);
  await user.type(screen.getByLabelText('Codebase question'), 'How does server health work?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  await screen.findByText(/~142 input tokens/);
  await user.click(screen.getByRole('checkbox', { name: /I confirm sending/i }));
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));

  // 409 auto-refreshes preview, displays warning banner, and clears consent!
  expect(await screen.findByRole('alert')).toHaveTextContent(/changed since your preview/i);
  expect(screen.getByText(/~168 input tokens/)).toBeInTheDocument();
  expect(screen.getByRole('checkbox', { name: /I confirm sending/i })).not.toBeChecked();
  expect(api.lexicalPreview).toHaveBeenCalledTimes(2);
});

it('forwards browser hybrid chunk hints, invalidates consent on input changes, and discloses history', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: true },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash', 'gemini-2.5-flash'], remote: true, requires_allowlist: true },
    ],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 },
  });
  const fakeEngine = {
    search: vi.fn().mockResolvedValue({
      query: 'How does server health work?', model: 'm', revision: 'r', stale_files: [],
      hits: [{
        chunk: { id: 'hint-chunk-1', path: 'src/api/client.ts', kind: 'function', name: 'serverHealth',
          start_line: 6, end_line: 10, text: 'export async function serverHealth() {}' },
        score: 0.91, graph_context: { imports: [], dependents: [] },
      }],
    }),
  };
  api.lexicalSearch.mockResolvedValue({
    query: 'How does server health work?', mode: 'lexical', stale_files: [], configuration_stale: false, missing_embeddings: 0,
    hits: [{
      chunk: { id: 'hint-chunk-1', path: 'src/api/client.ts', kind: 'function', name: 'serverHealth',
        start_line: 6, end_line: 10, text: 'export async function serverHealth() {}' },
      rank: 1, score: 0.5, lexical_rank: 1, lexical_score: 5.0, semantic_rank: null, semantic_score: null,
    }],
  });
  api.lexicalPreview.mockResolvedValue({
    ...MOCK_PREVIEW,
    retrieval: 'browser_hybrid_graph',
    hints_accepted: 1,
    hints_rejected: 0,
  });
  api.lexicalAsk.mockResolvedValue({
    question: 'How does server health work?', status: 'answered',
    answer: 'Checks health [src/api/client.ts:L6-L10].',
    citations: [{ id: 'E1', path: 'src/api/client.ts', start_line: 6, end_line: 10,
      chunk_id: 'hint-chunk-1', reason: 'hybrid_seed', graph_evidence: [] }],
    provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'browser_hybrid_graph',
    evidence_count: 1, stale_files: [], message: null,
  });

  const user = userEvent.setup();
  render(<CodebaseChat
    root="gh:hosted"
    sourceFiles={['src/api/client.ts']}
    onSelectFile={vi.fn()}
    serverMode="hosted"
    browserSemantic={{ root: 'gh:hosted', ready: true, count: 12, engine: fakeEngine as never }}
  />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  expect(await screen.findByText(/Browser hybrid \+ GraphRAG/)).toBeInTheDocument();

  const input = screen.getByLabelText('Codebase question');
  await user.type(input, 'How does server health work?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  expect(await screen.findByText(/1 browser hint used/i)).toBeInTheDocument();
  expect(api.lexicalPreview).toHaveBeenCalledWith(expect.objectContaining({
    hintChunkIds: ['hint-chunk-1'],
    graph: true,
  }));

  // Consent resets immediately when user changes model or edits question!
  const consentBox = screen.getByRole('checkbox', { name: /I confirm sending/i });
  await user.click(consentBox);
  expect(consentBox).toBeChecked();
  await user.click(screen.getByRole('button', { name: /Settings/i }));
  await user.selectOptions(screen.getByLabelText('Chat model'), 'gemini-2.5-flash');
  expect(consentBox).not.toBeChecked();
  expect(screen.getByText(/Inputs changed since this preview/i)).toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText('Chat model'), 'gemini-2.0-flash');

  // Send first turn -> follow-up preview discloses shared conversation history!
  await user.click(consentBox);
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));
  expect(await screen.findByText(/Checks health/)).toBeInTheDocument();
  expect(screen.getByLabelText('Conversation history count')).toHaveTextContent('2/6');

  await user.type(input, 'And what calls it?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  expect(await screen.findByRole('button', { name: /Also sharing 2 prior conversation turns/i })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: /Also sharing 2 prior conversation turns/i }));
  expect(within(screen.getByLabelText('Evidence preview')).getByText(/Checks health \[src\/api\/client\.ts:L6-L10\]\./)).toBeInTheDocument();
});

it('falls back gracefully when browser semantic engine throws, and renders honest insufficient evidence & provider errors', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: true },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
    ],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 },
  });
  const brokenEngine = { search: vi.fn().mockRejectedValue(new Error('Worker died')) };
  api.lexicalPreview
    .mockResolvedValueOnce({
      ...MOCK_PREVIEW,
      status: 'insufficient_evidence',
      evidence: [],
      evidence_count: 0,
      abstention_reason: 'no_evidence',
      message: null,
    })
    .mockResolvedValueOnce(MOCK_PREVIEW);
  api.lexicalAsk.mockResolvedValueOnce({
    question: 'How does server health work?', status: 'provider_error', answer: '',
    citations: [], provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'lexical_graph',
    evidence_count: 1, stale_files: [], message: 'HTTP 502 Bad Gateway', error_code: 'provider_unavailable',
  });

  const user = userEvent.setup();
  render(<CodebaseChat
    root="gh:hosted"
    sourceFiles={['src/api/client.ts']}
    onSelectFile={vi.fn()}
    serverMode="hosted"
    browserSemantic={{ root: 'gh:hosted', ready: true, count: 5, engine: brokenEngine as never }}
  />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await screen.findByText(/2 indexed files/);
  await user.type(screen.getByLabelText('Codebase question'), 'credit cards?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));

  // Graceful fallback message + honest insufficient evidence (no Send button shown!).
  expect(await screen.findByText(/fell back to keyword GraphRAG/i)).toBeInTheDocument();
  expect(screen.getByText('Not enough code evidence found')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Send question to AI' })).not.toBeInTheDocument();

  // Provider 502/503/504 error explains uncertain execution status plainly.
  await user.clear(screen.getByLabelText('Codebase question'));
  await user.type(screen.getByLabelText('Codebase question'), 'How does server health work?');
  await user.click(screen.getByRole('button', { name: 'Refresh preview' }));
  await screen.findByText('Review what will be shared');
  await user.click(screen.getByRole('checkbox', { name: /I confirm sending/i }));
  await user.click(screen.getByRole('button', { name: 'Send question to AI' }));
  expect(await screen.findByText(/may or may not have processed this request/i)).toBeInTheDocument();
  expect(screen.getByText('Could not answer')).toBeInTheDocument();
});

it('supports cancelling an in-flight evidence preview without losing the question', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: true },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
    ],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 },
  });
  api.lexicalPreview.mockImplementation(() => new Promise(() => {}));

  const user = userEvent.setup();
  render(<CodebaseChat root="gh:hosted" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await screen.findByText(/2 indexed files/);
  const input = screen.getByLabelText('Codebase question');
  await user.type(input, 'How does auth work?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  expect(await screen.findByRole('button', { name: 'Cancel' })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Request cancelled.');
  expect(input).toHaveValue('How does auth work?');
  expect(input).toBeEnabled();
});

it('prevents duplicate requests during active streaming, cancels cleanly, revokes consent on cancel, and invalidates consent on traversal change', async () => {
  api.ragStatus.mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'fixture', revision: 'r1',
    ml_extra_installed: false, model_cached: false, model_ready: false,
    availability_reason: 'Hosted server disables ML.',
  });
  api.lexicalStatus.mockResolvedValue({
    indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 6, configuration_stale: false,
  });
  api.lexicalChatConfig.mockResolvedValue({
    hosted: true, enabled: true,
    providers: [
      { id: 'ollama', state: 'local_only', models: [], remote: false, requires_allowlist: true },
      { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
    ],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 },
  });
  api.lexicalPreview.mockResolvedValue(MOCK_PREVIEW);
  api.lexicalAsk.mockImplementation(() => new Promise(() => {}));

  const user = userEvent.setup();
  render(<CodebaseChat root="gh:hosted" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await screen.findByText(/2 indexed files/);
  await user.type(screen.getByLabelText('Codebase question'), 'How does server health work?');
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  await screen.findByText('Review what will be shared');

  // Changing traversal direction immediately invalidates remote consent.
  const consentBox = screen.getByRole('checkbox', { name: /I confirm sending/i });
  await user.click(consentBox);
  expect(consentBox).toBeChecked();
  await user.click(screen.getByRole('button', { name: /Settings/i }));
  await user.selectOptions(screen.getByLabelText('Graph traversal direction'), 'dependents');
  expect(consentBox).not.toBeChecked();
  expect(screen.getByText(/Inputs changed since this preview/i)).toBeInTheDocument();

  // Re-preview with new direction, consent, and start an active stream.
  await user.click(screen.getByRole('button', { name: 'Refresh preview' }));
  await screen.findByText('Review what will be shared');
  await user.click(screen.getByRole('checkbox', { name: /I confirm sending/i }));
  const sendBtn = screen.getByRole('button', { name: 'Send question to AI' });
  await user.click(sendBtn);

  // While streaming: LiveProgressBar visible, Send & composer disabled (duplicate request prevented).
  expect(await screen.findByLabelText('Answer generation progress')).toBeInTheDocument();
  expect(sendBtn).toBeDisabled();
  expect(screen.getByLabelText('Codebase question')).toBeDisabled();
  expect(api.lexicalAsk).toHaveBeenCalledTimes(1);

  // Cancelling stops local stream, clears progress bar, and revokes consent in finally.
  await user.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Request cancelled.');
  expect(screen.queryByLabelText('Answer generation progress')).not.toBeInTheDocument();
  expect(screen.getByRole('checkbox', { name: /I confirm sending/i })).not.toBeChecked();
  expect(api.lexicalAsk).toHaveBeenCalledTimes(1);
});

it('starts on the provider and model the server has configured', async () => {
  api.lexicalChatConfig.mockResolvedValue({
    hosted: false, enabled: true,
    providers: [
      { id: 'ollama', state: 'available', models: [], remote: false, requires_allowlist: false },
      { id: 'openai', state: 'configured', models: ['configured-model'], remote: true, requires_allowlist: false },
    ],
    limits: { max_question_chars: 4096, max_context_chars: 12000, max_history_turns: 20, max_output_chars: 16000 },
  });
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.type(screen.getByLabelText('Codebase question'), 'main');
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  // Choosing the default does not consent for the reader.
  expect(screen.getByRole('alert')).toHaveTextContent('Confirm source sharing');
  expect(api.ragAsk).not.toHaveBeenCalled();
  await user.click(screen.getByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Ask' }));
  expect(api.ragAsk).toHaveBeenCalledWith(ROOT, 'main', 'openai', 'configured-model', [], true);
});
