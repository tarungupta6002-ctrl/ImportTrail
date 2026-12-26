import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { CodebaseChat } from './CodebaseChat';

const api = vi.hoisted(() => ({
  lexicalStatus: vi.fn(), lexicalIndex: vi.fn(), lexicalSearch: vi.fn(),
  lexicalChatConfig: vi.fn(), lexicalAsk: vi.fn(),
  ragStatus: vi.fn(), providerStatus: vi.fn(), providerDetails: vi.fn(), ragIndex: vi.fn(),
  ragSearch: vi.fn(), ragAsk: vi.fn(), githubSource: vi.fn(),
}));
vi.mock('../api/client', () => api);
const ROOT = String.raw`C:\repo`;

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset();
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
  await user.type(screen.getByLabelText('Chat model'), 'local');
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
  expect(api.lexicalSearch).toHaveBeenCalledWith('gh:demo', 'serverHealth');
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
  expect(screen.getByRole('button', { name: 'Search' })).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Ask AI' })).toBeDisabled();
  expect(screen.getByRole('option', { name: /ollama.*Local setup required/i })).toBeDisabled();
  expect(screen.getByRole('option', { name: /gemini.*Not configured/i })).toBeDisabled();
});

it('supports hosted lexical AI chat with allowlisted model, consent, citations, and retry', async () => {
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
        chunk_id: 'lex-1', reason: 'lexical_match', graph_evidence: [] }],
      provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'lexical',
      evidence_count: 1, stale_files: [], message: null,
    });
  const user = userEvent.setup();
  render(<CodebaseChat root="gh:demo" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted"
    github={{ repository_id: 'gh:demo', owner: 'example', repo: 'demo', commit: 'b'.repeat(40),
      requested_ref: 'main', file_count: 1, source_url: 'https://github.com/example/demo' }} />);
  expect(await screen.findByText(/1 indexed files · 2 chunks/)).toBeInTheDocument();
  await user.click(screen.getByRole('tab', { name: /^AI chat$/i }));
  expect(await screen.findByRole('option', { name: 'gemini-2.0-flash' })).toBeInTheDocument();
  await user.type(screen.getByLabelText('Codebase question'), 'How does server health work?');
  // Missing consent blocks call.
  await user.click(screen.getByRole('button', { name: 'Ask AI' }));
  expect(screen.getByRole('alert')).toHaveTextContent('Confirm source sharing');
  expect(api.lexicalAsk).not.toHaveBeenCalled();

  // Grant consent -> first call fails -> Retry succeeds after fresh consent.
  await user.click(screen.getByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Ask AI' }));
  expect(await screen.findByText('Temporary provider error')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Retry question' })).toBeInTheDocument();
  await user.click(screen.getByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Retry question' }));
  expect(await screen.findByText(/grounded on keyword search/i)).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'E1 ↗' })).toHaveAttribute(
    'href',
    `https://github.com/example/demo/blob/${'b'.repeat(40)}/src/api/client.ts#L6-L10`,
  );
  expect(api.lexicalAsk).toHaveBeenLastCalledWith(
    'gh:demo', 'How does server health work?', 'gemini', 'gemini-2.0-flash', [], true,
  );
});

it('clears conversation history, answers, and remote consent when repository changes', async () => {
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
  await user.click(screen.getByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Ask AI' }));
  expect(await screen.findByText(/Checks \/api\/health/)).toBeInTheDocument();
  await user.click(screen.getByRole('checkbox'));
  expect(screen.getByRole('checkbox')).toBeChecked();

  // Switching repository clears previous answers and resets consent.
  rerender(
    <CodebaseChat root="gh:repo-b" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />,
  );
  expect(await screen.findByText(/1 indexed files · 2 chunks/)).toBeInTheDocument();
  await user.click(screen.getByRole('tab', { name: /^AI chat$/i }));
  expect(screen.queryByText(/Checks \/api\/health/)).not.toBeInTheDocument();
  expect(screen.getByRole('checkbox')).not.toBeChecked();
});

it('requires remote consent, supports follow-up history and reset', async () => {
  const user = userEvent.setup();
  render(<CodebaseChat root={ROOT} sourceFiles={['a.ts']} onSelectFile={vi.fn()} />);
  await screen.findByText(/1 indexed files/);
  await user.selectOptions(screen.getByLabelText('Provider'), 'openai');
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
  await user.type(screen.getByLabelText('Chat model'), 'local');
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
  await user.type(screen.getByLabelText('Chat model'), 'local');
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
  await user.type(screen.getByLabelText('Chat model'), 'local');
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
  await user.type(screen.getByLabelText('Chat model'), 'local');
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

it('guides re-consent before retrying a failed remote ask and clears stale model on provider switch', async () => {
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
        chunk_id: 'lex-1', reason: 'lexical_match', graph_evidence: [] }],
      provider: 'gemini', model: 'gemini-2.0-flash', retrieval: 'lexical',
      evidence_count: 1, stale_files: [], message: null,
    });

  const user = userEvent.setup();
  render(<CodebaseChat root="gh:hosted" sourceFiles={['src/api/client.ts']} onSelectFile={vi.fn()} serverMode="hosted" />);
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  await screen.findByText(/2 indexed files/);
  expect(screen.getByLabelText('Chat model')).toHaveValue('gemini-2.0-flash');

  // Switch provider to groq (no models configured) -> stale gemini model must be cleared!
  await user.selectOptions(screen.getByLabelText('Provider'), 'groq');
  expect(screen.getByLabelText('Chat model')).toHaveValue('');
  await user.selectOptions(screen.getByLabelText('Provider'), 'gemini');
  expect(screen.getByLabelText('Chat model')).toHaveValue('gemini-2.0-flash');

  // Fail remote ask -> consent auto-resets and Retry asks user to re-confirm consent first!
  const consentBox = screen.getByRole('checkbox');
  await user.click(consentBox);
  await user.type(screen.getByLabelText('Codebase question'), 'Where is health?');
  await user.click(screen.getByRole('button', { name: 'Ask AI' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Upstream timeout');
  expect(consentBox).not.toBeChecked();

  await user.click(screen.getByRole('button', { name: 'Retry question' }));
  expect(api.lexicalAsk).toHaveBeenCalledTimes(1);
  expect(consentBox).toHaveFocus();
  expect(screen.getByRole('alert')).toHaveTextContent('Please re-confirm source sharing');

  // Re-check consent -> Retry succeeds with explicit per-question consent!
  await user.click(consentBox);
  await user.click(screen.getByRole('button', { name: 'Retry question' }));
  expect(await screen.findByText(/In client\.ts/)).toBeInTheDocument();
  expect(api.lexicalAsk).toHaveBeenCalledTimes(2);
  expect(api.lexicalAsk.mock.calls[1][5]).toBe(true);
});
