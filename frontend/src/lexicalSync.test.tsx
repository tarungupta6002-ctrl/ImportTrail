/** Integration tests verifying bidirectional lexical index sync inside StudioPage. */
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { StudioPage } from './StudioPage';
import { report } from './test/fixture';
import type { LexicalStatus } from './api/types';

const api = vi.hoisted(() => ({
  analyzeRepository: vi.fn(),
  analyzeImpact: vi.fn(),
  importGitHub: vi.fn(),
  refreshGitHub: vi.fn(),
  lexicalStatus: vi.fn(),
  lexicalIndex: vi.fn(),
  lexicalSearch: vi.fn(),
  lexicalChatConfig: vi.fn(),
  lexicalAsk: vi.fn(),
  mlStatus: vi.fn(),
  mlLexicalSimilar: vi.fn(),
  mlLexicalClusters: vi.fn(),
  mlLexicalChunks: vi.fn(),
  mlAnomalies: vi.fn(),
  ragStatus: vi.fn(),
  providerDetails: vi.fn(),
  providerStatus: vi.fn(),
}));

vi.mock('./api/client', () => ({
  ...api,
  githubSource: (_s: object, path: string, l1 = 1, l2 = 1) => `https://github.com/example/demo/blob/abc/${path}#L${l1}-L${l2}`,
}));
vi.mock('./components/GraphCanvas', () => ({
  GraphCanvas: ({ onSelect }: { onSelect: (id: string) => void }) => (
    <button type="button" onClick={() => onSelect('a.ts')}>Select a.ts</button>
  ),
}));

const NOT_INDEXED: LexicalStatus = {
  indexed: false,
  state: 'missing',
  file_count: 0,
  chunk_count: 0,
  configuration_stale: false,
  mode: 'lexical',
  lexical_ready: true,
};
const INDEXED_V1: LexicalStatus = {
  indexed: true,
  state: 'ready',
  file_count: 20,
  chunk_count: 106,
  configuration_stale: false,
  mode: 'lexical',
  lexical_ready: true,
};
const INDEXED_V2: LexicalStatus = {
  indexed: true,
  state: 'ready',
  file_count: 22,
  chunk_count: 112,
  configuration_stale: false,
  mode: 'lexical',
  lexical_ready: true,
};

function setupDefaults() {
  Object.values(api).forEach((fn) => fn.mockReset());
  api.importGitHub.mockResolvedValue({
    repository_id: 'gh:repo1',
    owner: 'example',
    repo: 'demo',
    commit: 'a'.repeat(40),
    requested_ref: 'main',
    file_count: 2,
    source_url: `https://github.com/example/demo/tree/${'a'.repeat(40)}`,
  });
  api.analyzeRepository.mockResolvedValue({ ...report, root: 'gh:repo1' });
  api.lexicalStatus.mockResolvedValue(NOT_INDEXED);
  api.lexicalChatConfig.mockResolvedValue({
    enabled: false,
    providers: [],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 4096 },
  });
  api.mlStatus.mockResolvedValue({
    indexed: false,
    state: 'missing',
    file_count: 0,
    chunk_count: 0,
    configuration_stale: false,
    model: 'none',
    revision: 'none',
    model_ready: false,
  });
  api.ragStatus.mockResolvedValue({
    indexed: false,
    state: 'missing',
    file_count: 0,
    chunk_count: 0,
    configuration_stale: false,
    model_ready: false,
    availability_reason: 'Hosted semantic search disabled.',
  });
  api.providerDetails.mockResolvedValue({
    ollama: { configured: false, available: false, state: 'local_only' },
    gemini: { configured: false, available: false, state: 'not_configured' },
    openai: { configured: false, available: false, state: 'not_configured' },
    groq: { configured: false, available: false, state: 'not_configured' },
    openrouter: { configured: false, available: false, state: 'not_configured' },
  });
}

beforeEach(setupDefaults);

it('syncs ML Insights indexing into CodebaseChat immediately, fetches status once, and prevents duplicate indexing', async () => {
  let resolveIndex!: (value: LexicalStatus) => void;
  api.lexicalIndex.mockImplementation(() => new Promise<LexicalStatus>((resolve) => { resolveIndex = resolve; }));

  const user = userEvent.setup();
  render(<StudioPage serverMode="hosted" />);

  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/demo');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));

  const ml = await screen.findByLabelText('ML insights', {}, { timeout: 8000 });
  const chat = await screen.findByLabelText('Codebase chat');

  // Shared status fetched once across both panels (no duplicate polling).
  await waitFor(() => expect(within(chat).getByText(/No keyword index yet\./)).toBeInTheDocument());
  expect(within(ml).getByText(/No keyword index yet\./)).toBeInTheDocument();
  expect(api.lexicalStatus).toHaveBeenCalledTimes(1);
  expect(within(chat).getByLabelText('Codebase question')).toBeDisabled();

  // Keep a file selected to verify unrelated workspace state is preserved.
  await user.click(screen.getByRole('button', { name: 'Select a.ts' }));
  expect(screen.getByRole('complementary', { name: 'Node details' })).toBeInTheDocument();

  // Start indexing from ML Insights -> both buttons show Indexing… and disable while in flight!
  await user.click(within(ml).getByRole('button', { name: 'Index repository' }));
  expect(within(chat).getByRole('button', { name: 'Indexing…' })).toBeDisabled();
  expect(within(ml).getByRole('button', { name: 'Indexing…' })).toBeDisabled();

  // Finish indexing -> BOTH panels update instantly with NO navigation/reload!
  resolveIndex(INDEXED_V1);
  expect(await within(ml).findByText(/20 indexed files · 106 chunks/)).toBeInTheDocument();
  expect(await within(chat).findByText(/20 indexed files · 106 chunks/)).toBeInTheDocument();
  expect(within(chat).getByLabelText('Codebase question')).toBeEnabled();
  expect(within(chat).getByRole('button', { name: 'Search' })).toBeEnabled();
  expect(within(chat).getByRole('button', { name: 'Refresh index' })).toBeEnabled();
  // Unrelated graph inspector selection stayed intact.
  expect(screen.getByRole('complementary', { name: 'Node details' })).toBeInTheDocument();
  expect(api.lexicalIndex).toHaveBeenCalledTimes(1);
});

it('syncs CodebaseChat indexing back into ML Insights and recovers cleanly on failure', async () => {
  api.lexicalIndex
    .mockResolvedValueOnce(INDEXED_V1)
    .mockRejectedValueOnce(new Error('Snapshot expired'))
    .mockResolvedValueOnce(INDEXED_V2);

  const user = userEvent.setup();
  render(<StudioPage serverMode="hosted" />);

  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/demo');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));

  const ml = await screen.findByLabelText('ML insights', {}, { timeout: 8000 });
  const chat = await screen.findByLabelText('Codebase chat');
  await waitFor(() => expect(within(chat).getByRole('button', { name: 'Index repository' })).toBeEnabled());

  // Index from CodebaseChat -> ML Insights updates immediately!
  await user.click(within(chat).getByRole('button', { name: 'Index repository' }));
  expect(await within(ml).findByText(/20 indexed files · 106 chunks/)).toBeInTheDocument();
  expect(within(ml).getByRole('button', { name: 'Refresh keyword index' })).toBeInTheDocument();
  expect(within(ml).getByRole('button', { name: 'Find pairs' })).toBeEnabled();

  // Refresh fails -> refreshes status once and keeps error visible.
  api.lexicalStatus.mockResolvedValueOnce(NOT_INDEXED);
  await user.click(within(chat).getByRole('button', { name: 'Refresh index' }));
  expect(await within(chat).findByRole('alert')).toHaveTextContent('Snapshot expired');
  expect(await within(ml).findByText(/No keyword index yet\./)).toBeInTheDocument();

  // Retry succeeds -> both panels recover to v2.
  await user.click(within(chat).getByRole('button', { name: 'Index repository' }));
  expect(await within(ml).findByText(/22 indexed files · 112 chunks/)).toBeInTheDocument();
  expect(await within(chat).findByText(/22 indexed files · 112 chunks/)).toBeInTheDocument();
});

it('ignores stale lexical status responses after switching repositories', async () => {
  let resolveOldStatus!: (value: LexicalStatus) => void;
  api.lexicalStatus
    .mockImplementationOnce(() => new Promise<LexicalStatus>((resolve) => { resolveOldStatus = resolve; }))
    .mockResolvedValueOnce(NOT_INDEXED);

  const user = userEvent.setup();
  render(<StudioPage serverMode="hosted" />);

  // Repo 1
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/repo1');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  await screen.findByLabelText('ML insights', {}, { timeout: 8000 });

  // Switch to Repo 2 via New analysis before Repo 1 status finishes
  api.importGitHub.mockResolvedValueOnce({
    repository_id: 'gh:repo2',
    owner: 'example',
    repo: 'repo2',
    commit: 'b'.repeat(40),
    requested_ref: 'main',
    file_count: 2,
    source_url: `https://github.com/example/repo2/tree/${'b'.repeat(40)}`,
  });
  api.analyzeRepository.mockResolvedValueOnce({ ...report, root: 'gh:repo2' });
  await user.click(screen.getByRole('button', { name: 'New analysis' }));
  await user.clear(screen.getByLabelText('Public GitHub repository URL'));
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/repo2');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));

  const ml2 = await screen.findByLabelText('ML insights', {}, { timeout: 8000 });
  const chat2 = await screen.findByLabelText('Codebase chat');
  expect(await within(chat2).findByText(/No keyword index yet\./)).toBeInTheDocument();

  // Resolve stale Repo 1 response -> must NOT overwrite Repo 2!
  resolveOldStatus(INDEXED_V1);
  await waitFor(() => {
    expect(within(ml2).getByText(/No keyword index yet\./)).toBeInTheDocument();
    expect(within(chat2).getByText(/No keyword index yet\./)).toBeInTheDocument();
  });
});
