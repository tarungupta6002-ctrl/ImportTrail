/** Opt-in semantic mode: explicit switch, server-graded evidence, and keyword fallback. */
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { EvidencePreviewResponse, SemanticAssessment } from '../api/types';
import { CodebaseChat } from './CodebaseChat';
import type { SharedBrowserSemanticState } from './ml/MLDashboard';

const api = vi.hoisted(() => ({
  ApiError: class ApiError extends Error { status = 0; },
  lexicalStatus: vi.fn(), lexicalIndex: vi.fn(), lexicalSearch: vi.fn(),
  lexicalChatConfig: vi.fn(), lexicalPreview: vi.fn(), lexicalAsk: vi.fn(), lexicalAskStream: vi.fn(),
  ragStatus: vi.fn(), providerStatus: vi.fn(), providerDetails: vi.fn(), ragIndex: vi.fn(),
  ragSearch: vi.fn(), ragAsk: vi.fn(), githubSource: vi.fn(),
}));
vi.mock('../api/client', () => api);

const QUESTION = 'How are visitors slowed down?';
const SWITCH = 'Semantic search (optional)';
const CANDIDATES = { snapshotId: 'index-1', candidates: [{ id: 'chunk-1', score: 0.62 }] };

function preview(semantic?: Partial<SemanticAssessment>, change: Partial<EvidencePreviewResponse> = {}) {
  return {
    question: QUESTION, status: 'ready', retrieval: 'semantic_fusion', direction: null,
    effective_query: QUESTION, snapshot_id: 'index-1', evidence_digest: 'evidence-1', consent_digest: 'consent-1',
    evidence: [{ id: 'E1', path: 'src/limiter.ts', symbol_name: 'throttle', start_line: 1, end_line: 2,
      code: 'export function throttle() {}', reason: 'hybrid_seed' }],
    evidence_count: 1, hints_accepted: 0, hints_rejected: 0, stale_files: [], input_tokens_estimate: 90,
    abstention_reason: null, message: null,
    ...(semantic ? { semantic: {
      applied: true, confidence: 'strong', accepted: 1, rejected: 0, fallback_reason: null, ...semantic,
    } } : {}),
    ...change,
  };
}
const weakPreview = () => preview({ confidence: 'weak' }, {
  status: 'insufficient_evidence', consent_digest: null, abstention_reason: 'weak_evidence' });

const search = vi.fn();
function engineState(change: Partial<SharedBrowserSemanticState> = {}): SharedBrowserSemanticState {
  return { root: 'gh:x', ready: true, count: 12, total: 12, phase: 'ready', progress: 100, error: null,
    snapshotId: 'index-1', engine: { search } as never, load: vi.fn(), cancel: vi.fn(), ...change };
}
const notReady = (change: Partial<SharedBrowserSemanticState>) =>
  engineState({ ready: false, count: 0, engine: null, snapshotId: null, ...change });

function chat(state: SharedBrowserSemanticState | null) {
  return <CodebaseChat root="gh:x" sourceFiles={['src/limiter.ts']} onSelectFile={vi.fn()}
    serverMode="hosted" browserSemantic={state} />;
}

async function open(state: SharedBrowserSemanticState | null, enable = true) {
  const user = userEvent.setup();
  const view = render(chat(state));
  await user.click(screen.getByRole('tab', { name: 'AI chat' }));
  const toggle = await screen.findByRole('checkbox', { name: SWITCH });
  if (enable) await user.click(toggle);
  return { user, view, toggle };
}
async function previewQuestion(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText('Codebase question'), QUESTION);
  await user.click(screen.getByRole('button', { name: 'Preview evidence' }));
  await screen.findByLabelText('Evidence preview');
}

beforeEach(() => {
  for (const value of Object.values(api)) if (vi.isMockFunction(value)) value.mockReset();
  search.mockReset().mockResolvedValue({ hits: [{ chunk: { id: 'chunk-1', path: 'src/limiter.ts',
    kind: 'function', name: 'throttle', start_line: 1, end_line: 2, text: 'throttle' }, score: 0.62 }] });
  api.lexicalSearch.mockResolvedValue({ hits: [] });
  api.lexicalStatus.mockResolvedValue({ indexed: true, state: 'ready', mode: 'lexical', lexical_ready: true,
    file_count: 2, chunk_count: 12, configuration_stale: false });
  api.ragStatus.mockResolvedValue({ indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, model: 'm', revision: 'r', model_ready: false });
  api.providerDetails.mockResolvedValue({ gemini: { configured: true, available: null, state: 'configured' } });
  api.lexicalChatConfig.mockResolvedValue({ hosted: true, enabled: true,
    providers: [{ id: 'gemini', state: 'configured', models: ['gemini-x'], remote: true, requires_allowlist: true }],
    limits: { max_context_chars: 8000, max_history_turns: 6, max_question_chars: 1000 } });
  api.lexicalPreview.mockResolvedValue(preview({}));
  api.lexicalAskStream.mockResolvedValue({ question: QUESTION, status: 'answered', answer: 'It throttles [E1].',
    citations: [], provider: 'gemini', model: 'gemini-x', retrieval: 'semantic_fusion', evidence_count: 1,
    stale_files: [], message: null, semantic: preview({}).semantic });
});

describe('opt-in', () => {
  it('stays off by default and keeps the existing hint behaviour', async () => {
    api.lexicalPreview.mockResolvedValue(preview());
    const { user, toggle } = await open(engineState(), false);
    expect(toggle).not.toBeChecked();
    await previewQuestion(user);
    expect(api.lexicalPreview).toHaveBeenCalledWith(expect.objectContaining({
      semantic: null, hintChunkIds: ['chunk-1'] }));
    expect(screen.queryByText('Strong evidence')).not.toBeInTheDocument();
  });

  it('never downloads a model until the user presses the download button', async () => {
    const state = notReady({ phase: 'idle' });
    const { user } = await open(state);
    expect(state.load).not.toHaveBeenCalled();
    expect(screen.getByText(/Until it is ready, chat uses keyword search/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Download model/ }));
    expect(state.load).toHaveBeenCalledTimes(1);
  });
});

describe('status', () => {
  it('shows download and indexing progress, then how much code is searchable', async () => {
    const { user, view } = await open(notReady({ phase: 'downloading', progress: 40 }));
    expect(screen.getByRole('progressbar', { name: 'Model download progress' })).toHaveValue(40);
    expect(screen.getByText('40%')).toBeInTheDocument();
    const indexing = notReady({ phase: 'indexing', progress: 65 });
    view.rerender(chat(indexing));
    expect(screen.getByRole('progressbar', { name: 'Code indexing progress' })).toHaveValue(65);
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(indexing.cancel).toHaveBeenCalledTimes(1);
    view.rerender(chat(engineState({ count: 5000, total: 7200 })));
    expect(screen.getByText(/5,000 of 7,200 code sections/)).toBeInTheDocument();
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  });

  it.each([
    [{ phase: 'unsupported' as const }, /cannot run semantic search/],
    [{ phase: 'error' as const, error: 'This device ran out of memory.' }, /ran out of memory.*keyword search for now/],
    [{ phase: 'idle' as const }, /Not loaded yet/],
  ])('falls back to keyword search when semantic search is unavailable: %o', async (change, text) => {
    api.lexicalPreview.mockResolvedValue(preview());
    const { user } = await open(notReady(change));
    expect(screen.getByText(text)).toBeInTheDocument();
    await previewQuestion(user);
    expect(api.lexicalPreview).toHaveBeenCalledWith(expect.objectContaining({ semantic: null, hintChunkIds: [] }));
    expect(screen.getByText(/this question used keyword search/)).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: /I confirm sending/ })).toBeEnabled();
  });

  it('falls back when the engine fails during a question', async () => {
    search.mockRejectedValue(new Error('worker crashed'));
    const { user } = await open(engineState());
    await previewQuestion(user);
    expect(api.lexicalPreview).toHaveBeenCalledWith(expect.objectContaining({ semantic: null }));
    expect(screen.getByText(/stopped working for this question/)).toBeInTheDocument();
  });
});

describe('evidence confidence', () => {
  it('sends strong evidence only after consent, with the previewed candidates', async () => {
    const { user } = await open(engineState());
    await previewQuestion(user);
    expect(search).toHaveBeenCalledWith('gh:x', QUESTION, 60);
    expect(api.lexicalPreview).toHaveBeenCalledWith(expect.objectContaining({
      semantic: CANDIDATES, hintChunkIds: [] }));
    expect(screen.getByText('Strong evidence')).toBeInTheDocument();
    const send = screen.getByRole('button', { name: 'Send question to AI' });
    expect(send).toBeDisabled();
    search.mockResolvedValue({ hits: [] }); // a later search must not replace what was previewed
    await user.click(screen.getByRole('checkbox', { name: /I confirm sending/ }));
    await user.click(send);
    await waitFor(() => expect(api.lexicalAskStream).toHaveBeenCalledTimes(1));
    expect(api.lexicalAskStream.mock.calls[0][7]).toMatchObject({
      semantic: CANDIDATES, hintChunkIds: [], expectedConsentDigest: 'consent-1' });
    expect(await screen.findByText(/It throttles/)).toBeInTheDocument();
  });

  it('shows weak evidence with a warning and no way to send it', async () => {
    api.lexicalPreview.mockResolvedValue(weakPreview());
    const { user } = await open(engineState());
    await previewQuestion(user);
    expect(screen.getByText('Weak evidence')).toBeInTheDocument();
    expect(screen.getByText('This evidence is incomplete')).toBeInTheDocument();
    expect(screen.getByText('throttle')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Send question to AI' })).not.toBeInTheDocument();
    expect(screen.queryByRole('checkbox', { name: /I confirm sending/ })).not.toBeInTheDocument();
    expect(api.lexicalAskStream).not.toHaveBeenCalled();
  });

  it('abstains with suggestions and offers keyword search for the same question', async () => {
    api.lexicalPreview.mockResolvedValue(preview({ confidence: 'none' }, {
      status: 'insufficient_evidence', evidence: [], evidence_count: 0, consent_digest: null,
      evidence_digest: null, abstention_reason: 'no_evidence' }));
    const { user, toggle } = await open(engineState());
    await previewQuestion(user);
    expect(screen.getByText('No evidence')).toBeInTheDocument();
    expect(screen.getByText(/Name a function, class or variable/)).toBeInTheDocument();
    expect(screen.getByText(/Name a file or folder/)).toBeInTheDocument();
    api.lexicalPreview.mockResolvedValue(preview());
    await user.click(screen.getByRole('button', { name: 'Use keyword search instead' }));
    await waitFor(() => expect(api.lexicalPreview).toHaveBeenLastCalledWith(
      expect.objectContaining({ question: QUESTION, semantic: null })));
    expect(toggle).not.toBeChecked();
    expect(await screen.findByRole('checkbox', { name: /I confirm sending/ })).toBeEnabled();
  });

  it('explains why the server ignored outdated scores', async () => {
    api.lexicalPreview.mockResolvedValue(preview({ applied: false, confidence: null, accepted: 0,
      rejected: 1, fallback_reason: 'snapshot_mismatch' }));
    const { user } = await open(engineState());
    await previewQuestion(user);
    expect(screen.getByText(/index changed after semantic search was loaded/)).toBeInTheDocument();
    expect(screen.queryByText('Strong evidence')).not.toBeInTheDocument();
  });

  it('withdraws consent when semantic mode changes', async () => {
    const { user, toggle } = await open(engineState());
    await previewQuestion(user);
    const consent = screen.getByRole('checkbox', { name: /I confirm sending/ });
    await user.click(consent);
    await user.click(toggle);
    expect(consent).not.toBeChecked();
    expect(screen.getByText(/Inputs changed since this preview/)).toBeInTheDocument();
  });
});
