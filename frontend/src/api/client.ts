/** Fetch real analysis data from the local FastAPI backend. */
import type { AnalysisResponse, AnswerResponse, ChatConfig, ChatProvider, ChatTurn,
  EvidencePreviewResponse, GitHubSnapshot,
  LexicalChunksResult, LexicalSearchResponse, LexicalStatus,
  MLAnomalyResult, MLClusterResult, MLSearchResult, MLSimilarResult, MLStatus,
  ImpactResponse, IndexStatus, ProviderDetail, SearchResponse, ServerHealth,
  SemanticCandidates, TraversalDirection } from './types';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export async function serverHealth(signal?: AbortSignal): Promise<ServerHealth> {
  const response = await fetch('/api/health', { signal });
  if (!response.ok) throw new Error('Backend health check unavailable.');
  return (await response.json()) as ServerHealth;
}

export async function analyzeRepository(path: string, signal?: AbortSignal): Promise<AnalysisResponse> {
  return postJson('/api/analyze', { path }, signal);
}

export function importGitHub(url: string, ref?: string): Promise<GitHubSnapshot> {
  return postJson('/api/github/import', { url, ref: ref || null });
}

export function refreshGitHub(repositoryId: string): Promise<GitHubSnapshot> {
  return postJson('/api/github/refresh', { repository_id: repositoryId });
}

export function mlStatus(path: string, model?: string, revision?: string): Promise<MLStatus> {
  return postJson('/api/ml/status', { path, model: model || null, revision: revision || null });
}

export function mlIndex(path: string, model?: string, revision?: string): Promise<MLStatus> {
  return postJson('/api/ml/index', { path, model: model || null, revision: revision || null });
}

export function mlSearch(path: string, query: string, model?: string, revision?: string): Promise<MLSearchResult> {
  return postJson('/api/ml/search', { path, query, model: model || null, revision: revision || null });
}

export function mlSimilar(path: string, threshold: number, model?: string, revision?: string): Promise<MLSimilarResult> {
  return postJson('/api/ml/similar', { path, threshold, model: model || null, revision: revision || null });
}

export function mlClusters(path: string, count: number, model?: string, revision?: string): Promise<MLClusterResult> {
  return postJson('/api/ml/clusters', { path, count, model: model || null, revision: revision || null });
}

export function mlAnomalies(path: string): Promise<MLAnomalyResult> {
  return postJson('/api/ml/anomalies', { path });
}

export function mlLexicalSimilar(path: string, threshold: number, limit = 30): Promise<MLSimilarResult> {
  return postJson('/api/ml/lexical/similar', { path, threshold, limit });
}

export function mlLexicalClusters(path: string, count: number): Promise<MLClusterResult> {
  return postJson('/api/ml/lexical/clusters', { path, count });
}

export function mlLexicalChunks(
  path: string,
  limit = 2000,
  offset = 0,
  includeGraphSummary = true,
  signal?: AbortSignal,
): Promise<LexicalChunksResult> {
  return postJson(
    '/api/ml/lexical/chunks',
    { path, limit, offset, include_graph_summary: includeGraphSummary },
    signal,
  );
}

export function githubSource(snapshot: GitHubSnapshot, path: string, line?: number, endLine?: number): string {
  const encoded = path.split('/').map(encodeURIComponent).join('/');
  return `https://github.com/${encodeURIComponent(snapshot.owner)}/${encodeURIComponent(snapshot.repo)}/blob/${snapshot.commit}/${encoded}${line ? `#L${line}${endLine && endLine > line ? `-L${endLine}` : ''}` : ''}`;
}

/** Request potential static impact for a root-relative source file. */
export async function analyzeImpact(
  path: string, file: string, signal?: AbortSignal,
): Promise<ImpactResponse> {
  return postJson('/api/impact', { path, file }, signal);
}

export async function providerStatus(): Promise<Record<ChatProvider, boolean>> {
  const response = await fetch('/api/rag/providers');
  if (!response.ok) throw new Error('Could not load provider configuration.');
  return (await response.json()) as Record<ChatProvider, boolean>;
}

export async function providerDetails(): Promise<Record<ChatProvider, ProviderDetail>> {
  const response = await fetch('/api/rag/providers/status');
  if (!response.ok) throw new Error('Could not load provider availability.');
  return (await response.json()) as Record<ChatProvider, ProviderDetail>;
}

export function lexicalStatus(path: string): Promise<LexicalStatus> {
  return postJson('/api/lexical/status', { path });
}

export function lexicalIndex(path: string): Promise<LexicalStatus> {
  return postJson('/api/lexical/index', { path });
}

export function lexicalSearch(
  path: string, query: string, limit = 10, signal?: AbortSignal,
): Promise<LexicalSearchResponse> {
  return postJson('/api/lexical/search', { path, query, limit }, signal);
}

export async function lexicalChatConfig(): Promise<ChatConfig> {
  const response = await fetch('/api/lexical/chat/config');
  if (!response.ok) throw new Error('Could not load AI chat configuration.');
  return (await response.json()) as ChatConfig;
}

export interface LexicalPreviewOptions {
  path: string;
  question: string;
  provider?: ChatProvider;
  model?: string;
  limit?: number;
  graph?: boolean;
  direction?: TraversalDirection | null;
  hintChunkIds?: string[];
  semantic?: SemanticCandidates | null;
  history?: ChatTurn[];
  signal?: AbortSignal;
}

function semanticPayload(semantic?: SemanticCandidates | null) {
  return semantic ? {
    semantic: {
      snapshot_id: semantic.snapshotId,
      candidates: semantic.candidates.map(({ id, score }) => ({ chunk_id: id, score })),
    },
  } : {};
}

export function lexicalPreview(options: LexicalPreviewOptions): Promise<EvidencePreviewResponse> {
  return postJson(
    '/api/lexical/chat/preview',
    {
      path: options.path,
      question: options.question,
      provider: options.provider ?? null,
      model: options.model || null,
      limit: options.limit ?? 6,
      graph: options.graph ?? true,
      direction: options.direction ?? null,
      hint_chunk_ids: options.hintChunkIds ?? [],
      ...semanticPayload(options.semantic),
      history: options.history ?? [],
    },
    options.signal,
  );
}

export interface LexicalAskOptions {
  graph?: boolean;
  direction?: TraversalDirection | null;
  hintChunkIds?: string[];
  semantic?: SemanticCandidates | null;
  expectedSnapshotId?: string | null;
  expectedEvidenceDigest?: string | null;
  expectedConsentDigest?: string | null;
  signal?: AbortSignal;
}

export function lexicalAsk(path: string, question: string, provider: ChatProvider, model: string,
  history: ChatTurn[], consentRemoteSource: boolean, limit = 6,
  options?: LexicalAskOptions): Promise<AnswerResponse> {
  const payload: Record<string, unknown> = {
    path, question, provider, model, history,
    consent_remote_source: consentRemoteSource, limit,
    graph: options?.graph ?? true,
  };
  if (options?.direction) payload.direction = options.direction;
  if (options?.hintChunkIds && options.hintChunkIds.length > 0) {
    payload.hint_chunk_ids = options.hintChunkIds;
  }
  Object.assign(payload, semanticPayload(options?.semantic));
  if (options?.expectedSnapshotId) payload.expected_snapshot_id = options.expectedSnapshotId;
  if (options?.expectedEvidenceDigest) payload.expected_evidence_digest = options.expectedEvidenceDigest;
  if (options?.expectedConsentDigest) payload.expected_consent_digest = options.expectedConsentDigest;
  return postJson('/api/lexical/chat', payload, options?.signal);
}

export interface LexicalStreamCallbacks {
  onStage?: (event: {
    stage: string;
    elapsed_ms: number;
    evidence_count?: number;
    input_tokens_estimate?: number;
  }) => void;
  onProgress?: (event: { chars_received: number; elapsed_ms: number }) => void;
}

/** Stream metadata-only SSE progress and resolve with one citation-validated AnswerResponse.
 *
 * Falls back once to POST /api/lexical/chat ONLY if the server returns 404/405 (older backend,
 * before any provider dispatch). Never retries after an active stream starts.
 */
export async function lexicalAskStream(
  path: string,
  question: string,
  provider: ChatProvider,
  model: string,
  history: ChatTurn[],
  consentRemoteSource: boolean,
  limit = 6,
  options?: {
    graph?: boolean;
    direction?: TraversalDirection | null;
    hintChunkIds?: string[];
    semantic?: SemanticCandidates | null;
    expectedSnapshotId?: string | null;
    expectedEvidenceDigest?: string | null;
    expectedConsentDigest?: string | null;
    signal?: AbortSignal;
  },
  callbacks?: LexicalStreamCallbacks,
): Promise<AnswerResponse> {
  const payload: Record<string, unknown> = {
    path, question, provider, model, history,
    consent_remote_source: consentRemoteSource, limit,
    graph: options?.graph ?? true,
  };
  if (options?.direction) payload.direction = options.direction;
  if (options?.hintChunkIds && options.hintChunkIds.length > 0) {
    payload.hint_chunk_ids = options.hintChunkIds;
  }
  Object.assign(payload, semanticPayload(options?.semantic));
  if (options?.expectedSnapshotId) payload.expected_snapshot_id = options.expectedSnapshotId;
  if (options?.expectedEvidenceDigest) payload.expected_evidence_digest = options.expectedEvidenceDigest;
  if (options?.expectedConsentDigest) payload.expected_consent_digest = options.expectedConsentDigest;

  let response: Response;
  try {
    response = await fetch('/api/lexical/chat/stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(payload),
      signal: options?.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new Error('Could not reach the ImportTrail backend. If hosted, wait briefly for startup and retry; if local, make sure importtrail-serve is running.');
  }

  if (response.status === 404 || response.status === 405) {
    return lexicalAsk(path, question, provider, model, history, consentRemoteSource, limit, options);
  }

  if (!response.ok) {
    let message = `Analysis failed (HTTP ${response.status}).`;
    try {
      const body: { detail?: string | { msg?: string }[] } = await response.json();
      if (typeof body.detail === 'string') message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((item) => item.msg).join('; ');
    } catch {
      // Keep HTTP status fallback.
    }
    throw new ApiError(message, response.status);
  }

  if (!response.body) {
    throw new Error('Streaming response body unavailable. Not retried automatically to avoid duplicate provider requests.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let completed: AnswerResponse | null = null;

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split('\n');
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(dataLines.join('\n')) as Record<string, unknown>;
    } catch {
      throw new Error('Received malformed stream data from the server.');
    }
    if (eventName === 'stage') {
      callbacks?.onStage?.({
        stage: String(parsed.stage ?? ''),
        elapsed_ms: Number(parsed.elapsed_ms ?? 0),
        evidence_count: typeof parsed.evidence_count === 'number' ? parsed.evidence_count : undefined,
        input_tokens_estimate: typeof parsed.input_tokens_estimate === 'number' ? parsed.input_tokens_estimate : undefined,
      });
    } else if (eventName === 'progress') {
      callbacks?.onProgress?.({
        chars_received: Number(parsed.chars_received ?? 0),
        elapsed_ms: Number(parsed.elapsed_ms ?? 0),
      });
    } else if (eventName === 'complete') {
      completed = parsed as unknown as AnswerResponse;
    } else if (eventName === 'error') {
      const status = typeof parsed.status === 'number' ? parsed.status : 500;
      const msg = typeof parsed.message === 'string' && parsed.message ? parsed.message : 'Streaming request failed.';
      throw new ApiError(msg, status);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
      let boundary = buffer.indexOf('\n\n');
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        dispatchFrame(frame);
        boundary = buffer.indexOf('\n\n');
      }
    }
    buffer += decoder.decode().replace(/\r\n/g, '\n');
    if (buffer.trim()) {
      dispatchFrame(buffer.trim());
    }
  } finally {
    reader.releaseLock();
  }

  if (!completed) {
    throw new Error('Stream ended before a verified answer arrived. Not retried automatically to avoid duplicate provider requests.');
  }
  return completed;
}

export function ragStatus(path: string): Promise<IndexStatus> {
  return postJson('/api/rag/status', { path });
}

export function ragIndex(path: string): Promise<object> {
  return postJson('/api/rag/index', { path });
}

export function ragSearch(path: string, query: string, graph = true): Promise<SearchResponse> {
  return postJson('/api/rag/search', { path, query, graph });
}

export function ragAsk(path: string, question: string, provider: ChatProvider, model: string,
  history: ChatTurn[], consentRemoteSource: boolean): Promise<AnswerResponse> {
  return postJson('/api/rag/chat', { path, question, provider, model, history,
    consent_remote_source: consentRemoteSource, graph: true });
}

async function postJson<T>(url: string, body: object, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new Error('Could not reach the ImportTrail backend. If hosted, wait briefly for startup and retry; if local, make sure importtrail-serve is running.');
  }
  if (!response.ok) {
    let message = `Analysis failed (HTTP ${response.status}).`;
    try {
      const body: { detail?: string | { msg?: string }[] } = await response.json();
      if (typeof body.detail === 'string') message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((item) => item.msg).join('; ');
    } catch {
      // Keep the HTTP status if the server did not send JSON.
    }
    if (response.status === 429 && url.startsWith('/api/github/')) {
      const retry = response.headers.get('Retry-After');
      if (retry) {
        const when = /^\d+$/.test(retry) ? Date.now() + Number(retry) * 1000 : Date.parse(retry);
        if (Number.isFinite(when) && when > Date.now() && when <= Date.now() + 86_400_000) {
          const local = new Date(when).toLocaleString(undefined, {
            month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
            second: '2-digit', timeZoneName: 'short',
          });
          message = `${message} Try again at ${local}.`;
        }
      }
    }
    throw new ApiError(message, response.status);
  }
  return (await response.json()) as T;
}
