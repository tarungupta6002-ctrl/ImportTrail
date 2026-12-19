/** Fetch real analysis data from the local FastAPI backend. */
import type { AnalysisResponse, AnswerResponse, ChatProvider, ChatTurn, GitHubSnapshot,
  ImpactResponse, IndexStatus, SearchResponse } from './types';

export async function analyzeRepository(path: string, signal?: AbortSignal): Promise<AnalysisResponse> {
  return postJson('/api/analyze', { path }, signal);
}

export function importGitHub(url: string, ref?: string): Promise<GitHubSnapshot> {
  return postJson('/api/github/import', { url, ref: ref || null });
}

export function refreshGitHub(repositoryId: string): Promise<GitHubSnapshot> {
  return postJson('/api/github/refresh', { repository_id: repositoryId });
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
    throw new Error('Could not reach the local backend. Start importtrail-serve and try again.');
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
    throw new Error(message);
  }
  return (await response.json()) as T;
}
