/** Fetch real analysis data from the local FastAPI backend. */
import type { AnalysisResponse, ImpactResponse } from './types';

export async function analyzeRepository(path: string, signal?: AbortSignal): Promise<AnalysisResponse> {
  return postJson('/api/analyze', { path }, signal);
}

/** Request potential static impact for a root-relative source file. */
export async function analyzeImpact(
  path: string, file: string, signal?: AbortSignal,
): Promise<ImpactResponse> {
  return postJson('/api/impact', { path, file }, signal);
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
