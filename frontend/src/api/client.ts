/** Fetch real analysis data from the local FastAPI backend. */
import type { AnalysisResponse } from './types';

export async function analyzeRepository(path: string, signal?: AbortSignal): Promise<AnalysisResponse> {
  let response: Response;
  try {
    response = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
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
  return (await response.json()) as AnalysisResponse;
}
