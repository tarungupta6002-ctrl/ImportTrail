/** Repository wiki endpoints. Errors keep the HTTP status and any retry delay. */

export interface WikiCitation { id: string; path: string; start_line: number; end_line: number; excerpt_ranges: [number, number][]; code: string }
export interface WikiContent {
  removed?: number; summary: string; sections: { heading: string; body: string }[]; citations: WikiCitation[] }
export interface WikiDiagram { nodes: { id: string; label: string; path?: string; page_id?: string; own?: boolean }[]; edges: [string, string][] }
export interface WikiPage {
  id: string; title: string; description: string | null; section: string;
  routes?: string[];
  endpoints?: { method: string; url: string; file: string }[];
  files: { path: string; symbols: string[]; used_by: number }[];
  diagram: WikiDiagram; content: WikiContent | null;
}
export interface Wiki { commit: string; shared: boolean; pages: WikiPage[] }
export interface WikiConfig { enabled: boolean; model: string | null; reason: string | null }
export interface WikiPreview {
  commit: string; model: string; shared: boolean; consent_digest: string;
  pages: { page_id: string; title: string; tokens: number; evidence: WikiCitation[] }[];
  reused: number; outline: object | null; requests: number; max_requests: number;
  input_tokens_estimate: number; max_output_tokens: number;
}

export class WikiApiError extends Error {
  status: number;
  retryAfter: number | null;
  constructor(message: string, status: number, retryAfter: number | null) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function request<T>(url: string, body?: object): Promise<T> {
  const response = await fetch(url, body === undefined ? undefined
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!response.ok) {
    let message = `The wiki request failed (HTTP ${response.status}).`;
    try {
      const data = (await response.json()) as { detail?: unknown };
      if (typeof data.detail === 'string') message = data.detail;
    } catch { /* keep the status message */ }
    const retry = Number(response.headers.get('Retry-After'));
    throw new WikiApiError(message, response.status, Number.isFinite(retry) && retry > 0 ? retry : null);
  }
  return (await response.json()) as T;
}

export const wikiConfig = () => request<WikiConfig>('/api/wiki/config');
export const readWiki = (path: string) => request<Wiki>('/api/wiki', { path });
export const previewWiki = (path: string) => request<WikiPreview>('/api/wiki/preview', { path });
export const generateWikiPage = (path: string, pageId: string, consentDigest: string, share: boolean) =>
  request<object>('/api/wiki/generate', {
    path, page_id: pageId, consent_digest: consentDigest, consent_remote_source: true, consent_share: share,
  });
