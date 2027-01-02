/** Repository wiki endpoints. Errors keep the HTTP status and any retry delay. */

export interface WikiCitation { id: string; path: string; start_line: number; end_line: number; excerpt_ranges: [number, number][]; code: string }
export interface WikiContent {
  removed?: number; summary: string; sections: { heading: string; body: string }[]; citations: WikiCitation[] }
export interface WikiDiagram { nodes: { id: string; label: string; path?: string; page_id?: string; own?: boolean }[]; edges: [string, string][] }

export type DiagramType =
  | 'dependency'
  | 'architecture'
  | 'er'
  | 'flowchart'
  | 'sequence'
  | 'decision'
  | 'dataflow'
  | 'state';
export type GroundingKind = 'static_verified' | 'partial_verified' | 'inferred_flow' | 'ast_verified';
export type DiagramRelation =
  | 'import'
  | 'call'
  | 'reference'
  | 'http_route'
  | 'schema_ref'
  | 'fk'
  | 'branch'
  | 'transition'
  | 'data_read'
  | 'data_write'
  | 'inferred_step';
export type DiagramOutcome = 'normal' | 'success' | 'failure' | 'branch';
export type DiagramNodeKind =
  | 'actor'
  | 'fn'
  | 'service'
  | 'store'
  | 'decision'
  | 'error'
  | 'entity'
  | 'state'
  | 'layer'
  | 'route'
  | 'module';

export interface DiagramEntityAttr {
  name: string;
  type: string;
  field_kind?: 'pk' | 'fk' | 'ref' | 'relation' | 'enum' | 'scalar';
  pk?: boolean;
  fk?: boolean;
}
export interface DiagramNodeIR {
  id: string;
  label: string;
  subtitle?: string;
  modules?: string[];
  tooltip?: string;
  kind: DiagramNodeKind;
  symbol?: string | null;
  path?: string;
  line?: number;
  layer?: string;
  own?: boolean;
  citation_id: string;
  attributes?: DiagramEntityAttr[];
}
export interface DiagramEdgeIR {
  id: string;
  from: string;
  to: string;
  label: string;
  relation: DiagramRelation;
  outcome: DiagramOutcome;
  verified?: boolean;
  condition?: string;
  order?: number;
  line?: number;
  citation_id: string;
  bidirectional?: boolean;
}
export interface DiagramIR {
  id: string;
  type: DiagramType;
  title: string;
  purpose?: string;
  explanation?: string;
  section_id: string;
  grounding_kind: GroundingKind;
  source_mode: 'deterministic' | 'ai_structured';
  mocked?: boolean;
  nodes: DiagramNodeIR[];
  edges: DiagramEdgeIR[];
  citations: WikiCitation[];
  summary_note?: string;
}
export interface WikiPage {
  id: string; title: string; description: string | null; section: string;
  routes?: string[];
  endpoints?: { method: string; url: string; file: string }[];
  files: { path: string; symbols: string[]; used_by: number }[];
  diagram: WikiDiagram; content: WikiContent | null;
}
export interface Wiki { commit: string; shared: boolean; pages: WikiPage[] }
export interface WikiConfig { enabled: boolean; detailed_enabled?: boolean; model: string | null; reason: string | null }

export interface DetailedSectionContent {
  summary: string;
  paragraphs: string[];
  removed?: number;
  citations: WikiCitation[];
}
export interface DetailedSectionTable {
  columns: string[];
  rows: Record<string, unknown>[];
}
export interface DetailedWikiSection {
  section_id: string;
  kind: string;
  title: string;
  level: number;
  files: string[];
  suggested_diagrams: DiagramType[];
  has_table: boolean;
  requires_ai: boolean;
  table: DetailedSectionTable | null;
  content: DetailedSectionContent | null;
  diagrams: DiagramIR[];
}
export interface DetailedWikiPage {
  page_id: string;
  title: string;
  domain: string;
  level: number;
  tier: string;
  page_group: number;
  parent_id: string | null;
  files: string[];
  shared_files: string[];
  routes: string[];
  related_ids: string[];
  sections: DetailedWikiSection[];
}
export interface DetailedWikiCacheInfo {
  status: 'hit' | 'miss' | 'refreshed';
  source: 'postgres' | 'sqlite';
  hit_commit: string;
  stored_bytes?: number;
  ai_sections_loaded: number;
  ai_diagrams_loaded: number;
  build_ms: number;
  coalesced?: boolean;
}
export interface DetailedWiki {
  mode: 'detailed';
  commit: string;
  shared: boolean;
  archetypes: { labels: string[]; entry_files: string[]; schema_files: string[]; cli_files: string[]; library_entries: string[] };
  excluded_counts: Record<string, number>;
  missing_core_files: string[];
  progress: { cached_sections: number; total_ai_sections: number };
  cache?: DetailedWikiCacheInfo;
  pages: DetailedWikiPage[];
}
export interface DetailedWikiPreviewItem {
  page_id: string;
  page_title: string;
  section_id: string;
  section_title: string;
  kind: string;
  tokens: number;
  max_output_tokens: number;
  evidence: WikiCitation[];
  cache_key: string;
}
export interface DetailedWikiBatchPreview {
  batch_id: string;
  page_id: string;
  page_title: string;
  section_ids: string[];
  section_titles: string[];
  evidence_count: number;
  raw_evidence_count: number;
  input_tokens_estimate: number;
  dedup_saved_tokens: number;
  max_output_tokens: number;
  estimated_cost_usd: number;
  max_cost_usd: number;
}
export interface DetailedWikiPreview {
  mode: 'detailed';
  commit: string;
  model: string;
  shared: boolean;
  include_subfeatures?: boolean;
  consent_digest: string;
  sections: DetailedWikiPreviewItem[];
  batches?: DetailedWikiBatchPreview[];
  reused: number;
  requests: number;
  unbatched_requests?: number;
  input_tokens_estimate: number;
  unbatched_input_tokens_estimate?: number;
  dedup_saved_tokens?: number;
  max_output_tokens: number;
  unbatched_max_output_tokens?: number;
  estimated_cost_usd: number;
  max_cost_usd: number;
  unbatched_max_cost_usd?: number;
}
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

export const readDetailedWiki = (path: string, refresh = false) =>
  request<DetailedWiki>('/api/wiki/v2', refresh ? { path, refresh: true } : { path });
export const previewDetailedWiki = (
  path: string,
  featureIds?: string[] | null,
  includeSubfeatures = false,
) =>
  request<DetailedWikiPreview>('/api/wiki/v2/preview', {
    path,
    feature_ids: featureIds && featureIds.length > 0 ? featureIds : null,
    include_subfeatures: includeSubfeatures,
  });
export const generateDetailedSection = (
  path: string,
  sectionId: string,
  consentDigest: string,
  share: boolean,
  featureIds?: string[] | null,
  includeSubfeatures = false,
) =>
  request<{ section_id: string; cached: boolean; content: DetailedSectionContent; diagram: DiagramIR | null }>(
    '/api/wiki/v2/generate',
    {
      path,
      section_id: sectionId,
      feature_ids: featureIds && featureIds.length > 0 ? featureIds : null,
      include_subfeatures: includeSubfeatures,
      consent_digest: consentDigest,
      consent_remote_source: true,
      consent_share: share,
    },
  );
export const generateDetailedBatch = (
  path: string,
  sectionIds: string[],
  consentDigest: string,
  share: boolean,
  featureIds?: string[] | null,
  includeSubfeatures = false,
) =>
  request<{
    sections: { section_id: string; cached: boolean; content: DetailedSectionContent; diagram: DiagramIR | null }[];
    missing_section_ids: string[];
    ai_calls: number;
    cached_count: number;
    dedup_saved_tokens: number;
    coalesced?: boolean;
  }>('/api/wiki/v2/generate-batch', {
    path,
    section_ids: sectionIds,
    feature_ids: featureIds && featureIds.length > 0 ? featureIds : null,
    include_subfeatures: includeSubfeatures,
    consent_digest: consentDigest,
    consent_remote_source: true,
    consent_share: share,
  });
