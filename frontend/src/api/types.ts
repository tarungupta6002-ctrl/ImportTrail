/** Data returned by the local ImportTrail API. */
export type ImportKind = 'import' | 'reexport' | 'require';
export type Resolution = 'local' | 'external' | 'asset' | 'unresolved' | 'ambiguous';

export interface ImportData {
  source: string;
  line: number;
  specifier: string;
  kind: ImportKind;
  resolution: Resolution;
  target: string | null;
  candidates: string[];
}

export interface ExportData {
  source: string;
  line: number;
  kind: string;
  names: string[];
  specifier: string | null;
}

export interface FileData {
  path: string;
  imports: ImportData[];
  exports: ExportData[];
}

export interface DependencyData {
  source: string;
  target: string;
  line: number;
  specifier: string;
  kind: ImportKind;
  external: boolean;
}

export interface DiagnosticData {
  source: string;
  line: number;
  code: string;
  message: string;
  specifier: string | null;
  candidates: string[];
}

export interface GraphNodeData {
  id: string;
  label: string;
  kind: 'file' | 'external';
}

export interface GraphEdgeData {
  source: string;
  target: string;
  occurrences: DependencyData[];
}

export interface AnalysisResponse {
  root: string;
  files: FileData[];
  dependencies: DependencyData[];
  diagnostics: DiagnosticData[];
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  cycles: string[][];
  cycles_truncated: boolean;
}

export interface GitHubSnapshot {
  repository_id: string;
  owner: string;
  repo: string;
  commit: string;
  requested_ref: string;
  file_count: number;
  source_url: string;
}

/** One affected source file reached by reverse dependency traversal. */
export interface AffectedFileData {
  path: string;
  distance: number;
  chain: string[];
}

/** Potential static impact of changing one scanned source file. */
export interface ImpactResponse {
  root: string;
  changed_file: string;
  direct_dependents: string[];
  indirect_dependents: string[];
  affected_files: AffectedFileData[];
  direct_count: number;
  indirect_count: number;
  total_count: number;
}

export type ChatProvider = 'ollama' | 'gemini' | 'openai' | 'groq' | 'openrouter';

export interface IndexStatus {
  indexed: boolean;
  file_count: number;
  chunk_count: number;
  configuration_stale: boolean;
  model: string;
  revision: string;
}

export interface RagChunk {
  id: string;
  path: string;
  start_line: number;
  end_line: number;
  text: string;
}

export interface GraphEvidence {
  from_path: string;
  to_path: string;
  direction: 'dependency' | 'dependent';
  dependency_source: string;
  dependency_target: string;
  line: number;
  specifier: string;
  kind: ImportKind;
}

export interface SearchHit {
  chunk: RagChunk;
  rank: number;
  score: number;
  reason?: 'hybrid_seed' | 'graph_context';
  dependency_path?: string[];
  evidence?: GraphEvidence[];
}

export interface SearchResponse {
  query: string;
  hits: SearchHit[];
  stale_files: string[];
  configuration_stale: boolean;
}

export interface ChatTurn { role: 'user' | 'assistant'; content: string }

export interface AnswerCitation {
  id: string;
  path: string;
  start_line: number;
  end_line: number;
  chunk_id: string;
  reason: string;
  graph_evidence: GraphEvidence[];
}

export interface AnswerResponse {
  question: string;
  status: 'answered' | 'insufficient_evidence' | 'provider_error' | 'retrieval_error';
  answer: string;
  citations: AnswerCitation[];
  provider: string;
  model: string;
  retrieval: 'graph' | 'hybrid';
  evidence_count: number;
  stale_files: string[];
  message: string | null;
}
