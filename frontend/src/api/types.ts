/** Data returned by the local ImportTrail API. */
export type ImportKind = 'import' | 'reexport' | 'require' | 'dynamic_import';
export type Resolution = 'local' | 'external' | 'asset' | 'unresolved' | 'ambiguous';
export type DiagnosticSeverity = 'error' | 'warning' | 'info';

export interface ImportData {
  source: string;
  line: number;
  specifier: string;
  kind: ImportKind;
  resolution: Resolution;
  target: string | null;
  candidates: string[];
  type_only?: boolean;
  dynamic?: boolean;
}

export interface ExportData {
  source: string;
  line: number;
  kind: string;
  names: string[];
  specifier: string | null;
  type_only?: boolean;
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
  type_only?: boolean;
  dynamic?: boolean;
}

export interface DiagnosticData {
  source: string;
  line: number;
  code: string;
  message: string;
  specifier: string | null;
  candidates: string[];
  severity?: DiagnosticSeverity;
  suggestion?: string | null;
}

export interface SkippedFileData {
  path: string;
  reason: string;
  size_bytes?: number | null;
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

export interface ServerHealth {
  status: string;
  version: string;
  hosted: boolean;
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
  type_only_cycles?: string[][];
  skipped_files?: SkippedFileData[];
  partial?: boolean;
}

export interface GitHubSnapshot {
  repository_id: string;
  owner: string;
  repo: string;
  commit: string;
  requested_ref: string;
  file_count: number;
  source_url: string;
  skipped_files?: SkippedFileData[];
  partial?: boolean;
}

export interface MLChunkEmbedMeta {
  doc?: string;
  imports?: string[];
  calls?: string[];
}

export interface MLChunk {
  id: string;
  path: string;
  kind: 'module' | 'function' | 'class' | 'method';
  name: string | null;
  start_line: number;
  end_line: number;
  text: string;
  embed_meta?: MLChunkEmbedMeta;
}

export type IndexState = 'missing' | 'empty' | 'stale' | 'failed' | 'ready';
export type MatchConfidence = 'strong' | 'moderate' | 'weak';

export interface CoverageMeta {
  analyzed_chunks: number;
  total_chunks: number;
  truncated: boolean;
  candidate_pairs_checked?: number;
}

export interface MLStatus {
  indexed: boolean;
  state?: IndexState;
  file_count: number;
  chunk_count: number;
  configuration_stale: boolean;
  model: string;
  revision: string;
  ml_extra_installed: boolean;
  model_cached?: boolean;
  model_ready?: boolean;
  availability_reason?: string | null;
}

export interface MLSearchResult {
  query: string;
  model: string;
  revision: string;
  hits: { chunk: MLChunk; score: number;
    graph_context: { imports: string[]; dependents: string[] } }[];
  stale_files: string[];
}

export interface MLSimilarResult {
  model: string;
  revision: string;
  mode?: 'lexical_tfidf' | 'embedding';
  threshold: number;
  pairs: { left: MLChunk; right: MLChunk; score: number; exact_text: boolean }[];
  warning: string;
  stale_files: string[];
  coverage?: CoverageMeta;
}

export interface MLClusterGroup {
  id: number;
  label?: string;
  top_terms?: string[];
  chunk_ids: string[];
  representative_id: string;
}

export interface MLClusterResult {
  model: string;
  revision: string;
  mode?: 'lexical_tfidf' | 'embedding';
  clusters: MLClusterGroup[];
  chunks: Record<string, MLChunk>;
  silhouette: number | null;
  silhouette_sampled?: boolean;
  silhouette_sample_size?: number;
  insufficient_data?: boolean;
  message?: string | null;
  stale_files: string[];
  coverage?: CoverageMeta;
}

export interface GraphRankContext {
  callersByChunk?: Record<string, string[]>;
  calleesByChunk?: Record<string, string[]>;
  testsByImpl?: Record<string, string[]>;
  dtsByImpl?: Record<string, string[]>;
  barrelsByTarget?: Record<string, string[]>;
  fileInDegree?: Record<string, number>;
  chunkInDegree?: Record<string, number>;
}

export interface LexicalChunksResult {
  chunks: MLChunk[];
  stale_files: string[];
  truncated: boolean;
  has_more?: boolean;
  offset?: number;
  next_offset?: number | null;
  snapshot_id?: string;
  /** Identity of the whole keyword index; semantic candidates are only valid for this version. */
  index_snapshot_id?: string;
  total_available: number;
  selected_count?: number;
  coverage_ratio?: number;
  directories_covered?: number;
  directories_total?: number;
  graph_summary?: GraphRankContext;
}

export interface MLAnomalyItem {
  chunk_id: string;
  path: string;
  metric: string;
  value: number;
  threshold: number;
  name?: string | null;
  kind?: string;
  start_line?: number;
  end_line?: number;
  reason?: string;
  suggestion?: string;
}

export interface MLAnomalyResult {
  experimental: true;
  anomalies: MLAnomalyItem[];
  chunks: Record<string, MLChunk>;
  summary?: {
    total: number;
    by_metric: Record<string, number>;
    files_analyzed: number;
    declarations_measured: number;
  };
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
export type ProviderAvailabilityState =
  | 'available'
  | 'configured'
  | 'not_configured'
  | 'unavailable'
  | 'local_only';

export interface ProviderDetail {
  configured: boolean;
  available: boolean | null;
  state: ProviderAvailabilityState;
}

export interface IndexStatus {
  indexed: boolean;
  state?: IndexState;
  file_count: number;
  chunk_count: number;
  configuration_stale: boolean;
  model: string;
  revision: string;
  ml_extra_installed?: boolean;
  model_cached?: boolean;
  model_ready?: boolean;
  availability_reason?: string | null;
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

export interface LexicalStatus {
  indexed: boolean;
  state: IndexState;
  mode: 'lexical';
  lexical_ready: boolean;
  file_count: number;
  chunk_count: number;
  configuration_stale: boolean;
}

export interface LexicalHit {
  chunk: MLChunk;
  rank: number;
  score: number;
  lexical_rank: number | null;
  lexical_score: number | null;
  semantic_rank: number | null;
  semantic_score: number | null;
  confidence?: MatchConfidence;
  matched_terms?: string[];
  matched_symbols?: string[];
  matched_lines?: number[];
  match_reasons?: string[];
}

export interface LexicalSearchResponse {
  query: string;
  mode: 'lexical';
  hits: LexicalHit[];
  stale_files: string[];
  configuration_stale: boolean;
  missing_embeddings: number;
  graph_context?: GraphRankContext;
}

export interface ChatConfigProvider {
  id: ChatProvider;
  state: ProviderAvailabilityState;
  models: string[];
  remote: boolean;
  requires_allowlist: boolean;
}

export interface ChatConfigLimits {
  session_daily: number;
  ip_daily: number;
  global_daily: number;
  max_concurrent: number;
  timeout_seconds: number;
  max_question_chars: number;
  max_context_chars: number;
  max_history_turns: number;
  max_output_chars: number;
}

export interface ChatConfig {
  hosted: boolean;
  enabled: boolean;
  providers: ChatConfigProvider[];
  limits: ChatConfigLimits;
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
  symbol_name?: string | null;
  symbol_kind?: string | null;
  excerpt_ranges?: [number, number][];
}

export interface EvidenceCallEdge {
  via_symbol: string;
  line: number | null;
  resolution: string;
}

export interface EvidenceSymbolDoc {
  doc_source_path: string;
  doc_line: number | null;
  doc_text: string;
}

export interface EvidenceItem {
  id: string;
  data_trust?: string;
  path: string;
  symbol_name?: string | null;
  symbol_kind?: string;
  start_line: number;
  end_line: number;
  excerpt_ranges?: [number, number][];
  code: string;
  reason: string;
  dependency_path?: string[];
  graph_evidence?: GraphEvidence[];
  symbol_docs?: EvidenceSymbolDoc[];
  call_edges?: EvidenceCallEdge[];
}

export type RetrievalMode = 'graph' | 'hybrid' | 'lexical' | 'lexical_graph' | 'browser_hybrid_graph'
  | 'semantic_fusion';

/** Browser similarity scores. The server treats all of it as untrusted. */
export interface SemanticCandidates {
  snapshotId: string;
  candidates: { id: string; score: number }[];
}

/** The server's own judgement; confidence is null when ordinary keyword rules were used instead. */
export interface SemanticAssessment {
  applied: boolean;
  confidence: 'strong' | 'weak' | 'none' | null;
  accepted: number;
  rejected: number;
  fallback_reason: 'snapshot_mismatch' | 'no_valid_candidates' | null;
}
export type TraversalDirection = 'dependencies' | 'dependents' | 'both';

export interface EvidencePreviewResponse {
  question: string;
  status: 'ready' | 'insufficient_evidence' | 'retrieval_error';
  retrieval: RetrievalMode;
  direction: TraversalDirection | null;
  effective_query: string;
  snapshot_id: string | null;
  evidence_digest: string | null;
  consent_digest: string | null;
  evidence: EvidenceItem[];
  evidence_count: number;
  hints_accepted: number;
  hints_rejected: number;
  stale_files: string[];
  input_tokens_estimate: number;
  abstention_reason: string | null;
  message: string | null;
  semantic?: SemanticAssessment;
  wiki_context?: string[];
  route_facts?: string[];
}

export interface AnswerResponse {
  question: string;
  status: 'answered' | 'insufficient_evidence' | 'provider_error' | 'retrieval_error';
  answer: string;
  citations: AnswerCitation[];
  provider: string;
  model: string;
  retrieval: RetrievalMode;
  evidence_count: number;
  stale_files: string[];
  message: string | null;
  evidence_digest?: string | null;
  error_code?: string | null;
  abstention_reason?: string | null;
  effective_query?: string | null;
  direction?: TraversalDirection | null;
  input_tokens_estimate?: number;
  semantic?: SemanticAssessment;
}
