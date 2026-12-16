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
