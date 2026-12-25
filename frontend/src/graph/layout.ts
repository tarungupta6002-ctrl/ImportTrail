/** Convert actual API graph data into laid-out React Flow elements. */
import dagre from '@dagrejs/dagre';
import type { Edge, Node } from '@xyflow/react';
import type { AnalysisResponse, ImpactResponse } from '../api/types';

type GraphNode = AnalysisResponse['nodes'][number];
type GraphEdge = AnalysisResponse['edges'][number];

export interface FlowNodeData extends Record<string, unknown> {
  label: string;
  fullPath: string;
  kind: 'file' | 'external';
  inCycle: boolean;
  highlighted: boolean;
}

export interface FlowFilterOptions {
  query?: string;
  showExternal?: boolean;
  onlyCycles?: boolean;
  connectedTo?: string | null;
  impactIds?: string[];
}

export interface FlowStyleOptions {
  selectedId?: string | null;
  impact?: ImpactResponse | null;
}

export interface FlowOptions extends FlowFilterOptions, FlowStyleOptions {}

export interface PositionedNode {
  raw: GraphNode;
  label: string;
  inCycle: boolean;
  position: { x: number; y: number };
}

export interface FlowLayout {
  nodes: PositionedNode[];
  edges: GraphEdge[];
  cycleEdges: Set<string>;
  neighbors: Map<string, Set<string>>;
}

/** Run Dagre once for the current graph structure and active filters. */
export function computeFlowLayout(report: AnalysisResponse, options: FlowFilterOptions = {}): FlowLayout {
  const layout = new dagre.graphlib.Graph();
  layout.setGraph({ rankdir: 'LR', nodesep: 42, ranksep: 92, marginx: 35, marginy: 35, ranker: 'network-simplex' });
  layout.setDefaultEdgeLabel(() => ({}));
  const cycleNodes = new Set(report.cycles.flat());
  const cycleEdges = new Set<string>();
  for (const cycle of report.cycles) {
    cycle.forEach((source, index) => cycleEdges.add(`${source}\0${cycle[(index + 1) % cycle.length]}`));
  }
  const query = options.query?.toLowerCase() ?? '';
  let connectedFilter: Set<string> | null = null;
  if (options.connectedTo) {
    connectedFilter = new Set([options.connectedTo]);
    for (const id of options.impactIds ?? []) connectedFilter.add(id);
    for (const edge of report.edges) {
      if (edge.source === options.connectedTo) connectedFilter.add(edge.target);
      if (edge.target === options.connectedTo) connectedFilter.add(edge.source);
    }
  }
  const nodes = report.nodes.filter((node) =>
    (options.showExternal !== false || node.kind !== 'external') &&
    (!options.onlyCycles || cycleNodes.has(node.id)) &&
    (!connectedFilter || connectedFilter.has(node.id)) &&
    (!query || node.label.toLowerCase().includes(query) ||
      node.id.toLowerCase().includes(query)));
  const visible = new Set(nodes.map((node) => node.id));
  const edges = report.edges.filter((edge) => visible.has(edge.source) && visible.has(edge.target));
  const neighbors = new Map<string, Set<string>>();
  for (const edge of edges) {
    let from = neighbors.get(edge.source);
    if (!from) { from = new Set(); neighbors.set(edge.source, from); }
    from.add(edge.target);
    let to = neighbors.get(edge.target);
    if (!to) { to = new Set(); neighbors.set(edge.target, to); }
    to.add(edge.source);
  }
  for (const node of nodes) layout.setNode(node.id, { width: 190, height: 54 });
  for (const edge of edges) layout.setEdge(edge.source, edge.target);
  if (nodes.length > 0) dagre.layout(layout);

  return {
    nodes: nodes.map((raw) => {
      const position = layout.node(raw.id);
      return {
        raw,
        label: raw.label.split(/[\\/]/).pop() ?? raw.label,
        inCycle: cycleNodes.has(raw.id),
        position: { x: position.x - 95, y: position.y - 27 },
      };
    }),
    edges,
    cycleEdges,
    neighbors,
  };
}

function nodeTypeClass(raw: GraphNode): string {
  if (raw.kind === 'external') return 'node-type-pkg';
  const lower = raw.id.toLowerCase();
  if (lower.endsWith('.tsx')) return 'node-type-tsx';
  if (lower.endsWith('.jsx')) return 'node-type-jsx';
  if (lower.endsWith('.ts') || lower.endsWith('.mts') || lower.endsWith('.cts')) return 'node-type-ts';
  return 'node-type-js';
}

/** Apply selection and impact styling without re-running Dagre layout. */
export function styleFlowLayout(
  layout: FlowLayout,
  options: FlowStyleOptions = {},
): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  const impacted = new Set(options.impact?.affected_files.map((file) => file.path) ?? []);
  const impactEdges = new Set<string>();
  for (const file of options.impact?.affected_files ?? []) {
    file.chain.slice(1).forEach((dependent, index) =>
      impactEdges.add(`${dependent}\0${file.chain[index]}`));
  }
  const connected = options.selectedId ? layout.neighbors.get(options.selectedId) : undefined;

  return {
    nodes: layout.nodes.map(({ raw, label, inCycle, position }) => {
      const highlighted = impacted.has(raw.id) || options.impact?.changed_file === raw.id;
      return {
        id: raw.id,
        type: 'file',
        position,
        data: { label, fullPath: raw.id, kind: raw.kind, inCycle, highlighted: Boolean(highlighted) },
        className: [raw.kind === 'external' ? 'external-node' : inCycle ? 'cycle-node' : 'file-node',
          nodeTypeClass(raw),
          options.selectedId === raw.id ? 'selected' : '', highlighted ? 'impact-node' : '',
          (options.impact ? !highlighted : options.selectedId && !connected?.has(raw.id) && raw.id !== options.selectedId) ? 'muted-node' : ''].filter(Boolean).join(' '),
      };
    }),
    edges: layout.edges.map((edge) => {
      const cyclic = layout.cycleEdges.has(`${edge.source}\0${edge.target}`);
      const affected = impactEdges.has(`${edge.source}\0${edge.target}`);
      const touchesSelection = Boolean(options.selectedId &&
        (edge.source === options.selectedId || edge.target === options.selectedId));
      return {
        id: `${edge.source}\0${edge.target}`,
        source: edge.source,
        target: edge.target,
        type: 'smoothstep',
        label: edge.occurrences.length > 1 ? `${edge.occurrences.length} imports` : undefined,
        animated: cyclic && !options.impact,
        className: affected ? 'impact-edge' : touchesSelection ? 'selected-edge' : cyclic ? 'cycle-edge' : undefined,
        style: {
          stroke: affected || touchesSelection ? 'var(--interactive)' : cyclic ? 'var(--warning)' : 'var(--edge-default)',
          strokeWidth: affected || touchesSelection ? 3 : cyclic ? 2.1 : 1.75,
          opacity: (options.impact ? !affected : options.selectedId && !touchesSelection) ? 0.22 : 1,
        },
      };
    }),
  };
}

/** Convenience helper combining layout computation and styling. */
export function toFlow(report: AnalysisResponse, options: FlowOptions = {}): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  return styleFlowLayout(computeFlowLayout(report, options), options);
}
