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

/** Compute the shortest unique trailing relative path for each visible file node. */
export function disambiguateLabels(nodes: GraphNode[]): Map<string, string> {
  const labels = new Map<string, string>();
  const fileParts = new Map<string, string[]>();
  const depth = new Map<string, number>();

  for (const node of nodes) {
    if (node.kind === 'external') {
      labels.set(node.id, node.label.split(/[\\/]/).pop() ?? node.label);
      continue;
    }
    const parts = node.label.split(/[\\/]/).filter(Boolean);
    fileParts.set(node.id, parts.length > 0 ? parts : [node.label]);
    depth.set(node.id, 1);
  }

  for (let guard = 0; guard < 16; guard += 1) {
    const groups = new Map<string, string[]>();
    for (const [id, parts] of fileParts) {
      const k = depth.get(id) ?? 1;
      const candidate = parts.slice(-k).join('/');
      let bucket = groups.get(candidate);
      if (!bucket) { bucket = []; groups.set(candidate, bucket); }
      bucket.push(id);
    }
    let expanded = false;
    for (const [candidate, ids] of groups) {
      if (ids.length <= 1) {
        labels.set(ids[0], candidate);
        continue;
      }
      for (const id of ids) {
        const parts = fileParts.get(id)!;
        const current = depth.get(id) ?? 1;
        if (current < parts.length) {
          depth.set(id, current + 1);
          expanded = true;
        } else {
          labels.set(id, candidate);
        }
      }
    }
    if (!expanded) break;
  }

  for (const [id, parts] of fileParts) {
    if (!labels.has(id)) {
      labels.set(id, parts.slice(-(depth.get(id) ?? 1)).join('/'));
    }
  }
  return labels;
}

/** Run Dagre once for the current graph structure and active filters. */
export function computeFlowLayout(report: AnalysisResponse, options: FlowFilterOptions = {}): FlowLayout {
  const layout = new dagre.graphlib.Graph();
  layout.setGraph({ rankdir: 'LR', nodesep: 56, ranksep: 112, marginx: 42, marginy: 40, ranker: 'network-simplex' });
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
  for (const node of nodes) layout.setNode(node.id, { width: 242, height: 60 });
  for (const edge of edges) layout.setEdge(edge.source, edge.target);
  if (nodes.length > 0) dagre.layout(layout);
  const labelMap = disambiguateLabels(nodes);

  return {
    nodes: nodes.map((raw) => {
      const position = layout.node(raw.id);
      return {
        raw,
        label: labelMap.get(raw.id) ?? (raw.label.split(/[\\/]/).pop() ?? raw.label),
        inCycle: cycleNodes.has(raw.id),
        position: { x: position.x - 121, y: position.y - 30 },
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

/** Pick a meaningful initial focus node for large, sparse, or disconnected graphs.
 *
 * Strategy (repository-independent, deterministic):
 * 1. Find connected components over rendered undirected edges.
 * 2. Select the largest component (tie-break: more edges, then more file nodes, then smallest ID).
 * 3. Inside that component, prefer a file node bridging callers & callees (in > 0 && out > 0),
 *    then highest total degree, then highest in-degree, then lexicographical ID.
 * 4. If all nodes are isolated, fall back to the first file node alphabetically.
 */
export function pickInitialFocusNode(layout: FlowLayout): string | null {
  if (layout.nodes.length === 0) return null;
  if (layout.nodes.length === 1) return layout.nodes[0].raw.id;

  const byId = new Map<string, PositionedNode>();
  const inDeg = new Map<string, number>();
  const outDeg = new Map<string, number>();
  for (const node of layout.nodes) {
    byId.set(node.raw.id, node);
    inDeg.set(node.raw.id, 0);
    outDeg.set(node.raw.id, 0);
  }
  for (const edge of layout.edges) {
    if (!byId.has(edge.source) || !byId.has(edge.target)) continue;
    outDeg.set(edge.source, (outDeg.get(edge.source) ?? 0) + 1);
    inDeg.set(edge.target, (inDeg.get(edge.target) ?? 0) + 1);
  }

  const visited = new Set<string>();
  const components: { ids: string[]; edgeSum: number; fileCount: number; minId: string }[] = [];

  for (const node of layout.nodes) {
    const startId = node.raw.id;
    if (visited.has(startId)) continue;
    const queue = [startId];
    visited.add(startId);
    const ids: string[] = [];
    let degSum = 0;
    let fileCount = 0;
    let minId = startId;

    while (queue.length > 0) {
      const cur = queue.shift()!;
      ids.push(cur);
      if (cur < minId) minId = cur;
      if (byId.get(cur)?.raw.kind === 'file') fileCount += 1;
      degSum += (inDeg.get(cur) ?? 0) + (outDeg.get(cur) ?? 0);
      const adj = layout.neighbors.get(cur);
      if (!adj) continue;
      for (const next of adj) {
        if (!visited.has(next) && byId.has(next)) {
          visited.add(next);
          queue.push(next);
        }
      }
    }
    components.push({ ids, edgeSum: Math.floor(degSum / 2), fileCount, minId });
  }

  components.sort((a, b) =>
    b.ids.length - a.ids.length ||
    b.edgeSum - a.edgeSum ||
    b.fileCount - a.fileCount ||
    a.minId.localeCompare(b.minId),
  );

  const chosen = components[0];
  const fileIds = chosen.ids.filter((id) => byId.get(id)?.raw.kind === 'file');
  const candidates = fileIds.length > 0 ? fileIds : chosen.ids;

  candidates.sort((a, b) => {
    const aIn = inDeg.get(a) ?? 0;
    const aOut = outDeg.get(a) ?? 0;
    const bIn = inDeg.get(b) ?? 0;
    const bOut = outDeg.get(b) ?? 0;
    const aBridge = aIn > 0 && aOut > 0 ? 1 : 0;
    const bBridge = bIn > 0 && bOut > 0 ? 1 : 0;
    return (
      bBridge - aBridge ||
      (bIn + bOut) - (aIn + aOut) ||
      bIn - aIn ||
      a.localeCompare(b)
    );
  });

  return candidates[0] ?? null;
}

/** Convenience helper combining layout computation and styling. */
export function toFlow(report: AnalysisResponse, options: FlowOptions = {}): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  return styleFlowLayout(computeFlowLayout(report, options), options);
}
