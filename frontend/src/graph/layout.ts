/** Convert actual API graph data into laid-out React Flow elements. */
import dagre from '@dagrejs/dagre';
import type { Edge, Node } from '@xyflow/react';
import type { AnalysisResponse, ImpactResponse } from '../api/types';

export interface FlowNodeData extends Record<string, unknown> {
  label: string;
  fullPath: string;
  kind: 'file' | 'external';
  inCycle: boolean;
  highlighted: boolean;
}

export interface FlowOptions {
  query?: string;
  showExternal?: boolean;
  onlyCycles?: boolean;
  selectedId?: string | null;
  impact?: ImpactResponse | null;
}

export function toFlow(report: AnalysisResponse, options: FlowOptions = {}): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  const layout = new dagre.graphlib.Graph();
  layout.setGraph({ rankdir: 'LR', nodesep: 42, ranksep: 92, marginx: 35, marginy: 35, ranker: 'network-simplex' });
  layout.setDefaultEdgeLabel(() => ({}));
  const cycleNodes = new Set(report.cycles.flat());
  const impacted = new Set(options.impact?.affected_files.map((file) => file.path) ?? []);
  const impactEdges = new Set<string>();
  for (const file of options.impact?.affected_files ?? []) {
    file.chain.slice(1).forEach((dependent, index) =>
      impactEdges.add(`${dependent}\0${file.chain[index]}`));
  }
  const cycleEdges = new Set<string>();
  for (const cycle of report.cycles) {
    cycle.forEach((source, index) => cycleEdges.add(`${source}\0${cycle[(index + 1) % cycle.length]}`));
  }
  const nodes = report.nodes.filter((node) =>
    (options.showExternal !== false || node.kind !== 'external') &&
    (!options.onlyCycles || cycleNodes.has(node.id)) &&
    (!options.query || node.label.toLowerCase().includes(options.query.toLowerCase()) ||
      node.id.toLowerCase().includes(options.query.toLowerCase())));
  const visible = new Set(nodes.map((node) => node.id));
  const edges = report.edges.filter((edge) => visible.has(edge.source) && visible.has(edge.target));
  const connected = new Set<string>();
  for (const edge of edges) if (edge.source === options.selectedId || edge.target === options.selectedId) {
    connected.add(edge.source); connected.add(edge.target);
  }
  for (const node of nodes) layout.setNode(node.id, { width: 190, height: 54 });
  for (const edge of edges) layout.setEdge(edge.source, edge.target);
  dagre.layout(layout);

  return {
    nodes: nodes.map((node) => {
      const position = layout.node(node.id);
      const highlighted = impacted.has(node.id) || options.impact?.changed_file === node.id;
      return {
        id: node.id,
        type: 'file',
        position: { x: position.x - 95, y: position.y - 27 },
        data: { label: node.label.split(/[\\/]/).pop() ?? node.label, fullPath: node.id,
          kind: node.kind, inCycle: cycleNodes.has(node.id), highlighted: Boolean(highlighted) },
        className: [node.kind === 'external' ? 'external-node' : cycleNodes.has(node.id) ? 'cycle-node' : 'file-node',
          options.selectedId === node.id ? 'selected' : '', highlighted ? 'impact-node' : '',
          options.impact && !highlighted || options.selectedId && !connected.has(node.id) && node.id !== options.selectedId ? 'muted-node' : ''].filter(Boolean).join(' '),
      };
    }),
    edges: edges.map((edge) => {
      const cyclic = cycleEdges.has(`${edge.source}\0${edge.target}`);
      const affected = impactEdges.has(`${edge.source}\0${edge.target}`);
      return {
        id: `${edge.source}\0${edge.target}`,
        source: edge.source,
        target: edge.target,
        type: 'smoothstep',
        label: edge.occurrences.length > 1 ? `${edge.occurrences.length} imports` : undefined,
        animated: cyclic && !options.impact,
        className: affected ? 'impact-edge' : undefined,
        style: { stroke: affected ? '#2668bd' : options.selectedId &&
          (edge.source === options.selectedId || edge.target === options.selectedId) ? '#2668bd' :
          cyclic ? '#bd7518' : '#87939d',
          strokeWidth: affected || (options.selectedId &&
            (edge.source === options.selectedId || edge.target === options.selectedId)) ? 2.7 : 1.5,
          opacity: (options.impact && !affected) || (options.selectedId &&
            edge.source !== options.selectedId && edge.target !== options.selectedId) ? 0.22 : 1 },
      };
    }),
  };
}
