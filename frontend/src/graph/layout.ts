/** Convert actual API graph data into laid-out React Flow elements. */
import dagre from '@dagrejs/dagre';
import type { Edge, Node } from '@xyflow/react';
import type { AnalysisResponse } from '../api/types';

export interface FlowNodeData extends Record<string, unknown> {
  label: string;
  kind: 'file' | 'external';
  inCycle: boolean;
}

export function toFlow(report: AnalysisResponse): { nodes: Node<FlowNodeData>[]; edges: Edge[] } {
  const layout = new dagre.graphlib.Graph();
  layout.setGraph({ rankdir: 'LR', nodesep: 42, ranksep: 110 });
  layout.setDefaultEdgeLabel(() => ({}));
  const cycleNodes = new Set(report.cycles.flat());
  const cycleEdges = new Set<string>();
  for (const cycle of report.cycles) {
    cycle.forEach((source, index) => cycleEdges.add(`${source}\0${cycle[(index + 1) % cycle.length]}`));
  }
  for (const node of report.nodes) layout.setNode(node.id, { width: 220, height: 64 });
  for (const edge of report.edges) layout.setEdge(edge.source, edge.target);
  dagre.layout(layout);

  return {
    nodes: report.nodes.map((node) => {
      const position = layout.node(node.id);
      return {
        id: node.id,
        type: 'default',
        position: { x: position.x - 110, y: position.y - 32 },
        data: { label: node.label, kind: node.kind, inCycle: cycleNodes.has(node.id) },
        className: node.kind === 'external' ? 'external-node' : cycleNodes.has(node.id) ? 'cycle-node' : 'file-node',
      };
    }),
    edges: report.edges.map((edge) => {
      const cyclic = cycleEdges.has(`${edge.source}\0${edge.target}`);
      return {
        id: `${edge.source}\0${edge.target}`,
        source: edge.source,
        target: edge.target,
        label: edge.occurrences.length > 1 ? `${edge.occurrences.length} imports` : undefined,
        animated: cyclic,
        style: { stroke: cyclic ? '#f97316' : '#64748b', strokeWidth: cyclic ? 2.5 : 1.5 },
      };
    }),
  };
}
