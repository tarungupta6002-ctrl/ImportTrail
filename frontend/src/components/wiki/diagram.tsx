/** Lay a wiki diagram out top to bottom: request addresses first, then the files they reach. */
import dagre from '@dagrejs/dagre';
import { Position, type Edge, type Node } from '@xyflow/react';
import type { WikiPage } from '../../api/wiki';

const WIDTH = 190;
const HEIGHT = 52;
const ROLES: [RegExp, string][] = [
  [/controller/i, 'controller'], [/service/i, 'service'], [/entity|model|schema/i, 'data model'],
  [/middleware/i, 'middleware'], [/module/i, 'module'], [/dto/i, 'input shape'], [/route/i, 'routes'],
];

export function roleOf(path: string): string {
  const name = path.split('/').pop() ?? path;
  return ROLES.find(([pattern]) => pattern.test(name))?.[1] ?? '';
}

export interface Flow {
  nodes: Node[];
  edges: Edge[];
  height: number;
  /** Files of the page with no import link inside the diagram, listed as text instead. */
  alone: string[];
}

export function layoutFlow(page: WikiPage): Flow | null {
  const entries = new Map<string, string[]>();
  for (const endpoint of page.endpoints ?? []) {
    if (!page.diagram.nodes.some((node) => node.path === endpoint.file)) continue;
    entries.set(endpoint.file, [...(entries.get(endpoint.file) ?? []), `${endpoint.method} ${endpoint.url}`]);
  }
  const edges: [string, string, boolean][] = page.diagram.edges.map(([source, target]) => [source, target, false]);
  for (const file of entries.keys()) edges.push([`request:${file}`, file, true]);
  const linked = new Set(edges.flatMap(([source, target]) => [source, target]));
  const files = page.diagram.nodes.filter((node) => linked.has(node.id));
  const alone = page.diagram.nodes.filter((node) => !linked.has(node.id)).map((node) => node.label);
  if (files.length === 0) return null;

  const items = [
    ...[...entries].map(([file, list]) => ({
      id: `request:${file}`, className: 'entry-node',
      title: list.length === 1 ? list[0] : `${list.length} request addresses`,
      note: list.length === 1 ? 'request' : list[0].split(' ')[1],
    })),
    ...files.map((node) => ({
      id: node.id, className: node.own === false ? 'external-node' : 'file-node',
      title: node.label, note: node.path ? roleOf(node.path) : '',
    })),
  ];
  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: 'TB', nodesep: 20, ranksep: 46, marginx: 12, marginy: 12 });
  graph.setDefaultEdgeLabel(() => ({}));
  items.forEach((item) => graph.setNode(item.id, { width: WIDTH, height: HEIGHT }));
  edges.forEach(([source, target]) => graph.setEdge(source, target));
  dagre.layout(graph);
  return {
    nodes: items.map((item) => ({
      id: item.id, className: item.className, sourcePosition: Position.Bottom, targetPosition: Position.Top,
      data: { label: <span className="wiki-node"><strong>{item.title}</strong>{item.note && <small>{item.note}</small>}</span> },
      position: { x: graph.node(item.id).x - WIDTH / 2, y: graph.node(item.id).y - HEIGHT / 2 },
      style: { width: WIDTH },
    })),
    edges: edges.map(([source, target, entry]) => ({ id: `${source}>${target}`, source, target, animated: entry })),
    height: Math.min(Math.max(graph.graph().height ?? 0, 220), 520),
    alone,
  };
}
