/** Lay a wiki diagram out: request addresses first, then the files they reach, grouped when dense. */
import dagre from '@dagrejs/dagre';
import { Position, type Edge, type Node } from '@xyflow/react';
import type { WikiPage } from '../../api/wiki';

const WIDTH = 188;
const HEIGHT = 52;
const ROW = 24;
/** More files than this are hard to read one box each. */
export const DENSE = 9;
const ROLES: [RegExp, string][] = [
  [/controller/i, 'controller'], [/service/i, 'service'], [/entity|model|schema/i, 'data model'],
  [/middleware/i, 'middleware'], [/module/i, 'module'], [/dto/i, 'input shape'], [/route/i, 'routes'],
];

export function roleOf(path: string): string {
  const name = path.split('/').pop() ?? path;
  return ROLES.find(([pattern]) => pattern.test(name))?.[1] ?? '';
}

/** One box of the diagram as a list entry, for screens too narrow to draw it. */
export interface Step {
  id: string;
  className: string;
  title: string;
  note: string;
  files: { id: string; label: string; path: string | null }[];
  uses: string[];
}

export interface Flow {
  stack: Step[];
  nodes: Node[];
  edges: Edge[];
  height: number;
  grouped: boolean;
  /** Every arrow by name, for readers who cannot use the drawing. */
  links: [string, string][];
  /** Files of the page with no import link inside the diagram, listed as text instead. */
  alone: string[];
}

type DiagramNode = WikiPage['diagram']['nodes'][number];

/** Folder names below the folder all files share; the role in the name when they sit together. */
function groupNames(files: DiagramNode[]): Map<string, string> {
  const folders = files.map((node) => (node.path ?? '').split('/').slice(0, -1));
  let shared = 0;
  while (folders.length > 0 && folders.every((parts) => parts.length > shared && parts[shared] === folders[0][shared])) shared += 1;
  const byFolder = new Map(files.map((node, i) => [node.id, folders[i].slice(shared).join('/') || folders[i].at(-1) || 'top level']));
  if (new Set(byFolder.values()).size > 1) return byFolder;
  return new Map(files.map((node) => [node.id, roleOf(node.path ?? '') || 'other files']));
}

interface Item { id: string; className: string; title: string; note: string; files?: DiagramNode[] }

export function layoutFlow(page: WikiPage, options: { group?: boolean; onFile?: (path: string) => void } = {}): Flow | null {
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

  const names = groupNames(files);
  const grouped = !!options.group && files.every((node) => node.path) && new Set(names.values()).size > 1;
  const owner = new Map(files.map((node) => [node.id, grouped ? `group:${names.get(node.id)}` : node.id]));
  const items: Item[] = [...entries].map(([file, list]) => ({
    id: `request:${file}`, className: 'entry-node',
    title: list.length === 1 ? list[0] : `${list.length} request addresses`,
    note: list.length === 1 ? 'request' : list[0].split(' ')[1],
  }));
  if (grouped) {
    for (const name of new Set(names.values())) {
      const members = files.filter((node) => names.get(node.id) === name);
      items.push({ id: `group:${name}`, className: 'group-node', title: name, note: '', files: members });
    }
  } else {
    items.push(...files.map((node) => ({
      id: node.id, className: node.own === false ? 'external-node' : 'file-node',
      title: node.label, note: node.path ? roleOf(node.path) : '',
    })));
  }
  const drawn = [...new Map(edges.map(([source, target, entry]) => {
    const from = owner.get(source) ?? source;
    const to = owner.get(target) ?? target;
    return [`${from}>${to}`, [from, to, entry] as const];
  })).values()].filter(([from, to]) => from !== to);

  const size = (item: Item) => ({ width: WIDTH, height: item.files ? 36 + item.files.length * ROW : HEIGHT });
  const arrange = (rankdir: 'TB' | 'LR') => {
    const graph = new dagre.graphlib.Graph();
    graph.setGraph({ rankdir, nodesep: 18, ranksep: 48, marginx: 12, marginy: 12 });
    graph.setDefaultEdgeLabel(() => ({}));
    items.forEach((item) => graph.setNode(item.id, size(item)));
    drawn.forEach(([source, target]) => graph.setEdge(source, target));
    dagre.layout(graph);
    const { width = 1, height = 1 } = graph.graph();
    // How large the labels stay when the whole drawing is fitted into a typical reading column.
    return { graph, rankdir, height, scale: Math.min(680 / width, 520 / height) };
  };
  const down = arrange('TB');
  const across = arrange('LR');
  const best = across.scale > down.scale * 1.15 ? across : down;
  const horizontal = best.rankdir === 'LR';

  const label = (item: Item) => <span className="wiki-node">
    <strong>{item.title}</strong>
    {item.note && <small>{item.note}</small>}
    {item.files?.map((file) => <button key={file.id} type="button" className="wiki-node-file nodrag nopan"
      title={file.path} onClick={(event) => { event.stopPropagation(); if (file.path) options.onFile?.(file.path); }}>
      {file.label}
    </button>)}
  </span>;

  const title = new Map(items.map((item) => [item.id, item.title]));
  const place = (id: string) => down.graph.node(id);
  const stack = [...items]
    .sort((a, b) => place(a.id).y - place(b.id).y || place(a.id).x - place(b.id).x)
    .map((item) => ({
      id: item.id, className: item.className, title: item.title, note: item.note,
      files: (item.files ?? []).map((file) => ({ id: file.id, label: file.label, path: file.path ?? null })),
      uses: drawn.filter(([source]) => source === item.id).map(([, target]) => title.get(target) ?? target),
    }));

  return {
    stack,
    nodes: items.map((item) => ({
      id: item.id, className: item.className,
      sourcePosition: horizontal ? Position.Right : Position.Bottom,
      targetPosition: horizontal ? Position.Left : Position.Top,
      data: { label: label(item) },
      position: { x: best.graph.node(item.id).x - size(item).width / 2, y: best.graph.node(item.id).y - size(item).height / 2 },
      style: { width: WIDTH },
    })),
    edges: drawn.map(([source, target, entry]) => ({
      id: `${source}>${target}`, source, target, animated: entry, markerEnd: { type: 'arrowclosed' as const },
    })),
    height: Math.min(Math.max(best.height + 40, 240), 600),
    grouped,
    links: edges.filter(([, , entry]) => !entry).map(([source, target]) => [
      files.find((node) => node.id === source)?.label ?? source, files.find((node) => node.id === target)?.label ?? target,
    ]),
    alone,
  };
}
