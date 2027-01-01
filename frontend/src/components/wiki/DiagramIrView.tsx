/** Unified interactive viewer for all 8 source-grounded Detailed Wiki diagram types (Phase DW-3/DW-4). */
import dagre from '@dagrejs/dagre';
import { Background, Controls, Position, ReactFlow, type Edge, type Node } from '@xyflow/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { DiagramEdgeIR, DiagramIR, DiagramNodeIR } from '../../api/wiki';
import { ErDiagram } from './ErDiagram';
import { SequenceDiagram } from './SequenceDiagram';

interface Props {
  diagram: DiagramIR;
  onSource?: (path: string, line?: number) => void;
}

const NODE_W = 224;
const NODE_H = 60;
const NARROW_QUERY = '(max-width: 600px)';

const GROUNDING_META = {
  static_verified: { label: 'Static references', cls: 'grounding-static' },
  partial_verified: { label: 'Partially verified', cls: 'grounding-ast' },
  ast_verified: { label: 'Partially verified', cls: 'grounding-ast' },
  inferred_flow: { label: 'Inferred flow', cls: 'grounding-inferred' },
} as const;

const TYPE_LABEL: Record<DiagramIR['type'], string> = {
  dependency: 'Dependencies',
  architecture: 'Architecture',
  er: 'ER Diagram',
  flowchart: 'Control Flow',
  sequence: 'Sequence',
  decision: 'Decision Tree',
  dataflow: 'Data Flow',
  state: 'State Lifecycle',
};

function useNarrowViewport(): boolean {
  const [narrow, setNarrow] = useState(() => window.matchMedia?.(NARROW_QUERY).matches ?? false);
  useEffect(() => {
    const query = window.matchMedia?.(NARROW_QUERY);
    if (!query) return;
    const onChange = () => setNarrow(query.matches);
    query.addEventListener('change', onChange);
    return () => query.removeEventListener('change', onChange);
  }, []);
  return narrow;
}

function edgeStroke(edge: DiagramEdgeIR): string {
  if (edge.outcome === 'failure') return 'var(--diag-failure)';
  if (edge.outcome === 'success') return 'var(--diag-success)';
  if (edge.relation === 'call' || edge.relation === 'http_route') return 'var(--accent)';
  if (edge.relation === 'schema_ref' || edge.relation === 'fk') return 'var(--diag-data)';
  if (edge.relation === 'inferred_step') return 'var(--diag-branch)';
  return 'var(--diag-edge)';
}

function edgeDashed(edge: DiagramEdgeIR): boolean {
  if (edge.verified === false) return true;
  return (
    edge.relation === 'import'
    || edge.relation === 'reference'
    || edge.relation === 'schema_ref'
    || edge.relation === 'inferred_step'
  );
}

function nodeHeight(n: DiagramNodeIR): number {
  let h = NODE_H;
  if (n.label.length > 28) h += 14;
  if (n.subtitle) h += 18;
  if (n.modules?.length) h += 16;
  return h;
}

export function getDiagramFitOptions(narrow: boolean, isFull: boolean) {
  return {
    minZoom: narrow ? 0.22 : isFull ? 0.32 : 0.26,
    maxZoom: 1.15,
    padding: isFull ? 0.12 : 0.18,
  };
}

function buildFlowLayout(diagram: DiagramIR): { nodes: Node[]; edges: Edge[]; height: number; width: number } {
  const rankdir: 'TB' | 'LR' =
    diagram.type === 'dataflow' || diagram.type === 'state' ? 'LR' : 'TB';
  const dense = diagram.nodes.length >= 10;
  const g = new dagre.graphlib.Graph();
  g.setGraph({
    rankdir,
    nodesep: dense ? 28 : 40,
    ranksep: dense ? 56 : 68,
    marginx: 20,
    marginy: 20,
  });
  g.setDefaultEdgeLabel(() => ({}));

  diagram.nodes.forEach((n) => g.setNode(n.id, { width: NODE_W, height: nodeHeight(n) }));
  diagram.edges.forEach((e) => g.setEdge(e.from, e.to));
  dagre.layout(g);

  const horizontal = rankdir === 'LR';
  const nodes: Node[] = diagram.nodes.map((n) => {
    const pos = g.node(n.id);
    const h = nodeHeight(n);
    const roleTag = n.layer ? `${n.kind} · ${n.layer}` : n.kind;
    return {
      id: n.id,
      className: `diag-node diag-kind-${n.kind}${n.own === false ? ' external-node' : ''}`,
      sourcePosition: horizontal ? Position.Right : Position.Bottom,
      targetPosition: horizontal ? Position.Left : Position.Top,
      position: { x: pos.x - NODE_W / 2, y: pos.y - h / 2 },
      style: { width: NODE_W },
      data: {
        label: (
          <span className="wiki-node" title={n.tooltip ?? (n.path ? `${n.path}:${n.line ?? 1}` : n.label)}>
            <strong>{n.label}</strong>
            {n.subtitle && <span className="wiki-node-sub">{n.subtitle}</span>}
            {n.modules && n.modules.length > 0 && (
              <span className="wiki-node-mods">{n.modules.join(', ')}</span>
            )}
            <small>
              {roleTag}
              {n.line ? ` · L${n.line}` : ''}
            </small>
          </span>
        ),
      },
    };
  });

  const edges: Edge[] = diagram.edges.map((e) => {
    const stroke = edgeStroke(e);
    const dashed = edgeDashed(e);
    const text = e.order ? `${e.order}. ${e.label}` : e.label;
    return {
      id: e.id,
      type: 'smoothstep',
      source: e.from,
      target: e.to,
      label: text,
      animated: e.relation === 'http_route',
      style: { stroke, strokeWidth: 1.7, strokeDasharray: dashed ? '5 4' : undefined },
      labelStyle: { fontSize: 10, fill: 'var(--text)', fontWeight: 600 },
      labelBgStyle: { fill: 'var(--surface)', fillOpacity: 0.94 },
      labelBgPadding: [4, 2] as [number, number],
      markerEnd: { type: 'arrowclosed' as const, color: stroke },
    };
  });

  const graphHeight = g.graph().height ?? 260;
  const graphWidth = g.graph().width ?? 360;
  return {
    nodes,
    edges,
    height: Math.min(Math.max(graphHeight + 52, 260), dense ? 560 : 600),
    width: Math.max(graphWidth, 320),
  };
}

function StepList({ diagram, onSource }: { diagram: DiagramIR; onSource: (path: string, line?: number) => void }) {
  const byId = new Map<string, DiagramNodeIR>(diagram.nodes.map((n) => [n.id, n]));
  const ordered = [...diagram.edges].sort((a, b) => (a.order ?? 999) - (b.order ?? 999));
  return (
    <ol className="wiki-stack wiki-diag-mobile" aria-label={`${diagram.title} as a list`}>
      {ordered.length > 0 ? ordered.map((edge) => {
        const src = byId.get(edge.from);
        const tgt = byId.get(edge.to);
        const cit = diagram.citations.find((c) => c.id === edge.citation_id);
        return (
          <li key={edge.id} className={`diag-step outcome-${edge.outcome}`}>
            <div className="diag-step-top">
              <strong>{edge.order ? `${edge.order}. ` : ''}{src?.label ?? edge.from}</strong>
              <span className="diag-step-arrow">→</span>
              <strong>{tgt?.label ?? edge.to}</strong>
            </div>
            <small>
              {edge.relation.replace('_', ' ')} · {edge.label}
              {edge.verified === false ? ' · inferred' : ''}
              {edge.outcome !== 'normal' ? ` (${edge.outcome})` : ''}
              {edge.condition ? ` · if ${edge.condition}` : ''}
            </small>
            {cit?.path && (
              <button type="button" className="wiki-node-file" onClick={() => onSource(cit.path, edge.line ?? cit.start_line)}>
                {cit.path}:L{edge.line ?? cit.start_line}
              </button>
            )}
          </li>
        );
      }) : diagram.nodes.map((node) => (
        <li key={node.id} className={`diag-step kind-${node.kind}`}>
          <button type="button" className="wiki-stack-title" onClick={() => { if (node.path) onSource(node.path, node.line); }}>
            {node.label}
          </button>
          <small>{node.kind}{node.path ? ` · ${node.path}:L${node.line ?? 1}` : ''}</small>
        </li>
      ))}
    </ol>
  );
}

export const ADAPTIVE_GROUP_THRESHOLD = 8;

export interface AdaptiveGroup {
  id: string;
  label: string;
  nodeIds: string[];
  nodeCount: number;
}

function groupKeyForNode(node: DiagramNodeIR): { id: string; label: string } {
  if (node.layer && node.layer.trim()) {
    const clean = node.layer.trim().toLowerCase();
    const label = clean.length <= 3 ? clean.toUpperCase() : clean.charAt(0).toUpperCase() + clean.slice(1);
    return { id: `layer:${clean}`, label };
  }
  const path = (node.path ?? '').replace(/\\/g, '/');
  if (path.includes('/')) {
    const parts = path.split('/').filter(Boolean);
    const dir = parts.length >= 3 ? `${parts[0]}/${parts[1]}` : parts[0];
    return { id: `dir:${dir}`, label: dir };
  }
  return { id: `kind:${node.kind}`, label: node.kind };
}

/**
 * Group wide dependency diagrams (>= 8 nodes) adaptively by layer, folder, or kind
 * so the initial view stays crisp and readable with progressive disclosure.
 */
export function buildAdaptiveGroupedDiagram(
  diagram: DiagramIR,
): { grouped: DiagramIR; groups: AdaptiveGroup[] } | null {
  if (diagram.type !== 'dependency' || diagram.nodes.length < ADAPTIVE_GROUP_THRESHOLD) {
    return null;
  }
  const buckets = new Map<string, { label: string; nodes: DiagramNodeIR[] }>();
  const nodeGroup = new Map<string, string>();
  for (const node of diagram.nodes) {
    const { id, label } = groupKeyForNode(node);
    const bucket = buckets.get(id) ?? { label, nodes: [] };
    bucket.nodes.push(node);
    buckets.set(id, bucket);
    nodeGroup.set(node.id, id);
  }
  if (buckets.size < 2 || buckets.size >= diagram.nodes.length) {
    return null;
  }
  const groups: AdaptiveGroup[] = [];
  const groupNodes: DiagramNodeIR[] = [];
  for (const [id, { label, nodes }] of buckets.entries()) {
    groups.push({ id, label, nodeIds: nodes.map((n) => n.id), nodeCount: nodes.length });
    const sample = nodes.slice(0, 3).map((n) => n.label.split('/').pop() ?? n.label);
    const extra = nodes.length > 3 ? ` +${nodes.length - 3}` : '';
    const rep = nodes[0];
    groupNodes.push({
      id,
      label: `${label} (${nodes.length} module${nodes.length === 1 ? '' : 's'})`,
      subtitle: 'Click to expand group',
      modules: [...sample, ...(extra ? [extra] : [])],
      kind: 'layer',
      layer: rep.layer,
      path: rep.path,
      line: rep.line,
      citation_id: rep.citation_id,
      tooltip: `${label}: ${nodes.map((n) => n.label).join(', ')}`,
    });
  }
  const pairEdges = new Map<string, { from: string; to: string; calls: number; imports: number; sample: DiagramEdgeIR }>();
  for (const edge of diagram.edges) {
    const sg = nodeGroup.get(edge.from);
    const tg = nodeGroup.get(edge.to);
    if (!sg || !tg || sg === tg) continue;
    const key = `${sg}->${tg}`;
    const agg = pairEdges.get(key) ?? { from: sg, to: tg, calls: 0, imports: 0, sample: edge };
    if (edge.relation === 'call' || edge.relation === 'http_route') agg.calls += 1;
    else agg.imports += 1;
    pairEdges.set(key, agg);
  }
  const groupEdges: DiagramEdgeIR[] = [];
  let idx = 1;
  for (const agg of pairEdges.values()) {
    const parts: string[] = [];
    if (agg.calls > 0) parts.push(`${agg.calls} call${agg.calls === 1 ? '' : 's'}`);
    if (agg.imports > 0) parts.push(`${agg.imports} import${agg.imports === 1 ? '' : 's'}`);
    groupEdges.push({
      id: `grp-e${idx++}`,
      from: agg.from,
      to: agg.to,
      label: parts.join(' · ') || 'links',
      relation: agg.calls > 0 ? 'call' : 'import',
      outcome: 'normal',
      verified: true,
      line: agg.sample.line,
      citation_id: agg.sample.citation_id,
    });
  }
  return {
    grouped: {
      ...diagram,
      id: `${diagram.id}-grouped`,
      nodes: groupNodes,
      edges: groupEdges,
    },
    groups,
  };
}

function buildGroupSubgraph(diagram: DiagramIR, groupId: string, groups: AdaptiveGroup[]): DiagramIR {
  const target = groups.find((g) => g.id === groupId);
  if (!target) return diagram;
  const focusIds = new Set(target.nodeIds);
  const includedIds = new Set(target.nodeIds);
  const relEdges = diagram.edges.filter((e) => focusIds.has(e.from) || focusIds.has(e.to));
  for (const e of relEdges) {
    includedIds.add(e.from);
    includedIds.add(e.to);
  }
  return {
    ...diagram,
    id: `${diagram.id}-${groupId}`,
    nodes: diagram.nodes.filter((n) => includedIds.has(n.id)),
    edges: relEdges,
  };
}

export function DiagramIrView({ diagram, onSource }: Props) {
  const [full, setFull] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [fitBucket, setFitBucket] = useState(0);
  const flowWrapRef = useRef<HTMLDivElement>(null);
  const [mobileMode, setMobileMode] = useState<'interactive' | 'list'>(() =>
    (typeof window !== 'undefined' && window.matchMedia?.(NARROW_QUERY).matches) ? 'list' : 'interactive',
  );
  const dialogRef = useRef<HTMLDialogElement>(null);
  const narrow = useNarrowViewport();
  const safeSource = onSource ?? (() => {});
  const isCustomSvg = diagram.type === 'sequence' || diagram.type === 'er';
  const adaptive = useMemo(() => (isCustomSvg ? null : buildAdaptiveGroupedDiagram(diagram)), [diagram, isCustomSvg]);
  const [depView, setDepView] = useState<'grouped' | 'all' | string>(() => (adaptive ? 'grouped' : 'all'));
  useEffect(() => {
    setDepView(adaptive ? 'grouped' : 'all');
  }, [diagram.id, adaptive]);

  const activeDiagram = useMemo(() => {
    if (!adaptive || depView === 'all') return diagram;
    if (depView === 'grouped') return adaptive.grouped;
    return buildGroupSubgraph(diagram, depView, adaptive.groups);
  }, [adaptive, depView, diagram]);

  const flowLayout = useMemo(() => (isCustomSvg ? null : buildFlowLayout(activeDiagram)), [activeDiagram, isCustomSvg]);
  const grounding = GROUNDING_META[diagram.grounding_kind] ?? GROUNDING_META.inferred_flow;

  useEffect(() => {
    if (isCustomSvg || typeof ResizeObserver === 'undefined') return;
    const el = flowWrapRef.current;
    if (!el) return;
    let lastBucket = Math.round(el.clientWidth / 48);
    const observer = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect?.width ?? 0;
      const next = Math.round(w / 48);
      if (next > 0 && next !== lastBucket) {
        lastBucket = next;
        setFitBucket(next);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [isCustomSvg, full, mobileMode]);

  useEffect(() => {
    const el = dialogRef.current;
    if (!full || !el) return;
    if (el.showModal) el.showModal();
    else el.setAttribute('open', '');
  }, [full]);

  const relations = useMemo(
    () => Array.from(new Set(diagram.edges.map((e) => e.relation))),
    [diagram.edges],
  );
  const hasInferred = useMemo(
    () => diagram.edges.some((e) => e.verified === false),
    [diagram.edges],
  );

  const openNode = (nodeId: string) => {
    if (adaptive && depView === 'grouped' && adaptive.groups.some((g) => g.id === nodeId)) {
      setDepView(nodeId);
      return;
    }
    const node = activeDiagram.nodes.find((n) => n.id === nodeId) ?? diagram.nodes.find((n) => n.id === nodeId);
    if (node?.path) safeSource(node.path, node.line);
  };
  const openEdge = (edgeId: string) => {
    const edge = activeDiagram.edges.find((e) => e.id === edgeId) ?? diagram.edges.find((e) => e.id === edgeId);
    if (!edge) return;
    const cit = diagram.citations.find((c) => c.id === edge.citation_id);
    if (cit?.path) safeSource(cit.path, edge.line ?? cit.start_line);
  };

  const renderCanvas = (isFull: boolean) => {
    if (diagram.type === 'sequence') {
      return <SequenceDiagram diagram={diagram} zoom={isFull ? zoom : Math.min(zoom, 1.5)} onSource={safeSource} />;
    }
    if (diagram.type === 'er') {
      return <ErDiagram diagram={diagram} zoom={isFull ? zoom : Math.min(zoom, 1.5)} onSource={safeSource} />;
    }
    if (!flowLayout) return null;
    const fitOptions = getDiagramFitOptions(narrow, isFull);
    return (
      <div
        ref={isFull ? undefined : flowWrapRef}
        className="wiki-diag-flow"
        style={{ height: isFull ? '72vh' : narrow ? 340 : flowLayout.height }}
      >
        <ReactFlow
          key={`${activeDiagram.id}-${isFull}-${narrow}-${zoom}-${fitBucket}`}
          nodes={flowLayout.nodes}
          edges={flowLayout.edges}
          fitView
          fitViewOptions={fitOptions}
          minZoom={0.18}
          maxZoom={2.5}
          panOnDrag
          zoomOnPinch
          nodesDraggable={false}
          nodesConnectable={false}
          zoomOnScroll={isFull}
          preventScrolling={isFull}
          onNodeClick={(_e, n) => openNode(n.id)}
          onEdgeClick={(_e, e) => openEdge(e.id)}
        >
          <Background />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
    );
  };

  const showListInline = narrow && mobileMode === 'list';

  return (
    <figure className={`wiki-diag-frame diag-type-${diagram.type}`} aria-label={diagram.title}>
      <figcaption className="wiki-diag-header">
        <div className="wiki-diag-title-group">
          <span className="wiki-diag-type-pill">{TYPE_LABEL[diagram.type]}</span>
          <strong>{diagram.title}</strong>
          <span className={`wiki-diag-grounding ${grounding.cls}`}>{grounding.label}</span>
          {diagram.mocked && <span className="wiki-diag-mocked">Mocked AI output</span>}
        </div>
        <div className="wiki-diag-actions">
          {narrow && (
            <div className="wiki-diag-mode-toggle" role="group" aria-label="Diagram view mode">
              <button
                type="button"
                className={`button ${mobileMode === 'interactive' ? 'button-primary' : 'button-ghost'}`}
                onClick={() => setMobileMode('interactive')}
              >
                Interactive
              </button>
              <button
                type="button"
                className={`button ${mobileMode === 'list' ? 'button-primary' : 'button-ghost'}`}
                onClick={() => setMobileMode('list')}
              >
                List view
              </button>
            </div>
          )}
          {isCustomSvg && !showListInline && (
            <>
              <button type="button" className="button button-ghost" aria-label="Zoom out" onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}>−</button>
              <button type="button" className="button button-ghost" aria-label="Fit to view" onClick={() => setZoom(1)}>Fit</button>
              <button type="button" className="button button-ghost" aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(2, Number((z + 0.15).toFixed(2))))}>+</button>
            </>
          )}
          <button type="button" className="button button-ghost" onClick={() => setFull((v) => !v)}>
            {full ? 'Close' : 'Full screen'}
          </button>
        </div>
      </figcaption>

      {(diagram.purpose || diagram.explanation) && (
        narrow ? (
          <details className="wiki-diag-purpose wiki-diag-details">
            <summary>{diagram.purpose ?? 'About this diagram'}</summary>
            {diagram.explanation && <small>{diagram.explanation}</small>}
          </details>
        ) : (
          <div className="wiki-diag-purpose">
            {diagram.purpose && <span>{diagram.purpose}</span>}
            {diagram.explanation && <small>{diagram.explanation}</small>}
          </div>
        )
      )}

      {adaptive && !showListInline && !full && (
        <div className="wiki-diag-groups" role="group" aria-label="Dependency diagram detail level">
          <button
            type="button"
            className={`button ${depView === 'grouped' ? 'button-primary' : 'button-ghost'}`}
            onClick={() => setDepView('grouped')}
          >
            Overview ({adaptive.groups.length} groups)
          </button>
          {adaptive.groups.map((grp) => (
            <button
              key={grp.id}
              type="button"
              className={`button ${depView === grp.id ? 'button-primary' : 'button-ghost'}`}
              onClick={() => setDepView(grp.id)}
            >
              {grp.label} ({grp.nodeCount})
            </button>
          ))}
          <button
            type="button"
            className={`button ${depView === 'all' ? 'button-primary' : 'button-ghost'}`}
            onClick={() => setDepView('all')}
          >
            All modules ({diagram.nodes.length})
          </button>
        </div>
      )}

      <div className="wiki-diagram">
        {showListInline ? <StepList diagram={diagram} onSource={safeSource} /> : (!full && renderCanvas(false))}
      </div>

      {full && (
        <dialog
          ref={dialogRef}
          className="wiki-diagram-full wiki-diag-dialog"
          aria-label={`Full screen ${diagram.title}`}
          onClose={() => setFull(false)}
        >
          <div className="wiki-diag-header">
            <div className="wiki-diag-title-group">
              <span className="wiki-diag-type-pill">{TYPE_LABEL[diagram.type]}</span>
              <strong>{diagram.title}</strong>
              <span className={`wiki-diag-grounding ${grounding.cls}`}>{grounding.label}</span>
              {diagram.mocked && <span className="wiki-diag-mocked">Mocked AI output</span>}
            </div>
            <div className="wiki-diag-actions">
              {isCustomSvg && (
                <>
                  <button type="button" className="button button-ghost" aria-label="Zoom out" onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}>−</button>
                  <button type="button" className="button button-ghost" aria-label="Fit to view" onClick={() => setZoom(1)}>Fit</button>
                  <button type="button" className="button button-ghost" aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(2, Number((z + 0.15).toFixed(2))))}>+</button>
                </>
              )}
              <button type="button" className="button button-ghost" onClick={() => setFull(false)}>Close</button>
            </div>
          </div>
          {adaptive && !showListInline && (
        <div className="wiki-diag-groups" role="group" aria-label="Dependency diagram detail level">
          <button
            type="button"
            className={`button ${depView === 'grouped' ? 'button-primary' : 'button-ghost'}`}
            onClick={() => setDepView('grouped')}
          >
            Overview ({adaptive.groups.length} groups)
          </button>
          {adaptive.groups.map((grp) => (
            <button
              key={grp.id}
              type="button"
              className={`button ${depView === grp.id ? 'button-primary' : 'button-ghost'}`}
              onClick={() => setDepView(grp.id)}
            >
              {grp.label} ({grp.nodeCount})
            </button>
          ))}
          <button
            type="button"
            className={`button ${depView === 'all' ? 'button-primary' : 'button-ghost'}`}
            onClick={() => setDepView('all')}
          >
            All modules ({diagram.nodes.length})
          </button>
        </div>
      )}

      <div className="wiki-diagram">{renderCanvas(true)}</div>
        </dialog>
      )}

      <div className="wiki-diag-footer">
        <span className="wiki-diag-legend" aria-label="Relationship legend">
          {relations.map((rel) => (
            <span key={rel} className={`wiki-legend-item rel-${rel}`}>
              {rel.replace('_', ' ')}
            </span>
          ))}
          {hasInferred && (
            <span className="wiki-legend-item rel-inferred_step">dashed = inferred order</span>
          )}
        </span>
        {diagram.summary_note && <p className="wiki-note">{diagram.summary_note}</p>}
      </div>
    </figure>
  );
}
