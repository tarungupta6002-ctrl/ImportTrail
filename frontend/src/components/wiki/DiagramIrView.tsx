/** Unified interactive viewer for all 8 source-grounded Detailed Wiki diagram types (Phase DW-3). */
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

const NODE_W = 204;
const NODE_H = 58;
const NARROW_QUERY = '(max-width: 600px)';

const GROUNDING_META = {
  static_verified: { label: 'Static code analysis', cls: 'grounding-static' },
  ast_verified: { label: 'AST-verified', cls: 'grounding-ast' },
  inferred_flow: { label: 'Inferred from static code', cls: 'grounding-inferred' },
} as const;

const TYPE_LABEL: Record<DiagramIR['type'], string> = {
  dependency: 'Dependencies',
  architecture: 'Architecture',
  er: 'ER Diagram',
  flowchart: 'Execution Flow',
  sequence: 'Sequence',
  decision: 'Decision Tree',
  dataflow: 'Data Flow',
  state: 'State Transitions',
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
  return (
    edge.relation === 'import'
    || edge.relation === 'reference'
    || edge.relation === 'schema_ref'
    || edge.relation === 'inferred_step'
  );
}

function buildFlowLayout(diagram: DiagramIR): { nodes: Node[]; edges: Edge[]; height: number } {
  const rankdir: 'TB' | 'LR' =
    diagram.type === 'dataflow' || diagram.type === 'state' ? 'LR' : 'TB';
  const g = new dagre.graphlib.Graph();
  g.setGraph({ rankdir, nodesep: 42, ranksep: 72, marginx: 22, marginy: 22 });
  g.setDefaultEdgeLabel(() => ({}));

  diagram.nodes.forEach((n) => {
    const extra = n.label.length > 28 ? 14 : 0;
    g.setNode(n.id, { width: NODE_W, height: NODE_H + extra });
  });
  diagram.edges.forEach((e) => g.setEdge(e.from, e.to));
  dagre.layout(g);

  const horizontal = rankdir === 'LR';
  const nodes: Node[] = diagram.nodes.map((n) => {
    const pos = g.node(n.id);
    const h = NODE_H + (n.label.length > 28 ? 14 : 0);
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
          <span className="wiki-node">
            <strong>{n.label}</strong>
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
      labelBgStyle: { fill: 'var(--surface)', fillOpacity: 0.92 },
      labelBgPadding: [4, 2] as [number, number],
      markerEnd: { type: 'arrowclosed' as const, color: stroke },
    };
  });

  const graphHeight = g.graph().height ?? 260;
  return { nodes, edges, height: Math.min(Math.max(graphHeight + 48, 250), 580) };
}

function MobileList({ diagram, onSource }: { diagram: DiagramIR; onSource: (path: string, line?: number) => void }) {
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

export function DiagramIrView({ diagram, onSource }: Props) {
  const [full, setFull] = useState(false);
  const [zoom, setZoom] = useState(1);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const narrow = useNarrowViewport();
  const safeSource = onSource ?? (() => {});
  const isCustomSvg = diagram.type === 'sequence' || diagram.type === 'er';
  const flowLayout = useMemo(() => (isCustomSvg ? null : buildFlowLayout(diagram)), [diagram, isCustomSvg]);
  const grounding = GROUNDING_META[diagram.grounding_kind] ?? GROUNDING_META.inferred_flow;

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

  const openNode = (nodeId: string) => {
    const node = diagram.nodes.find((n) => n.id === nodeId);
    if (node?.path) safeSource(node.path, node.line);
  };
  const openEdge = (edgeId: string) => {
    const edge = diagram.edges.find((e) => e.id === edgeId);
    if (!edge) return;
    const cit = diagram.citations.find((c) => c.id === edge.citation_id);
    if (cit?.path) safeSource(cit.path, edge.line ?? cit.start_line);
  };

  const renderCanvas = (isFull: boolean) => {
    if (diagram.type === 'sequence') {
      return <SequenceDiagram diagram={diagram} zoom={isFull ? zoom : Math.min(zoom, 1.25)} onSource={safeSource} />;
    }
    if (diagram.type === 'er') {
      return <ErDiagram diagram={diagram} zoom={isFull ? zoom : Math.min(zoom, 1.25)} onSource={safeSource} />;
    }
    if (!flowLayout) return null;
    return (
      <div className="wiki-diag-flow" style={{ height: isFull ? '72vh' : flowLayout.height }}>
        <ReactFlow
          key={`${diagram.id}-${isFull}-${zoom}`}
          nodes={flowLayout.nodes}
          edges={flowLayout.edges}
          fitView
          fitViewOptions={{ minZoom: narrow && isFull ? 0.25 : isFull ? 0.55 : 0.65, maxZoom: 1.15, padding: 0.1 }}
          minZoom={0.2}
          maxZoom={2}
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
          {isCustomSvg && !narrow && (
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

      <div className="wiki-diagram">
        {narrow && !full ? <MobileList diagram={diagram} onSource={safeSource} /> : (!full && renderCanvas(false))}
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
          <div className="wiki-diagram">{renderCanvas(true)}</div>
        </dialog>
      )}

      <div className="wiki-diag-footer">
        {relations.length > 0 && (
          <span className="wiki-diag-legend" aria-label="Relationship legend">
            {relations.map((rel) => (
              <span key={rel} className={`wiki-legend-item rel-${rel}`}>
                {rel.replace('_', ' ')}
              </span>
            ))}
          </span>
        )}
        {diagram.summary_note && <p className="wiki-note">{diagram.summary_note}</p>}
      </div>
    </figure>
  );
}
