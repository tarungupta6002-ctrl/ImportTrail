/** Lightweight accessible SVG sequence diagram renderer (zero extra dependencies). */
import type { DiagramEdgeIR, DiagramIR, DiagramNodeIR } from '../../api/wiki';

interface Props {
  diagram: DiagramIR;
  zoom: number;
  onSource: (path: string, line?: number) => void;
}

const COL_W = 186;
const MARGIN_X = 28;
const HEADER_H = 56;
const STEP_H = 62;
const BOTTOM_PAD = 30;

function edgeColor(edge: DiagramEdgeIR): string {
  if (edge.outcome === 'failure') return 'var(--diag-failure)';
  if (edge.outcome === 'success') return 'var(--diag-success)';
  if (edge.relation === 'http_route') return 'var(--accent)';
  if (edge.relation === 'schema_ref') return 'var(--diag-data)';
  if (edge.relation === 'inferred_step') return 'var(--diag-branch)';
  return 'var(--diag-edge)';
}

function edgeDash(edge: DiagramEdgeIR): string | undefined {
  if (edge.relation === 'reference' || edge.relation === 'import' || edge.relation === 'schema_ref' || edge.relation === 'inferred_step') {
    return '6 4';
  }
  return undefined;
}

export function SequenceDiagram({ diagram, zoom, onSource }: Props) {
  const participants = diagram.nodes;
  const steps = [...diagram.edges].sort((a, b) => (a.order ?? 999) - (b.order ?? 999));
  const indexById = new Map<string, number>(participants.map((n, i) => [n.id, i]));
  const rawW = Math.max(participants.length * COL_W + MARGIN_X * 2, 420);
  const rawH = HEADER_H + Math.max(steps.length, 1) * STEP_H + BOTTOM_PAD + 28;

  const centerX = (idx: number) => MARGIN_X + idx * COL_W + COL_W / 2;
  const openNode = (node: DiagramNodeIR) => {
    if (node.path) onSource(node.path, node.line);
  };
  const openEdge = (edge: DiagramEdgeIR) => {
    const cit = diagram.citations.find((c) => c.id === edge.citation_id);
    const path = cit?.path;
    if (path) onSource(path, edge.line ?? cit?.start_line);
  };

  const markerId = `seq-arrow-${diagram.id.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  return (
    <div className="wiki-seq-scroll">
      <svg
        className="wiki-seq-svg"
        role="img"
        aria-label={`${diagram.title} sequence diagram`}
        width={zoom === 1 ? '100%' : Math.round(rawW * zoom)}
        height={zoom === 1 ? undefined : Math.round(rawH * zoom)}
        style={zoom === 1 ? { minWidth: `${Math.min(rawW, Math.round(rawW * 0.72))}px`, maxWidth: `${rawW}px`, height: 'auto' } : undefined}
        viewBox={`0 0 ${rawW} ${rawH}`}
      >
        <defs>
          <marker id={`${markerId}-normal`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--diag-edge)" />
          </marker>
          <marker id={`${markerId}-accent`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)" />
          </marker>
          <marker id={`${markerId}-failure`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--diag-failure)" />
          </marker>
          <marker id={`${markerId}-success`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--diag-success)" />
          </marker>
        </defs>

        {/* Lifelines */}
        {participants.map((node, idx) => {
          const cx = centerX(idx);
          return (
            <line
              key={`life-${node.id}`}
              x1={cx}
              y1={HEADER_H + 8}
              x2={cx}
              y2={rawH - BOTTOM_PAD}
              className="wiki-seq-lifeline"
            />
          );
        })}

        {/* Participant headers */}
        {participants.map((node, idx) => {
          const cx = centerX(idx);
          const bx = cx - (COL_W - 24) / 2;
          return (
            <g
              key={node.id}
              className={`wiki-seq-actor kind-${node.kind}`}
              onClick={() => openNode(node)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openNode(node); } }}
            >
              <title>{node.path ? `${node.path}:${node.line ?? 1}` : node.label}</title>
              <rect x={bx} y={10} width={COL_W - 24} height={46} rx={6} />
              <text x={cx} y={31} textAnchor="middle" className="wiki-seq-actor-title">
                {node.label.length > 22 ? `${node.label.slice(0, 21)}…` : node.label}
              </text>
              <text x={cx} y={46} textAnchor="middle" className="wiki-seq-actor-meta">
                {node.layer ?? node.kind}
              </text>
            </g>
          );
        })}

        {/* Ordered messages */}
        {steps.map((edge, idx) => {
          const fi = indexById.get(edge.from);
          const ti = indexById.get(edge.to);
          if (fi === undefined || ti === undefined) return null;
          const x1 = centerX(fi);
          const x2 = centerX(ti);
          const y = HEADER_H + 34 + idx * STEP_H;
          const self = fi === ti;
          const color = edgeColor(edge);
          const dash = edgeDash(edge);
          const marker = edge.outcome === 'failure'
            ? `${markerId}-failure`
            : edge.outcome === 'success'
              ? `${markerId}-success`
              : edge.relation === 'http_route'
                ? `${markerId}-accent`
                : `${markerId}-normal`;
          const midX = self ? x1 + 48 : (x1 + x2) / 2;
          const stepLabel = `${edge.order ? `${edge.order}. ` : ''}${edge.label}`;
          const relTag = `${edge.relation.replace('_', ' ')}${edge.line ? ` · L${edge.line}` : ''}`;

          return (
            <g
              key={edge.id}
              className="wiki-seq-edge"
              onClick={() => openEdge(edge)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openEdge(edge); } }}
            >
              <title>{`${stepLabel} (${relTag})`}</title>
              {self ? (
                <path
                  d={`M ${x1} ${y - 8} H ${x1 + 52} V ${y + 14} H ${x1 + 4}`}
                  fill="none"
                  stroke={color}
                  strokeWidth="1.8"
                  strokeDasharray={dash}
                  markerEnd={`url(#${marker})`}
                />
              ) : (
                <line
                  x1={x1}
                  y1={y}
                  x2={x2}
                  y2={y}
                  stroke={color}
                  strokeWidth="1.8"
                  strokeDasharray={dash}
                  markerEnd={`url(#${marker})`}
                />
              )}
              <rect
                x={midX - Math.min(Math.max(stepLabel.length * 3.8 + 14, 74), 160)}
                y={y - 24}
                width={Math.min(Math.max(stepLabel.length * 7.6 + 28, 148), 320)}
                height={18}
                rx={4}
                className="wiki-seq-label-bg"
              />
              <text x={midX} y={y - 11} textAnchor="middle" className="wiki-seq-msg">
                {stepLabel.length > 36 ? `${stepLabel.slice(0, 35)}…` : stepLabel}
              </text>
              <text x={midX} y={y + 14} textAnchor="middle" className="wiki-seq-rel">
                {relTag}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
