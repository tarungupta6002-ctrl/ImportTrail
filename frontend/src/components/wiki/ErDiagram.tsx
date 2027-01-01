/** Dagre-positioned ER entity card & FK connector renderer (zero extra dependencies). */
import dagre from '@dagrejs/dagre';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { DiagramIR, DiagramNodeIR } from '../../api/wiki';

interface Props {
  diagram: DiagramIR;
  zoom: number;
  onSource: (path: string, line?: number) => void;
}

const CARD_W = 228;
const HEADER_H = 38;
const ROW_H = 26;

function cardHeight(node: DiagramNodeIR): number {
  const rows = Math.max(node.attributes?.length ?? 0, 1);
  return HEADER_H + rows * ROW_H + 18;
}

export function ErDiagram({ diagram, zoom, onSource }: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [containerW, setContainerW] = useState(960);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const update = () => {
      if (el.clientWidth > 0) setContainerW(el.clientWidth - 24);
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const layout = useMemo(() => {
    const g = new dagre.graphlib.Graph();
    g.setGraph({ rankdir: 'LR', nodesep: 54, ranksep: 132, marginx: 32, marginy: 32 });
    g.setDefaultEdgeLabel(() => ({}));
    diagram.nodes.forEach((n) => g.setNode(n.id, { width: CARD_W, height: cardHeight(n) }));
    diagram.edges.forEach((e) => g.setEdge(e.from, e.to));
    dagre.layout(g);
    const placed = new Map(
      diagram.nodes.map((n) => {
        const pos = g.node(n.id);
        const h = cardHeight(n);
        return [n.id, { x: pos.x - CARD_W / 2, y: pos.y - h / 2, w: CARD_W, h, cx: pos.x, cy: pos.y }];
      }),
    );
    const info = g.graph();
    return {
      placed,
      width: Math.max((info.width ?? 400) + 40, 420),
      height: Math.max((info.height ?? 280) + 48, 250),
    };
  }, [diagram]);

  // Fit entire ER graph cleanly into the reading column when zoom is at Fit (1.0).
  const fitScale = Math.min(1, containerW / layout.width);
  const effectiveScale = zoom === 1 ? Math.max(fitScale, 0.68) : zoom;
  const markerId = `er-arrow-${diagram.id.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  return (
    <div className="wiki-er-scroll" ref={scrollRef}>
      <div
        className="wiki-er-canvas"
        style={{
          width: Math.round(layout.width * effectiveScale),
          height: Math.round(layout.height * effectiveScale),
        }}
      >
        <div
          className="wiki-er-stage"
          style={{
            width: layout.width,
            height: layout.height,
            transform: `scale(${effectiveScale})`,
            transformOrigin: 'top left',
          }}
        >
          <svg className="wiki-er-edges" width={layout.width} height={layout.height} aria-hidden="true">
            <defs>
              <marker id={markerId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--diag-data)" />
              </marker>
            </defs>
            {diagram.edges.map((edge, idx) => {
              const s = layout.placed.get(edge.from);
              const t = layout.placed.get(edge.to);
              if (!s || !t) return null;
              const x1 = s.cx <= t.cx ? s.x + s.w : s.x;
              const y1 = s.cy;
              const x2 = s.cx <= t.cx ? t.x : t.x + t.w;
              const y2 = t.cy;
              const mx = (x1 + x2) / 2;
              // Slight vertical stagger reduces FK label overlaps on dense hubs.
              const my = (y1 + y2) / 2 + ((idx % 3) - 1) * 14;
              const pillW = Math.min(Math.max(edge.label.length * 6.2 + 12, 46), 148);
              return (
                <g key={edge.id}>
                  <path
                    d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                    fill="none"
                    stroke="var(--diag-data)"
                    strokeWidth="1.6"
                    opacity="0.88"
                    markerEnd={`url(#${markerId})`}
                  />
                  <rect
                    x={mx - pillW / 2}
                    y={my - 9}
                    width={pillW}
                    height={16}
                    rx={3}
                    fill="var(--surface)"
                    stroke="var(--line-subtle)"
                    strokeWidth="0.6"
                  />
                  <text x={mx} y={my + 2.5} textAnchor="middle" className="wiki-er-edge-label">
                    {edge.label.length > 22 ? `${edge.label.slice(0, 21)}…` : edge.label}
                  </text>
                </g>
              );
            })}
          </svg>

          {diagram.nodes.map((node) => {
            const box = layout.placed.get(node.id);
            if (!box) return null;
            return (
              <button
                key={node.id}
                type="button"
                className="wiki-er-card"
                style={{ left: box.x, top: box.y, width: box.w, minHeight: box.h }}
                onClick={() => { if (node.path) onSource(node.path, node.line); }}
                title={node.path ? `${node.path}:${node.line ?? 1}` : node.label}
              >
                <span className="wiki-er-head">
                  <strong>{node.label}</strong>
                  <small>entity</small>
                </span>
                <span className="wiki-er-fields">
                  {(node.attributes?.length ?? 0) === 0 ? (
                    <span className="wiki-er-row"><span className="wiki-er-muted">declared in schema</span></span>
                  ) : (
                    node.attributes!.map((attr) => {
                      const fkind = attr.field_kind ?? (attr.pk ? 'pk' : attr.fk ? 'fk' : 'scalar');
                      return (
                        <span key={attr.name} className="wiki-er-row">
                          <span className="wiki-er-name">
                            {fkind === 'pk' && <em className="wiki-er-key pk">PK</em>}
                            {fkind === 'fk' && <em className="wiki-er-key fk">FK</em>}
                            {fkind === 'ref' && <em className="wiki-er-key ref">REF</em>}
                            {fkind === 'relation' && <em className="wiki-er-key rel">REL</em>}
                            {fkind === 'enum' && <em className="wiki-er-key enum">ENUM</em>}
                            {attr.name}
                          </span>
                          <span className="wiki-er-type">{attr.type}</span>
                        </span>
                      );
                    })
                  )}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
