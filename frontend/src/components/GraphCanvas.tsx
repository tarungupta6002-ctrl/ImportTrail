/** Pan, zoom, and select real dependency nodes. */
import { memo, useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background, Handle, MiniMap, Position, ReactFlow, ReactFlowProvider,
  useReactFlow, useViewport,
} from '@xyflow/react';
import type { Node, NodeProps } from '@xyflow/react';
import type { AnalysisResponse, ImpactResponse } from '../api/types';
import { computeFlowLayout, styleFlowLayout } from '../graph/layout';
import type { FlowNodeData } from '../graph/layout';
import { FitViewIcon, ZoomInIcon, ZoomOutIcon } from './Icons';

function useCompactViewport(breakpoint = 760): boolean {
  const [compact, setCompact] = useState(() => window.innerWidth <= breakpoint);
  useEffect(() => {
    const sync = () => setCompact(window.innerWidth <= breakpoint);
    window.addEventListener('resize', sync);
    window.addEventListener('orientationchange', sync);
    return () => {
      window.removeEventListener('resize', sync);
      window.removeEventListener('orientationchange', sync);
    };
  }, [breakpoint]);
  return compact;
}

function nodeBadge(data: FlowNodeData): { text: string; className: string } {
  if (data.kind === 'external') return { text: 'PKG', className: 'node-badge badge-pkg' };
  const lower = data.fullPath.toLowerCase();
  if (lower.endsWith('.tsx')) return { text: 'TSX', className: 'node-badge badge-tsx' };
  if (lower.endsWith('.jsx')) return { text: 'JSX', className: 'node-badge badge-jsx' };
  if (lower.endsWith('.ts') || lower.endsWith('.mts') || lower.endsWith('.cts')) return { text: 'TS', className: 'node-badge badge-ts' };
  return { text: 'JS', className: 'node-badge badge-js' };
}

const FileNode = memo(function FileNode({ data }: NodeProps<Node<FlowNodeData>>) {
  const badge = nodeBadge(data);
  return <div className="graph-node-label" title={data.fullPath}>
    <Handle type="target" position={Position.Left} />
    <span className={badge.className} aria-hidden="true">{badge.text}</span>
    <span className="node-text">{data.label}</span>
    <Handle type="source" position={Position.Right} />
  </div>;
});
const nodeTypes = { file: FileNode };
const miniMapNodeColor = (node: Node<FlowNodeData>) => node.data.kind === 'external' ? '#9ca2a7' : '#5273a0';

function GraphZoomControls() {
  const { zoomIn, zoomOut, fitView } = useReactFlow();
  const { zoom } = useViewport();
  return (
    <div className="graph-zoom-group" role="group" aria-label="Graph zoom controls">
      <button
        type="button"
        className="graph-zoom-btn"
        aria-label="Zoom out"
        title="Zoom out"
        onClick={() => void zoomOut({ duration: 150 })}
      >
        <ZoomOutIcon width={14} height={14} />
      </button>
      <span className="graph-zoom-readout" aria-label="Current zoom level">
        {Math.round(zoom * 100)}%
      </span>
      <button
        type="button"
        className="graph-zoom-btn"
        aria-label="Zoom in"
        title="Zoom in"
        onClick={() => void zoomIn({ duration: 150 })}
      >
        <ZoomInIcon width={14} height={14} />
      </button>
      <button
        type="button"
        className="graph-zoom-btn"
        aria-label="Fit graph to view"
        title="Fit to view"
        onClick={() => void fitView({ padding: 0.14, maxZoom: 1.15, duration: 180 })}
      >
        <FitViewIcon width={14} height={14} />
        <span>Fit</span>
      </button>
    </div>
  );
}

interface Props {
  report: AnalysisResponse;
  onSelect: (id: string) => void;
  onClearSelection?: () => void;
  selectedId?: string | null;
  impact?: ImpactResponse | null;
}

function GraphLegend() {
  return (
    <div className="graph-legend" aria-label="Graph legend">
      <span className="graph-legend-item"><i className="legend-swatch legend-ts" aria-hidden="true" />TS</span>
      <span className="graph-legend-item"><i className="legend-swatch legend-tsx" aria-hidden="true" />TSX</span>
      <span className="graph-legend-item"><i className="legend-swatch legend-js" aria-hidden="true" />JS</span>
      <span className="graph-legend-item"><i className="legend-swatch legend-pkg" aria-hidden="true" />PKG</span>
      <span className="graph-legend-item"><i className="legend-swatch legend-selected" aria-hidden="true" />Selected</span>
      <span className="graph-legend-item"><i className="legend-swatch legend-impact" aria-hidden="true" />Impact</span>
      <span className="graph-legend-item"><i className="legend-swatch legend-cycle" aria-hidden="true" />Cycle</span>
    </div>
  );
}

function GraphCanvasInner({ report, onSelect, onClearSelection, selectedId, impact }: Props) {
  const [query, setQuery] = useState('');
  const [showExternal, setShowExternal] = useState(true);
  const [onlyCycles, setOnlyCycles] = useState(false);
  const [showMiniMap, setShowMiniMap] = useState(false);
  const trimmedQuery = query.trim();
  const compactViewport = useCompactViewport(760);
  const { fitView } = useReactFlow();

  const baseLayout = useMemo(
    () => computeFlowLayout(report, { query: trimmedQuery, showExternal, onlyCycles }),
    [report, trimmedQuery, showExternal, onlyCycles],
  );
  const styled = useMemo(
    () => styleFlowLayout(baseLayout, { selectedId, impact }),
    [baseLayout, selectedId, impact],
  );
  const initialViewport = useMemo(() => {
    if (!baseLayout.nodes.length) return { x: 0, y: 0, zoom: 1 };
    let minX = Infinity;
    let minY = Infinity;
    for (const node of baseLayout.nodes) {
      if (node.position.x < minX) minX = node.position.x;
      if (node.position.y < minY) minY = node.position.y;
    }
    const zoom = compactViewport ? 0.62 : 0.72;
    return { x: (compactViewport ? 18 : 40) - minX * zoom, y: (compactViewport ? 20 : 35) - minY * zoom, zoom };
  }, [baseLayout, compactViewport]);

  // Keep nodes framed in view on initial mount and viewport orientation changes.
  useEffect(() => {
    if (!baseLayout.nodes.length) return;
    const frame = window.requestAnimationFrame(() => {
      void fitView({ padding: 0.14, maxZoom: 1.05, minZoom: 0.2, duration: 0 });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [baseLayout, compactViewport, fitView]);

  const handleNodeClick = useCallback((_: unknown, node: Node<FlowNodeData>) => onSelect(node.id), [onSelect]);

  return (
    <div className="graph-container" aria-label="Dependency graph">
      <div className="graph-toolbar">
        <span className="graph-count">
          {styled.nodes.length} nodes · {styled.edges.length} edges{impact && ` · ${impact.total_count} affected`}
        </span>
        <div className="graph-tools">
          <label className="sr-only" htmlFor="graph-search">Search graph nodes</label>
          <input id="graph-search" className="input" placeholder="Search files or packages" value={query} onChange={(event) => setQuery(event.target.value)} />
          <label className="filter-toggle"><input type="checkbox" checked={showExternal} onChange={(event) => setShowExternal(event.target.checked)} /> Packages</label>
          <label className="filter-toggle"><input type="checkbox" checked={onlyCycles} onChange={(event) => setOnlyCycles(event.target.checked)} /> Cycles only</label>
          <label className="filter-toggle"><input type="checkbox" checked={showMiniMap} onChange={(event) => setShowMiniMap(event.target.checked)} /> MiniMap</label>
          <GraphZoomControls />
          {onClearSelection && (selectedId || impact) && <button
            type="button"
            className="graph-reset-button"
            onClick={onClearSelection}
            aria-label={impact ? 'Reset impact and clear selection' : 'Clear selection'}
          >{impact ? 'Reset impact' : 'Clear selection'}</button>}
        </div>
      </div>
      <div className="graph-stage">
        <ReactFlow
          key={`${trimmedQuery}\0${showExternal}\0${onlyCycles}`}
          nodes={styled.nodes}
          edges={styled.edges}
          nodeTypes={nodeTypes}
          onNodeClick={handleNodeClick}
          fitView
          fitViewOptions={{ padding: 0.14, maxZoom: 1.05, minZoom: 0.2 }}
          defaultViewport={initialViewport}
          minZoom={0.08}
          maxZoom={2}
          nodesDraggable={false}
          onlyRenderVisibleElements
        >
          <Background color="var(--graph-grid)" gap={24} />
          {showMiniMap && <MiniMap pannable zoomable nodeColor={miniMapNodeColor} />}
        </ReactFlow>
        {styled.nodes.length === 0 && <p className="graph-empty">No graph nodes match these filters.</p>}
      </div>
      <GraphLegend />
    </div>
  );
}

export function GraphCanvas(props: Props) {
  return (
    <ReactFlowProvider>
      <GraphCanvasInner {...props} />
    </ReactFlowProvider>
  );
}
