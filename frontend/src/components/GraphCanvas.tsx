/** Pan, zoom, and select real dependency nodes. */
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background, Handle, MiniMap, Position, ReactFlow, ReactFlowProvider,
  useReactFlow, useViewport,
} from '@xyflow/react';
import type { Node, NodeProps } from '@xyflow/react';
import type { AnalysisResponse, ImpactResponse } from '../api/types';
import { computeFlowLayout, pickInitialFocusNode, styleFlowLayout } from '../graph/layout';
import type { FlowNodeData } from '../graph/layout';
import { FitViewIcon, FocusIcon, MaximizeIcon, MinimizeIcon, ZoomInIcon, ZoomOutIcon } from './Icons';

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

function GraphZoomControls({ onFocusSelected, canFocus, fullscreen, onToggleFullscreen }: {
  onFocusSelected: () => void;
  canFocus: boolean;
  fullscreen: boolean;
  onToggleFullscreen: () => void;
}) {
  const { zoomIn, zoomOut, fitView } = useReactFlow();
  const { zoom } = useViewport();
  return (
    <>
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
          aria-label="Fit all nodes to view"
          title="Fit all nodes to view"
          onClick={() => void fitView({ padding: 0.14, minZoom: 0.15, maxZoom: 1.15, duration: 180 })}
        >
          <FitViewIcon width={14} height={14} />
          <span>Fit all</span>
        </button>
      </div>
      <button
        type="button"
        className="graph-action-btn"
        disabled={!canFocus}
        onClick={onFocusSelected}
        aria-label="Focus on selected node"
        title={canFocus ? 'Center and zoom onto the selected node' : 'Select a node to focus'}
      >
        <FocusIcon width={14} height={14} />
        <span>Focus</span>
      </button>
      <button
        type="button"
        className="graph-fullscreen-btn"
        aria-pressed={fullscreen}
        aria-label={fullscreen ? 'Exit fullscreen graph' : 'Enter fullscreen graph'}
        title={fullscreen ? 'Exit fullscreen (Esc)' : 'Expand graph fullscreen'}
        onClick={onToggleFullscreen}
      >
        {fullscreen ? <MinimizeIcon width={14} height={14} /> : <MaximizeIcon width={14} height={14} />}
        <span>{fullscreen ? 'Exit' : 'Fullscreen'}</span>
      </button>
    </>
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
  const [connectedOnly, setConnectedOnly] = useState(false);
  const [showMiniMap, setShowMiniMap] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const filterPopoverRef = useRef<HTMLDivElement | null>(null);
  const trimmedQuery = query.trim();
  const compactViewport = useCompactViewport(760);
  const { fitView, setCenter, getZoom } = useReactFlow();

  const activeFilterCount = Number(!showExternal) + Number(onlyCycles) + Number(connectedOnly) + Number(showMiniMap);

  const neighborhood = useMemo(() => {
    if (!selectedId) return null;
    const nodeIds = new Set(report.nodes.map((node) => node.id));
    if (!nodeIds.has(selectedId)) return null;
    const callers = new Set<string>();
    const dependencies = new Set<string>();
    for (const edge of report.edges) {
      if (edge.target === selectedId && edge.source !== selectedId && nodeIds.has(edge.source)) {
        callers.add(edge.source);
      }
      if (edge.source === selectedId && edge.target !== selectedId && nodeIds.has(edge.target)) {
        dependencies.add(edge.target);
      }
    }
    const sortedCallers = [...callers].sort();
    const sortedDeps = [...dependencies].sort();
    return {
      label: selectedId.split('/').pop() || selectedId,
      callers: sortedCallers,
      dependencies: sortedDeps,
    };
  }, [report.edges, report.nodes, selectedId]);

  const activeConnectedTo = connectedOnly && selectedId ? selectedId : null;
  const impactIds = useMemo(
    () => impact?.affected_files.map((item) => item.path) ?? [],
    [impact],
  );
  const baseLayout = useMemo(
    () => computeFlowLayout(report, {
      query: trimmedQuery,
      showExternal,
      onlyCycles,
      connectedTo: activeConnectedTo,
      impactIds,
    }),
    [report, trimmedQuery, showExternal, onlyCycles, activeConnectedTo, impactIds],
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
    const zoom = compactViewport ? 0.84 : 0.88;
    return { x: (compactViewport ? 20 : 44) - minX * zoom, y: (compactViewport ? 22 : 38) - minY * zoom, zoom };
  }, [baseLayout, compactViewport]);

  const focusNode = useCallback((nodeId: string, zoomOverride?: number) => {
    const found = baseLayout.nodes.find((item) => item.raw.id === nodeId);
    if (!found) return;
    const nextZoom = zoomOverride ?? Math.max(compactViewport ? 0.86 : 0.95, getZoom());
    void setCenter(found.position.x + 119, found.position.y + 38, { zoom: Math.min(1.5, nextZoom), duration: 220 });
  }, [baseLayout.nodes, compactViewport, getZoom, setCenter]);

  const handleFocusSelected = useCallback(() => {
    if (selectedId) focusNode(selectedId);
  }, [focusNode, selectedId]);

  // Close mobile filters popover on Escape or outside click.
  useEffect(() => {
    if (!filtersOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        setFiltersOpen(false);
      }
    };
    const onPointerDown = (event: MouseEvent) => {
      if (filterPopoverRef.current && !filterPopoverRef.current.contains(event.target as globalThis.Node)) {
        setFiltersOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('mousedown', onPointerDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('mousedown', onPointerDown);
    };
  }, [filtersOpen]);

  // Escape exits fullscreen cleanly before Studio clears node selection.
  useEffect(() => {
    if (!fullscreen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        setFullscreen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [fullscreen]);

  // Keep file names readable and avoid empty whitespace on large, sparse, or disconnected graphs.
  // Preserves Fit All, manual zoom/pan, and node selection.
  const initialFocusId = useMemo(() => pickInitialFocusNode(baseLayout), [baseLayout]);

  useEffect(() => {
    if (!baseLayout.nodes.length) return;
    const frame = window.requestAnimationFrame(() => {
      if (selectedId && baseLayout.nodes.some((item) => item.raw.id === selectedId)) {
        focusNode(selectedId, compactViewport ? 0.88 : 0.86);
        return;
      }
      if (activeConnectedTo || onlyCycles || trimmedQuery) {
        void fitView({ padding: 0.2, maxZoom: 0.96, minZoom: compactViewport ? 0.62 : 0.4, duration: 0 });
        return;
      }
      // On narrow mobile screens, focus the central hub node at a readable zoom instead of shrinking everything tiny.
      if (compactViewport && initialFocusId && baseLayout.nodes.length > 4) {
        focusNode(initialFocusId, 0.84);
        return;
      }
      if (baseLayout.nodes.length <= 16) {
        void fitView({ padding: 0.2, maxZoom: 0.96, minZoom: compactViewport ? 0.6 : 0.48, duration: 0 });
        return;
      }
      if (initialFocusId) {
        focusNode(initialFocusId, compactViewport ? 0.84 : 0.84);
      } else {
        void fitView({ padding: 0.16, maxZoom: 0.96, minZoom: compactViewport ? 0.62 : 0.55, duration: 0 });
      }
    });
    return () => window.cancelAnimationFrame(frame);
  }, [activeConnectedTo, baseLayout.nodes, compactViewport, fitView, focusNode, fullscreen, initialFocusId, onlyCycles, selectedId, trimmedQuery]);

  const handleNodeClick = useCallback((_: unknown, node: Node<FlowNodeData>) => onSelect(node.id), [onSelect]);
  const handleNodeDoubleClick = useCallback((_: unknown, node: Node<FlowNodeData>) => {
    onSelect(node.id);
    focusNode(node.id, 1.0);
  }, [focusNode, onSelect]);

  return (
    <div
      className={fullscreen ? 'graph-container graph-fullscreen' : 'graph-container'}
      aria-label="Dependency graph"
    >
      <div className="graph-toolbar">
        <span className="graph-count">
          {styled.nodes.length} nodes · {styled.edges.length} edges{impact && ` · ${impact.total_count} affected`}
        </span>
        <div className="graph-tools">
          <label className="sr-only" htmlFor="graph-search">Search graph nodes</label>
          <input id="graph-search" className="input" placeholder="Search files or packages" value={query} onChange={(event) => setQuery(event.target.value)} />
          {compactViewport ? (
            <div ref={filterPopoverRef} className="graph-filters-popover-wrap">
              <button
                type="button"
                className="graph-action-btn"
                aria-expanded={filtersOpen}
                aria-controls="graph-filters-popover"
                onClick={() => setFiltersOpen((prev) => !prev)}
              >
                <span>{activeFilterCount > 0 ? `Filters (${activeFilterCount})` : 'Filters'} ▾</span>
              </button>
              {filtersOpen && (
                <div id="graph-filters-popover" className="graph-filters-popover" role="group" aria-label="Graph filters">
                  <label className="filter-toggle"><input type="checkbox" checked={showExternal} onChange={(event) => setShowExternal(event.target.checked)} /> Packages</label>
                  <label className="filter-toggle"><input type="checkbox" checked={onlyCycles} onChange={(event) => setOnlyCycles(event.target.checked)} /> Cycles only</label>
                  <label className="filter-toggle" title={selectedId ? 'Show only the selected node and its direct connections' : 'Select a node first'}>
                    <input type="checkbox" checked={connectedOnly} disabled={!selectedId} onChange={(event) => setConnectedOnly(event.target.checked)} /> Connected only
                  </label>
                  <label className="filter-toggle"><input type="checkbox" checked={showMiniMap} onChange={(event) => setShowMiniMap(event.target.checked)} /> MiniMap</label>
                </div>
              )}
            </div>
          ) : (
            <>
              <label className="filter-toggle"><input type="checkbox" checked={showExternal} onChange={(event) => setShowExternal(event.target.checked)} /> Packages</label>
              <label className="filter-toggle"><input type="checkbox" checked={onlyCycles} onChange={(event) => setOnlyCycles(event.target.checked)} /> Cycles only</label>
              <label className="filter-toggle" title={selectedId ? 'Show only the selected node and its direct connections' : 'Select a node first'}>
                <input type="checkbox" checked={connectedOnly} disabled={!selectedId} onChange={(event) => setConnectedOnly(event.target.checked)} /> Connected only
              </label>
              <label className="filter-toggle"><input type="checkbox" checked={showMiniMap} onChange={(event) => setShowMiniMap(event.target.checked)} /> MiniMap</label>
            </>
          )}
          <GraphZoomControls
            canFocus={Boolean(selectedId)}
            onFocusSelected={handleFocusSelected}
            fullscreen={fullscreen}
            onToggleFullscreen={() => setFullscreen((prev) => !prev)}
          />
          {onClearSelection && (selectedId || impact) && <button
            type="button"
            className="graph-reset-button"
            onClick={() => { setConnectedOnly(false); onClearSelection(); }}
            aria-label={impact ? 'Reset impact and clear selection' : 'Clear selection'}
          >{impact ? 'Reset impact' : 'Clear selection'}</button>}
        </div>
      </div>
      {neighborhood && (
        <div className="graph-neighborhood-bar" aria-label="Selected node connections">
          <span className="graph-neighborhood-title" title={selectedId ?? undefined}>
            <strong>{neighborhood.label}</strong>
          </span>
          <span className="graph-neighborhood-meta">
            ← {neighborhood.callers.length} {neighborhood.callers.length === 1 ? 'caller' : 'callers'} · → {neighborhood.dependencies.length} {neighborhood.dependencies.length === 1 ? 'dep' : 'deps'}
          </span>
          <div className="graph-neighborhood-jumps">
            {neighborhood.callers.slice(0, 3).map((callerId) => (
              <button
                key={`in:${callerId}`}
                type="button"
                className="graph-jump-chip"
                title={`Jump to caller: ${callerId}`}
                onClick={() => { onSelect(callerId); focusNode(callerId); }}
              >
                ← {callerId.split('/').pop() || callerId}
              </button>
            ))}
            {neighborhood.dependencies.slice(0, 3).map((depId) => (
              <button
                key={`out:${depId}`}
                type="button"
                className="graph-jump-chip"
                title={`Jump to dependency: ${depId}`}
                onClick={() => { onSelect(depId); focusNode(depId); }}
              >
                → {depId.split('/').pop() || depId}
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="graph-stage">
        <ReactFlow
          key={`${trimmedQuery}\0${showExternal}\0${onlyCycles}\0${activeConnectedTo ?? ''}`}
          nodes={styled.nodes}
          edges={styled.edges}
          nodeTypes={nodeTypes}
          onNodeClick={handleNodeClick}
          onNodeDoubleClick={handleNodeDoubleClick}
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
