/** Pan, zoom, and select real dependency nodes. */
import { useMemo, useState } from 'react';
import { Background, Controls, Handle, MiniMap, Position, ReactFlow } from '@xyflow/react';
import type { Node, NodeProps } from '@xyflow/react';
import type { AnalysisResponse, ImpactResponse } from '../api/types';
import { toFlow } from '../graph/layout';
import type { FlowNodeData } from '../graph/layout';

function FileNode({ data }: NodeProps<Node<FlowNodeData>>) {
  return <div className="graph-node-label" title={data.fullPath}>
    <Handle type="target" position={Position.Left} />
    <span>{data.label}</span>
    <Handle type="source" position={Position.Right} />
  </div>;
}
const nodeTypes = { file: FileNode };

interface Props {
  report: AnalysisResponse;
  onSelect: (id: string) => void;
  selectedId?: string | null;
  impact?: ImpactResponse | null;
}

export function GraphCanvas({ report, onSelect, selectedId, impact }: Props) {
  const [query, setQuery] = useState('');
  const [showExternal, setShowExternal] = useState(true);
  const [onlyCycles, setOnlyCycles] = useState(false);
  const layout = useMemo(() => toFlow(report, { query: query.trim(), showExternal,
    onlyCycles, selectedId, impact }), [report, query, showExternal, onlyCycles, selectedId, impact]);
  const initialViewport = layout.nodes.length ? {
    x: 40 - Math.min(...layout.nodes.map((node) => node.position.x)) * 0.72,
    y: 35 - Math.min(...layout.nodes.map((node) => node.position.y)) * 0.72, zoom: 0.72,
  } : { x: 0, y: 0, zoom: 1 };
  const compactViewport = window.innerWidth <= 760;
  return (
    <div className="graph-container" aria-label="Dependency graph">
      <div className="graph-toolbar"><span className="graph-count">{layout.nodes.length} nodes · {layout.edges.length} edges{impact && ` · ${impact.total_count} affected`}</span>
        <div className="graph-tools"><label className="sr-only" htmlFor="graph-search">Search graph nodes</label>
          <input id="graph-search" className="input" placeholder="Search files or packages" value={query} onChange={(event) => setQuery(event.target.value)} />
          <label className="filter-toggle"><input type="checkbox" checked={showExternal} onChange={(event) => setShowExternal(event.target.checked)} /> Packages</label>
          <label className="filter-toggle"><input type="checkbox" checked={onlyCycles} onChange={(event) => setOnlyCycles(event.target.checked)} /> Cycles only</label>
        </div>
      </div>
      <div className="graph-stage">
      <ReactFlow
        key={`${query}\0${showExternal}\0${onlyCycles}`}
        nodes={layout.nodes}
        edges={layout.edges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, node) => onSelect(node.id)}
        fitView={compactViewport || layout.nodes.length <= 18}
        fitViewOptions={{ padding: 0.12, maxZoom: 1.15 }}
        defaultViewport={initialViewport}
        minZoom={0.08}
        maxZoom={2}
        nodesDraggable={false}
      >
        <Background color="var(--graph-grid)" gap={24} />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable nodeColor={(node) => node.data.kind === 'external' ? '#9ca2a7' : '#5273a0'} />
      </ReactFlow>
      {layout.nodes.length === 0 && <p className="graph-empty">No graph nodes match these filters.</p>}
      </div>
    </div>
  );
}
