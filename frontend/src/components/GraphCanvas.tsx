/** Pan, zoom, and select real dependency nodes. */
import { useEffect, useMemo } from 'react';
import { Background, Controls, MiniMap, ReactFlow, useEdgesState, useNodesState } from '@xyflow/react';
import type { AnalysisResponse } from '../api/types';
import { toFlow } from '../graph/layout';

interface Props {
  report: AnalysisResponse;
  onSelect: (id: string) => void;
}

export function GraphCanvas({ report, onSelect }: Props) {
  const layout = useMemo(() => toFlow(report), [report]);
  const [nodes, setNodes, onNodesChange] = useNodesState(layout.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState(layout.edges);

  useEffect(() => {
    setNodes(layout.nodes);
    setEdges(layout.edges);
  }, [layout, setNodes, setEdges]);

  return (
    <div className="h-full min-h-[28rem] w-full" aria-label="Dependency graph">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={(_, node) => onSelect(node.id)}
        fitView
        minZoom={0.15}
      >
        <Background color="#cbd5e1" gap={20} />
        <Controls />
        <MiniMap pannable zoomable />
      </ReactFlow>
    </div>
  );
}
