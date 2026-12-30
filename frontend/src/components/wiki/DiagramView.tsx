/** One wiki diagram: readable by default, with grouping, zoom, full screen and a text version. */
import { Background, Controls, ReactFlow } from '@xyflow/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { WikiPage } from '../../api/wiki';
import { DENSE, layoutFlow, type Flow } from './diagram';

interface Props {
  page: WikiPage;
  onPage: (id: string) => void;
  onFile: (path: string) => void;
}

function Drawing({ flow, full, open }: { flow: Flow; full: boolean; open: (id: string) => void }) {
  // Fitting never shrinks labels below a readable size; larger drawings are moved by dragging.
  return <ReactFlow key={`${flow.grouped}-${full}`} nodes={flow.nodes} edges={flow.edges} fitView
    fitViewOptions={{ minZoom: full ? 0.6 : 0.7, maxZoom: 1.1, padding: 0.06 }} minZoom={0.2} maxZoom={2}
    nodesDraggable={false} nodesConnectable={false} zoomOnScroll={full} preventScrolling={full}
    onNodeClick={(_event, node) => open(node.id)}>
    <Background />
    <Controls showInteractive={false} />
  </ReactFlow>;
}

export function DiagramView({ page, onPage, onFile }: Props) {
  const files = page.diagram.nodes.filter((node) => node.path).length;
  const [group, setGroup] = useState(files > DENSE);
  const [full, setFull] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const flow = useMemo(() => layoutFlow(page, { group, onFile }), [page, group, onFile]);

  useEffect(() => {
    const element = dialog.current;
    if (!full || !element) return;
    if (element.showModal) element.showModal(); else element.setAttribute('open', '');
  }, [full]);

  if (!flow) return <p className="wiki-note">No import links between these files.</p>;
  const open = (id: string) => {
    const node = page.diagram.nodes.find((item) => item.id === id);
    if (node?.page_id) onPage(node.page_id); else if (node?.path) onFile(node.path);
  };
  const tools = <div className="wiki-diagram-tools">
    {files > DENSE && <label><input type="checkbox" checked={group} onChange={(event) => setGroup(event.target.checked)} /> Group by folder</label>}
    <button type="button" className="button button-ghost" onClick={() => setFull(!full)}>{full ? 'Close' : 'Full screen'}</button>
  </div>;

  return <>
    {!full && tools}
    <div className="wiki-diagram" style={{ height: flow.height }}>{!full && <Drawing flow={flow} full={false} open={open} />}</div>
    {full && <dialog ref={dialog} className="wiki-diagram-full" aria-label={`Diagram of ${page.title}`} onClose={() => setFull(false)}>
      {tools}
      <div className="wiki-diagram"><Drawing flow={flow} full open={open} /></div>
    </dialog>}
    <p className="wiki-note">Arrows are imports and request handlers found in the code, not a recording of the program running. Drag to move; use + and − to zoom.</p>
    {flow.links.length > 0 && <details className="wiki-note">
      <summary>Read the connections as a list ({flow.links.length})</summary>
      <ul>{flow.links.map(([from, to]) => <li key={`${from}>${to}`}>{from} uses {to}</li>)}</ul>
    </details>}
    {flow.alone.length > 0 && <p className="wiki-note">Not linked here: {flow.alone.join(', ')}</p>}
  </>;
}
