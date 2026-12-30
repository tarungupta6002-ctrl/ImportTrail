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

function Drawing({ flow, full, open, whole = false }: { flow: Flow; full: boolean; open: (id: string) => void; whole?: boolean }) {
  // Fitting keeps labels readable and larger drawings are dragged. On a phone the full screen view shows
  // everything first (`whole`), since the list already gives the readable version.
  return <ReactFlow key={`${flow.grouped}-${full}`} nodes={flow.nodes} edges={flow.edges} fitView
    fitViewOptions={{ minZoom: whole ? 0.2 : full ? 0.6 : 0.7, maxZoom: 1.1, padding: 0.06 }} minZoom={0.2} maxZoom={2}
    nodesDraggable={false} nodesConnectable={false} zoomOnScroll={full} preventScrolling={full}
    onNodeClick={(_event, node) => open(node.id)}>
    <Background />
    <Controls showInteractive={false} />
  </ReactFlow>;
}

const NARROW = '(max-width: 600px)';

function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(() => window.matchMedia?.(NARROW).matches ?? false);
  useEffect(() => {
    const query = window.matchMedia?.(NARROW);
    if (!query) return;
    const update = () => setNarrow(query.matches);
    query.addEventListener('change', update);
    return () => query.removeEventListener('change', update);
  }, []);
  return narrow;
}

/** The same boxes, top to bottom at full text size, so nothing is cut off on a phone. */
function Stack({ flow, open, onFile }: { flow: Flow; open: (id: string) => void; onFile: (path: string) => void }) {
  return <ol className="wiki-stack" aria-label="Diagram as a list">
    {flow.stack.map((step) => <li key={step.id} className={step.className}>
      {step.files.length > 0 || step.className === 'entry-node'
        ? <strong>{step.title}</strong>
        : <button type="button" className="wiki-stack-title" onClick={() => open(step.id)}>{step.title}</button>}
      {step.note && <small>{step.note}</small>}
      {step.files.map((file) => <button key={file.id} type="button" className="wiki-node-file"
        onClick={() => { if (file.path) onFile(file.path); }}>{file.label}</button>)}
      {step.uses.length > 0 && <p>Uses: {step.uses.join(', ')}</p>}
    </li>)}
  </ol>;
}

export function DiagramView({ page, onPage, onFile }: Props) {
  const files = page.diagram.nodes.filter((node) => node.path).length;
  const [group, setGroup] = useState(files > DENSE);
  const [full, setFull] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const narrow = useNarrow();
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
    {narrow
      ? <div className="wiki-diagram">{!full && <Stack flow={flow} open={open} onFile={onFile} />}</div>
      : <div className="wiki-diagram" style={{ height: flow.height }}>{!full && <Drawing flow={flow} full={false} open={open} />}</div>}
    {full && <dialog ref={dialog} className="wiki-diagram-full" aria-label={`Diagram of ${page.title}`} onClose={() => setFull(false)}>
      {tools}
      <div className="wiki-diagram"><Drawing flow={flow} full open={open} whole={narrow} /></div>
    </dialog>}
    <p className="wiki-note">Arrows are imports and request handlers found in the code, not a recording of the program running.{narrow ? ' Full screen shows the drawing.' : ' Drag to move; use + and − to zoom.'}</p>
    {flow.links.length > 0 && <details className="wiki-note">
      <summary>Read the connections as a list ({flow.links.length})</summary>
      <ul>{flow.links.map(([from, to]) => <li key={`${from}>${to}`}>{from} uses {to}</li>)}</ul>
    </details>}
    {flow.alone.length > 0 && <p className="wiki-note">Not linked here: {flow.alone.join(', ')}</p>}
  </>;
}
