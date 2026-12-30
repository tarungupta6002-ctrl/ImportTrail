/** Three-column repository wiki: topics, page and source. Structure is free; AI pages need consent. */
import dagre from '@dagrejs/dagre';
import { Background, Controls, Position, ReactFlow, type Edge, type Node } from '@xyflow/react';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import '@xyflow/react/dist/style.css';
import { githubSource } from '../api/client';
import type { GitHubSnapshot, LexicalStatus } from '../api/types';
import {
  generateWikiPage, previewWiki, readWiki, wikiConfig, WikiApiError,
  type Wiki, type WikiCitation, type WikiConfig, type WikiDiagram, type WikiPage, type WikiPreview,
} from '../api/wiki';

interface Props {
  root: string;
  github?: GitHubSnapshot | null;
  onRunLexicalIndex: (root: string) => Promise<LexicalStatus>;
  onSelectFile?: (path: string) => void;
}

const wait = (seconds: number) => new Promise((resolve) => setTimeout(resolve, seconds * 1000));
const message = (cause: unknown) => (cause instanceof Error ? cause.message : 'The wiki request failed.');

function layout(diagram: WikiDiagram): { nodes: Node[]; edges: Edge[] } {
  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: 'LR', nodesep: 24, ranksep: 60 });
  graph.setDefaultEdgeLabel(() => ({}));
  diagram.nodes.forEach((node) => graph.setNode(node.id, { width: 180, height: 44 }));
  diagram.edges.forEach(([source, target]) => graph.setEdge(source, target));
  dagre.layout(graph);
  return {
    nodes: diagram.nodes.map((node) => ({
      id: node.id, data: { label: node.label }, className: node.own === false ? 'external-node' : 'file-node',
      sourcePosition: Position.Right, targetPosition: Position.Left,
      position: { x: graph.node(node.id).x - 90, y: graph.node(node.id).y - 22 }, style: { width: 180 },
    })),
    edges: diagram.edges.map(([source, target]) => ({ id: `${source}>${target}`, source, target })),
  };
}

/** Turn [E1] markers into buttons that open the cited excerpt. */
function cited(text: string, citations: WikiCitation[], open: (citation: WikiCitation) => void): ReactNode[] {
  return text.split(/(\[E\d+\])/g).map((part, position) => {
    const found = citations.find((citation) => `[${citation.id}]` === part);
    return found
      ? <button key={position} type="button" className="wiki-cite" title={`${found.path} lines ${found.start_line}-${found.end_line}`}
        onClick={() => open(found)}>{found.id}</button>
      : part;
  });
}

function SourceView({ citation, github, close }: { citation: WikiCitation; github?: GitHubSnapshot | null; close: () => void }) {
  const numbers = citation.excerpt_ranges.flatMap(([start, end]) => Array.from({ length: end - start + 1 }, (_, i) => start + i));
  let next = 0;
  return (
    <aside className="wiki-source" aria-label="Cited source">
      <header>
        <strong>{citation.path}</strong>
        <button type="button" className="button button-ghost" onClick={close}>Close</button>
      </header>
      <pre>{citation.code.split('\n').map((line, position) => {
        const gap = /^\.\.\. \(L\d+-L\d+ omitted\) \.\.\.$/.test(line);
        return <div key={position}><span>{gap ? '' : numbers[next++]}</span><code>{line}</code></div>;
      })}</pre>
      {github && <a href={githubSource(github, citation.path, citation.start_line, citation.end_line)}
        target="_blank" rel="noopener noreferrer">Open on GitHub ↗</a>}
    </aside>
  );
}

export function WikiPanel({ root, github, onRunLexicalIndex, onSelectFile }: Props) {
  const [config, setConfig] = useState<WikiConfig | null>(null);
  const [wiki, setWiki] = useState<Wiki | null>(null);
  const [pageId, setPageId] = useState('overview');
  const [source, setSource] = useState<WikiCitation | null>(null);
  const [plan, setPlan] = useState<WikiPreview | null>(null);
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    let live = true;
    wikiConfig().then((value) => { if (live) setConfig(value); }).catch(() => undefined);
    return () => { live = false; };
  }, []);

  const page: WikiPage | undefined = wiki?.pages.find((item) => item.id === pageId) ?? wiki?.pages[0];
  const flow = useMemo(() => (page && page.diagram.nodes.length > 0 ? layout(page.diagram) : null), [page]);
  if (!config?.enabled) return null;

  async function run(label: string, work: () => Promise<void>) {
    setBusy(label);
    setError('');
    try { await work(); } catch (cause) { setError(message(cause)); } finally { setBusy(''); }
  }

  const build = () => run('Reading the repository…', async () => {
    await onRunLexicalIndex(root);
    setWiki(await readWiki(root));
  });

  const review = () => run('Preparing the preview…', async () => {
    setAgreed(false);
    setPlan(await previewWiki(root));
  });

  const generate = (approved: WikiPreview) => run('Writing pages…', async () => {
    const jobs = [...(approved.outline ? ['outline'] : []), ...approved.pages.map((item) => item.page_id)];
    setPlan(null);
    const failed: string[] = [];
    for (const [position, job] of jobs.entries()) {
      setBusy(`Writing page ${position + 1} of ${jobs.length}…`);
      for (let attempt = 0; ; attempt += 1) {
        try {
          await generateWikiPage(root, job, approved.consent_digest, approved.shared);
          break;
        } catch (cause) {
          // Pacing answers carry a short delay; an exhausted daily budget does not.
          if (cause instanceof WikiApiError && cause.status === 429 && cause.retryAfter && attempt < 5) {
            await wait(cause.retryAfter);
            continue;
          }
          if (cause instanceof WikiApiError && cause.status === 502) { failed.push(job); break; }
          setWiki(await readWiki(root));
          throw cause;
        }
      }
      setWiki(await readWiki(root));
    }
    if (failed.length) throw new Error(`${failed.length} page(s) could not be written with valid citations.`);
  });

  const sections = [...new Set(wiki?.pages.map((item) => item.section))];
  return (
    <section className="panel wiki-panel" aria-label="Repository wiki">
      <header className="wiki-header">
        <div>
          <p className="eyebrow">Repository wiki</p>
          <h2>Understand this codebase</h2>
        </div>
        {!wiki
          ? <button type="button" className="button button-primary" disabled={!!busy} onClick={() => void build()}>Build wiki</button>
          : config.model
            ? <button type="button" className="button button-secondary" disabled={!!busy} onClick={() => void review()}>Explain with AI</button>
            : <small>{config.reason}</small>}
      </header>
      {busy && <p role="status">{busy}</p>}
      {error && <p role="alert" className="studio-error-banner">{error}</p>}
      {plan && (plan.pages.length === 0
        ? <p role="status">All {plan.reused} pages are already up to date.</p>
        : <div className="wiki-consent">
          <h3>Review before anything is sent</h3>
          <p>{plan.pages.length} page(s) to write, {plan.reused} reused. {plan.requests} requests (at most {plan.max_requests}) to
            Gemini model {plan.model}, about {plan.input_tokens_estimate.toLocaleString()} input tokens and at most {plan.max_output_tokens.toLocaleString()} output
            tokens. This uses the server&apos;s key at no cost to you. On Gemini&apos;s free tier, Google may use what is sent to improve its products.</p>
          <details>
            <summary>Show every excerpt that will be sent</summary>
            {plan.pages.map((item) => <details key={item.page_id}>
              <summary>{item.title} ({item.evidence.length} excerpts)</summary>
              {item.evidence.map((entry) => <div key={entry.id}>
                <strong>{entry.id} {entry.path} L{entry.start_line}-{entry.end_line}</strong>
                <pre>{entry.code}</pre>
              </div>)}
            </details>)}
          </details>
          <label>
            <input type="checkbox" checked={agreed} onChange={(event) => setAgreed(event.target.checked)} />
            {plan.shared
              ? ' Send these excerpts to Google, and share the finished pages with anyone who opens this public commit.'
              : ' Send these excerpts to Google. The pages stay private to this local folder.'}
          </label>
          <div>
            <button type="button" className="button button-primary" disabled={!agreed || !!busy} onClick={() => void generate(plan)}>Generate pages</button>
            <button type="button" className="button button-ghost" onClick={() => setPlan(null)}>Cancel</button>
          </div>
        </div>)}
      {wiki && page && <div className={`wiki-columns${source ? ' with-source' : ''}`}>
        <nav aria-label="Wiki topics">
          <select aria-label="Wiki page" value={page.id} onChange={(event) => { setPageId(event.target.value); setSource(null); }}>
            {wiki.pages.map((item) => <option key={item.id} value={item.id}>{item.section}: {item.title}</option>)}
          </select>
          <div className="wiki-tree">
            {sections.map((section) => <div key={section}>
              <h4>{section}</h4>
              {wiki.pages.filter((item) => item.section === section).map((item) => <button key={item.id} type="button"
                aria-current={item.id === page.id ? 'page' : undefined}
                onClick={() => { setPageId(item.id); setSource(null); }}>{item.title}</button>)}
            </div>)}
          </div>
        </nav>
        <article>
          <h3>{page.title}</h3>
          {page.description && <p>{page.description}</p>}
          {page.content ? <>
            <p><strong>In short:</strong> {cited(page.content.summary, page.content.citations, setSource)}</p>
            {page.content.sections.map((section) => <section key={section.heading}>
              <h4>{section.heading}</h4>
              {section.body.split(/\n\s*\n/).map((text, position) => <p key={position}>{cited(text, page.content!.citations, setSource)}</p>)}
            </section>)}
            {!!page.content.removed && <p><small>{page.content.removed} sentence(s) were removed because the cited code did not support them.</small></p>}
            <small>Written by AI. Each citation shows where a statement comes from; check it before relying on it.</small>
          </> : <p>No AI explanation yet. The files and connections below come directly from the code.</p>}
          {!!page.routes?.length && <>
            <h4>Web addresses handled here</h4>
            <ul>{page.routes.map((route) => <li key={route}><code>{route}</code></li>)}</ul>
          </>}
          {flow && <>
            <h4>{page.id === 'overview' ? 'How the parts connect' : 'Which file uses which'}</h4>
            <div className="wiki-diagram">
              <ReactFlow key={page.id} nodes={flow.nodes} edges={flow.edges} fitView nodesDraggable={false} nodesConnectable={false}
                onNodeClick={(_event, node) => {
                  const data = page.diagram.nodes.find((item) => item.id === node.id);
                  if (data?.page_id) { setPageId(data.page_id); setSource(null); } else if (data?.path) onSelectFile?.(data.path);
                }}>
                <Background />
                <Controls showInteractive={false} />
              </ReactFlow>
            </div>
          </>}
          <h4>{page.id === 'overview' ? 'Where to start reading' : 'Files on this page'}</h4>
          <ul>{page.files.map((file) => <li key={file.path}>
            <button type="button" className="wiki-file" onClick={() => onSelectFile?.(file.path)}>{file.path}</button>
            {file.used_by > 0 && <small> used by {file.used_by} file(s)</small>}
            {file.symbols.length > 0 && <small> · {file.symbols.join(', ')}</small>}
          </li>)}</ul>
        </article>
        {source && <SourceView citation={source} github={github} close={() => setSource(null)} />}
      </div>}
    </section>
  );
}
