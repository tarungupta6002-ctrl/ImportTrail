/** Repository wiki: topics, page, then "On this page" or the cited source. AI pages need consent. */
import { Background, Controls, ReactFlow } from '@xyflow/react';
import { useEffect, useMemo, useState } from 'react';
import '@xyflow/react/dist/style.css';
import type { AnswerCitation, GitHubSnapshot, LexicalStatus } from '../api/types';
import {
  generateWikiPage, previewWiki, readWiki, wikiConfig, WikiApiError,
  type Wiki, type WikiCitation, type WikiConfig, type WikiContent, type WikiPage, type WikiPreview,
} from '../api/wiki';
import { SafeMarkdownBody } from './chat/Markdown';
import { layoutFlow } from './wiki/diagram';
import { shortLabel, SourceView } from './wiki/source';
import { WikiAsk } from './wiki/WikiAsk';

interface Props {
  root: string;
  github?: GitHubSnapshot | null;
  onRunLexicalIndex: (root: string) => Promise<LexicalStatus>;
  onSelectFile?: (path: string) => void;
}

const wait = (seconds: number) => new Promise((resolve) => setTimeout(resolve, seconds * 1000));
const message = (cause: unknown) => (cause instanceof Error ? cause.message : 'The wiki request failed.');

/** A summary that only repeats sentences of the page below adds nothing. */
function repeats(content: WikiContent): boolean {
  const flat = (text: string) => text.replace(/\[E\d+\]/g, '').replace(/[\s.]+/g, ' ').trim().toLowerCase();
  const body = flat(content.sections.map((section) => section.body).join(' '));
  return content.summary.split(/(?<=\])\.?\s+|(?<=[.!?])\s+/).map(flat).filter(Boolean).every((sentence) => body.includes(sentence));
}

const asAnswerCitations = (citations: WikiCitation[]): AnswerCitation[] =>
  citations.map((item) => ({ ...item, chunk_id: item.id, reason: '', graph_evidence: [] }));

/** The files a section cites, once each, as links into the source viewer. */
function sectionSources(body: string, citations: WikiCitation[]): WikiCitation[] {
  return citations.filter((item) => body.includes(`[${item.id}]`));
}

const anchor = (id: string) => `wiki-${id}`;

function jump(id: string) {
  const target = document.getElementById(anchor(id));
  target?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
}

function headings(page: WikiPage): { id: string; title: string }[] {
  return [
    ...(page.content?.sections.map((section, position) => ({ id: `s${position}`, title: section.heading })) ?? []),
    ...(page.routes?.length ? [{ id: 'addresses', title: 'Web addresses' }] : []),
    ...(page.diagram.nodes.length ? [{ id: 'diagram', title: page.id === 'overview' ? 'How the parts connect' : 'Request flow and files' }] : []),
    { id: 'files', title: page.id === 'overview' ? 'Where to start reading' : 'Files on this page' },
  ];
}

const count = (number: number, noun: string) => `${number} ${noun}${number === 1 ? '' : noun.endsWith('s') ? 'es' : 's'}`;

function describe(page: WikiPage): string {
  if (page.id === 'overview') return 'What the project is made of';
  const parts = [page.routes?.length ? count(page.routes.length, 'address') : '', count(page.files.length, 'file')];
  return parts.filter(Boolean).join(' · ');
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
  const flow = useMemo(() => (page && page.diagram.nodes.length > 0 ? layoutFlow(page) : null), [page]);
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
  const outline = page ? headings(page) : [];
  const show = (id: string) => { setPageId(id); setSource(null); };
  const open = (citation: AnswerCitation) => {
    const found = page?.content?.citations.find((item) => item.id === citation.id);
    if (found) setSource(found);
  };
  const prose = (text: string) => <SafeMarkdownBody text={text} citations={asAnswerCitations(page!.content!.citations)}
    onCitationClick={open} label={shortLabel} />;
  const contents = <ul>{outline.map((item) => <li key={item.id}>
    <button type="button" onClick={() => jump(item.id)}>{item.title}</button>
  </li>)}</ul>;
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
          <select aria-label="Wiki page" value={page.id} onChange={(event) => show(event.target.value)}>
            {wiki.pages.map((item) => <option key={item.id} value={item.id}>{item.section}: {item.title}</option>)}
          </select>
          <div className="wiki-tree">
            {sections.map((section) => <div key={section}>
              <h4>{section}</h4>
              {wiki.pages.filter((item) => item.section === section).map((item) => <div key={item.id}>
                <button type="button" className="wiki-topic" aria-label={item.title}
                  aria-current={item.id === page.id ? 'page' : undefined} onClick={() => show(item.id)}>
                  {item.title}<small>{describe(item)}</small>
                </button>
                {item.id === page.id && <div className="wiki-subtopics">{contents}</div>}
              </div>)}
            </div>)}
          </div>
        </nav>
        <article>
          <h3>{page.title}</h3>
          <p className="wiki-lede">{describe(page)}</p>
          <details className="wiki-toc-inline"><summary>On this page</summary>{contents}</details>
          {page.content ? <>
            {!repeats(page.content) && <div className="wiki-summary">{prose(page.content.summary)}</div>}
            {page.content.sections.map((section, position) => <section key={section.heading} id={anchor(`s${position}`)}>
              <h4>{section.heading}</h4>
              {prose(section.body)}
              <p className="wiki-sources">Sources:{' '}
                {sectionSources(section.body, page.content!.citations).map((item) => <button key={item.id} type="button"
                  className="chat-cite-pill" title={item.path} onClick={() => setSource(item)}>{shortLabel(item)}</button>)}
              </p>
            </section>)}
            {!!page.content.removed && <p className="wiki-note">{page.content.removed} sentence(s) were removed: they had no citation, or the cited code did not support them.</p>}
            <p className="wiki-note">Written by AI. Each citation shows where a statement comes from; check it before relying on it.</p>
          </> : <p className="wiki-note">No AI explanation yet. The files and connections below come directly from the code.</p>}
          {!!page.routes?.length && <section id={anchor('addresses')}>
            <h4>Web addresses handled here</h4>
            <ul className="wiki-routes">{page.routes.map((route) => {
              const [method, ...url] = route.split(' ');
              return <li key={route}><span>{method}</span><code>{url.join(' ')}</code></li>;
            })}</ul>
          </section>}
          {page.diagram.nodes.length > 0 && <section id={anchor('diagram')}>
            <h4>{page.id === 'overview' ? 'How the parts connect' : 'Request flow and files'}</h4>
            {flow ? <>
              <div className="wiki-diagram" style={{ height: flow.height }}>
                <ReactFlow key={page.id} nodes={flow.nodes} edges={flow.edges} fitView minZoom={0.2}
                  nodesDraggable={false} nodesConnectable={false} zoomOnScroll={false} preventScrolling={false}
                  onNodeClick={(_event, node) => {
                    const data = page.diagram.nodes.find((item) => item.id === node.id);
                    if (data?.page_id) show(data.page_id); else if (data?.path) onSelectFile?.(data.path);
                  }}>
                  <Background />
                  <Controls showInteractive={false} />
                </ReactFlow>
              </div>
              <p className="wiki-note">Arrows are imports and request handlers found in the code, not a recording of the program running.</p>
              {flow.alone.length > 0 && <p className="wiki-note">Not linked here: {flow.alone.join(', ')}</p>}
            </> : <p className="wiki-note">No import links between these files.</p>}
          </section>}
          <section id={anchor('files')}>
            <h4>{page.id === 'overview' ? 'Where to start reading' : 'Files on this page'}</h4>
            <ul className="wiki-files">{page.files.map((file) => <li key={file.path}>
              <button type="button" className="wiki-file" onClick={() => onSelectFile?.(file.path)}>{file.path}</button>
              {file.used_by > 0 && <small> used by {count(file.used_by, 'file')}</small>}
              {file.symbols.length > 0 && <small> · {file.symbols.join(', ')}</small>}
            </li>)}</ul>
          </section>
          <WikiAsk key={root} root={root} page={page.title} onOpen={setSource} />
        </article>
        {source
          ? <SourceView citation={source} github={github} close={() => setSource(null)} />
          : <aside className="wiki-toc" aria-label="On this page"><h4>On this page</h4>{contents}</aside>}
      </div>}
    </section>
  );
}
