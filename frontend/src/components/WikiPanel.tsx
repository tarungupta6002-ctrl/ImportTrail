/** Repository wiki: topics, page, then "On this page" or the cited source. AI pages need consent. */
import { useCallback, useEffect, useRef, useState } from 'react';
import '@xyflow/react/dist/style.css';
import type { AnswerCitation, GitHubSnapshot, LexicalStatus } from '../api/types';
import {
  generateWikiPage, previewWiki, readWiki, wikiConfig, WikiApiError,
  type Wiki, type WikiCitation, type WikiConfig, type WikiContent, type WikiPage, type WikiPreview,
} from '../api/wiki';
import { SafeMarkdownBody } from './chat/Markdown';
import { DiagramView } from './wiki/DiagramView';
import { DetailedWikiView } from './wiki/DetailedWikiView';
import { roleOf } from './wiki/diagram';
import { fileNumbers, sectionSources, shortLabel, SourceView } from './wiki/source';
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

const cited = (text: string) => [...text.matchAll(/\b(E\d+)\b/g)].map(([, id]) => id);

const WORDS: Record<string, string> = {
  controller: 'receives a web request and decides what should happen.',
  service: 'does the actual work, often reading or saving data.',
  'data model': 'describes what one stored record looks like.',
  middleware: 'runs before a request reaches its handler, for example to check who is asking.',
  module: 'bundles related pieces so the framework can wire them together.',
  'input shape': 'lists the fields a request is expected to send.',
  routes: 'maps web addresses to the code that handles them.',
};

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
  const [source, setSource] = useState<{ citation: WikiCitation; excerpts: WikiCitation[] } | null>(null);
  const [plan, setPlan] = useState<WikiPreview | null>(null);
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [mode, setMode] = useState<'quick' | 'detailed'>('quick');

  useEffect(() => {
    let live = true;
    wikiConfig().then((value) => { if (live) setConfig(value); }).catch(() => undefined);
    return () => { live = false; };
  }, []);

  const page: WikiPage | undefined = wiki?.pages.find((item) => item.id === pageId) ?? wiki?.pages[0];
  const article = useRef<HTMLElement>(null);
  const live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => { live.current = false; };
  }, []);
  const selectFile = useRef(onSelectFile);
  selectFile.current = onSelectFile;
  const openFile = useCallback((path: string) => selectFile.current?.(path), []);
  if (!config?.enabled) return null;

  async function run(label: string, work: () => Promise<void>) {
    setBusy(label);
    setError('');
    try { await work(); } catch (cause) { if (live.current) setError(message(cause)); } finally { if (live.current) setBusy(''); }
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
    const unanswered: string[] = [];
    let silent = 0; // consecutive pages the model service did not answer
    for (const [position, job] of jobs.entries()) {
      if (!live.current) return;
      setBusy(`Writing page ${position + 1} of ${jobs.length}…`);
      for (let attempt = 0; ; attempt += 1) {
        if (!live.current) return;
        try {
          await generateWikiPage(root, job, approved.consent_digest, approved.shared);
          silent = 0;
          break;
        } catch (cause) {
          if (!live.current) return;
          // Pacing answers carry a short delay; an exhausted daily budget does not.
          if (cause instanceof WikiApiError && cause.status === 429 && cause.retryAfter && attempt < 5) {
            await wait(cause.retryAfter);
            continue;
          }
          if (cause instanceof WikiApiError && cause.status === 502) { failed.push(job); break; }
          // One silent page does not end the run; two in a row means the service is down.
          if (cause instanceof WikiApiError && cause.status === 503 && ++silent < 2) { unanswered.push(job); break; }
          setWiki(await readWiki(root));
          throw cause;
        }
      }
      if (!live.current) return;
      setWiki(await readWiki(root));
    }
    const problems = [
      ...(failed.length ? [`${failed.length} page(s) could not be written with valid citations.`] : []),
      ...(unanswered.length ? [`${unanswered.length} page(s) got no reply from the model service. Explain with AI again to write only the missing pages.`] : []),
    ];
    if (problems.length) throw new Error(problems.join(' '));
  });

  const sections = [...new Set(wiki?.pages.map((item) => item.section))];
  const outline = page ? headings(page) : [];
  const show = (id: string) => {
    setPageId(id);
    setSource(null);
    // On a phone the new page would otherwise start somewhere in the middle of the screen.
    if (article.current && article.current.getBoundingClientRect().top < 0) article.current.scrollIntoView?.({ block: 'start' });
  };
  const cite = (citation: WikiCitation, excerpts = page?.content?.citations ?? []) => setSource({ citation, excerpts });
  const open = (citation: AnswerCitation) => {
    const found = page?.content?.citations.find((item) => item.id === citation.id);
    if (found) cite({ ...found, start_line: citation.start_line, end_line: citation.end_line,
      excerpt_ranges: citation.excerpt_ranges ?? found.excerpt_ranges });
  };
  const numbers = page?.content
    ? fileNumbers(cited([page.content.summary, ...page.content.sections.map((section) => section.body)].join(' ')), page.content.citations)
    : new Map<string, number>();
  const prose = (text: string) => <SafeMarkdownBody text={text} citations={asAnswerCitations(page!.content!.citations)}
    onCitationClick={open} label={shortLabel} marker={(item) => String(numbers.get(item.path) ?? '•')} />;
  const contents = <ul>{outline.map((item) => <li key={item.id}>
    <button type="button" onClick={() => jump(item.id)}>{item.title}</button>
  </li>)}</ul>;
  const position = wiki && page ? wiki.pages.indexOf(page) : 0;
  const roles = page ? [...new Set(page.files.map((file) => roleOf(file.path)).filter((role) => role in WORDS))] : [];
  return (
    <section className="panel wiki-panel" aria-label="Repository wiki">
      <header className="wiki-header">
        <div>
          <p className="eyebrow">Repository wiki <span className="wiki-beta-badge">Beta</span></p>
          <h2>Understand this codebase</h2>
        </div>
        <div className="wiki-header-actions">
          {config.detailed_enabled && (
            <div className="wiki-mode-toggle" role="group" aria-label="Wiki mode">
              <button
                type="button"
                className={`button ${mode === 'quick' ? 'button-primary' : 'button-ghost'}`}
                onClick={() => setMode('quick')}
              >
                Quick Wiki
              </button>
              <button
                type="button"
                className={`button ${mode === 'detailed' ? 'button-primary' : 'button-ghost'}`}
                onClick={() => setMode('detailed')}
              >
                Detailed Wiki
              </button>
            </div>
          )}
          {mode === 'quick' && (!wiki
            ? <button type="button" className="button button-primary" disabled={!!busy} onClick={() => void build()}>Build wiki</button>
            : config.model
              ? <button type="button" className="button button-secondary" disabled={!!busy} onClick={() => void review()}>Explain with AI</button>
              : <small>{config.reason}</small>)}
        </div>
      </header>
      {mode === 'detailed' && config.detailed_enabled ? (
        <DetailedWikiView
          root={root}
          displayName={github ? `${github.owner}/${github.repo}` : undefined}
          model={config.model}
          reason={config.reason}
          onRunLexicalIndex={onRunLexicalIndex}
          onSelectFile={onSelectFile}
        />
      ) : <>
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
        <article ref={article}>
          <p className="wiki-crumb">{page.section}</p>
          <h3>{page.title}</h3>
          <p className="wiki-lede">{describe(page)}</p>
          <details className="wiki-toc-inline"><summary>On this page</summary>{contents}</details>
          {roles.length > 0 && <details className="wiki-words">
            <summary>New to these words?</summary>
            <dl>{roles.map((role) => <div key={role}><dt>{role}</dt><dd>{WORDS[role]}</dd></div>)}</dl>
          </details>}
          {page.content ? <>
            {!repeats(page.content) && <div className="wiki-summary"><strong>In short</strong>{prose(page.content.summary)}</div>}
            {page.content.sections.map((section, position) => <section key={section.heading} id={anchor(`s${position}`)}>
              <h4>{section.heading}</h4>
              {prose(section.body)}
              <p className="wiki-sources">Sources:{' '}
                {sectionSources(cited(section.body), page.content!.citations)
                  .sort((a, b) => numbers.get(a.path)! - numbers.get(b.path)!).map((item) => <button key={item.id} type="button"
                  className="chat-cite-pill" title={item.path} aria-label={shortLabel(item)} onClick={() => cite(item)}>
                  <b>{numbers.get(item.path)}</b> {shortLabel(item)}</button>)}
              </p>
            </section>)}
            {!!page.content.removed && <p className="wiki-note">{page.content.removed} sentence(s) were removed: they had no citation, or the cited code did not support them.</p>}
            <p className="wiki-note">Written by AI (Beta). Automatic checks only verify cited words match the source—they cannot prove correctness; check cited lines before relying on it.</p>
          </> : <p className="wiki-note">No AI explanation yet. The files and connections below come directly from the code.</p>}
          {!!page.routes?.length && <section id={anchor('addresses')}>
            <h4>Web addresses handled here</h4>
            <ul className="wiki-routes">{page.routes.map((route) => {
              const [method, ...url] = route.split(' ');
              return <li key={route}><span>{method}</span><code>{url.join(' ')}</code></li>;
            })}</ul>
          </section>}
          {page.id === 'overview' && wiki.pages.length > 1 && <section aria-label="Explore the parts">
            <h4>Explore the parts</h4>
            <ul className="wiki-cards">{wiki.pages.slice(1).map((item) => <li key={item.id}>
              <button type="button" onClick={() => show(item.id)} aria-label={`Open ${item.title}`}>
                <small>{item.section}</small><strong>{item.title}</strong><span>{describe(item)}</span>
              </button>
            </li>)}</ul>
          </section>}
          {page.diagram.nodes.length > 0 && <section id={anchor('diagram')}>
            <h4>{page.id === 'overview' ? 'How the parts connect' : 'Request flow and files'}</h4>
            <DiagramView key={page.id} page={page} onPage={show} onFile={openFile} />
          </section>}
          <section id={anchor('files')}>
            <h4>{page.id === 'overview' ? 'Where to start reading' : 'Files on this page'}</h4>
            <ul className="wiki-files">{page.files.map((file) => <li key={file.path}>
              <button type="button" className="wiki-file" onClick={() => onSelectFile?.(file.path)}>{file.path}</button>
              {file.used_by > 0 && <small> used by {count(file.used_by, 'file')}</small>}
              {file.symbols.length > 0 && <small> · {file.symbols.join(', ')}</small>}
            </li>)}</ul>
          </section>
          <div className="wiki-pager">
            {position > 0 ? <button type="button" className="button button-ghost" onClick={() => show(wiki.pages[position - 1].id)}>
              ← {wiki.pages[position - 1].title}</button> : <span />}
            {position < wiki.pages.length - 1 && <button type="button" className="button button-ghost"
              onClick={() => show(wiki.pages[position + 1].id)}>{wiki.pages[position + 1].title} →</button>}
          </div>
          <WikiAsk key={root} root={root} page={page.title} fallbackModel={config.model} onOpen={cite} />
        </article>
        {source
          ? <SourceView citation={source.citation} excerpts={source.excerpts} github={github} close={() => setSource(null)} />
          : <aside className="wiki-toc" aria-label="On this page"><h4>On this page</h4>{contents}</aside>}
      </div>}</>}
    </section>
  );
}
