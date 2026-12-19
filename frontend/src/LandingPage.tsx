/** Product overview and a preview backed by actual local analysis. */
import { lazy, Suspense, useState } from 'react';
import type { FormEvent } from 'react';
import { analyzeRepository, importGitHub } from './api/client';
import type { AnalysisResponse, GitHubSnapshot } from './api/types';

const GraphCanvas = lazy(() => import('./components/GraphCanvas').then((module) => ({ default: module.GraphCanvas })));

interface Props {
  onOpenStudio: (path?: string, report?: AnalysisResponse | null, github?: GitHubSnapshot | null) => void;
  onNavigate: (page: 'docs' | 'insights') => void;
}
const features = [
  ['01', 'See every connection', 'Trace local imports, external packages, cycles, and unresolved paths in an interactive graph.'],
  ['02', 'Know the blast radius', 'Follow reverse dependencies to see the potential static impact of a file change.'],
  ['03', 'Ask with evidence', 'Search indexed code and inspect source citations before trusting an AI answer.'],
];

export function LandingPage({ onOpenStudio, onNavigate }: Props) {
  const [path, setPath] = useState('');
  const [report, setReport] = useState<AnalysisResponse | null>(null);
  const [github, setGithub] = useState<GitHubSnapshot | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  async function preview(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!path.trim()) { setError('Enter an absolute local repository path.'); return; }
    setLoading(true); setError(null); setReport(null); setGithub(null);
    try { setReport(await analyzeRepository(path.trim())); }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Analysis failed.'); }
    finally { setLoading(false); }
  }
  async function demo() {
    setLoading(true); setError(null); setReport(null);
    try {
      const snapshot = await importGitHub('https://github.com/sindresorhus/js-types');
      setGithub(snapshot);
      setReport(await analyzeRepository(snapshot.repository_id));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'GitHub demo unavailable.');
    } finally { setLoading(false); }
  }
  return <main>
    <section className="hero surface-grid">
      <div className="hero-copy"><p className="eyebrow"><span className="signal-dot" /> LOCAL-FIRST CODE INTELLIGENCE</p>
        <h1>Follow the imports.<br /><em>Understand the impact.</em></h1>
        <p className="hero-lede">Map JavaScript and TypeScript dependencies, trace the files a change may affect, and ask questions grounded in your own source code.</p>
        <div className="hero-actions"><button className="button button-primary" onClick={() => onOpenStudio()}>Open ImportTrail Studio ↗</button><button className="button button-secondary" onClick={() => onNavigate('docs')}>Explore documentation</button></div>
        <p className="hero-footnote">Local or public GitHub · No account required · AI source sharing is opt-in</p>
      </div>
      <div className="hero-live panel"><div className="hero-live-header"><strong>Repository preview</strong>{github ? <a href={github.source_url} target="_blank" rel="noopener noreferrer">{github.owner}/{github.repo} @ {github.commit.slice(0, 8)}</a> : <span>Live analysis</span>}</div>
        {report ? <div className="hero-live-graph"><Suspense fallback={<p role="status">Loading graph…</p>}><GraphCanvas report={report} onSelect={() => onOpenStudio(report.root, report, github)} /></Suspense></div> :
          <div className="hero-live-empty"><p>See actual dependency paths from your repository.</p><form onSubmit={(event) => void preview(event)}><label htmlFor="hero-path">Repository path</label><input id="hero-path" className="input" value={path} onChange={(event) => setPath(event.target.value)} placeholder="D:\\my-project" /><button className="button button-primary" disabled={loading}>{loading ? 'Analyzing…' : 'Analyze locally'}</button></form><button type="button" className="text-link" disabled={loading} onClick={() => void demo()}>Try a small public GitHub demo →</button>{error && <p role="alert">{error}</p>}</div>}
      </div>
    </section>
    <section className="landing-section"><div className="section-intro"><p className="eyebrow">THE WORKFLOW</p><h2>From imports to insight.</h2><p>A single local workflow for understanding connections and consequences.</p></div><div className="feature-grid">{features.map(([number, title, body]) => <article className="feature-card" key={number}><span className="feature-number">{number}</span><h3>{title}</h3><p>{body}</p></article>)}</div></section>
    <section className="landing-section preview-section"><div className="section-intro"><p className="eyebrow">LIVE PRODUCT PREVIEW</p><h2>See your own codebase.</h2><p>Enter an absolute path on the computer running the local backend. Results come directly from the analyzer.</p></div>
      <div className="preview-panel"><form onSubmit={(event) => void preview(event)} className="preview-form"><label htmlFor="preview-path">Local repository path</label><div><input id="preview-path" value={path} onChange={(event) => setPath(event.target.value)} placeholder="D:\\my-project" /><button className="button button-primary" disabled={loading}>{loading ? 'Analyzing…' : 'Preview graph'}</button></div></form>
        {error && <p role="alert" className="alert-error">{error}</p>}{loading && <p role="status">Scanning and analyzing repository…</p>}
        {!report && !loading && !error && <div className="preview-empty"><span className="preview-glyph" aria-hidden="true">⌁</span><strong>Your dependency map starts here</strong><p>The preview stays empty until you analyze a real repository.</p></div>}
        {report && <div className="preview-result"><div className="preview-stats"><span><strong>{report.files.length}</strong> source files</span><span><strong>{report.edges.length}</strong> graph edges</span><span><strong>{report.cycles.length}</strong> cycles</span></div><p className="preview-path">{github ? `${github.owner}/${github.repo} @ ${github.commit.slice(0, 12)}` : report.root}</p><div className="landing-graph-preview"><Suspense fallback={<p role="status">Loading graph…</p>}><GraphCanvas report={report} onSelect={() => onOpenStudio(report.root, report, github)} /></Suspense></div><button className="button button-secondary" onClick={() => onOpenStudio(report.root, report, github)}>Explore this graph in Studio →</button></div>}
      </div></section>
    <section className="landing-section architecture-section"><div className="section-intro"><p className="eyebrow">ARCHITECTURE</p><h2>One engine. Several ways in.</h2></div><div className="architecture-flow"><div><strong>JS / TS repository</strong><span>Local files</span></div><b>→</b><div><strong>Python core</strong><span>Parse · resolve · graph</span></div><b>→</b><div><strong>Studio · SDK · CLI</strong><span>Explore and automate</span></div></div><p className="architecture-note">Optional ML indexing and cited answers build on the same local analysis. Remote AI requires explicit configuration and source-sharing consent.</p></section>
    <section className="landing-section benchmark-section"><div className="section-intro"><p className="eyebrow">MEASURED, NOT ESTIMATED</p><h2>Retrieval on a labeled fixture.</h2><p>One local Windows run · 12 JS/TS files · 14 manually labeled queries · cached code embedding model.</p></div><div className="benchmark-grid"><div><span>Hybrid Recall@1</span><strong>0.9167</strong></div><div><span>Hybrid MRR</span><strong>1.0000</strong></div><div><span>Hybrid median retrieval</span><strong>28.954 ms</strong></div><div><span>GraphRAG median retrieval</span><strong>37.769 ms</strong></div></div><p className="benchmark-note">Small, simple fixture; results do not predict performance on unfamiliar repositories. GraphRAG did not improve retrieval on this fixture and added latency. <a href="https://github.com/tarungupta6002-ctrl/ImportTrail/blob/main/docs/evaluation-milestone7.md" target="_blank" rel="noreferrer">Read method and limitations ↗</a></p></section>
    <section className="landing-section examples-section"><div className="section-intro"><p className="eyebrow">BUILT FOR DEVELOPERS</p><h2>Use it your way.</h2></div><div className="example-grid"><article><p>PYTHON SDK</p><pre><code>{'from importtrail import analyze_repository\n\nreport = analyze_repository("D:/my-project")\nprint(report.to_dict()["dependencies"])'}</code></pre></article><article><p>LOCAL CLI</p><pre><code>{'importtrail-cli analyze D:/my-project --json\nimporttrail-cli cycles D:/my-project\nimporttrail-cli impact D:/my-project src/main.ts'}</code></pre></article></div><button className="text-link" onClick={() => onNavigate('docs')}>View setup and API documentation →</button></section>
  </main>;
}
