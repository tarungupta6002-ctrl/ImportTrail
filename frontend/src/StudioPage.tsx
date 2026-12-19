/** Repository workspace backed by the existing analysis, impact, and RAG APIs. */
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { analyzeImpact, analyzeRepository, importGitHub, refreshGitHub } from './api/client';
import type { AnalysisResponse, GitHubSnapshot, ImpactResponse } from './api/types';
import { DetailsPanel } from './components/DetailsPanel';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { GraphCanvas } from './components/GraphCanvas';
import { ImpactPanel } from './components/ImpactPanel';

const CodebaseChat = lazy(() => import('./components/CodebaseChat').then((module) => ({ default: module.CodebaseChat })));
const MLDashboard = lazy(() => import('./components/ml/MLDashboard').then((module) => ({ default: module.MLDashboard })));

export function StudioPage({ initialPath = '', initialReport = null, initialGitHub = null, onReportChange,
  onWorkspaceChange, serverMode = 'local', onRetryHealth }: {
  initialPath?: string; initialReport?: AnalysisResponse | null;
  initialGitHub?: GitHubSnapshot | null;
  onReportChange?: (ready: boolean) => void;
  onWorkspaceChange?: (state: { path: string; report: AnalysisResponse | null; github: GitHubSnapshot | null }) => void;
  serverMode?: 'loading' | 'local' | 'hosted' | 'unavailable';
  onRetryHealth?: () => void;
}) {
  const hosted = serverMode === 'hosted';
  const [path, setPath] = useState(initialPath);
  const [mode, setMode] = useState<'local' | 'github'>(hosted || initialGitHub ? 'github' : 'local');
  const [githubUrl, setGithubUrl] = useState(initialGitHub ? `https://github.com/${initialGitHub.owner}/${initialGitHub.repo}` : '');
  const [githubRef, setGithubRef] = useState(initialGitHub?.requested_ref ?? '');
  const [github, setGithub] = useState<GitHubSnapshot | null>(initialGitHub);
  const [report, setReport] = useState<AnalysisResponse | null>(initialReport);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [impact, setImpact] = useState<ImpactResponse | null>(null);
  const [impactLoading, setImpactLoading] = useState(false);
  const [impactError, setImpactError] = useState<string | null>(null);
  const [explorerOpen, setExplorerOpen] = useState(() => window.innerWidth > 900);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const impactRequestId = useRef(0);

  useEffect(() => {
    if (hosted && mode === 'local') {
      setMode('github');
      setReport(null);
      setSelectedId(null);
      setImpact(null);
      onReportChange?.(false);
    }
  }, [hosted, mode, onReportChange]);

  useEffect(() => {
    let wasNarrow = window.innerWidth <= 900;
    const onResize = () => {
      const narrow = window.innerWidth <= 900;
      if (narrow && !wasNarrow) setExplorerOpen(false);
      wasNarrow = narrow;
    };
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('orientationchange', onResize);
    };
  }, []);

  const clearSelection = useCallback(() => {
    impactRequestId.current += 1;
    setSelectedId(null);
    setInspectorOpen(false);
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA'
        || target.tagName === 'SELECT' || target.isContentEditable)) {
        return;
      }
      if (selectedId || impact) clearSelection();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [clearSelection, selectedId, impact]);

  function selectNode(id: string) {
    impactRequestId.current += 1;
    setSelectedId(id);
    setInspectorOpen(true);
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
  }

  async function runImpact() {
    if (loading || !report || !selectedId || !report.files.some((file) => file.path === selectedId)) return;
    const requestId = ++impactRequestId.current;
    setImpactLoading(true);
    setImpactError(null);
    setImpact(null);
    try {
      const result = await analyzeImpact(report.root, selectedId);
      if (requestId === impactRequestId.current) setImpact(result);
    } catch (cause) {
      if (requestId === impactRequestId.current) {
        setImpactError(cause instanceof Error ? cause.message : 'Impact analysis failed.');
      }
    } finally {
      if (requestId === impactRequestId.current) setImpactLoading(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!(mode === 'github' ? githubUrl.trim() : path.trim())) {
      setError(mode === 'github' ? 'Enter a public GitHub repository URL.' : 'Enter an absolute repository path.');
      return;
    }
    setLoading(true);
    setError(null);
    setReport(null);
    onReportChange?.(false);
    onWorkspaceChange?.({ path, report: null, github: null });
    setSelectedId(null);
    impactRequestId.current += 1;
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    try {
      const snapshot = mode === 'github' ? await importGitHub(githubUrl.trim(), githubRef.trim()) : null;
      const target = snapshot?.repository_id ?? path.trim();
      const nextReport = await analyzeRepository(target);
      setGithub(snapshot);
      setReport(nextReport);
      onReportChange?.(true);
      onWorkspaceChange?.({ path: target, report: nextReport, github: snapshot });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Analysis failed.');
      onReportChange?.(false);
    } finally {
      setLoading(false);
    }
  }

  async function refresh() {
    if (!github) return;
    setLoading(true);
    setError(null);
    impactRequestId.current += 1;
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    try {
      const snapshot = await refreshGitHub(github.repository_id);
      const nextReport = await analyzeRepository(snapshot.repository_id);
      setGithub(snapshot);
      setReport(nextReport);
      setSelectedId(null);
      onWorkspaceChange?.({ path: snapshot.repository_id, report: nextReport, github: snapshot });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'GitHub refresh failed.');
    } finally { setLoading(false); }
  }

  function switchMode(next: 'local' | 'github') {
    if (hosted && next === 'local') return;
    if (loading || next === mode) return;
    const nextPath = next === 'local' && path.startsWith('gh:') ? '' : path;
    if (nextPath !== path) setPath(nextPath);
    setMode(next); setReport(null); setSelectedId(null); setImpact(null); setError(null);
    onReportChange?.(false);
    onWorkspaceChange?.({ path: nextPath, report: null, github: null });
  }

  return (
    <main className="studio-main">
        {serverMode === 'unavailable' ? (
          <div className="panel p-6 text-sm" role="alert">
            <p>Backend unavailable. Start the ImportTrail server and retry.</p>
            {onRetryHealth && <button type="button" className="button button-secondary mt-3" onClick={onRetryHealth}>Retry connection</button>}
          </div>
        ) : <>
        {!hosted && <div className="repository-modes" role="group" aria-label="Repository source">
          <button type="button" aria-pressed={mode === 'local'} disabled={loading} onClick={() => switchMode('local')}>Local repository</button>
          <button type="button" aria-pressed={mode === 'github'} disabled={loading} onClick={() => switchMode('github')}>GitHub repository</button>
        </div>}
        <form onSubmit={submit} className="studio-repository-bar">
          {mode === 'local' ? <label className="studio-path-label" htmlFor="repository-path">
            <span>Repository</span>
            <input
              id="repository-path"
              aria-label="Local repository path"
              className="input w-full font-mono"
              value={path}
              onChange={(event) => setPath(event.target.value)}
              placeholder="C:\path\to\repository"
            />
          </label> : <>
            <label className="studio-path-label" htmlFor="github-url"><span>GitHub URL</span>
              <input id="github-url" aria-label="Public GitHub repository URL" className="input w-full font-mono"
                value={githubUrl} onChange={(event) => setGithubUrl(event.target.value)}
                placeholder="https://github.com/owner/repo" /></label>
            <label className="studio-ref-label" htmlFor="github-ref">Branch or commit
              <input id="github-ref" className="input font-mono" value={githubRef}
                onChange={(event) => setGithubRef(event.target.value)} placeholder="default" /></label>
          </>}
          <button className="button button-primary" type="submit" disabled={loading}>
            {loading ? 'Analyzing…' : 'Analyze repository'}
          </button>
        </form>
        {report && github && mode === 'github' && <div className="github-provenance">
          <a href={github.source_url} target="_blank" rel="noopener noreferrer">{github.owner}/{github.repo} @ {github.commit.slice(0, 12)}</a>
          <button type="button" onClick={() => void refresh()} disabled={loading}>Refresh branch</button>
        </div>}
        {loading && <p role="status" className="panel p-5 text-sm">Scanning and analyzing repository…</p>}
        {error && <p role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
        {!loading && !error && !report && <div className="panel p-10 text-center text-slate-500">{hosted || mode === 'github' ? 'Enter a public GitHub repository URL to see its dependency graph.' : 'Enter an absolute local path to see its dependency graph.'}</div>}
        {report && <>
          <div className="studio-metrics" aria-label="Analysis summary">
            <span><strong>{report.files.length}</strong> files</span><span><strong>{report.edges.length}</strong> connections</span>
            <span><strong>{report.nodes.filter((node) => node.kind === 'external').length}</strong> packages</span>
            <a href="#studio-diagnostics"><strong>{report.diagnostics.length}</strong> diagnostics</a>
          </div>
          {report.nodes.length === 0 ? <div className="panel p-10 text-center text-slate-500">No supported source files were found.</div> :
            <section id="studio-graph" className={`graph-workspace${explorerOpen ? ' explorer-open' : ''}${inspectorOpen ? ' inspector-open' : ''}`}>
              <aside className="source-explorer" aria-label="Source-file explorer">
                <button type="button" className="workspace-toggle" aria-expanded={explorerOpen}
                  aria-label={explorerOpen ? 'Collapse Source files' : 'Expand Files panel'}
                  title={explorerOpen ? 'Collapse source files' : 'Expand source files'}
                  onClick={() => setExplorerOpen(!explorerOpen)}>
                  <span aria-hidden="true">{explorerOpen ? '‹' : '›'}</span>
                  {explorerOpen && <span>Source files</span>}
                </button>
                {explorerOpen && <div className="source-list">{report.files.map((file) =>
                  <button key={file.path} type="button" title={file.path} className={selectedId === file.path ? 'active' : ''}
                    onClick={() => selectNode(file.path)}>{file.path.split(/[\\/]/).pop()}</button>)}</div>}
              </aside>
              <div className="graph-panel"><GraphCanvas report={report} selectedId={selectedId} impact={impact} onSelect={selectNode} onClearSelection={clearSelection} /></div>
              <aside className="inspector-shell" aria-label="Node inspector">
                <button type="button" className="workspace-toggle" aria-expanded={inspectorOpen}
                  aria-label={inspectorOpen ? 'Collapse Inspector' : 'Expand Inspector'}
                  title={inspectorOpen ? 'Collapse inspector' : 'Expand inspector'}
                  onClick={() => setInspectorOpen(!inspectorOpen)}>
                  <span aria-hidden="true">{inspectorOpen ? '›' : '‹'}</span>
                  {inspectorOpen && <span>Inspector</span>}
                </button>
                {inspectorOpen && <DetailsPanel
                report={report}
                github={github}
                selectedId={selectedId}
                onAnalyzeImpact={selectedId && report.files.some((file) => file.path === selectedId) ? runImpact : undefined}
                impactLoading={impactLoading}
              />}
              </aside>
            </section>
          }
          <div id="studio-impact"><ImpactPanel report={impact} loading={impactLoading} error={impactError} /></div>
          <div id="studio-ml"><Suspense fallback={<p role="status" className="panel p-4 text-sm">Loading ML insights…</p>}><MLDashboard key={report.root} root={report.root} github={github}
            onSelectFile={selectNode} /></Suspense></div>
          <div id="studio-chat"><Suspense fallback={<p role="status" className="panel p-4 text-sm">Loading codebase chat…</p>}><CodebaseChat key={report.root} root={report.root} github={github}
            sourceFiles={report.files.map((file) => file.path)} onSelectFile={selectNode} /></Suspense></div>
          <div id="studio-diagnostics"><DiagnosticsPanel report={report} /></div>
        </>}
        </>}
    </main>
  );
}
