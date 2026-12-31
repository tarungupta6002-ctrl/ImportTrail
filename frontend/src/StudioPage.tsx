/** Repository workspace backed by the existing analysis, impact, and RAG APIs. */
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { analyzeImpact, analyzeRepository, importGitHub, lexicalIndex, lexicalStatus, refreshGitHub } from './api/client';
import type { AnalysisResponse, GitHubSnapshot, ImpactResponse, LexicalStatus } from './api/types';
import type { SharedBrowserSemanticState } from './components/ml/MLDashboard';
import { DetailsPanel } from './components/DetailsPanel';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { GraphCanvas } from './components/GraphCanvas';
import { ChevronLeftIcon, ChevronRightIcon, GraphIcon } from './components/Icons';
import { ImpactPanel } from './components/ImpactPanel';
import { PanelSkeleton } from './components/Skeletons';
import { SourceTree } from './components/SourceTree';

const DEMO_REPOSITORY = 'https://github.com/ai/nanoid';
const EXAMPLE_REPOSITORIES = [
  { label: 'sindresorhus/js-types', url: 'https://github.com/sindresorhus/js-types' },
  { label: 'pmndrs/zustand', url: 'https://github.com/pmndrs/zustand' },
  { label: 'fastify/demo', url: 'https://github.com/fastify/demo' },
];

const CodebaseChat = lazy(() => import('./components/CodebaseChat').then((module) => ({ default: module.CodebaseChat })));
const WikiPanel = lazy(() => import('./components/WikiPanel').then((module) => ({ default: module.WikiPanel })));
const MLDashboard = lazy(() => import('./components/ml/MLDashboard').then((module) => ({ default: module.MLDashboard })));

export function StudioPage({ initialPath = '', initialReport = null, initialGitHub = null,
  initialSelectedId = null, initialImpact = null, onReportChange,
  onWorkspaceChange, onResetWorkspace, serverMode = 'local', onRetryHealth,
  diagnosticsOpenSignal = 0, chatOpenSignal = 0 }: {
  initialPath?: string; initialReport?: AnalysisResponse | null;
  initialGitHub?: GitHubSnapshot | null;
  initialSelectedId?: string | null;
  initialImpact?: ImpactResponse | null;
  onReportChange?: (ready: boolean) => void;
  onWorkspaceChange?: (state: {
    path: string; report: AnalysisResponse | null; github: GitHubSnapshot | null;
    selectedId: string | null; impact: ImpactResponse | null;
  }) => void;
  onResetWorkspace?: () => void;
  serverMode?: 'loading' | 'local' | 'hosted' | 'unavailable';
  onRetryHealth?: () => void;
  diagnosticsOpenSignal?: number;
  chatOpenSignal?: number;
}) {
  const hosted = serverMode === 'hosted';
  const [path, setPath] = useState(initialPath);
  const [mode, setMode] = useState<'local' | 'github'>(hosted || initialGitHub ? 'github' : 'local');
  const [githubUrl, setGithubUrl] = useState(initialGitHub ? `https://github.com/${initialGitHub.owner}/${initialGitHub.repo}` : '');
  const [githubRef, setGithubRef] = useState(initialGitHub?.requested_ref ?? '');
  const [github, setGithub] = useState<GitHubSnapshot | null>(initialGitHub);
  const [report, setReport] = useState<AnalysisResponse | null>(initialReport);
  const [selectedId, setSelectedId] = useState<string | null>(initialSelectedId);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [impact, setImpact] = useState<ImpactResponse | null>(initialImpact);
  const [impactLoading, setImpactLoading] = useState(false);
  const [impactError, setImpactError] = useState<string | null>(null);
  const [explorerOpen, setExplorerOpen] = useState(() => window.innerWidth > 900);
  const [inspectorOpen, setInspectorOpen] = useState(() => Boolean(initialSelectedId));
  const [localDiagSignal, setLocalDiagSignal] = useState(0);
  const combinedDiagSignal = diagnosticsOpenSignal + localDiagSignal;
  const [lexicalState, setLexicalState] = useState<{
    root: string | null; status: LexicalStatus | null; busy: boolean; version: number;
  }>({ root: null, status: null, busy: false, version: 0 });
  const [browserSemantic, setBrowserSemantic] = useState<SharedBrowserSemanticState | null>(null);
  const impactRequestId = useRef(0);
  const analysisRequestId = useRef(0);
  const lexicalRequestId = useRef(0);
  const lexicalBusyRef = useRef(false);
  const activeReportRoot = report?.root ?? null;
  const activeLexicalStatus = activeReportRoot && lexicalState.root === activeReportRoot ? lexicalState.status : null;
  const activeLexicalBusy = Boolean(activeReportRoot && lexicalState.root === activeReportRoot && lexicalState.busy);
  const activeLexicalVersion = activeReportRoot && lexicalState.root === activeReportRoot ? lexicalState.version : 0;
  const activeBrowserSemantic = activeReportRoot && browserSemantic?.root === activeReportRoot
    ? browserSemantic : null;
  const handleBrowserSemanticChange = useCallback((next: SharedBrowserSemanticState) => {
    setBrowserSemantic(next);
  }, []);

  function friendlySnapshotError(cause: unknown, fallback: string): string {
    const message = cause instanceof Error ? cause.message : fallback;
    if (/unknown or expired repository snapshot|unknown repository snapshot/i.test(message)) {
      return 'This GitHub snapshot has expired or is no longer available on the server. Import the repository again to continue.';
    }
    return message;
  }

  useEffect(() => {
    if (hosted && mode === 'local') {
      analysisRequestId.current += 1;
      impactRequestId.current += 1;
      setMode('github');
      setReport(null);
      setGithub(null);
      setSelectedId(null);
      setImpact(null);
      setInspectorOpen(false);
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

  useEffect(() => {
    const requestId = ++lexicalRequestId.current;
    lexicalBusyRef.current = false;
    if (!activeReportRoot) {
      setLexicalState({ root: null, status: null, busy: false, version: 0 });
      return;
    }
    setLexicalState({ root: activeReportRoot, status: null, busy: false, version: 0 });
    if (typeof lexicalStatus !== 'function') return;
    let active = true;
    void lexicalStatus(activeReportRoot).then((nextStatus) => {
      if (active && requestId === lexicalRequestId.current) {
        setLexicalState((prev) => (prev.root === activeReportRoot
          ? { ...prev, status: nextStatus } : prev));
      }
    }).catch(() => {
      // Panels remain usable (e.g., anomalies/local ML) if lexical status fails transiently.
    });
    return () => { active = false; };
  }, [activeReportRoot]);

  const runSharedLexicalIndex = useCallback(async (targetRoot: string): Promise<LexicalStatus> => {
    if (activeReportRoot !== targetRoot) {
      throw new Error('Repository changed before indexing started.');
    }
    if (lexicalBusyRef.current) {
      throw new Error('Keyword indexing is already in progress for this repository.');
    }
    lexicalBusyRef.current = true;
    const requestId = ++lexicalRequestId.current;
    setLexicalState((prev) => ({
      root: targetRoot,
      status: prev.root === targetRoot ? prev.status : null,
      busy: true,
      version: prev.root === targetRoot ? prev.version : 0,
    }));
    try {
      const next = await lexicalIndex(targetRoot);
      if (requestId === lexicalRequestId.current) {
        lexicalBusyRef.current = false;
        setLexicalState((prev) => (prev.root === targetRoot
          ? { root: targetRoot, status: next, busy: false, version: prev.version + 1 } : prev));
      }
      return next;
    } catch (cause) {
      if (requestId === lexicalRequestId.current) {
        try {
          if (typeof lexicalStatus === 'function') {
            const current = await lexicalStatus(targetRoot);
            if (requestId === lexicalRequestId.current) {
              lexicalBusyRef.current = false;
              setLexicalState((prev) => (prev.root === targetRoot
                ? { ...prev, status: current, busy: false } : prev));
            }
          } else {
            lexicalBusyRef.current = false;
            setLexicalState((prev) => (prev.root === targetRoot ? { ...prev, busy: false } : prev));
          }
        } catch {
          if (requestId === lexicalRequestId.current) {
            lexicalBusyRef.current = false;
            setLexicalState((prev) => (prev.root === targetRoot ? { ...prev, busy: false } : prev));
          }
        }
      }
      throw cause;
    }
  }, [activeReportRoot]);

  const updateSharedLexicalStatus = useCallback((targetRoot: string, next: LexicalStatus | null) => {
    setLexicalState((prev) => (prev.root === targetRoot ? { ...prev, status: next } : prev));
  }, []);

  const clearSelection = useCallback(() => {
    impactRequestId.current += 1;
    setSelectedId(null);
    setInspectorOpen(false);
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    onWorkspaceChange?.({ path, report, github, selectedId: null, impact: null });
  }, [github, onWorkspaceChange, path, report]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return;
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
    onWorkspaceChange?.({ path, report, github, selectedId: id, impact: null });
  }

  async function runImpact() {
    if (loading || !report || !selectedId || !report.files.some((file) => file.path === selectedId)) return;
    const requestId = ++impactRequestId.current;
    setImpactLoading(true);
    setImpactError(null);
    setImpact(null);
    try {
      const result = await analyzeImpact(report.root, selectedId);
      if (requestId === impactRequestId.current) {
        setImpact(result);
        onWorkspaceChange?.({ path, report, github, selectedId, impact: result });
      }
    } catch (cause) {
      if (requestId === impactRequestId.current) {
        setImpactError(friendlySnapshotError(cause, 'Impact analysis failed.'));
      }
    } finally {
      if (requestId === impactRequestId.current) setImpactLoading(false);
    }
  }

  async function runAnalysis(targetMode: 'local' | 'github', targetUrl: string, targetRef: string) {
    if (!targetUrl.trim()) {
      setError(targetMode === 'github' ? 'Enter a public GitHub repository URL.' : 'Enter an absolute repository path.');
      return;
    }
    const requestId = ++analysisRequestId.current;
    setLoading(true);
    setError(null);
    setReport(null);
    setGithub(null);
    setInspectorOpen(false);
    onReportChange?.(false);
    onWorkspaceChange?.({ path: targetMode === 'local' ? targetUrl : path, report: null, github: null, selectedId: null, impact: null });
    setSelectedId(null);
    impactRequestId.current += 1;
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    try {
      const snapshot = targetMode === 'github' ? await importGitHub(targetUrl.trim(), targetRef.trim()) : null;
      if (requestId !== analysisRequestId.current) return;
      const target = snapshot?.repository_id ?? targetUrl.trim();
      const nextReport = await analyzeRepository(target);
      if (requestId !== analysisRequestId.current) return;
      setGithub(snapshot);
      setReport(nextReport);
      onReportChange?.(true);
      onWorkspaceChange?.({ path: target, report: nextReport, github: snapshot, selectedId: null, impact: null });
    } catch (cause) {
      if (requestId !== analysisRequestId.current) return;
      setError(friendlySnapshotError(cause, 'Analysis failed.'));
      onReportChange?.(false);
    } finally {
      if (requestId === analysisRequestId.current) setLoading(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    await runAnalysis(mode, mode === 'github' ? githubUrl : path, githubRef);
  }

  function tryExampleRepo(url: string) {
    if (loading) return;
    setMode('github');
    setGithubUrl(url);
    setGithubRef('');
    void runAnalysis('github', url, '');
  }

  async function refresh() {
    if (!github) return;
    const requestId = ++analysisRequestId.current;
    setLoading(true);
    setError(null);
    impactRequestId.current += 1;
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    try {
      const snapshot = await refreshGitHub(github.repository_id);
      if (requestId !== analysisRequestId.current) return;
      const nextReport = await analyzeRepository(snapshot.repository_id);
      if (requestId !== analysisRequestId.current) return;
      setGithub(snapshot);
      setReport(nextReport);
      setSelectedId(null);
      setInspectorOpen(false);
      onWorkspaceChange?.({
        path: snapshot.repository_id, report: nextReport, github: snapshot,
        selectedId: null, impact: null,
      });
    } catch (cause) {
      if (requestId !== analysisRequestId.current) return;
      const message = friendlySnapshotError(cause, 'GitHub refresh failed.');
      setError(message);
      if (/expired|no longer available/i.test(message)) {
        setGithub(null);
        setReport(null);
        setSelectedId(null);
        setInspectorOpen(false);
        onReportChange?.(false);
        onWorkspaceChange?.({ path: '', report: null, github: null, selectedId: null, impact: null });
      }
    } finally {
      if (requestId === analysisRequestId.current) setLoading(false);
    }
  }

  function switchMode(next: 'local' | 'github') {
    if (hosted && next === 'local') return;
    if (loading || next === mode) return;
    analysisRequestId.current += 1;
    impactRequestId.current += 1;
    const nextPath = next === 'local' && path.startsWith('gh:') ? '' : path;
    if (nextPath !== path) setPath(nextPath);
    setMode(next); setReport(null); setGithub(null); setSelectedId(null);
    setInspectorOpen(false); setImpact(null); setImpactError(null); setError(null);
    onReportChange?.(false);
    onWorkspaceChange?.({ path: nextPath, report: null, github: null, selectedId: null, impact: null });
  }

  function handleReset() {
    analysisRequestId.current += 1;
    impactRequestId.current += 1;
    if (onResetWorkspace) {
      onResetWorkspace();
      return;
    }
    setPath('');
    setGithubUrl('');
    setGithubRef('');
    setGithub(null);
    setReport(null);
    setSelectedId(null);
    setInspectorOpen(false);
    setImpact(null);
    setImpactError(null);
    setError(null);
    onReportChange?.(false);
    onWorkspaceChange?.({ path: '', report: null, github: null, selectedId: null, impact: null });
  }

  return (
    <main className="studio-main">
        {serverMode === 'unavailable' ? (
          <div className="panel p-6 text-sm" role="alert">
            <p>Backend unavailable. Wait briefly if the hosted server is starting, or start importtrail-serve locally and retry.</p>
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
          {(report || error) && <button className="button button-secondary" type="button" disabled={loading}
            onClick={handleReset}>New analysis</button>}
        </form>
        {report && github && mode === 'github' && <div className="github-provenance">
          <a href={github.source_url} target="_blank" rel="noopener noreferrer">{github.owner}/{github.repo} @ {github.commit.slice(0, 12)}</a>
          <button type="button" onClick={() => void refresh()} disabled={loading}>Refresh branch</button>
        </div>}
        {loading && <PanelSkeleton label="Scanning and analyzing repository…" lines={4} />}
        {error && <div role="alert" className="studio-error-banner"><span>{error}</span></div>}
        {!loading && !error && !report && <div className="panel studio-empty-card">
          <GraphIcon className="studio-empty-icon" width={30} height={30} />
          <strong>Ready to map your dependencies</strong>
          <p>{hosted || mode === 'github'
            ? 'Enter a public GitHub repository URL above to generate its dependency graph, impact map, Repository Wiki, and search index.'
            : 'Enter an absolute local path above — or try a public GitHub repository below — to explore dependencies, impact, Wiki, and search.'}</p>
          <div className="studio-demo-actions">
            <button type="button" className="button button-primary" disabled={loading}
              onClick={() => tryExampleRepo(DEMO_REPOSITORY)}>
              Try Demo (ai/nanoid)
            </button>
          </div>
          <div className="studio-example-list" aria-label="Example repositories">
            <span className="studio-example-label">Or try an example:</span>
            {EXAMPLE_REPOSITORIES.map((repo) => (
              <button key={repo.url} type="button" className="studio-example-chip" disabled={loading}
                onClick={() => tryExampleRepo(repo.url)}>
                {repo.label}
              </button>
            ))}
          </div>
        </div>}
        {report && <>
          <div className="studio-metrics" aria-label="Analysis summary">
            <span><strong>{report.files.length}</strong> files</span><span><strong>{report.edges.length}</strong> connections</span>
            <span><strong>{report.nodes.filter((node) => node.kind === 'external').length}</strong> packages</span>
            <a href="#studio-diagnostics" onClick={() => setLocalDiagSignal((n) => n + 1)}>
              <strong>{report.diagnostics.length}</strong> diagnostics
            </a>
          </div>
          {report.nodes.length === 0 ? <div className="panel p-10 text-center text-slate-500">No supported source files were found.</div> :
            <section id="studio-graph" className={`graph-workspace${explorerOpen ? ' explorer-open' : ''}${inspectorOpen ? ' inspector-open' : ''}`}>
              <aside className="source-explorer" aria-label="Source-file explorer">
                <button type="button" className="workspace-toggle" aria-expanded={explorerOpen}
                  aria-label={explorerOpen ? 'Collapse Source files' : 'Expand Files panel'}
                  title={explorerOpen ? 'Collapse source files' : 'Expand source files'}
                  onClick={() => setExplorerOpen(!explorerOpen)}>
                  {explorerOpen ? <ChevronLeftIcon width={14} height={14} /> : <ChevronRightIcon width={14} height={14} />}
                  {explorerOpen && <span>Source files</span>}
                </button>
                {explorerOpen && <SourceTree files={report.files.map((file) => file.path)} selectedId={selectedId} onSelect={selectNode} />}
              </aside>
              <div className="graph-panel"><GraphCanvas report={report} selectedId={selectedId} impact={impact} onSelect={selectNode} onClearSelection={clearSelection} /></div>
              <aside className="inspector-shell" aria-label="Node inspector">
                <button type="button" className="workspace-toggle" aria-expanded={inspectorOpen}
                  aria-label={inspectorOpen ? 'Collapse Inspector' : 'Expand Inspector'}
                  title={inspectorOpen ? 'Collapse inspector' : 'Expand inspector'}
                  onClick={() => setInspectorOpen(!inspectorOpen)}>
                  {inspectorOpen ? <ChevronRightIcon width={14} height={14} /> : <ChevronLeftIcon width={14} height={14} />}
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
          <div id="studio-wiki"><Suspense fallback={null}><WikiPanel key={report.root} root={report.root} github={github}
            onRunLexicalIndex={runSharedLexicalIndex} onSelectFile={selectNode} /></Suspense></div>
          <div id="studio-impact"><ImpactPanel report={impact} loading={impactLoading} error={impactError} /></div>
          <div id="studio-ml"><Suspense fallback={<PanelSkeleton label="Loading ML insights…" lines={4} />}><MLDashboard key={report.root} root={report.root} github={github}
            serverMode={serverMode} onSelectFile={selectNode}
            sharedLexicalStatus={activeLexicalStatus}
            sharedLexicalBusy={activeLexicalBusy}
            sharedLexicalVersion={activeLexicalVersion}
            onRunLexicalIndex={runSharedLexicalIndex}
            onBrowserSemanticChange={handleBrowserSemanticChange} /></Suspense></div>
          <div id="studio-chat"><Suspense fallback={<PanelSkeleton label="Loading codebase chat…" lines={4} />}><CodebaseChat key={report.root} root={report.root} github={github}
            serverMode={serverMode} sourceFiles={report.files.map((file) => file.path)} onSelectFile={selectNode}
            sharedLexicalStatus={activeLexicalStatus}
            sharedLexicalBusy={activeLexicalBusy}
            sharedLexicalVersion={activeLexicalVersion}
            onRunLexicalIndex={runSharedLexicalIndex}
            onLexicalStatusChange={updateSharedLexicalStatus}
            browserSemantic={activeBrowserSemantic}
            chatOpenSignal={chatOpenSignal} /></Suspense></div>
          <div id="studio-diagnostics"><DiagnosticsPanel report={report} openSignal={combinedDiagSignal} /></div>
        </>}
        </>}
    </main>
  );
}
