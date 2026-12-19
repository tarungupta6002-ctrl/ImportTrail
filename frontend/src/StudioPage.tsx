/** Repository workspace backed by the existing analysis, impact, and RAG APIs. */
import { useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { analyzeImpact, analyzeRepository } from './api/client';
import type { AnalysisResponse, ImpactResponse } from './api/types';
import { DetailsPanel } from './components/DetailsPanel';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { GraphCanvas } from './components/GraphCanvas';
import { ImpactPanel } from './components/ImpactPanel';
import { CodebaseChat } from './components/CodebaseChat';

export function StudioPage({ initialPath = '', initialReport = null, onReportChange }: {
  initialPath?: string; initialReport?: AnalysisResponse | null;
  onReportChange?: (ready: boolean) => void;
}) {
  const [path, setPath] = useState(initialPath);
  const [report, setReport] = useState<AnalysisResponse | null>(initialReport);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [impact, setImpact] = useState<ImpactResponse | null>(null);
  const [impactLoading, setImpactLoading] = useState(false);
  const [impactError, setImpactError] = useState<string | null>(null);
  const [explorerOpen, setExplorerOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const impactRequestId = useRef(0);

  function selectNode(id: string) {
    impactRequestId.current += 1;
    setSelectedId(id);
    setInspectorOpen(true);
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
  }

  async function runImpact() {
    if (!report || !selectedId || !report.files.some((file) => file.path === selectedId)) return;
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
    if (!path.trim()) {
      setError('Enter an absolute repository path.');
      return;
    }
    setLoading(true);
    setError(null);
    setReport(null);
    onReportChange?.(false);
    setSelectedId(null);
    impactRequestId.current += 1;
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    try {
      setReport(await analyzeRepository(path.trim()));
      onReportChange?.(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Analysis failed.');
      onReportChange?.(false);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="studio-main">
        <form onSubmit={submit} className="studio-repository-bar">
          <label className="studio-path-label" htmlFor="repository-path">
            <span>Repository</span>
            <input
              id="repository-path"
              aria-label="Local repository path"
              className="input w-full font-mono"
              value={path}
              onChange={(event) => setPath(event.target.value)}
              placeholder="C:\\path\\to\\repository"
            />
          </label>
          <button className="button button-primary" type="submit" disabled={loading}>
            {loading ? 'Analyzing…' : 'Analyze repository'}
          </button>
        </form>
        {loading && <p role="status" className="panel p-5 text-sm">Scanning and analyzing repository…</p>}
        {error && <p role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
        {!loading && !error && !report && <div className="panel p-10 text-center text-slate-500">Enter an absolute local path to see its dependency graph.</div>}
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
                  onClick={() => setExplorerOpen(!explorerOpen)}>{explorerOpen ? '‹' : '›'}<span>{explorerOpen ? 'Source files' : 'Files'}</span></button>
                {explorerOpen && <div className="source-list">{report.files.map((file) =>
                  <button key={file.path} type="button" title={file.path} className={selectedId === file.path ? 'active' : ''}
                    onClick={() => selectNode(file.path)}>{file.path.split(/[\\/]/).pop()}</button>)}</div>}
              </aside>
              <div className="graph-panel"><GraphCanvas report={report} selectedId={selectedId} impact={impact} onSelect={selectNode} /></div>
              <aside className="inspector-shell" aria-label="Node inspector">
                <button type="button" className="workspace-toggle" aria-expanded={inspectorOpen}
                  onClick={() => setInspectorOpen(!inspectorOpen)}>{inspectorOpen ? '›' : '‹'}<span>{inspectorOpen ? 'Inspector' : 'Details'}</span></button>
                {inspectorOpen && <DetailsPanel
                report={report}
                selectedId={selectedId}
                onAnalyzeImpact={selectedId && report.files.some((file) => file.path === selectedId) ? runImpact : undefined}
                impactLoading={impactLoading}
              />}
              </aside>
            </section>
          }
          <div id="studio-impact"><ImpactPanel report={impact} loading={impactLoading} error={impactError} /></div>
          <div id="studio-chat"><CodebaseChat key={report.root} root={report.root}
            sourceFiles={report.files.map((file) => file.path)} onSelectFile={selectNode} /></div>
          <div id="studio-diagnostics"><DiagnosticsPanel report={report} /></div>
        </>}
    </main>
  );
}
