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
  const impactRequestId = useRef(0);

  function selectNode(id: string) {
    impactRequestId.current += 1;
    setSelectedId(id);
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
      <div className="studio-heading"><div><p className="eyebrow">IMPORTTRAIL STUDIO / WORKSPACE</p><h1>Dependency graph</h1><p>Explore JavaScript and TypeScript imports in a local repository.</p></div><span className="local-badge"><span className="signal-dot" /> LOCAL ANALYSIS</span></div>
        <form onSubmit={submit} className="panel flex flex-col gap-3 p-5 sm:flex-row sm:items-end">
          <label className="flex-1 text-sm font-medium" htmlFor="repository-path">
            Local repository path
            <input
              id="repository-path"
              className="input mt-2 w-full font-mono"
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
          <section className="summary-grid" aria-label="Analysis summary">
            <div className="stat"><strong>{report.files.length}</strong><span>source files</span></div>
            <div className="stat"><strong>{report.edges.length}</strong><span>graph edges</span></div>
            <div className="stat"><strong>{report.nodes.filter((node) => node.kind === 'external').length}</strong><span>external packages</span></div>
            <div className="stat"><strong>{report.diagnostics.length}</strong><span>diagnostics</span></div>
          </section>
          <p className="break-all font-mono text-xs text-slate-500">{report.root}</p>
          {report.nodes.length === 0 ? <div className="panel p-10 text-center text-slate-500">No supported source files were found.</div> :
            <section id="studio-graph" className="graph-workspace">
              <div className="panel graph-panel"><GraphCanvas report={report} selectedId={selectedId} impact={impact} onSelect={selectNode} /></div>
              <DetailsPanel
                report={report}
                selectedId={selectedId}
                onAnalyzeImpact={selectedId && report.files.some((file) => file.path === selectedId) ? runImpact : undefined}
                impactLoading={impactLoading}
              />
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
