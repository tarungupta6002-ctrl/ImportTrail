/** Local repository form and dependency visualization. */
import { useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { analyzeImpact, analyzeRepository } from './api/client';
import type { AnalysisResponse, ImpactResponse } from './api/types';
import { DetailsPanel } from './components/DetailsPanel';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { GraphCanvas } from './components/GraphCanvas';
import { ImpactPanel } from './components/ImpactPanel';
import { CodebaseChat } from './components/CodebaseChat';

export default function App() {
  const [path, setPath] = useState('');
  const [report, setReport] = useState<AnalysisResponse | null>(null);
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
    setSelectedId(null);
    impactRequestId.current += 1;
    setImpact(null);
    setImpactError(null);
    setImpactLoading(false);
    try {
      setReport(await analyzeRepository(path.trim()));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Analysis failed.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      <header className="border-b border-slate-200 bg-white px-5 py-5 shadow-sm">
        <div className="mx-auto max-w-7xl">
          <p className="eyebrow">ImportTrail</p>
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">Dependency graph</h1>
          <p className="mt-1 text-sm text-slate-600">Explore JavaScript and TypeScript imports in a local repository.</p>
        </div>
      </header>
      <main className="mx-auto max-w-7xl space-y-5 px-5 py-7">
        <form onSubmit={submit} className="panel flex flex-col gap-3 p-5 sm:flex-row sm:items-end">
          <label className="flex-1 text-sm font-medium" htmlFor="repository-path">
            Local repository path
            <input
              id="repository-path"
              className="mt-2 w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 font-mono text-sm outline-none focus:border-blue-600 focus:ring-2 focus:ring-blue-100"
              value={path}
              onChange={(event) => setPath(event.target.value)}
              placeholder="C:\\path\\to\\repository"
            />
          </label>
          <button className="rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:cursor-wait disabled:opacity-60" type="submit" disabled={loading}>
            {loading ? 'Analyzing…' : 'Analyze repository'}
          </button>
        </form>
        {loading && <p role="status" className="panel p-5 text-sm">Scanning and analyzing repository…</p>}
        {error && <p role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
        {!loading && !error && !report && <div className="panel p-10 text-center text-slate-500">Enter an absolute local path to see its dependency graph.</div>}
        {report && <>
          <section className="grid gap-3 sm:grid-cols-4" aria-label="Analysis summary">
            <div className="stat"><strong>{report.files.length}</strong><span>source files</span></div>
            <div className="stat"><strong>{report.edges.length}</strong><span>graph edges</span></div>
            <div className="stat"><strong>{report.nodes.filter((node) => node.kind === 'external').length}</strong><span>external packages</span></div>
            <div className="stat"><strong>{report.diagnostics.length}</strong><span>diagnostics</span></div>
          </section>
          <p className="break-all font-mono text-xs text-slate-500">{report.root}</p>
          {report.nodes.length === 0 ? <div className="panel p-10 text-center text-slate-500">No supported source files were found.</div> :
            <section className="grid min-h-[36rem] gap-4 lg:grid-cols-[minmax(0,1fr)_21rem]">
              <div className="panel overflow-hidden"><GraphCanvas report={report} onSelect={selectNode} /></div>
              <DetailsPanel
                report={report}
                selectedId={selectedId}
                onAnalyzeImpact={selectedId && report.files.some((file) => file.path === selectedId) ? runImpact : undefined}
                impactLoading={impactLoading}
              />
            </section>
          }
          {selectedId && report.files.some((file) => file.path === selectedId) &&
            <ImpactPanel report={impact} loading={impactLoading} error={impactError} />}
          <CodebaseChat key={report.root} root={report.root}
            sourceFiles={report.files.map((file) => file.path)} onSelectFile={selectNode} />
          <DiagnosticsPanel report={report} />
        </>}
      </main>
    </div>
  );
}
