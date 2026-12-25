/** Summarize potential static dependents and their shortest chains. */
import type { ImpactResponse } from '../api/types';
import { SearchSkeleton } from './Skeletons';

interface Props {
  report: ImpactResponse | null;
  loading: boolean;
  error: string | null;
}

export function ImpactPanel({ report, loading, error }: Props) {
  return (
    <section className="panel p-4" aria-label="Change impact">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-lg font-semibold">Change impact</h2>
        <p className="text-xs text-slate-500">Potential static impact based on imports. Runtime behavior may differ.</p>
      </div>
      {loading && <div className="mt-3"><SearchSkeleton count={1} label="Finding dependent files…" /></div>}
      {error && <p role="alert" className="studio-error-banner mt-3">{error}</p>}
      {!report && !loading && !error && <p className="mt-3 text-sm text-slate-500">Select a source file in the graph, then choose Analyze Impact.</p>}
      {report && <div className="fade-in-panel">
        <p className="mt-3 break-all font-mono text-xs font-semibold">Changed file: {report.changed_file}</p>
        <div className="impact-stat-grid">
          <div className="impact-stat"><strong>{report.direct_count}</strong>direct</div>
          <div className="impact-stat"><strong>{report.indirect_count}</strong>indirect</div>
          <div className="impact-stat"><strong>{report.total_count}</strong>total</div>
        </div>
        {report.total_count === 0 ? <p className="mt-3 text-sm text-slate-500">No dependent source files found.</p> :
          <ol className="mt-3 space-y-2">
            {report.affected_files.map((item) => <li key={item.path} className="detail-row text-sm">
              <div className="flex items-center justify-between gap-3"><strong className="break-all">{item.path}</strong><span className="shrink-0 text-slate-500">{item.distance === 1 ? 'Direct' : 'Indirect'}</span></div>
              <p className="break-all font-mono text-xs text-slate-600">{item.chain.join(' → ')}</p>
            </li>)}
          </ol>}
      </div>}
    </section>
  );
}
