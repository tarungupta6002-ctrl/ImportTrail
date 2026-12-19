/** Summarize potential static dependents and their shortest chains. */
import type { ImpactResponse } from '../api/types';

interface Props {
  report: ImpactResponse | null;
  loading: boolean;
  error: string | null;
}

export function ImpactPanel({ report, loading, error }: Props) {
  return (
    <section className="panel p-5" aria-label="Change impact">
      <h2 className="text-lg font-semibold">Change impact</h2>
      <p className="mt-1 text-sm text-slate-500">Potential static impact based on imports. Runtime behavior may differ.</p>
      {loading && <p role="status" className="mt-4 text-sm">Finding dependent files…</p>}
      {error && <p role="alert" className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-800">{error}</p>}
      {!report && !loading && !error && <p className="mt-4 text-sm text-slate-500">Select a source file in the graph, then choose Analyze Impact.</p>}
      {report && <>
        <p className="mt-4 break-all font-mono text-sm font-semibold">Changed file: {report.changed_file}</p>
        <div className="mt-4 grid grid-cols-3 gap-2 text-center text-sm">
          <div className="rounded-lg bg-blue-50 p-3"><strong className="block text-xl">{report.direct_count}</strong>direct</div>
          <div className="rounded-lg bg-indigo-50 p-3"><strong className="block text-xl">{report.indirect_count}</strong>indirect</div>
          <div className="rounded-lg bg-slate-100 p-3"><strong className="block text-xl">{report.total_count}</strong>total</div>
        </div>
        {report.total_count === 0 ? <p className="mt-4 text-sm text-slate-500">No dependent source files found.</p> :
          <ol className="mt-4 space-y-2">
            {report.affected_files.map((item) => <li key={item.path} className="detail-row text-sm">
              <div className="flex items-center justify-between gap-3"><strong className="break-all">{item.path}</strong><span className="shrink-0 text-slate-500">{item.distance === 1 ? 'Direct' : 'Indirect'}</span></div>
              <p className="break-all font-mono text-xs text-slate-600">{item.chain.join(' → ')}</p>
            </li>)}
          </ol>}
      </>}
    </section>
  );
}
