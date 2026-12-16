/** Repository issues and circular dependency summaries. */
import type { AnalysisResponse } from '../api/types';

export function DiagnosticsPanel({ report }: { report: AnalysisResponse }) {
  return (
    <section className="grid gap-4 lg:grid-cols-2" aria-label="Analysis findings">
      <div className="panel p-5">
        <h2 className="text-base font-semibold">Diagnostics <span className="text-slate-500">({report.diagnostics.length})</span></h2>
        {report.diagnostics.length === 0 && <p className="mt-3 text-sm text-slate-500">No issues reported.</p>}
        <ul className="mt-3 space-y-2 text-sm">
          {report.diagnostics.map((item, index) => (
            <li key={`${item.source}-${item.line}-${index}`} className="detail-row">
              <span className="font-medium">{item.source}:{item.line}</span>
              <span className="text-amber-800">{item.message}</span>
            </li>
          ))}
        </ul>
      </div>
      <div className="panel p-5">
        <h2 className="text-base font-semibold">Circular dependencies <span className="text-slate-500">({report.cycles.length}{report.cycles_truncated ? '+' : ''})</span></h2>
        {report.cycles.length === 0 && <p className="mt-3 text-sm text-slate-500">No cycles found among local files.</p>}
        <ul className="mt-3 space-y-2 text-sm">
          {report.cycles.map((cycle, index) => (
            <li key={index} className="detail-row break-all text-orange-800">{[...cycle, cycle[0]].join(' → ')}</li>
          ))}
        </ul>
        {report.cycles_truncated && <p className="mt-3 text-xs text-amber-700">Showing the first 100 cycles.</p>}
      </div>
    </section>
  );
}
