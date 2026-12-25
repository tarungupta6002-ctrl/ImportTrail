/** Repository issues, skipped files, and circular dependency summaries. */
import { useEffect, useState } from 'react';
import type { AnalysisResponse, DiagnosticSeverity } from '../api/types';
import { AlertIcon, ChevronDownIcon } from './Icons';

type SeverityFilter = 'all' | DiagnosticSeverity;

const SEVERITY_LABEL: Record<DiagnosticSeverity, string> = {
  error: 'Error',
  warning: 'Warning',
  info: 'Info',
};

const SEVERITY_CLASS: Record<DiagnosticSeverity, string> = {
  error: 'text-red-700',
  warning: 'text-amber-800',
  info: 'text-slate-600',
};

export function DiagnosticsPanel({
  report,
  openSignal = 0,
}: {
  report: AnalysisResponse;
  openSignal?: number;
}) {
  const [filter, setFilter] = useState<SeverityFilter>('all');
  const [expanded, setExpanded] = useState(() => window.location.hash === '#studio-diagnostics');
  const skipped = report.skipped_files ?? [];
  const typeOnlyCycles = report.type_only_cycles ?? [];
  const errors = report.diagnostics.filter((item) => item.severity === 'error').length;
  const warnings = report.diagnostics.filter((item) => (item.severity ?? 'warning') === 'warning').length;
  const infos = report.diagnostics.filter((item) => item.severity === 'info').length;
  const visible = report.diagnostics.filter((item) =>
    filter === 'all' ? true : (item.severity ?? 'warning') === filter);
  const totalIssues = report.diagnostics.length + report.cycles.length + skipped.length;

  useEffect(() => {
    if (openSignal > 0) setExpanded(true);
  }, [openSignal]);

  useEffect(() => {
    const onHash = () => {
      if (window.location.hash === '#studio-diagnostics') setExpanded(true);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  return (
    <section aria-label="Analysis findings">
      <details
        className="diagnostics-disclosure"
        open={expanded}
        onToggle={(event) => setExpanded(event.currentTarget.open)}
      >
        <summary className="diagnostics-summary">
          <span className="diagnostics-summary-title">
            <AlertIcon width={16} height={16} />
            <span>Diagnostics &amp; cycles</span>
            <span className="diag-badge diag-badge-ok">{totalIssues}</span>
          </span>
          <span className="diagnostics-summary-badges">
            {errors > 0 && <span className="diag-badge diag-badge-error">{errors} {errors === 1 ? 'error' : 'errors'}</span>}
            {warnings > 0 && <span className="diag-badge diag-badge-warning">{warnings} {warnings === 1 ? 'warning' : 'warnings'}</span>}
            {infos > 0 && <span className="diag-badge">{infos} info</span>}
            {report.cycles.length > 0 && (
              <span className="diag-badge diag-badge-cycle">
                {report.cycles.length}{report.cycles_truncated ? '+' : ''} {report.cycles.length === 1 ? 'cycle' : 'cycles'}
              </span>
            )}
            {typeOnlyCycles.length > 0 && (
              <span className="diag-badge">{typeOnlyCycles.length} type-only</span>
            )}
            {(report.partial || skipped.length > 0) && (
              <span className="diag-badge diag-badge-warning">{skipped.length} skipped</span>
            )}
            {totalIssues === 0 && typeOnlyCycles.length === 0 && <span className="diag-badge">No issues</span>}
            <ChevronDownIcon className="disclosure-chevron" width={15} height={15} />
          </span>
        </summary>
        <div className="diagnostics-body">
          {(report.partial || skipped.length > 0) && (
            <div className="panel border-amber-300 bg-amber-50 p-4 text-sm text-amber-900" role="status">
              <strong>Partial analysis:</strong> {skipped.length} source {skipped.length === 1 ? 'file was' : 'files were'} skipped.
              Results below reflect only the analyzed subset.
              {skipped.length > 0 && (
                <ul className="mt-2 space-y-1 text-xs">
                  {skipped.slice(0, 20).map((item) => (
                    <li key={item.path}>
                      <code>{item.path}</code> — {item.reason}
                      {typeof item.size_bytes === 'number' ? ` (${item.size_bytes.toLocaleString()} bytes)` : ''}
                    </li>
                  ))}
                  {skipped.length > 20 && <li>…and {skipped.length - 20} more skipped files.</li>}
                </ul>
              )}
            </div>
          )}
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="panel p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold">Diagnostics <span className="text-slate-500">({report.diagnostics.length})</span></h2>
                {report.diagnostics.length > 0 && (
                  <div className="flex flex-wrap gap-1 text-xs" role="group" aria-label="Filter diagnostics by severity">
                    {(['all', 'error', 'warning', 'info'] as const).map((level) => {
                      const count = level === 'all' ? report.diagnostics.length
                        : level === 'error' ? errors
                        : level === 'warning' ? warnings : infos;
                      return (
                        <button key={level} type="button" aria-pressed={filter === level}
                          onClick={() => setFilter(level)}
                          className={`rounded border px-2 py-0.5 ${filter === level ? 'font-semibold border-current' : 'text-slate-500 border-transparent'}`}>
                          {level === 'all' ? 'All' : SEVERITY_LABEL[level]} ({count})
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
              {visible.length === 0 && <p className="mt-3 text-sm text-slate-500">
                {report.diagnostics.length === 0 ? 'No issues reported.' : 'No diagnostics match this severity.'}
              </p>}
              <ul className="mt-3 space-y-2 text-sm">
                {visible.map((item, index) => {
                  const sev = item.severity ?? 'warning';
                  return (
                    <li key={`${item.source}-${item.line}-${item.code}-${index}`} className="detail-row flex-col items-start gap-1">
                      <div className="flex w-full flex-wrap justify-between gap-2">
                        <span className="font-medium">{item.source}:{item.line}</span>
                        <span className={`text-xs uppercase ${SEVERITY_CLASS[sev]}`}>{SEVERITY_LABEL[sev]}</span>
                      </div>
                      <span className={SEVERITY_CLASS[sev]}>{item.message}</span>
                      {item.suggestion && <span className="text-xs text-slate-500">{item.suggestion}</span>}
                    </li>
                  );
                })}
              </ul>
            </div>
            <div className="panel p-4 space-y-4">
              <div>
                <h2 className="text-base font-semibold">Circular dependencies <span className="text-slate-500">({report.cycles.length}{report.cycles_truncated ? '+' : ''})</span></h2>
                {report.cycles.length === 0 && <p className="mt-3 text-sm text-slate-500">No runtime circular dependencies found.</p>}
                <ul className="mt-3 space-y-2 text-sm">
                  {report.cycles.map((cycle, index) => (
                    <li key={index} className="detail-row break-all text-orange-800">{[...cycle, cycle[0]].join(' → ')}</li>
                  ))}
                </ul>
                {report.cycles_truncated && <p className="mt-3 text-xs text-amber-700">Showing the first 100 cycles.</p>}
              </div>
              {typeOnlyCycles.length > 0 && (
                <div className="border-t pt-3">
                  <h3 className="text-sm font-semibold">Type-only cycles <span className="text-slate-500">({typeOnlyCycles.length})</span></h3>
                  <p className="mt-1 text-xs text-slate-500">Compile-time TypeScript type relationships only (erased at runtime).</p>
                  <ul className="mt-2 space-y-2 text-sm">
                    {typeOnlyCycles.map((cycle, index) => (
                      <li key={index} className="detail-row break-all text-slate-600">{[...cycle, cycle[0]].join(' → ')}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        </div>
      </details>
    </section>
  );
}
