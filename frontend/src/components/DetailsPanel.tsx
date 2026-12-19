/** Details for a selected file or external package. */
import type { AnalysisResponse, GitHubSnapshot } from '../api/types';
import { githubSource } from '../api/client';

interface Props {
  report: AnalysisResponse;
  selectedId: string | null;
  onAnalyzeImpact?: () => void;
  impactLoading?: boolean;
  github?: GitHubSnapshot | null;
}

export function DetailsPanel({ report, selectedId, onAnalyzeImpact, impactLoading = false, github }: Props) {
  if (!selectedId) return <aside className="panel p-5 text-slate-500">Select a node to inspect its dependencies.</aside>;
  const node = report.nodes.find((item) => item.id === selectedId);
  if (!node) return null;
  if (node.kind === 'external') {
    const packageName = selectedId.slice('package:'.length);
    const importers = report.dependencies.filter((item) => item.external && item.target === packageName);
    return (
      <aside className="panel p-5" aria-label="Node details">
        <p className="eyebrow">External package</p>
        <h2 className="break-all text-lg font-semibold">{packageName}</h2>
        <h3 className="section-heading">Imported by</h3>
        <ul className="space-y-2 text-sm">
          {importers.map((item, index) => (
            <li key={`${item.source}-${item.line}-${index}`} className="detail-row">
              <span>{item.source}:{item.line}</span><span className="text-slate-500">{item.specifier}</span>
            </li>
          ))}
        </ul>
      </aside>
    );
  }
  const file = report.files.find((item) => item.path === selectedId);
  if (!file) return null;
  const related = report.diagnostics.filter((item) => item.source === selectedId);
  const inbound = report.dependencies.filter((item) => !item.external && item.target === selectedId);
  return (
    <aside className="panel max-h-full overflow-auto p-5" aria-label="Node details">
      <p className="eyebrow">Source file</p>
      <h2 className="break-all text-lg font-semibold">{file.path}</h2>
      {github && <a className="github-source-link" href={githubSource(github, file.path)} target="_blank" rel="noopener noreferrer">View at analyzed commit ↗</a>}
      {onAnalyzeImpact && <button
        type="button"
        onClick={onAnalyzeImpact}
        disabled={impactLoading}
        className="mt-4 w-full rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-60"
      >{impactLoading ? 'Analyzing impact…' : 'Analyze Impact'}</button>}
      <h3 className="section-heading">Imports and re-exports ({file.imports.length})</h3>
      {file.imports.length === 0 && <p className="text-sm text-slate-500">None</p>}
      <ul className="space-y-2 text-sm">
        {file.imports.map((item, index) => (
          <li key={`${item.line}-${index}`} className="detail-row">
            <div><span className="text-slate-500">Line {item.line} · {item.kind}</span><div className="break-all font-medium">{item.specifier}</div></div>
            <span className={item.resolution === 'unresolved' || item.resolution === 'ambiguous' ? 'text-amber-700' : 'text-slate-600'}>
              {item.resolution}{item.target ? ` → ${item.target}` : ''}
            </span>
            {item.candidates.length > 1 && <span className="text-xs text-amber-700">Candidates: {item.candidates.join(', ')}</span>}
          </li>
        ))}
      </ul>
      <h3 className="section-heading">Exports ({file.exports.length})</h3>
      {file.exports.length === 0 && <p className="text-sm text-slate-500">None</p>}
      <ul className="space-y-2 text-sm">
        {file.exports.map((item, index) => (
          <li key={`${item.line}-${index}`} className="detail-row">
            Line {item.line} · {item.kind}: {item.names.join(', ') || 'unnamed'}
          </li>
        ))}
      </ul>
      <h3 className="section-heading">Imported by ({inbound.length})</h3>
      {inbound.length === 0 && <p className="text-sm text-slate-500">None</p>}
      <ul className="space-y-2 text-sm">{inbound.map((item, index) => <li key={`${item.source}-${index}`} className="detail-row">{item.source}:{item.line}</li>)}</ul>
      {related.length > 0 && <>
        <h3 className="section-heading">Diagnostics ({related.length})</h3>
        <ul className="space-y-2 text-sm">{related.map((item, index) => <li key={`${item.line}-${index}`} className="detail-row text-amber-800">Line {item.line}: {item.message}</li>)}</ul>
      </>}
    </aside>
  );
}
