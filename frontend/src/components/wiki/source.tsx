/** file:line labels and the cited-source viewer shared by wiki pages and follow-up answers. */
import { githubSource } from '../../api/client';
import type { GitHubSnapshot } from '../../api/types';
import type { WikiCitation } from '../../api/wiki';

export function shortLabel(citation: { path: string; start_line: number; end_line: number }): string {
  const name = citation.path.split('/').pop() || citation.path;
  return citation.start_line === citation.end_line
    ? `${name}:${citation.start_line}` : `${name}:${citation.start_line}-${citation.end_line}`;
}

export function SourceView({ citation, github, close }: { citation: WikiCitation; github?: GitHubSnapshot | null; close: () => void }) {
  const numbers = citation.excerpt_ranges.flatMap(([start, end]) => Array.from({ length: end - start + 1 }, (_, i) => start + i));
  let next = 0;
  return (
    <aside className="wiki-source" aria-label="Cited source">
      <header>
        <strong>{citation.path}</strong>
        <button type="button" className="button button-ghost" onClick={close}>Close</button>
      </header>
      <pre>{citation.code.split('\n').map((line, position) => {
        const gap = /^\.\.\. \(L\d+-L\d+ omitted\) \.\.\.$/.test(line);
        return <div key={position}><span>{gap ? '' : numbers[next++]}</span><code>{line}</code></div>;
      })}</pre>
      {github && <a href={githubSource(github, citation.path, citation.start_line, citation.end_line)}
        target="_blank" rel="noopener noreferrer">Open on GitHub ↗</a>}
    </aside>
  );
}
