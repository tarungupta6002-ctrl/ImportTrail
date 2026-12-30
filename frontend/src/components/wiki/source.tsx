/** file:line labels and the cited-source viewer shared by wiki pages and follow-up answers. */
import { githubSource } from '../../api/client';
import type { GitHubSnapshot } from '../../api/types';
import type { WikiCitation } from '../../api/wiki';
import { CodeSnippet } from '../CodeSnippet';

type Range = [number, number];
const OMITTED = /^\.\.\. \(L\d+-L\d+ omitted\) \.\.\.$/;

const spans = (ranges: Range[]) => ranges.map(([from, to]) => (from === to ? `${from}` : `${from}-${to}`)).join(', ');

export function shortLabel(citation: { path: string; start_line: number; end_line: number; excerpt_ranges?: Range[] }): string {
  const name = citation.path.split('/').pop() || citation.path;
  const ranges = citation.excerpt_ranges ?? [];
  return `${name}:${spans(ranges.length > 1 ? ranges : [[citation.start_line, citation.end_line]])}`;
}

export function mergeRanges(ranges: Range[]): Range[] {
  const merged: Range[] = [];
  for (const [from, to] of [...ranges].sort((a, b) => a[0] - b[0])) {
    const last = merged.at(-1);
    if (last && from <= last[1] + 1) last[1] = Math.max(last[1], to);
    else merged.push([from, to]);
  }
  return merged;
}

type Cited = { id: string; path: string; start_line: number; end_line: number; excerpt_ranges: Range[] };

/** One entry per cited file, carrying all the lines cited there, in file-number order. */
export function sectionSources<T extends Cited>(ids: string[], citations: T[]): T[] {
  const files = new Map<string, T>();
  for (const item of citations.filter((entry) => ids.includes(entry.id))) {
    const kept = files.get(item.path);
    const ranges = mergeRanges([...(kept?.excerpt_ranges ?? []), ...item.excerpt_ranges]);
    files.set(item.path, { ...(kept ?? item), start_line: ranges[0][0], end_line: ranges.at(-1)![1], excerpt_ranges: ranges });
  }
  return [...files.values()];
}

/** Numbers for cited files, in the order the text first mentions them. */
export function fileNumbers(ids: string[], citations: Cited[]): Map<string, number> {
  const numbers = new Map<string, number>();
  for (const id of ids) {
    const path = citations.find((item) => item.id === id)?.path;
    if (path && !numbers.has(path)) numbers.set(path, numbers.size + 1);
  }
  return numbers;
}

/** Every excerpt we hold of one file, stitched in line order so cited lines are seen in context. */
export function fileExcerpt(path: string, excerpts: WikiCitation[]): { code: string; ranges: Range[] } {
  const lines = new Map<number, string>();
  for (const item of excerpts.filter((entry) => entry.path === path)) {
    const numbers = item.excerpt_ranges.flatMap(([from, to]) => Array.from({ length: to - from + 1 }, (_, i) => from + i));
    item.code.split('\n').filter((line) => !OMITTED.test(line)).forEach((line, position) => {
      if (position < numbers.length) lines.set(numbers[position], line);
    });
  }
  const ranges = mergeRanges([...lines.keys()].map((number) => [number, number]));
  const code = ranges.map(([from, to], position) => [
    ...(position ? [`... (L${ranges[position - 1][1] + 1}-L${from - 1} omitted) ...`] : []),
    ...Array.from({ length: to - from + 1 }, (_, i) => lines.get(from + i)!),
  ].join('\n')).join('\n');
  return { code, ranges };
}

export function SourceView({ citation, excerpts, github, close }: {
  citation: WikiCitation; excerpts: WikiCitation[]; github?: GitHubSnapshot | null; close: () => void;
}) {
  const shown = fileExcerpt(citation.path, [...excerpts, citation]);
  const cited = citation.excerpt_ranges.flatMap(([from, to]) => Array.from({ length: to - from + 1 }, (_, i) => from + i));
  return (
    <aside className="wiki-source" aria-label="Cited source">
      <header>
        <strong>{citation.path}</strong>
        <button type="button" className="button button-ghost" onClick={close}>Close</button>
      </header>
      <p className="wiki-note">Highlighted: cited lines {spans(citation.excerpt_ranges)}.</p>
      <CodeSnippet key={`${citation.path}:${cited[0]}`} code={shown.code} startLine={shown.ranges[0]?.[0] ?? citation.start_line}
        excerptRanges={shown.ranges} highlightLines={cited} focusLine={cited[0]} />
      {github && <a href={githubSource(github, citation.path, citation.start_line, citation.end_line)}
        target="_blank" rel="noopener noreferrer">Open on GitHub ↗</a>}
    </aside>
  );
}
