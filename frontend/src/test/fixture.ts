/** A test-only API response representing a two-file cycle and one package. */
import type { AnalysisResponse, ImpactResponse } from '../api/types';

export const report: AnalysisResponse = {
  root: 'C:\\sample',
  files: [
    {
      path: 'a.ts',
      imports: [
        { source: 'a.ts', line: 1, specifier: './b', kind: 'import', resolution: 'local', target: 'b.ts', candidates: ['b.ts'] },
        { source: 'a.ts', line: 2, specifier: './missing', kind: 'import', resolution: 'unresolved', target: null, candidates: [] },
        { source: 'a.ts', line: 3, specifier: 'react', kind: 'import', resolution: 'external', target: 'react', candidates: [] },
        { source: 'a.ts', line: 5, specifier: './styles.css', kind: 'import', resolution: 'asset', target: 'styles.css', candidates: [] },
      ],
      exports: [{ source: 'a.ts', line: 4, kind: 'declaration', names: ['value'], specifier: null }],
    },
    {
      path: 'b.ts',
      imports: [{ source: 'b.ts', line: 1, specifier: './a', kind: 'import', resolution: 'local', target: 'a.ts', candidates: ['a.ts'] }],
      exports: [],
    },
  ],
  dependencies: [
    { source: 'a.ts', target: 'b.ts', line: 1, specifier: './b', kind: 'import', external: false },
    { source: 'a.ts', target: 'react', line: 3, specifier: 'react', kind: 'import', external: true },
    { source: 'b.ts', target: 'a.ts', line: 1, specifier: './a', kind: 'import', external: false },
  ],
  diagnostics: [{ source: 'a.ts', line: 2, code: 'unresolved_import', message: 'Unresolved import: ./missing', specifier: './missing', candidates: [] }],
  nodes: [
    { id: 'a.ts', label: 'a.ts', kind: 'file' },
    { id: 'b.ts', label: 'b.ts', kind: 'file' },
    { id: 'package:react', label: 'react', kind: 'external' },
  ],
  edges: [
    { source: 'a.ts', target: 'b.ts', occurrences: [{ source: 'a.ts', target: 'b.ts', line: 1, specifier: './b', kind: 'import', external: false }] },
    { source: 'a.ts', target: 'package:react', occurrences: [{ source: 'a.ts', target: 'react', line: 3, specifier: 'react', kind: 'import', external: true }] },
    { source: 'b.ts', target: 'a.ts', occurrences: [{ source: 'b.ts', target: 'a.ts', line: 1, specifier: './a', kind: 'import', external: false }] },
  ],
  cycles: [['a.ts', 'b.ts']],
  cycles_truncated: false,
};

export const impactReport: ImpactResponse = {
  root: 'C:\\sample',
  changed_file: 'a.ts',
  direct_dependents: ['b.ts'],
  indirect_dependents: [],
  affected_files: [{ path: 'b.ts', distance: 1, chain: ['a.ts', 'b.ts'] }],
  direct_count: 1,
  indirect_count: 0,
  total_count: 1,
};
