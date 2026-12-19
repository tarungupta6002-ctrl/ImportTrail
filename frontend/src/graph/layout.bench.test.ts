/** Reproducible layout benchmark: warmup + median of 5 runs across 100, 300, and 500 nodes. */
import { describe, expect, it } from 'vitest';
import type { AnalysisResponse, ImpactResponse } from '../api/types';
import { computeFlowLayout, styleFlowLayout } from './layout';

function makeGraph(nodeCount: number): AnalysisResponse {
  const nodes = Array.from({ length: nodeCount }, (_, index) => ({
    id: `src/mod${Math.floor(index / 20)}/file${index}.ts`,
    label: `src/mod${Math.floor(index / 20)}/file${index}.ts`,
    kind: (index % 10 === 9 ? 'external' : 'file') as 'file' | 'external',
  }));
  const edges = [];
  for (let index = 0; index < nodeCount - 1; index += 1) {
    edges.push({ source: nodes[index].id, target: nodes[index + 1].id, occurrences: [] });
    if (index + 3 < nodeCount) {
      edges.push({ source: nodes[index].id, target: nodes[index + 3].id, occurrences: [] });
    }
  }
  return {
    root: 'C:\\bench',
    files: nodes.filter((node) => node.kind === 'file').map((node) => ({
      path: node.id, imports: [], exports: [],
    })),
    dependencies: [],
    diagnostics: [],
    nodes,
    edges,
    cycles: [],
    cycles_truncated: false,
  };
}

function makeImpact(report: AnalysisResponse): ImpactResponse {
  const chain = report.nodes.slice(0, Math.min(10, report.nodes.length)).map((node) => node.id);
  return {
    root: report.root,
    changed_file: chain[0],
    direct_dependents: chain.slice(1, 2),
    indirect_dependents: chain.slice(2),
    affected_files: chain.slice(1).map((path, index) => ({
      path,
      distance: index + 1,
      chain: chain.slice(0, index + 2),
    })),
    direct_count: 1,
    indirect_count: Math.max(0, chain.length - 2),
    total_count: Math.max(0, chain.length - 1),
  };
}

function median(values: number[]): number {
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
}

describe('graph layout benchmark', () => {
  it('measures median initial layout and 20 selection updates across 100, 300, and 500 nodes', () => {
    const lines: string[] = [];
    for (const size of [100, 300, 500]) {
      const report = makeGraph(size);
      const impact = makeImpact(report);
      // Warmup run to avoid JIT/cold-start noise.
      styleFlowLayout(computeFlowLayout(report, {}), {});

      const initialRuns: number[] = [];
      const selectionRuns: number[] = [];
      for (let trial = 0; trial < 5; trial += 1) {
        const startInitial = globalThis.performance.now();
        const layout = computeFlowLayout(report, {});
        styleFlowLayout(layout, {});
        initialRuns.push(globalThis.performance.now() - startInitial);

        const startSelect = globalThis.performance.now();
        for (let step = 0; step < 20; step += 1) {
          styleFlowLayout(layout, { selectedId: report.nodes[step % report.nodes.length].id, impact });
        }
        selectionRuns.push(globalThis.performance.now() - startSelect);
      }
      const initialMedian = median(initialRuns);
      const selectionMedian = median(selectionRuns);
      lines.push(
        `${size} nodes (${report.edges.length} edges): initial median=${initialMedian.toFixed(1)}ms ` +
        `[${initialRuns.map((value) => value.toFixed(1)).join(', ')}], ` +
        `20 selections median=${selectionMedian.toFixed(1)}ms (${(selectionMedian / 20).toFixed(2)}ms/select)`,
      );
      expect(selectionMedian).toBeLessThan(1000);
    }
    console.log('BENCHMARK:\n' + lines.join('\n'));
  }, 30000);
});
