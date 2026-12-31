import { describe, expect, it } from 'vitest';
import { impactReport, report } from '../test/fixture';
import { computeFlowLayout, pickInitialFocusNode, styleFlowLayout, toFlow } from './layout';

describe('API graph mapping', () => {
  it('uses real response nodes and edges, including packages and cycles', () => {
    const flow = toFlow(report);

    expect(flow.nodes.map((node) => node.id)).toEqual(['a.ts', 'b.ts', 'package:react']);
    expect(flow.edges.map((edge) => [edge.source, edge.target])).toEqual([
      ['a.ts', 'b.ts'], ['a.ts', 'package:react'], ['b.ts', 'a.ts'],
    ]);
    expect(flow.nodes.find((node) => node.id === 'a.ts')?.data.inCycle).toBe(true);
    expect(flow.nodes.find((node) => node.id === 'package:react')?.data.inCycle).toBe(false);
    expect(flow.edges.filter((edge) => edge.animated)).toHaveLength(2);
    expect(flow.nodes.every((node) => Number.isFinite(node.position.x) && Number.isFinite(node.position.y))).toBe(true);
    expect(flow.nodes.find((node) => node.id === './missing')).toBeUndefined();
  });

  it('handles an empty repository', () => {
    const flow = toFlow({ ...report, nodes: [], edges: [], cycles: [] });
    expect(flow).toEqual({ nodes: [], edges: [] });
  });

  it('filters actual nodes and edges, then highlights impact chains', () => {
    const filtered = toFlow(report, { query: 'a.ts' });
    expect(filtered.nodes.map((node) => node.id)).toEqual(['a.ts']);
    expect(filtered.edges).toEqual([]);
    const noPackages = toFlow(report, { showExternal: false });
    expect(noPackages.nodes.map((node) => node.id)).toEqual(['a.ts', 'b.ts']);
    const highlighted = toFlow(report, { impact: impactReport, selectedId: 'a.ts' });
    expect(highlighted.nodes.find((node) => node.id === 'b.ts')?.data.highlighted).toBe(true);
    expect(highlighted.nodes.find((node) => node.id === 'a.ts')?.className).toContain('selected');
    expect(highlighted.edges.find((edge) => edge.source === 'b.ts' && edge.target === 'a.ts')?.className).toBe('impact-edge');
  });

  it('uses short visible labels while retaining the full source path', () => {
    const flow = toFlow({ ...report, nodes: [
      { id: 'src/nested/component.tsx', label: 'src/nested/component.tsx', kind: 'file' },
    ], edges: [], cycles: [] });
    expect(flow.nodes[0].data.label).toBe('component.tsx');
    expect(flow.nodes[0].data.fullPath).toBe('src/nested/component.tsx');
  });

  it('disambiguates duplicate filenames using the shortest unique relative path', () => {
    const flow = toFlow({ ...report, nodes: [
      { id: 'index.js', label: 'index.js', kind: 'file' },
      { id: 'async/index.js', label: 'async/index.js', kind: 'file' },
      { id: 'non-secure/index.js', label: 'non-secure/index.js', kind: 'file' },
      { id: 'src/app/index.js', label: 'src/app/index.js', kind: 'file' },
      { id: 'src/lib/index.js', label: 'src/lib/index.js', kind: 'file' },
      { id: 'src/lib/url-alphabet.js', label: 'src/lib/url-alphabet.js', kind: 'file' },
      { id: 'package:node:crypto', label: 'node:crypto', kind: 'external' },
    ], edges: [], cycles: [] });
    const byId = new Map(flow.nodes.map((node) => [node.id, node.data.label]));
    expect(byId.get('index.js')).toBe('index.js');
    expect(byId.get('async/index.js')).toBe('async/index.js');
    expect(byId.get('non-secure/index.js')).toBe('non-secure/index.js');
    expect(byId.get('src/app/index.js')).toBe('app/index.js');
    expect(byId.get('src/lib/index.js')).toBe('lib/index.js');
    expect(byId.get('src/lib/url-alphabet.js')).toBe('url-alphabet.js');
    expect(byId.get('package:node:crypto')).toBe('node:crypto');
  });

  it('dims nodes outside a selected file\'s immediate connections', () => {
    const selected = toFlow(report, { selectedId: 'a.ts' });
    expect(selected.nodes.find((node) => node.id === 'a.ts')?.className).toContain('selected');
    expect(selected.nodes.find((node) => node.id === 'b.ts')?.className).not.toContain('muted-node');
    expect(selected.nodes.find((node) => node.id === 'package:react')?.className).not.toContain('muted-node');
    const disconnected = toFlow({ ...report, nodes: [...report.nodes,
      { id: 'orphan.ts', label: 'orphan.ts', kind: 'file' }] }, { selectedId: 'a.ts' });
    expect(disconnected.nodes.find((node) => node.id === 'orphan.ts')?.className).toContain('muted-node');
    expect(disconnected.edges.every((edge) => edge.type === 'smoothstep')).toBe(true);
  });

  it('keeps transitive impact nodes and edges unmuted when source file is selected', () => {
    const chainReport = {
      ...report,
      nodes: [
        { id: 'a.ts', label: 'a.ts', kind: 'file' as const },
        { id: 'b.ts', label: 'b.ts', kind: 'file' as const },
        { id: 'c.ts', label: 'c.ts', kind: 'file' as const },
        { id: 'd.ts', label: 'd.ts', kind: 'file' as const },
      ],
      edges: [
        { source: 'b.ts', target: 'a.ts', occurrences: [] },
        { source: 'c.ts', target: 'b.ts', occurrences: [] },
        { source: 'd.ts', target: 'c.ts', occurrences: [] },
      ],
      cycles: [],
    };
    const chainImpact = {
      ...impactReport,
      changed_file: 'a.ts',
      affected_files: [
        { path: 'b.ts', distance: 1, chain: ['a.ts', 'b.ts'] },
        { path: 'c.ts', distance: 2, chain: ['a.ts', 'b.ts', 'c.ts'] },
      ],
    };
    const flow = toFlow(chainReport, { selectedId: 'a.ts', impact: chainImpact });
    expect(flow.nodes.find((node) => node.id === 'c.ts')?.className).toContain('impact-node');
    expect(flow.nodes.find((node) => node.id === 'c.ts')?.className).not.toContain('muted-node');
    expect(flow.nodes.find((node) => node.id === 'd.ts')?.className).toContain('muted-node');
    expect(flow.edges.find((edge) => edge.source === 'c.ts' && edge.target === 'b.ts')?.className).toBe('impact-edge');
    expect(flow.edges.find((edge) => edge.source === 'c.ts' && edge.target === 'b.ts')?.style?.opacity).toBe(1);
    expect(flow.edges.find((edge) => edge.source === 'd.ts' && edge.target === 'c.ts')?.style?.opacity).toBe(0.22);
  });

  it('reuses memoized positions across selection and impact styling updates', () => {
    const base = computeFlowLayout(report);
    const first = styleFlowLayout(base, { selectedId: 'a.ts' });
    const second = styleFlowLayout(base, { selectedId: 'b.ts', impact: impactReport });
    expect(second.nodes[0].position).toBe(first.nodes[0].position);
    expect(second.nodes.find((node) => node.id === 'b.ts')?.className).toContain('selected');
  });

  it('filters to only the selected node and its direct connections when connectedTo is set', () => {
    const extended = {
      ...report,
      nodes: [
        ...report.nodes,
        { id: 'orphan.ts', label: 'orphan.ts', kind: 'file' as const },
      ],
    };
    const flow = toFlow(extended, { connectedTo: 'b.ts' });
    expect(flow.nodes.map((node) => node.id).sort()).toEqual(['a.ts', 'b.ts']);
    expect(flow.nodes.find((node) => node.id === 'orphan.ts')).toBeUndefined();
    expect(flow.nodes.find((node) => node.id === 'package:react')).toBeUndefined();
  });

  it('picks the central file hub inside the largest connected component for initial framing', () => {
    const sparse = {
      ...report,
      nodes: [
        { id: 'orphan-a.ts', label: 'orphan-a.ts', kind: 'file' as const },
        { id: 'orphan-b.ts', label: 'orphan-b.ts', kind: 'file' as const },
        { id: 'entry.ts', label: 'entry.ts', kind: 'file' as const },
        { id: 'core.ts', label: 'core.ts', kind: 'file' as const },
        { id: 'helper.ts', label: 'helper.ts', kind: 'file' as const },
        { id: 'package:zod', label: 'zod', kind: 'external' as const },
      ],
      edges: [
        { source: 'entry.ts', target: 'core.ts', occurrences: [] },
        { source: 'core.ts', target: 'helper.ts', occurrences: [] },
        { source: 'core.ts', target: 'package:zod', occurrences: [] },
      ],
      cycles: [],
    };
    const layout = computeFlowLayout(sparse);
    expect(pickInitialFocusNode(layout)).toBe('core.ts');

    const isolated = computeFlowLayout({
      ...report,
      nodes: [
        { id: 'package:alpha', label: 'alpha', kind: 'external' as const },
        { id: 'z.ts', label: 'z.ts', kind: 'file' as const },
        { id: 'a.ts', label: 'a.ts', kind: 'file' as const },
      ],
      edges: [],
      cycles: [],
    });
    expect(pickInitialFocusNode(isolated)).toBe('a.ts');
    expect(pickInitialFocusNode(computeFlowLayout({ ...report, nodes: [], edges: [], cycles: [] }))).toBeNull();
  });
});
