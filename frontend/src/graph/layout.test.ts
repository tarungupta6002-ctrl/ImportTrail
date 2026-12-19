import { describe, expect, it } from 'vitest';
import { impactReport, report } from '../test/fixture';
import { toFlow } from './layout';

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
});
