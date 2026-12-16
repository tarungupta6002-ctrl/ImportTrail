import { describe, expect, it } from 'vitest';
import { report } from '../test/fixture';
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
});
