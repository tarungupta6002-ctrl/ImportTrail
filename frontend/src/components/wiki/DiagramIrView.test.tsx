import { fireEvent, render, screen } from '@testing-library/react';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import type { DiagramIR } from '../../api/wiki';
import { buildAdaptiveGroupedDiagram, DiagramIrView, getDiagramFitOptions } from './DiagramIrView';

beforeAll(() => {
  if (typeof globalThis.ResizeObserver === 'undefined') {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  }
});

const BASE_CITATIONS = [
  {
    id: 'E1',
    path: 'src/a.ts',
    start_line: 1,
    end_line: 10,
    excerpt_ranges: [[1, 10]] as [number, number][],
    code: 'export function runA() { return helperB(); }',
  },
  {
    id: 'E2',
    path: 'src/b.ts',
    start_line: 5,
    end_line: 12,
    excerpt_ranges: [[5, 12]] as [number, number][],
    code: 'export function helperB() { return 42; }',
  },
];

function sampleDiagram(type: DiagramIR['type'], overrides: Partial<DiagramIR> = {}): DiagramIR {
  return {
    id: `diag-${type}`,
    type,
    title: `Sample ${type}`,
    section_id: 'sec-1',
    grounding_kind: type === 'dependency' || type === 'architecture' || type === 'er' ? 'static_verified' : 'partial_verified',
    source_mode: 'deterministic',
    nodes: type === 'er'
      ? [
        { id: 'e1', label: 'Workspace', kind: 'entity', path: 'prisma/schema.prisma', line: 1, citation_id: 'E1', attributes: [{ name: 'id', type: 'Int', pk: true }] },
        { id: 'e2', label: 'Record', kind: 'entity', path: 'prisma/schema.prisma', line: 8, citation_id: 'E2', attributes: [{ name: 'id', type: 'Int', pk: true }, { name: 'workspaceId', type: 'Int', fk: true }] },
      ]
      : [
        { id: 'n1', label: 'runA()', kind: 'fn', path: 'src/a.ts', line: 1, citation_id: 'E1' },
        { id: 'n2', label: 'helperB()', kind: 'service', path: 'src/b.ts', line: 5, citation_id: 'E2' },
      ],
    edges: [
      {
        id: 'ed1',
        from: type === 'er' ? 'e2' : 'n1',
        to: type === 'er' ? 'e1' : 'n2',
        label: type === 'er' ? 'workspace (N:1)' : 'calls helperB()',
        relation: type === 'er' ? 'fk' : 'call',
        outcome: 'normal',
        order: 1,
        line: 1,
        citation_id: 'E1',
      },
    ],
    citations: BASE_CITATIONS,
    summary_note: 'Source-grounded diagram.',
    ...overrides,
  };
}

describe('DiagramIrView (Phase DW-3)', () => {
  const allTypes: DiagramIR['type'][] = [
    'dependency', 'architecture', 'er', 'flowchart', 'sequence', 'decision', 'dataflow', 'state',
  ];

  it.each(allTypes)('renders %s diagram with honest grounding badge and legend', (type) => {
    render(<DiagramIrView diagram={sampleDiagram(type)} onSource={vi.fn()} />);
    expect(screen.getByText(`Sample ${type}`)).toBeInTheDocument();
    expect(screen.getByText(type === 'dependency' || type === 'architecture' || type === 'er' ? 'Static references' : 'Partially verified')).toBeInTheDocument();
    expect(screen.getByLabelText('Relationship legend')).toBeInTheDocument();
  });

  it('shows mocked AI output badge clearly for inferred mocked specs', () => {
    render(
      <DiagramIrView
        diagram={sampleDiagram('flowchart', { grounding_kind: 'inferred_flow', source_mode: 'ai_structured', mocked: true })}
        onSource={vi.fn()}
      />,
    );
    expect(screen.getByText('Inferred flow')).toBeInTheDocument();
    expect(screen.getByText('Mocked AI output')).toBeInTheDocument();
  });

  it('supports click-to-source on sequence diagram and ER diagram plus zoom/fit/fullscreen', () => {
    const onSource = vi.fn();
    render(<DiagramIrView diagram={sampleDiagram('sequence')} onSource={onSource} />);
    fireEvent.click(screen.getByRole('button', { name: /runA\(\)/i }));
    expect(onSource).toHaveBeenCalledWith('src/a.ts', 1);

    fireEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
    fireEvent.click(screen.getByRole('button', { name: 'Fit to view' }));
    fireEvent.click(screen.getByRole('button', { name: 'Full screen' }));
    expect(screen.getByRole('dialog', { name: /Full screen Sample sequence/i })).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole('button', { name: 'Close' })[0]);
  });

  it('offers interactive mobile diagram with accessible list toggle', () => {
    const original = window.matchMedia;
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query.includes('600px'),
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
      onchange: null,
    }));
    try {
      const onSource = vi.fn();
      render(<DiagramIrView diagram={sampleDiagram('flowchart')} onSource={onSource} />);
      // Defaults to readable List view on narrow mobile with toggle to Interactive pan/zoom canvas.
      expect(screen.getByRole('list', { name: /Sample flowchart as a list/i })).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'src/a.ts:L1' }));
      expect(onSource).toHaveBeenCalledWith('src/a.ts', 1);
      expect(screen.getByRole('button', { name: 'Interactive' })).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Interactive' }));
      expect(screen.queryByRole('list', { name: /Sample flowchart as a list/i })).not.toBeInTheDocument();
    } finally {
      window.matchMedia = original;
    }
  });

  it('uses responsive fit options that prevent wide dependency graph clipping', () => {
    const desktop = getDiagramFitOptions(false, false);
    const full = getDiagramFitOptions(false, true);
    const mobile = getDiagramFitOptions(true, false);
    expect(desktop.minZoom).toBeLessThanOrEqual(0.3);
    expect(desktop.padding).toBeGreaterThanOrEqual(0.16);
    expect(full.minZoom).toBeLessThanOrEqual(0.35);
    expect(mobile.minZoom).toBeLessThanOrEqual(0.25);

    const wideNodes = Array.from({ length: 13 }, (_, i) => ({
      id: `n${i}`,
      label: `module-${i}.ts`,
      kind: 'module' as const,
      layer: i < 6 ? 'ui' : i < 10 ? 'logic' : 'infra',
      path: `src/module-${i}.ts`,
      line: 1,
      citation_id: 'E1',
    }));
    const wideEdges = wideNodes.slice(1).map((n, i) => ({
      id: `e${i}`,
      from: 'n0',
      to: n.id,
      label: 'imports',
      relation: 'import' as const,
      outcome: 'normal' as const,
      line: 1,
      citation_id: 'E1',
    }));
    const wideDiag = sampleDiagram('dependency', { title: 'Wide 13-node graph', nodes: wideNodes, edges: wideEdges });
    const grouped = buildAdaptiveGroupedDiagram(wideDiag);
    expect(grouped).not.toBeNull();
    expect(grouped?.groups).toHaveLength(3);

    render(<DiagramIrView diagram={wideDiag} onSource={vi.fn()} />);
    expect(screen.getByText('Wide 13-node graph')).toBeInTheDocument();
    // Defaults to readable grouped overview with progressive disclosure controls
    expect(screen.getByRole('button', { name: 'Overview (3 groups)' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'UI (6)' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'All modules (13)' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Logic (4)' }));
    fireEvent.click(screen.getByRole('button', { name: 'All modules (13)' }));
  });
});
