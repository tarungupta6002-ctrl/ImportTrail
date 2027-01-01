import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DetailedWiki, DetailedWikiPreview } from '../../api/wiki';
import { DetailedWikiView } from './DetailedWikiView';

vi.mock('../../api/wiki', () => ({
  readDetailedWiki: vi.fn(),
  previewDetailedWiki: vi.fn(),
  generateDetailedSection: vi.fn(),
  generateDetailedBatch: vi.fn(),
}));

import { generateDetailedBatch, generateDetailedSection, previewDetailedWiki, readDetailedWiki } from '../../api/wiki';

beforeAll(() => {
  if (typeof globalThis.ResizeObserver === 'undefined') {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  }
});

const SAMPLE_WIKI: DetailedWiki = {
  mode: 'detailed',
  commit: 'abc123',
  shared: false,
  archetypes: { labels: ['http_api', 'data_schema'], entry_files: ['src/app.ts'], schema_files: ['prisma/schema.prisma'], cli_files: [], library_entries: [] },
  excluded_counts: { test: 2 },
  missing_core_files: [],
  progress: { cached_sections: 0, total_ai_sections: 1 },
  pages: [
    {
      page_id: 'overview',
      title: 'Overview & Architecture',
      domain: 'Overview',
      level: 1,
      tier: 'primary',
      page_group: 0,
      parent_id: null,
      files: ['src/app.ts'],
      shared_files: [],
      routes: [],
      related_ids: ['feat-alpha'],
      sections: [
        {
          section_id: 'overview:overview',
          kind: 'overview',
          title: 'Project overview',
          level: 2,
          files: ['src/app.ts'],
          suggested_diagrams: ['architecture'],
          has_table: false,
          requires_ai: true,
          table: null,
          content: null,
          diagrams: [],
        },
      ],
    },
    {
      page_id: 'feat-alpha',
      title: 'Alpha',
      domain: 'Features & APIs',
      level: 2,
      tier: 'primary',
      page_group: 0,
      parent_id: null,
      files: ['src/alpha.ts'],
      shared_files: [],
      routes: ['GET /alpha'],
      related_ids: ['overview'],
      sections: [
        {
          section_id: 'feat-alpha:api_reference',
          kind: 'api_reference',
          title: 'API reference',
          level: 2,
          files: ['src/alpha.ts'],
          suggested_diagrams: [],
          has_table: true,
          requires_ai: false,
          table: {
            columns: ['method', 'url', 'declared_in', 'handler'],
            rows: [{ method: 'GET', url: '/alpha', declared_in: 'src/alpha.ts', handler: 'src/alpha.ts' }],
          },
          content: null,
          diagrams: [],
        },
      ],
    },
  ],
};

const SAMPLE_PREVIEW: DetailedWikiPreview = {
  mode: 'detailed',
  commit: 'abc123',
  model: 'gemini-3.1-flash-lite',
  shared: false,
  consent_digest: 'digest-123456',
  sections: [
    {
      page_id: 'overview',
      page_title: 'Overview & Architecture',
      section_id: 'overview:overview',
      section_title: 'Project overview',
      kind: 'overview',
      tokens: 450,
      max_output_tokens: 1536,
      evidence: [{ id: 'E1', path: 'src/app.ts', start_line: 1, end_line: 5, excerpt_ranges: [[1, 5]], code: 'export const app = 1;' }],
      cache_key: 'ck-1',
    },
  ],
  reused: 0,
  requests: 1,
  input_tokens_estimate: 450,
  max_output_tokens: 1536,
  estimated_cost_usd: 0.0012,
  max_cost_usd: 0.0024,
};

beforeEach(() => {
  window.location.hash = '';
});

describe('DetailedWikiView (Phase DW-4)', () => {
  it('loads hierarchy, navigates pages, previews cost, requires consent, and generates section', async () => {
    vi.mocked(readDetailedWiki).mockResolvedValue(SAMPLE_WIKI);
    vi.mocked(previewDetailedWiki).mockResolvedValue(SAMPLE_PREVIEW);
    vi.mocked(generateDetailedSection).mockResolvedValue({
      section_id: 'overview:overview',
      cached: false,
      content: { summary: 'Mocked summary [E1].', paragraphs: ['Mocked detail [E1].'], citations: SAMPLE_PREVIEW.sections[0].evidence },
      diagram: null,
    });

    const onIndex = vi.fn().mockResolvedValue({ indexed: true });
    render(<DetailedWikiView root="/repo" model="gemini-3.1-flash-lite" reason={null} onRunLexicalIndex={onIndex} />);

    fireEvent.click(screen.getByRole('button', { name: 'Load Detailed Wiki' }));
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Project overview' })).toBeInTheDocument());

    // Open preview -> Confirm button stays disabled until explicit consent checkbox ticked!
    fireEvent.click(screen.getByRole('button', { name: 'Generate feature' }));
    await waitFor(() => expect(screen.getByLabelText('Detailed Wiki consent preview')).toBeInTheDocument());
    const confirmBtn = screen.getByRole('button', { name: 'Confirm & Generate' });
    expect(confirmBtn).toBeDisabled();

    fireEvent.click(screen.getByRole('checkbox', { name: /I approve sending/i }));
    expect(confirmBtn).toBeEnabled();
    fireEvent.click(confirmBtn);
    await waitFor(() => expect(generateDetailedSection).toHaveBeenCalledTimes(1));

    // Switch to Alpha page via Next button -> deterministic API reference table renders.
    fireEvent.click(screen.getByRole('button', { name: /Alpha →/i }));
    expect(screen.getByText('/alpha')).toBeInTheDocument();
  });

  it('defaults includeSubfeatures to false and sends batched requests with dedup savings', async () => {
    vi.mocked(readDetailedWiki).mockResolvedValue(SAMPLE_WIKI);
    vi.mocked(previewDetailedWiki).mockResolvedValue({
      ...SAMPLE_PREVIEW,
      include_subfeatures: false,
      unbatched_requests: 3,
      dedup_saved_tokens: 900,
      requests: 1,
      batches: [
        {
          batch_id: 'b1-abc',
          page_id: 'overview',
          page_title: 'Overview & Architecture',
          section_ids: ['overview:overview', 'overview:architecture'],
          section_titles: ['Project overview', 'Architecture overview'],
          evidence_count: 2,
          raw_evidence_count: 4,
          input_tokens_estimate: 600,
          dedup_saved_tokens: 900,
          max_output_tokens: 1280,
          estimated_cost_usd: 0.001,
          max_cost_usd: 0.0021,
        },
      ],
    });
    vi.mocked(generateDetailedBatch).mockResolvedValue({
      sections: [],
      missing_section_ids: [],
      ai_calls: 1,
      cached_count: 0,
      dedup_saved_tokens: 900,
    });

    const onIndex = vi.fn().mockResolvedValue({ indexed: true });
    render(<DetailedWikiView root="/repo" model="gemini-3.1-flash-lite" reason={null} onRunLexicalIndex={onIndex} />);

    fireEvent.click(screen.getByRole('button', { name: 'Load Detailed Wiki' }));
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Project overview' })).toBeInTheDocument());

    const subToggle = screen.getByRole('checkbox', { name: /Include subfeatures/i });
    expect(subToggle).not.toBeChecked();

    fireEvent.click(screen.getByRole('button', { name: 'Generate feature' }));
    await waitFor(() => expect(screen.getByText(/combines 3 sections/i)).toBeInTheDocument());
    expect(previewDetailedWiki).toHaveBeenLastCalledWith('/repo', ['overview'], false);
    expect(screen.getByText(/saved 900 dedup tokens/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('checkbox', { name: /I approve sending/i }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm & Generate' }));
    await waitFor(() => expect(generateDetailedBatch).toHaveBeenCalledTimes(1));
    expect(generateDetailedBatch).toHaveBeenCalledWith(
      '/repo',
      ['overview:overview', 'overview:architecture'],
      'digest-123456',
      false,
      ['overview'],
      false,
    );
  });

  it('supports Reader mode toggle, Escape exit, breadcrumbs, prev/next and collapsible symbol table', async () => {
    const manySymbols = Array.from({ length: 10 }, (_, i) => ({
      symbol: i === 0 ? '_internalHelper' : `publicFn${i}`,
      kind: i === 0 ? 'function' : 'function',
      path: `src/f${i}.ts`,
      lines: `L1-L${i + 2}`,
    }));
    vi.mocked(readDetailedWiki).mockResolvedValue({
      ...SAMPLE_WIKI,
      pages: [
        ...SAMPLE_WIKI.pages,
        {
          page_id: 'feat-symbols',
          title: 'Symbol Demo',
          domain: 'Core Modules',
          level: 2,
          tier: 'primary',
          page_group: 0,
          parent_id: null,
          files: ['src/f0.ts'],
          shared_files: [],
          routes: [],
          related_ids: [],
          sections: [
            {
              section_id: 'feat-symbols:symbols',
              kind: 'symbols',
              title: 'Functions & classes',
              level: 3,
              files: ['src/f0.ts'],
              suggested_diagrams: [],
              has_table: true,
              requires_ai: false,
              table: { columns: ['symbol', 'kind', 'path', 'lines'], rows: manySymbols },
              content: null,
              diagrams: [],
            },
          ],
        },
      ],
    });
    const onIndex = vi.fn().mockResolvedValue({ indexed: true });
    render(<DetailedWikiView root="/repo" model="gemini-3.1-flash-lite" reason={null} onRunLexicalIndex={onIndex} />);
    fireEvent.click(screen.getByRole('button', { name: 'Load Detailed Wiki' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reader mode' })).toBeInTheDocument());

    fireEvent.click(screen.getByRole('button', { name: 'Reader mode' }));
    expect(screen.getByRole('button', { name: '← Return to Studio' })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.getByRole('button', { name: 'Reader mode' })).toBeInTheDocument();

    // Navigate via next button to Alpha, then Symbol Demo
    fireEvent.click(screen.getByRole('button', { name: /Alpha →/i }));
    fireEvent.click(screen.getByRole('button', { name: /Symbol Demo →/i }));
    // Symbol table starts collapsed by default with public-first preview!
    const toggle = screen.getByRole('button', { name: /Show 10 symbol/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    expect(screen.getByLabelText('Filter symbols')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Filter symbols'), { target: { value: 'publicFn3' } });
    expect(screen.getByText('publicFn3')).toBeInTheDocument();
    expect(screen.queryByText('publicFn4')).not.toBeInTheDocument();
  });
});
