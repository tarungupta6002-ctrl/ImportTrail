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
  commit: 'abc123def456',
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
    {
      page_id: 'feat-alpha-sub',
      title: 'Alpha Helpers',
      domain: 'Features & APIs',
      level: 3,
      tier: 'primary',
      page_group: 0,
      parent_id: 'feat-alpha',
      files: ['src/alpha/helpers.ts'],
      shared_files: [],
      routes: [],
      related_ids: [],
      sections: [
        {
          section_id: 'feat-alpha-sub:symbols',
          kind: 'symbols',
          title: 'Functions & classes',
          level: 3,
          files: ['src/alpha/helpers.ts'],
          suggested_diagrams: [],
          has_table: true,
          requires_ai: false,
          table: {
            columns: ['symbol', 'kind', 'path', 'lines'],
            rows: [{ symbol: 'formatAlphaToken', kind: 'function', path: 'src/alpha/helpers.ts', lines: 'L1-L8' }],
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
  document.body.style.overflow = '';
  document.documentElement.style.overflow = '';
  vi.clearAllMocks();
});

describe('DetailedWikiView (Phase DW-6)', () => {
  it('opens compact Generate dropdown, requires consent before dispatching, and supports navigation without window top reset', async () => {
    const scrollSpy = vi.fn();
    window.scrollTo = scrollSpy;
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

    fireEvent.click(screen.getAllByRole('button', { name: 'Load Detailed Wiki' })[0]);
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Project overview' })).toBeInTheDocument());

    // Bulk checkboxes are hidden by default for a clean reading experience!
    expect(screen.queryByRole('checkbox', { name: /Select Alpha for generation/i })).not.toBeInTheDocument();

    // Open Generate dropdown -> Generate current feature -> consent preview required
    fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Generate current feature' }));
    await waitFor(() => expect(screen.getByLabelText('Detailed Wiki consent preview')).toBeInTheDocument());
    expect(generateDetailedSection).not.toHaveBeenCalled();

    const confirmBtn = screen.getByRole('button', { name: 'Confirm & Generate' });
    expect(confirmBtn).toBeDisabled();
    fireEvent.click(screen.getByRole('checkbox', { name: /I approve sending/i }));
    expect(confirmBtn).toBeEnabled();
    fireEvent.click(confirmBtn);
    await waitFor(() => expect(generateDetailedSection).toHaveBeenCalledTimes(1));

    // Switch to Alpha via Next button — must NOT call window.scrollTo({ top: 0 })!
    scrollSpy.mockClear();
    fireEvent.click(screen.getByRole('button', { name: /Next →\s*Alpha/i }));
    await waitFor(() => expect(screen.getByText('/alpha')).toBeInTheDocument());
    const resetToZero = scrollSpy.mock.calls.some((call) => {
      const arg = call[0];
      return arg === 0 || (typeof arg === 'object' && arg?.top === 0);
    });
    expect(resetToZero).toBe(false);
  });

  it('supports bulk-selection mode via Generate dropdown and defaults Include subfeatures off', async () => {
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
    fireEvent.click(screen.getAllByRole('button', { name: 'Load Detailed Wiki' })[0]);
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Project overview' })).toBeInTheDocument());

    // Open Generate dropdown -> Include subfeatures unchecked by default
    fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    expect(screen.getByRole('checkbox', { name: /Include subfeatures/i })).not.toBeChecked();

    // Activate bulk-selection mode -> checkboxes appear!
    fireEvent.click(screen.getByRole('menuitem', { name: 'Select multiple features' }));
    const alphaCheck = screen.getByRole('checkbox', { name: 'Select Alpha for generation' });
    fireEvent.click(alphaCheck);
    expect(screen.getByRole('button', { name: 'Generate selected (1)' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Generate selected (1)' }));
    await waitFor(() => expect(previewDetailedWiki).toHaveBeenLastCalledWith('/repo', ['feat-alpha'], false));

    fireEvent.click(screen.getByRole('checkbox', { name: /I approve sending/i }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm & Generate' }));
    await waitFor(() => expect(generateDetailedBatch).toHaveBeenCalledTimes(1));

    // Cancel exits bulk-selection mode and hides checkboxes again
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('checkbox', { name: 'Select Alpha for generation' })).not.toBeInTheDocument();
  });

  it('supports searchable feature tree (files & symbols), preserves collapsed groups on clear, and Reader portal scroll lock/Escape', async () => {
    vi.mocked(readDetailedWiki).mockResolvedValue(SAMPLE_WIKI);
    const onIndex = vi.fn().mockResolvedValue({ indexed: true });
    render(<DetailedWikiView root="/repo" model="gemini-3.1-flash-lite" reason={null} onRunLexicalIndex={onIndex} />);
    fireEvent.click(screen.getAllByRole('button', { name: 'Load Detailed Wiki' })[0]);
    await waitFor(() => expect(screen.getByRole('button', { name: 'Reader mode' })).toBeInTheDocument());

    // Collapse Alpha group explicitly
    fireEvent.click(screen.getByRole('button', { name: 'Collapse Alpha' }));
    expect(screen.queryByRole('button', { name: /Alpha Helpers/i })).not.toBeInTheDocument();

    // Search by symbol inside hidden child -> auto-expands matching parent & shows symbol hint!
    const search = screen.getByLabelText('Search wiki navigation');
    fireEvent.change(search, { target: { value: 'formatAlphaToken' } });
    expect(screen.getByRole('button', { name: /Alpha Helpers/i })).toBeInTheDocument();
    expect(screen.getByText(/symbol:/i)).toBeInTheDocument();

    // Clearing search restores original collapsed state!
    fireEvent.click(screen.getByRole('button', { name: 'Clear search' }));
    expect(screen.queryByRole('button', { name: /Alpha Helpers/i })).not.toBeInTheDocument();

    // Reader mode mounts portal on document.body, locks background scroll, and exits cleanly on Escape!
    fireEvent.click(screen.getByRole('button', { name: 'Reader mode' }));
    expect(document.body.style.overflow).toBe('hidden');
    expect(document.querySelector('.dw6-shell.is-reader')?.parentElement).toBe(document.body);
    expect(screen.getByRole('button', { name: 'Return to Studio' })).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(document.body.style.overflow).toBe('');
    expect(screen.getByRole('button', { name: 'Reader mode' })).toBeInTheDocument();

    // Info popover shows compact metadata (archetypes, pages, cached AI sections)
    fireEvent.click(screen.getByRole('button', { name: 'Wiki details' }));
    expect(screen.getByRole('dialog', { name: 'Repository wiki metadata' })).toBeInTheDocument();
    expect(screen.getByText(/http_api, data_schema/i)).toBeInTheDocument();
  });

  it('collapses long symbol tables by default with public-first preview and filter', async () => {
    const manySymbols = Array.from({ length: 10 }, (_, i) => ({
      symbol: i === 0 ? '_internalHelper' : `publicFn${i}`,
      kind: 'function',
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
    fireEvent.click(screen.getAllByRole('button', { name: 'Load Detailed Wiki' })[0]);
    await waitFor(() => expect(screen.getByRole('button', { name: /Symbol Demo/i })).toBeInTheDocument());

    fireEvent.click(screen.getByRole('button', { name: /Symbol Demo/i }));
    const toggle = screen.getByRole('button', { name: /Show 10 symbol/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    fireEvent.change(screen.getByLabelText('Filter symbols'), { target: { value: 'publicFn3' } });
    expect(screen.getByText('publicFn3')).toBeInTheDocument();
    expect(screen.queryByText('publicFn4')).not.toBeInTheDocument();
  });

  it('displays owner/repo displayName instead of internal gh: token and supports force refresh', async () => {
    vi.mocked(readDetailedWiki).mockResolvedValue({
      ...SAMPLE_WIKI,
      cache: {
        status: 'hit',
        source: 'postgres',
        hit_commit: 'abc123def456',
        ai_sections_loaded: 0,
        ai_diagrams_loaded: 0,
        build_ms: 84.2,
      },
    });
    const onIndex = vi.fn().mockResolvedValue({ indexed: true });
    render(
      <DetailedWikiView
        root="gh:a6d73bdbf7afd1cc17f8659188f6645f4"
        displayName="acme/widgets"
        model="gemini-3.1-flash-lite"
        reason={null}
        onRunLexicalIndex={onIndex}
      />,
    );
    fireEvent.click(screen.getAllByRole('button', { name: 'Load Detailed Wiki' })[0]);
    await waitFor(() => expect(screen.getByText('acme/widgets')).toBeInTheDocument());
    expect(screen.queryByText(/gh:a6d73/)).not.toBeInTheDocument();
    expect(screen.getByText(/Cached · 84ms/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Refresh structure' }));
    await waitFor(() => expect(readDetailedWiki).toHaveBeenLastCalledWith('gh:a6d73bdbf7afd1cc17f8659188f6645f4', true));
  });
});
