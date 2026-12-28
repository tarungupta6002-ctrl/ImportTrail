import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createRef } from 'react';
import { describe, expect, it, vi } from 'vitest';
import { ChatComposer } from './ChatComposer';
import { ChatMessageThread } from './ChatMessageThread';
import { ChatSettingsDrawer } from './ChatSettingsDrawer';
import { LiveProgressBar } from './LiveProgressBar';
import { buildCitationLookup, parseInlineSegments, STARTER_QUESTIONS } from './chatFormatting';

describe('ChatComposer', () => {
  it('submits on Enter, inserts newline on Shift+Enter, and fills starter pills', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const onSubmit = vi.fn();
    const onClear = vi.fn();

    const { rerender } = render(
      <ChatComposer
        value=""
        onChange={onChange}
        onSubmit={onSubmit}
        onClear={onClear}
        disabled={false}
        busy={false}
        busyAction={null}
        maxLength={500}
        showSearchButton={false}
        showPreviewButton={true}
        requiresPreviewFirst={true}
        hasPreview={false}
        askDisabled={false}
        clearLabel="Clear conversation"
        showStarters={true}
      />,
    );

    await user.click(screen.getByRole('button', { name: STARTER_QUESTIONS[0] }));
    expect(onChange).toHaveBeenCalledWith(STARTER_QUESTIONS[0]);

    rerender(
      <ChatComposer
        value="How does auth work?"
        onChange={onChange}
        onSubmit={onSubmit}
        onClear={onClear}
        disabled={false}
        busy={false}
        busyAction={null}
        maxLength={500}
        showSearchButton={false}
        showPreviewButton={true}
        requiresPreviewFirst={true}
        hasPreview={false}
        askDisabled={false}
        clearLabel="Clear conversation"
        showStarters={false}
      />,
    );

    const textarea = screen.getByLabelText('Codebase question');
    expect(screen.getByText('19/500 chars')).toBeInTheDocument();
    await user.type(textarea, '{Shift>}{Enter}{/Shift}');
    expect(onSubmit).not.toHaveBeenCalled();
    await user.type(textarea, '{Enter}');
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });
});

describe('ChatSettingsDrawer', () => {
  it('closes on Escape and emits Graph traversal direction changes', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onDirectionChange = vi.fn();
    const consentInputRef = createRef<HTMLInputElement>();

    render(
      <ChatSettingsDrawer
        open={true}
        onToggleOpen={vi.fn()}
        onClose={onClose}
        groundingText="GraphRAG (keyword + dependencies)"
        useLexicalForChat={true}
        browserSemanticActive={false}
        browserSemanticCount={0}
        browserFallbackNotice={null}
        historyCount={2}
        maxHistoryTurns={6}
        hosted={true}
        provider="gemini"
        chosenModel="gemini-2.0-flash"
        model="gemini-2.0-flash"
        providers={null}
        chatConfig={{
          hosted: true,
          enabled: true,
          providers: [
            { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
          ],
          limits: {
            session_daily: 10,
            ip_daily: 20,
            global_daily: 200,
            max_concurrent: 4,
            timeout_seconds: 25,
            max_question_chars: 1000,
            max_context_chars: 8000,
            max_history_turns: 6,
            max_output_chars: 4000,
          },
        }}
        providerUsable={true}
        mustPickAllowlisted={true}
        allowlistedModels={['gemini-2.0-flash']}
        useGraph={true}
        direction={null}
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
        onGraphChange={vi.fn()}
        onDirectionChange={onDirectionChange}
        isRemoteProvider={true}
        maxContextChars={8000}
        consent={false}
        needsConsentRetry={false}
        consentInputRef={consentInputRef}
        onConsentChange={vi.fn()}
      />,
    );

    await user.selectOptions(screen.getByLabelText('Graph traversal direction'), 'dependents');
    expect(onDirectionChange).toHaveBeenCalledWith('dependents');

    await user.keyboard('{Escape}');
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe('ChatMessageThread', () => {
  it('renders safe Markdown (XSS-proof), compact clickable citation pills, shared evidence drawer, and scroll button', async () => {
    const user = userEvent.setup();
    const onExpandCitation = vi.fn();
    const onEditResubmit = vi.fn();

    const { container, rerender } = render(
      <ChatMessageThread
        answers={[
          {
            response: {
              question: 'How does parsing work?',
              status: 'answered',
              answer: '**Summary** with `parse()` [lib/parse.js:L1-L5, L20-L30]\n- Item <script>alert(1)</script>\n\n```ts\nconst x = 1;\n```',
              citations: [
                {
                  id: 'E1',
                  path: 'lib/parse.js',
                  start_line: 1,
                  end_line: 30,
                  excerpt_ranges: [[1, 5], [20, 30]],
                  chunk_id: 'c1',
                  reason: 'hybrid_seed',
                  symbol_name: 'parse',
                  graph_evidence: [],
                },
              ],
              provider: 'gemini',
              model: 'gemini-3.1-flash-lite',
              retrieval: 'lexical_graph',
              evidence_count: 1,
              stale_files: [],
              message: null,
            },
            evidenceById: {
              E1: {
                id: 'E1',
                path: 'lib/parse.js',
                start_line: 1,
                end_line: 30,
                excerpt_ranges: [[1, 5], [20, 30]],
                reason: 'hybrid_seed',
                symbol_name: 'parse',
                code: 'function parse() { return 1; }',
                graph_evidence: [],
                call_edges: [],
              },
            },
            usedBrowserHints: false,
          },
        ]}
        expandedCitationIds={{}}
        onToggleCitation={vi.fn()}
        onExpandCitation={onExpandCitation}
        sourceFiles={['lib/parse.js']}
        onFocusFile={vi.fn()}
        busy={false}
        requiresPreviewFirst={true}
        onRetryQuestion={vi.fn()}
        onEditResubmit={onEditResubmit}
      />,
    );

    // Safe JSX rendering: zero <script> element created.
    expect(container.querySelector('script')).toBeNull();
    expect(screen.getByText(/<script>alert\(1\)<\/script>/)).toBeInTheDocument();
    expect(screen.getByText('Summary').tagName).toBe('STRONG');
    expect(screen.getByText('parse()').tagName).toBe('CODE');
    expect(screen.getByText('const x = 1;')).toBeInTheDocument();

    // Compact clickable citation pill expands the matching citation card.
    const pill = screen.getByRole('button', { name: 'E1 parse.js · 2 spans' });
    await user.click(pill);
    expect(onExpandCitation).toHaveBeenCalledWith('0:E1:lib/parse.js:1');

    // Auto-collapsed shared evidence drawer toggles cleanly.
    const evidenceToggle = screen.getByRole('button', { name: /Show evidence shared \(1\)/i });
    await user.click(evidenceToggle);
    expect(screen.getByRole('list', { name: 'Evidence shared for this answer' })).toBeInTheDocument();

    // Scroll-to-bottom button appears when user scrolls up away from bottom.
    const thread = screen.getByLabelText('Conversation');
    Object.defineProperty(thread, 'scrollHeight', { value: 900, configurable: true });
    Object.defineProperty(thread, 'clientHeight', { value: 300, configurable: true });
    Object.defineProperty(thread, 'scrollTop', { value: 100, configurable: true });
    fireEvent.scroll(thread);
    expect(screen.getByRole('button', { name: 'Scroll to bottom' })).toBeInTheDocument();

    // Edit & resubmit appears on failed answers and never auto-sends.
    rerender(
      <ChatMessageThread
        answers={[
          {
            response: {
              question: 'Broken query?',
              status: 'provider_error',
              error_code: 'timeout',
              answer: '',
              citations: [],
              provider: 'gemini',
              model: 'gemini-3.1-flash-lite',
              retrieval: 'lexical_graph',
              evidence_count: 1,
              stale_files: [],
              message: 'Timed out',
            },
            evidenceById: {},
            usedBrowserHints: false,
          },
        ]}
        expandedCitationIds={{}}
        onToggleCitation={vi.fn()}
        onExpandCitation={onExpandCitation}
        sourceFiles={[]}
        onFocusFile={vi.fn()}
        busy={false}
        requiresPreviewFirst={true}
        onRetryQuestion={vi.fn()}
        onEditResubmit={onEditResubmit}
      />,
    );
    await user.click(screen.getByRole('button', { name: /Edit & resubmit/i }));
    expect(onEditResubmit).toHaveBeenCalledWith('Broken query?');
  });
});

describe('LiveProgressBar', () => {
  it('displays metadata-only stage progress and calls onCancel', async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
    render(
      <LiveProgressBar
        state={{ stage: 'calling_provider', elapsedMs: 1500, charsReceived: 280, evidenceCount: 3 }}
        onCancel={onCancel}
      />,
    );
    expect(screen.getByText(/1\.5s elapsed/i)).toBeInTheDocument();
    expect(screen.getByText(/3 excerpts/i)).toBeInTheDocument();
    expect(screen.getByText(/280 chars buffered/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });
});

describe('dynamic-path citation parsing (P0)', () => {
  it('parses escaped brackets, catch-all routes, route groups, and literal backslashes into clickable pills', () => {
    const citations = [
      {
        id: 'E1',
        path: 'src/app/api/orders/[id]/route.ts',
        start_line: 10,
        end_line: 25,
        chunk_id: 'c1',
        reason: 'hybrid_seed',
        graph_evidence: [],
      },
      {
        id: 'E2',
        path: 'src/app/(auth)/[...slug]/page.tsx',
        start_line: 1,
        end_line: 30,
        excerpt_ranges: [[1, 5], [20, 30]] as [number, number][],
        chunk_id: 'c2',
        reason: 'hybrid_seed',
        graph_evidence: [],
      },
      {
        id: 'E3',
        path: 'src/app/[[...catchall]]/route.ts',
        start_line: 4,
        end_line: 9,
        chunk_id: 'c3',
        reason: 'hybrid_seed',
        graph_evidence: [],
      },
    ];
    const lookup = buildCitationLookup(citations);
    const line = (
      'Handled by [src/app/api/orders/[id\\]/route.ts:L10-L25], ' +
      '[src/app/(auth)/[...slug\\]/page.tsx:L1-L5, L20-L30], and ' +
      '[src/app/[[...catchall\\]\\]/route.ts:L4-L9].'
    );
    const parsed = parseInlineSegments(line, lookup).filter((seg) => seg.kind === 'citation');
    expect(parsed).toHaveLength(3);
    expect(parsed.map((seg) => seg.kind === 'citation' ? seg.citation.id : '')).toEqual(['E1', 'E2', 'E3']);

    // Double backslash before ] unescapes to literal \] instead of corrupting the path.
    const special = {
      id: 'E4',
      path: 'src/weird\\]file.ts',
      start_line: 1,
      end_line: 2,
      chunk_id: 'c4',
      reason: 'hybrid_seed',
      graph_evidence: [],
    };
    const spLookup = buildCitationLookup([special]);
    const spParsed = parseInlineSegments('See [src/weird\\\\\\]file.ts:L1-L2].', spLookup);
    const cit = spParsed.find((seg) => seg.kind === 'citation');
    expect(cit && cit.kind === 'citation' ? cit.citation.id : null).toBe('E4');
  });
});
