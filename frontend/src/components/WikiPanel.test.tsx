import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import { buildCitationLookup, parseInlineSegments } from './chat/chatFormatting';
import { joinCitations } from './chat/Markdown';
import { layoutFlow } from './wiki/diagram';
import { DiagramView } from './wiki/DiagramView';
import { fileExcerpt } from './wiki/source';
import { WikiPanel } from './WikiPanel';

vi.mock('@xyflow/react', () => ({ Position: { Top: 'top', Bottom: 'bottom', Left: 'left', Right: 'right' }, ReactFlow: () => null, Background: () => null, Controls: () => null }));

const citation = { id: 'E1', path: 'src/user.js', start_line: 3, end_line: 4, excerpt_ranges: [[3, 4]], code: 'function save() {\n}' };
const page = {
  id: 'overview', title: 'Overview', description: null, section: 'Start here',
  files: [{ path: 'src/user.js', symbols: ['save'], used_by: 1 }],
  diagram: { nodes: [], edges: [] }, content: null as object | null,
};

function server(enabled = true) {
  const calls: { url: string; body: Record<string, unknown> }[] = [];
  let written = false;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : {} });
    const reply = (data: object) => new Response(JSON.stringify(data), { status: 200 });
    if (url === '/api/wiki/config') return reply({ enabled, model: 'mock-model', reason: null });
    if (url === '/api/wiki/preview') return reply({
      commit: 'c', model: 'mock-model', shared: true, consent_digest: 'digest', reused: 0, outline: null,
      requests: 1, max_requests: 2, input_tokens_estimate: 100, max_output_tokens: 2048,
      pages: [{ page_id: 'overview', title: 'Overview', tokens: 100, evidence: [citation] }],
    });
    if (url === '/api/wiki/generate') { written = true; return reply({}); }
    return reply({ commit: 'c', shared: true, pages: [{ ...page, content: written
      ? { summary: 'Saves users [E1].', sections: [], citations: [citation] } : null }] });
  }));
  return calls;
}

afterEach(() => vi.unstubAllGlobals());
const index = vi.fn(async () => ({}) as never);

it('stays hidden when the server has not enabled the wiki', async () => {
  const calls = server(false);
  const { container } = render(<WikiPanel root="gh:x" onRunLexicalIndex={index} />);
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(container).toBeEmptyDOMElement();
});

it('sends nothing to the model until consent, then opens a cited source line', async () => {
  const calls = server();
  const user = userEvent.setup();
  render(<WikiPanel root="gh:x" onRunLexicalIndex={index} />);
  await user.click(await screen.findByRole('button', { name: 'Build wiki' }));
  expect(screen.getByText('Beta')).toBeInTheDocument();
  await user.click(await screen.findByRole('button', { name: 'Explain with AI' }));
  const generate = await screen.findByRole('button', { name: 'Generate pages' });
  expect(generate).toBeDisabled();
  expect(calls.some((call) => call.url === '/api/wiki/generate')).toBe(false);
  await user.click(screen.getByRole('checkbox'));
  await user.click(generate);
  await user.click((await screen.findAllByRole('button', { name: 'user.js:3-4' }))[0]);
  const shown = screen.getByRole('complementary', { name: 'Cited source' });
  expect(shown).toHaveTextContent('Highlighted: cited lines 3-4');
  expect([...shown.querySelectorAll('.code-line-match')].map((line) => line.getAttribute('data-line'))).toEqual(['3', '4']);
  expect(shown.querySelector('.tok-keyword')).toHaveTextContent('function');
  expect(calls.find((call) => call.url === '/api/wiki/generate')?.body).toMatchObject(
    { consent_digest: 'digest', consent_remote_source: true, consent_share: true });
});

it('renders markdown, hides a repeated summary and lists the page headings', async () => {
  const content = {
    summary: 'Calls `save` first [E1].',
    sections: [{ heading: 'Saving', body: 'Calls `save` first [E1].\n\n1. Then it stops [E1].' }],
    citations: [citation],
  };
  vi.stubGlobal('fetch', vi.fn(async (url: string) => new Response(JSON.stringify(
    url === '/api/wiki/config' ? { enabled: true, model: null, reason: 'off' }
      : url === '/api/wiki' ? { commit: 'c', shared: false, pages: [{ ...page, content }] }
        : { enabled: false, providers: [] }))));
  const user = userEvent.setup();
  const { container } = render(<WikiPanel root="gh:x" onRunLexicalIndex={index} />);
  await user.click(await screen.findByRole('button', { name: 'Build wiki' }));
  await screen.findByRole('complementary', { name: 'On this page' });
  expect(container.querySelector('.wiki-summary')).toBeNull();
  expect(container.querySelector('article code')).toHaveTextContent('save');
  expect(container.querySelector('article ol li')).toHaveTextContent('Then it stops');
  expect(screen.getAllByRole('button', { name: 'Saving' }).length).toBeGreaterThan(0);
});

it('asks a follow-up only after the excerpts are reviewed and confirmed', async () => {
  const bodies: Record<string, unknown>[] = [];
  const evidence = [{ ...citation, reason: 'lexical_match' }];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const reply = (data: object) => new Response(JSON.stringify(data), { status: 200 });
    if (url === '/api/wiki/config') return reply({ enabled: true, model: null, reason: 'off' });
    if (url === '/api/wiki') return reply({ commit: 'c', shared: false, pages: [page] });
    if (url === '/api/lexical/chat/config') return reply({ enabled: true, limits: { max_history_turns: 6, max_question_chars: 500 },
      providers: [{ id: 'gemini', state: 'configured', models: ['m'], remote: true, requires_allowlist: false }] });
    if (url === '/api/lexical/chat/preview') return reply({ status: 'ready', question: 'How?', evidence, evidence_count: 1,
      input_tokens_estimate: 10, snapshot_id: 's', evidence_digest: 'e', consent_digest: 'c', route_facts: ['GET /api/a (a.ts)'] });
    bodies.push(JSON.parse(String(init?.body)));
    return reply({ question: 'How?', status: 'answered', answer: 'It saves [src/user.js:L3-L4].',
      citations: [{ ...citation, chunk_id: 'x', reason: 'lexical_match', graph_evidence: [] }], stale_files: [] });
  }));
  const user = userEvent.setup();
  render(<WikiPanel root="gh:x" onRunLexicalIndex={index} />);
  await user.click(await screen.findByRole('button', { name: 'Build wiki' }));
  await user.type(await screen.findByRole('textbox', { name: 'Ask a follow-up question' }), 'How?');
  await user.click(screen.getByRole('button', { name: 'Review' }));
  const send = await screen.findByRole('button', { name: 'Send question' });
  expect(send).toBeDisabled();
  expect(screen.getByText(/GET \/api\/a/)).toBeInTheDocument();
  expect(bodies).toHaveLength(0);
  await user.click(screen.getByRole('checkbox'));
  await user.click(send);
  // The answer marks the sentence and lists the file once underneath.
  const sources = await screen.findAllByRole('button', { name: 'user.js:3-4' });
  expect(sources.map((button) => button.textContent)).toEqual(['1', '1 user.js:3-4']);
  await user.click(sources[0]);
  expect(screen.getByRole('complementary', { name: 'Cited source' })).toHaveTextContent('function save()');
  expect(bodies[0]).toMatchObject({ consent_remote_source: true, expected_consent_digest: 'c' });
});

it('joins neighbouring citations of one file and stitches its excerpts for the source view', () => {
  const excerpt = (id: string, from: number, code: string) =>
    ({ id, path: 'src/a.ts', start_line: from, end_line: from, excerpt_ranges: [[from, from]] as [number, number][], code });
  const lookup = buildCitationLookup([excerpt('E1', 2, 'two'), excerpt('E2', 9, 'nine')]
    .map((item) => ({ ...item, chunk_id: item.id, reason: '', graph_evidence: [] })));
  const joined = joinCitations(parseInlineSegments('Done [E2] [E1].', lookup)).filter((part) => part.kind === 'citation');
  expect(joined).toHaveLength(1);
  expect(joined[0].kind === 'citation' && joined[0].citation.excerpt_ranges).toEqual([[2, 2], [9, 9]]);
  expect(fileExcerpt('src/a.ts', [excerpt('E2', 9, 'nine'), excerpt('E1', 2, 'two')])).toEqual(
    { code: 'two\n... (L3-L8 omitted) ...\nnine', ranges: [[2, 2], [9, 9]] });
});

it('lays out a dense diagram in folder groups and keeps every connection readable as text', () => {
  const paths = Array.from({ length: 12 }, (_, i) => `src/${i < 6 ? 'article' : 'user'}/f${i}.ts`);
  const dense = { ...page, id: 'f', content: null, diagram: {
    nodes: paths.map((path) => ({ id: path, label: path.split('/').pop()!, path })),
    edges: paths.slice(1).map((path, i) => [paths[i], path] as [string, string]),
  } };
  const grouped = layoutFlow(dense, { group: true })!;
  expect(grouped.grouped).toBe(true);
  expect(grouped.nodes.map((node) => node.id)).toEqual(['group:article', 'group:user']);
  expect(grouped.edges.map((edge) => edge.id)).toEqual(['group:article>group:user']);
  expect(grouped.links).toHaveLength(11);
  expect(layoutFlow(dense)!.nodes).toHaveLength(12);
});

it('shows a diagram as a readable list on a phone-width screen', async () => {
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener: () => {}, removeEventListener: () => {} }));
  const onFile = vi.fn();
  const small = { ...page, id: 'f', content: null, diagram: {
    nodes: [{ id: 'a', label: 'a.ts', path: 'src/a.ts' }, { id: 'b', label: 'b.ts', path: 'src/b.ts' }],
    edges: [['a', 'b'] as [string, string]],
  } };
  render(<DiagramView page={small} onPage={() => {}} onFile={onFile} />);
  expect(screen.getByRole('list', { name: 'Diagram as a list' })).toBeTruthy();
  expect(screen.getByText('Uses: b.ts')).toBeTruthy();
  await userEvent.click(screen.getByRole('button', { name: 'b.ts' }));
  expect(onFile).toHaveBeenCalledWith('src/b.ts');
  vi.unstubAllGlobals();
});

it('after a provider failure keeps the reviewed excerpts and resends only on a new consent', async () => {
  let asked = 0;
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    const reply = (data: object) => new Response(JSON.stringify(data), { status: 200 });
    if (url === '/api/wiki/config') return reply({ enabled: true, model: null, reason: 'off' });
    if (url === '/api/wiki') return reply({ commit: 'c', shared: false, pages: [page] });
    if (url === '/api/lexical/chat/config') return reply({ enabled: true, limits: { max_history_turns: 6, max_question_chars: 500 },
      providers: [{ id: 'gemini', state: 'configured', models: ['m'], remote: true, requires_allowlist: false }] });
    if (url === '/api/lexical/chat/preview') return reply({ status: 'ready', question: 'How?',
      evidence: [{ ...citation, reason: 'lexical_match' }], evidence_count: 1, input_tokens_estimate: 10,
      snapshot_id: 's', evidence_digest: 'e', consent_digest: 'c' });
    asked += 1;
    return reply({ question: 'How?', status: 'provider_error', answer: '', message: 'Busy (HTTP 503).',
      citations: [], stale_files: [] });
  }));
  const user = userEvent.setup();
  render(<WikiPanel root="gh:x" onRunLexicalIndex={index} />);
  await user.click(await screen.findByRole('button', { name: 'Build wiki' }));
  await user.type(await screen.findByRole('textbox', { name: 'Ask a follow-up question' }), 'How?');
  await user.click(screen.getByRole('button', { name: 'Review' }));
  await user.click(await screen.findByRole('checkbox'));
  await user.click(screen.getByRole('button', { name: 'Send question' }));
  expect(await screen.findByText(/Busy \(HTTP 503\)/)).toBeInTheDocument();
  expect(screen.getByRole('checkbox')).not.toBeChecked();
  expect(screen.getByRole('button', { name: 'Send question' })).toBeDisabled();
  expect(asked).toBe(1);
});
