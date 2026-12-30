import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import { WikiPanel } from './WikiPanel';

vi.mock('@xyflow/react', () => ({ ReactFlow: () => null, Background: () => null, Controls: () => null }));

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
  await user.click(await screen.findByRole('button', { name: 'Explain with AI' }));
  const generate = await screen.findByRole('button', { name: 'Generate pages' });
  expect(generate).toBeDisabled();
  expect(calls.some((call) => call.url === '/api/wiki/generate')).toBe(false);
  await user.click(screen.getByRole('checkbox'));
  await user.click(generate);
  await user.click(await screen.findByRole('button', { name: 'E1' }));
  expect(screen.getByRole('complementary', { name: 'Cited source' })).toHaveTextContent('3function save() {4}');
  expect(calls.find((call) => call.url === '/api/wiki/generate')?.body).toMatchObject(
    { consent_digest: 'digest', consent_remote_source: true, consent_share: true });
});
