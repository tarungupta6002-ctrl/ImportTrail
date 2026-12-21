import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { StudioPage as App } from './StudioPage';
import { impactReport, report } from './test/fixture';

const { analyzeRepository, analyzeImpact, importGitHub, refreshGitHub } = vi.hoisted(() => ({
  analyzeRepository: vi.fn(), analyzeImpact: vi.fn(), importGitHub: vi.fn(), refreshGitHub: vi.fn(),
}));
vi.mock('./api/client', () => ({ analyzeRepository, analyzeImpact, importGitHub, refreshGitHub,
  lexicalStatus: vi.fn().mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, mode: 'lexical', lexical_ready: true,
  }),
  lexicalIndex: vi.fn(),
  githubSource: (_snapshot: object, path: string) => `https://github.com/example/demo/blob/${'b'.repeat(40)}/${path}` }));
vi.mock('./components/CodebaseChat', () => ({ CodebaseChat: () => <div>Codebase chat</div> }));
vi.mock('./components/ml/MLDashboard', () => ({ MLDashboard: () => <div>ML dashboard</div> }));
vi.mock('./components/GraphCanvas', () => ({
  GraphCanvas: ({ onSelect }: { onSelect: (id: string) => void }) =>
    <><button onClick={() => onSelect('a.ts')}>Select a.ts</button>
      <button onClick={() => onSelect('package:react')}>Select package</button></>,
}));

beforeEach(() => { analyzeRepository.mockReset(); analyzeImpact.mockReset(); importGitHub.mockReset(); refreshGitHub.mockReset(); });

it('imports a public GitHub snapshot and opens commit-pinned source details', async () => {
  const snapshot = { repository_id: 'gh:test', owner: 'example', repo: 'demo',
    commit: 'b'.repeat(40), requested_ref: 'main', file_count: 2,
    source_url: `https://github.com/example/demo/tree/${'b'.repeat(40)}` };
  importGitHub.mockResolvedValue(snapshot);
  analyzeRepository.mockResolvedValue({ ...report, root: snapshot.repository_id });
  const user = userEvent.setup();
  render(<App />);
  await user.click(screen.getByRole('button', { name: 'GitHub repository' }));
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/demo');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByText('Select a.ts')).toBeInTheDocument();
  expect(analyzeRepository).toHaveBeenCalledWith('gh:test');
  await user.click(screen.getByText('Select a.ts'));
  expect(screen.getByRole('link', { name: /View at analyzed commit/ })).toHaveAttribute('href',
    `https://github.com/example/demo/blob/${'b'.repeat(40)}/a.ts`);
});

it('loads a repository, shows its findings, and selects a file', async () => {
  analyzeRepository.mockResolvedValue(report);
  const user = userEvent.setup();
  render(<App />);

  await user.type(screen.getByLabelText('Local repository path'), 'C:\\sample');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));

  expect(await screen.findByText('Select a.ts')).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: /Circular dependencies/ })).toBeInTheDocument();
  expect(screen.getByText('Unresolved import: ./missing')).toBeInTheDocument();
  await user.click(screen.getByText('Select a.ts'));
  expect(screen.getByRole('complementary', { name: 'Node details' })).toHaveTextContent('./missing');
  expect(screen.getByRole('button', { name: /Source files/ })).toHaveAttribute('aria-expanded', 'true');
  await user.click(screen.getByRole('button', { name: /Source files/ }));
  expect(screen.getByRole('button', { name: /Files/ })).toHaveAttribute('aria-expanded', 'false');
  await user.click(screen.getByRole('button', { name: /Inspector/ }));
  expect(screen.queryByRole('complementary', { name: 'Node details' })).not.toBeInTheDocument();
});

it('shows loading while analysis is in progress', async () => {
  let resolve!: (value: typeof report) => void;
  analyzeRepository.mockReturnValue(new Promise((resolvePromise) => { resolve = resolvePromise; }));
  const user = userEvent.setup();
  render(<App />);

  await user.type(screen.getByLabelText('Local repository path'), 'C:\\bad');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(screen.getByRole('status')).toHaveTextContent('Scanning and analyzing');
  expect(screen.getByRole('button', { name: 'GitHub repository' })).toBeDisabled();
  resolve(report);
  expect(await screen.findByText('Select a.ts')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'GitHub repository' })).toBeEnabled();
});

it('asks for a path before contacting the backend', async () => {
  const user = userEvent.setup();
  render(<App />);
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(screen.getByRole('alert')).toHaveTextContent('Enter an absolute repository path.');
  expect(analyzeRepository).not.toHaveBeenCalled();
});

it('analyzes impact only for a selected source file', async () => {
  analyzeRepository.mockResolvedValue(report);
  analyzeImpact.mockResolvedValue(impactReport);
  const user = userEvent.setup();
  render(<App />);

  await user.type(screen.getByLabelText('Local repository path'), 'C:\\sample');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  await user.click(await screen.findByText('Select package'));
  expect(screen.queryByRole('button', { name: 'Analyze Impact' })).not.toBeInTheDocument();
  await user.click(screen.getByText('Select a.ts'));
  await user.click(screen.getByRole('button', { name: 'Analyze Impact' }));

  expect(analyzeImpact).toHaveBeenCalledWith('C:\\sample', 'a.ts');
  expect(await screen.findByText('a.ts → b.ts')).toBeInTheDocument();
});

it('invalidates pending impact requests when refreshing a GitHub snapshot', async () => {
  const snapshot = { repository_id: 'gh:test', owner: 'example', repo: 'demo',
    commit: 'b'.repeat(40), requested_ref: 'main', file_count: 2,
    source_url: `https://github.com/example/demo/tree/${'b'.repeat(40)}` };
  const refreshedSnapshot = { ...snapshot, commit: 'c'.repeat(40) };
  let resolveImpact!: (value: typeof impactReport) => void;
  importGitHub.mockResolvedValue(snapshot);
  refreshGitHub.mockResolvedValue(refreshedSnapshot);
  analyzeRepository.mockResolvedValue({ ...report, root: snapshot.repository_id });
  analyzeImpact.mockReturnValue(new Promise((resolve) => { resolveImpact = resolve; }));
  const user = userEvent.setup();
  render(<App />);

  await user.click(screen.getByRole('button', { name: 'GitHub repository' }));
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/demo');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  await user.click(await screen.findByText('Select a.ts'));
  await user.click(screen.getByRole('button', { name: 'Analyze Impact' }));
  expect(screen.getByText('Analyzing impact…')).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Refresh branch' }));
  expect(await screen.findByText(`example/demo @ ${'c'.repeat(12)}`)).toBeInTheDocument();
  expect(screen.queryByText('Analyzing impact…')).not.toBeInTheDocument();

  resolveImpact(impactReport);
  await Promise.resolve();
  expect(screen.queryByText('a.ts → b.ts')).not.toBeInTheDocument();
});

it('keeps previous snapshot and report if analysis fails during GitHub refresh', async () => {
  const snapshot = { repository_id: 'gh:test', owner: 'example', repo: 'demo',
    commit: 'b'.repeat(40), requested_ref: 'main', file_count: 2,
    source_url: `https://github.com/example/demo/tree/${'b'.repeat(40)}` };
  const refreshedSnapshot = { ...snapshot, commit: 'c'.repeat(40) };
  importGitHub.mockResolvedValue(snapshot);
  refreshGitHub.mockResolvedValue(refreshedSnapshot);
  analyzeRepository
    .mockResolvedValueOnce({ ...report, root: snapshot.repository_id })
    .mockRejectedValueOnce(new Error('Re-analysis failed'));
  const user = userEvent.setup();
  render(<App />);

  await user.click(screen.getByRole('button', { name: 'GitHub repository' }));
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/example/demo');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByText(`example/demo @ ${'b'.repeat(12)}`)).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Refresh branch' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Re-analysis failed');
  expect(screen.getByText(`example/demo @ ${'b'.repeat(12)}`)).toBeInTheDocument();
  expect(screen.queryByText(`example/demo @ ${'c'.repeat(12)}`)).not.toBeInTheDocument();
  expect(screen.getByText('Select a.ts')).toBeInTheDocument();
});

it('clears selection via Escape except when typing in a text input', async () => {
  analyzeRepository.mockResolvedValue(report);
  const user = userEvent.setup();
  render(<App />);

  const input = screen.getByLabelText('Local repository path');
  await user.type(input, 'C:\\sample');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  await user.click(await screen.findByText('Select a.ts'));
  expect(screen.getByRole('complementary', { name: 'Node details' })).toBeInTheDocument();

  await user.click(input);
  await user.keyboard('{Escape}');
  expect(screen.getByRole('complementary', { name: 'Node details' })).toBeInTheDocument();

  input.blur();
  await user.keyboard('{Escape}');
  expect(screen.queryByRole('complementary', { name: 'Node details' })).not.toBeInTheDocument();
});
