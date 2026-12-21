import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import RootApp from './RootApp';
import { report } from './test/fixture';

const { analyzeRepository, importGitHub, refreshGitHub, serverHealth } = vi.hoisted(() => ({
  analyzeRepository: vi.fn(), importGitHub: vi.fn(), refreshGitHub: vi.fn(), serverHealth: vi.fn(),
}));
vi.mock('./api/client', () => ({ analyzeRepository, importGitHub, refreshGitHub, serverHealth,
  lexicalStatus: vi.fn().mockResolvedValue({
    indexed: false, state: 'missing', file_count: 0, chunk_count: 0,
    configuration_stale: false, mode: 'lexical', lexical_ready: true,
  }),
  lexicalIndex: vi.fn() }));
vi.mock('./components/CodebaseChat', () => ({ CodebaseChat: () => <div>Codebase chat</div> }));
vi.mock('./components/ml/MLDashboard', () => ({ MLDashboard: () => <div>ML dashboard</div> }));
vi.mock('./components/GraphCanvas', () => ({ GraphCanvas: () => <div>Live dependency graph</div> }));

beforeEach(() => {
  window.location.hash = '/home';
  window.localStorage.clear();
  Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: 1440 });
  analyzeRepository.mockReset();
  importGitHub.mockReset();
  refreshGitHub.mockReset();
  serverHealth.mockReset();
  serverHealth.mockResolvedValue({ status: 'ok', version: '0.6.0', hosted: false });
});

it('shows the official PyPI package and copies each local setup command separately', async () => {
  const user = userEvent.setup();
  render(<RootApp />);
  const setup = screen.getByRole('region', { name: 'Run Studio locally' });
  expect(setup).toHaveTextContent('Python 3.12+');
  expect(setup).toHaveTextContent('http://127.0.0.1:8000');
  expect(screen.getByRole('link', { name: /View on PyPI/ })).toHaveAttribute('href', 'https://pypi.org/project/importtrail/');
  for (const command of ['pip install importtrail', 'importtrail-cli serve']) {
    expect(screen.getByText(command)).toBeVisible();
    const button = screen.getByRole('button', { name: `Copy ${command}` });
    await user.click(button);
    expect(await navigator.clipboard.readText()).toBe(command);
    expect(button).toHaveTextContent('Copied');
  }
});

it('keeps commands selectable if clipboard access is blocked', async () => {
  const user = userEvent.setup();
  const write = vi.spyOn(navigator.clipboard, 'writeText').mockRejectedValueOnce(new Error('Denied'));
  try {
    render(<RootApp />);
    await user.click(screen.getByRole('button', { name: 'Copy pip install importtrail' }));
    expect(await screen.findByText(/copy it manually/)).toBeVisible();
    expect(screen.getByText('pip install importtrail')).toBeVisible();
  } finally {
    write.mockRestore();
  }
});

it('runs the public demo through GitHub import and real analysis APIs', async () => {
  const snapshot = { repository_id: 'gh:demo', owner: 'sindresorhus', repo: 'js-types',
    commit: 'b'.repeat(40), requested_ref: 'main', file_count: 3, source_url: 'https://github.com/example' };
  importGitHub.mockResolvedValue(snapshot);
  analyzeRepository.mockResolvedValue({ ...report, root: snapshot.repository_id });
  const user = userEvent.setup();
  render(<RootApp />);
  await user.click(screen.getByRole('button', { name: /Try a small public GitHub demo/ }));
  expect(await screen.findAllByText('Live dependency graph')).toHaveLength(2);
  expect(importGitHub).toHaveBeenCalledWith('https://github.com/sindresorhus/js-types');
  expect(analyzeRepository).toHaveBeenCalledWith('gh:demo');
});

it('separates landing, Studio, documentation, and ML guidance', async () => {
  const user = userEvent.setup();
  render(<RootApp />);
  expect(screen.getByRole('heading', { name: /Follow the imports/ })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Open Studio ↗' }));
  expect(await screen.findByLabelText('Local repository path')).toBeInTheDocument();
  expect(screen.queryByRole('link', { name: /Change impact/ })).not.toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Documentation' }));
  expect(await screen.findByRole('heading', { name: 'Build with a clear map.' })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'ML insights' }));
  expect(await screen.findByRole('button', { name: 'Open Studio' })).toBeInTheDocument();
});

it('switches theme and persists the selected theme', async () => {
  const user = userEvent.setup();
  render(<RootApp />);
  await user.click(screen.getByRole('button', { name: 'Switch to dark theme' }));
  expect(document.documentElement.dataset.theme).toBe('dark');
  expect(window.localStorage.getItem('importtrail-theme')).toBe('dark');
});

it('previews real analysis and opens that result in Studio', async () => {
  analyzeRepository.mockResolvedValue(report);
  const user = userEvent.setup();
  render(<RootApp />);
  await user.type(await screen.findByLabelText('Local repository path'), 'C:\\sample');
  await user.click(screen.getByRole('button', { name: 'Preview graph' }));
  expect(await screen.findByRole('button', { name: /Explore this graph in Studio/ })).toBeInTheDocument();
  expect(screen.getByText('3')).toBeInTheDocument();
  expect(analyzeRepository).toHaveBeenCalledWith('C:\\sample');
  await user.click(screen.getByRole('button', { name: /Explore this graph in Studio/ }));
  expect(screen.getByText('Live dependency graph')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /Change impact/ })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Documentation' }));
  await user.click(screen.getByRole('button', { name: 'Studio' }));
  expect(screen.getByText('Live dependency graph')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /Change impact/ })).toBeInTheDocument();
  await user.click(screen.getByRole('link', { name: /Change impact/ }));
  expect(screen.getByText('Live dependency graph')).toBeInTheDocument();
  expect(screen.getByLabelText('Local repository path')).toBeInTheDocument();
});

it('shows an interactive GitHub demo in the hero without a duplicate local path form', async () => {
  const user = userEvent.setup();
  render(<RootApp />);
  expect(screen.queryByLabelText('Repository path')).not.toBeInTheDocument();
  expect(await screen.findByLabelText('Local repository path')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /Try a small public GitHub demo/ })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Explore documentation' }));
  expect(await screen.findByRole('heading', { name: 'Build with a clear map.' })).toBeInTheDocument();
});

it('hides local path actions in hosted mode across landing and Studio', async () => {
  serverHealth.mockResolvedValue({ status: 'ok', version: '0.6.0', hosted: true });
  const user = userEvent.setup();
  render(<RootApp />);
  expect(await screen.findByLabelText('Public GitHub repository URL')).toBeInTheDocument();
  expect(screen.queryByLabelText('Local repository path')).not.toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Open Studio ↗' }));
  expect(await screen.findByLabelText('Public GitHub repository URL')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Local repository' })).not.toBeInTheDocument();
});

it('shows unavailable retry state instead of assuming local mode when health check fails', async () => {
  serverHealth
    .mockRejectedValueOnce(new Error('offline'))
    .mockResolvedValueOnce({ status: 'ok', version: '0.6.0', hosted: false });
  const user = userEvent.setup();
  render(<RootApp />);
  expect(await screen.findByText(/Backend status unavailable/)).toBeInTheDocument();
  expect(screen.queryByLabelText('Local repository path')).not.toBeInTheDocument();
  await user.click(screen.getAllByRole('button', { name: 'Retry connection' })[0]);
  expect(await screen.findByLabelText('Local repository path')).toBeInTheDocument();
});

it('collapses Studio navigation without hiding the workspace', async () => {
  const user = userEvent.setup();
  render(<RootApp />);
  await user.click(screen.getByRole('button', { name: 'Open Studio ↗' }));
  await user.click(screen.getByRole('button', { name: 'Collapse sidebar' }));
  expect(screen.getByRole('button', { name: 'Expand sidebar' })).toBeInTheDocument();
  expect(screen.getByLabelText('Local repository path')).toBeInTheDocument();
});

it('preserves initial and re-analyzed Studio state across Documentation navigation', async () => {
  const firstReport = { ...report, root: 'C:\\first', diagnostics: [] };
  const secondReport = { ...report, root: 'C:\\second', files: [report.files[0]], edges: [], cycles: [] };
  analyzeRepository
    .mockResolvedValueOnce(firstReport)
    .mockResolvedValueOnce(secondReport);
  const user = userEvent.setup();
  render(<RootApp />);

  await user.click(screen.getByRole('button', { name: 'Open Studio ↗' }));
  const input = screen.getByLabelText('Local repository path');
  await user.type(input, 'C:\\first');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByText('Live dependency graph')).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Documentation' }));
  await user.click(screen.getByRole('button', { name: 'Studio' }));
  expect(screen.getByLabelText('Local repository path')).toHaveValue('C:\\first');
  expect(screen.getByText('Live dependency graph')).toBeInTheDocument();

  const reloadedInput = screen.getByLabelText('Local repository path');
  await user.clear(reloadedInput);
  await user.type(reloadedInput, 'C:\\second');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByText('Live dependency graph')).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Documentation' }));
  await user.click(screen.getByRole('button', { name: 'Studio' }));
  expect(screen.getByLabelText('Local repository path')).toHaveValue('C:\\second');
  expect(screen.getByText('Live dependency graph')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /Change impact/ })).toBeInTheDocument();
});

it('preserves the retry time on the hosted demo without suggesting a local path', async () => {
  const user = userEvent.setup();
  serverHealth.mockResolvedValue({ status: 'ok', version: '0.6.1', hosted: true });
  const message = 'GitHub API rate limit reached. Try again at Dec 20, 10:45:00 PM IST.';
  importGitHub.mockRejectedValue(new Error(message));
  render(<RootApp />);
  await user.click(screen.getByRole('button', { name: /Try a small public GitHub demo/ }));
  expect(await screen.findByText(message)).toBeVisible();
  expect(analyzeRepository).not.toHaveBeenCalled();
});

it('preserves workspace across ML insights, Docs, and Open Studio buttons, and resets intentionally', async () => {
  const snapshot = {
    repository_id: 'gh:persist', owner: 'sindresorhus', repo: 'js-types',
    commit: 'b'.repeat(40), requested_ref: 'main', file_count: 2,
    source_url: 'https://github.com/sindresorhus/js-types',
  };
  const ghReport = { ...report, root: 'gh:persist', diagnostics: [] };
  serverHealth.mockResolvedValue({ status: 'ok', version: '0.6.1', hosted: true });
  importGitHub.mockResolvedValue(snapshot);
  analyzeRepository.mockResolvedValue(ghReport);
  window.localStorage.clear();
  const user = userEvent.setup();
  render(<RootApp />);

  await user.click(screen.getByRole('button', { name: 'Open Studio ↗' }));
  expect(await screen.findByText(/public GitHub repositories are processed on this server/i)).toBeInTheDocument();
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/sindresorhus/js-types');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByText(/sindresorhus\/js-types/)).toBeInTheDocument();

  // Navigate to ML insights and click Open Studio (must preserve workspace!)
  await user.click(screen.getByRole('button', { name: 'ML insights' }));
  expect(await screen.findByText(/enabled on the server/i)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Open Studio' }));
  expect(await screen.findByText(/sindresorhus\/js-types/)).toBeInTheDocument();

  // Navigate to Documentation and click Open Studio ↗ (must preserve workspace!)
  await user.click(screen.getByRole('button', { name: 'Documentation' }));
  expect(await screen.findByText(/analyzes public GitHub repositories on the server/i)).toBeInTheDocument();
  await user.click(screen.getAllByRole('button', { name: 'Open Studio ↗' })[1]);
  await user.click(screen.getAllByRole('button', { name: 'Open Studio ↗' })[0]);
  expect(await screen.findByText(/sindresorhus\/js-types/)).toBeInTheDocument();

  // Verify no sensitive data or snapshot IDs are persisted in localStorage
  expect(Object.keys(window.localStorage).filter((k) => k !== 'importtrail-theme')).toEqual([]);

  // Intentional New analysis resets cleanly
  await user.click(screen.getByRole('button', { name: 'New analysis' }));
  expect(await screen.findByText(/Enter a public GitHub repository URL/)).toBeInTheDocument();
});

it('handles expired GitHub snapshot gracefully during refresh', async () => {
  const snapshot = {
    repository_id: 'gh:expired', owner: 'sindresorhus', repo: 'js-types',
    commit: 'b'.repeat(40), requested_ref: 'main', file_count: 2,
    source_url: 'https://github.com/sindresorhus/js-types',
  };
  const ghReport = { ...report, root: 'gh:expired', diagnostics: [] };
  serverHealth.mockResolvedValue({ status: 'ok', version: '0.6.1', hosted: true });
  importGitHub.mockResolvedValue(snapshot);
  analyzeRepository.mockResolvedValue(ghReport);
  refreshGitHub.mockRejectedValue(new Error('Unknown or expired repository snapshot'));
  const user = userEvent.setup();
  render(<RootApp />);

  await user.click(screen.getByRole('button', { name: 'Open Studio ↗' }));
  await user.type(screen.getByLabelText('Public GitHub repository URL'), 'https://github.com/sindresorhus/js-types');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByText(/sindresorhus\/js-types/)).toBeInTheDocument();

  await user.click(screen.getByRole('button', { name: 'Refresh branch' }));
  expect(await screen.findByRole('alert')).toHaveTextContent(/expired or is no longer available/i);
  expect(screen.queryByRole('button', { name: 'Refresh branch' })).not.toBeInTheDocument();
});
