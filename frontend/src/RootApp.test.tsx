import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import RootApp from './RootApp';
import { report } from './test/fixture';

const { analyzeRepository, importGitHub } = vi.hoisted(() => ({ analyzeRepository: vi.fn(), importGitHub: vi.fn() }));
vi.mock('./api/client', () => ({ analyzeRepository, importGitHub }));
vi.mock('./components/CodebaseChat', () => ({ CodebaseChat: () => <div>Codebase chat</div> }));
vi.mock('./components/ml/MLDashboard', () => ({ MLDashboard: () => <div>ML dashboard</div> }));
vi.mock('./components/GraphCanvas', () => ({ GraphCanvas: () => <div>Live dependency graph</div> }));

beforeEach(() => {
  window.location.hash = '/home';
  window.localStorage.clear();
  analyzeRepository.mockReset();
  importGitHub.mockReset();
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
  await user.type(screen.getByLabelText('Local repository path'), 'C:\\sample');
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

it('uses live analysis in the hero repository preview', async () => {
  analyzeRepository.mockResolvedValue(report);
  const user = userEvent.setup();
  render(<RootApp />);
  await user.type(screen.getByLabelText('Repository path'), 'C:\\sample');
  await user.click(screen.getByRole('button', { name: 'Analyze locally' }));
  expect(await screen.findAllByText('Live dependency graph')).toHaveLength(2);
  expect(analyzeRepository).toHaveBeenCalledWith('C:\\sample');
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
