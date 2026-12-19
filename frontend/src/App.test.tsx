import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, it, vi } from 'vitest';
import { StudioPage as App } from './StudioPage';
import { impactReport, report } from './test/fixture';

const { analyzeRepository, analyzeImpact } = vi.hoisted(() => ({
  analyzeRepository: vi.fn(), analyzeImpact: vi.fn(),
}));
vi.mock('./api/client', () => ({ analyzeRepository, analyzeImpact }));
vi.mock('./components/CodebaseChat', () => ({ CodebaseChat: () => <div>Codebase chat</div> }));
vi.mock('./components/GraphCanvas', () => ({
  GraphCanvas: ({ onSelect }: { onSelect: (id: string) => void }) =>
    <><button onClick={() => onSelect('a.ts')}>Select a.ts</button>
      <button onClick={() => onSelect('package:react')}>Select package</button></>,
}));

beforeEach(() => { analyzeRepository.mockReset(); analyzeImpact.mockReset(); });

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
  resolve(report);
  expect(await screen.findByText('Select a.ts')).toBeInTheDocument();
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
