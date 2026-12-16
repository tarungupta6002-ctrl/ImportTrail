import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import { impactReport } from '../test/fixture';
import { ImpactPanel } from './ImpactPanel';

it('shows impact counts and the shortest chain', () => {
  render(<ImpactPanel report={impactReport} loading={false} error={null} />);

  expect(screen.getByText('Potential static impact based on imports. Runtime behavior may differ.')).toBeInTheDocument();
  expect(screen.getByText('a.ts → b.ts')).toBeInTheDocument();
  expect(screen.getAllByText('1', { selector: 'strong' })).toHaveLength(2);
});

it('shows an empty impact result', () => {
  render(<ImpactPanel report={{ ...impactReport, direct_count: 0, total_count: 0, direct_dependents: [], affected_files: [] }} loading={false} error={null} />);
  expect(screen.getByText('No dependent source files found.')).toBeInTheDocument();
});

it('shows loading and errors', () => {
  const { rerender } = render(<ImpactPanel report={null} loading error={null} />);
  expect(screen.getByRole('status')).toHaveTextContent('Finding dependent files');
  rerender(<ImpactPanel report={null} loading={false} error="Changed file is not a scanned source file" />);
  expect(screen.getByRole('alert')).toHaveTextContent('not a scanned source file');
});
