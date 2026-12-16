import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import { report } from '../test/fixture';
import { DetailsPanel } from './DetailsPanel';

it('shows source locations, unresolved imports, exports, and diagnostics', () => {
  render(<DetailsPanel report={report} selectedId="a.ts" />);

  expect(screen.getByText('Line 2 · import')).toBeInTheDocument();
  expect(screen.getByText('./missing')).toBeInTheDocument();
  expect(screen.getByText('unresolved')).toBeInTheDocument();
  expect(screen.getByText('Line 4 · declaration: value')).toBeInTheDocument();
  expect(screen.getByText('./styles.css')).toBeInTheDocument();
  expect(screen.getByText('asset → styles.css')).toBeInTheDocument();
  expect(screen.getByText('Line 2: Unresolved import: ./missing')).toBeInTheDocument();
});

it('shows actual importers for an external package', () => {
  render(<DetailsPanel report={report} selectedId="package:react" />);
  expect(screen.getByText('a.ts:3')).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'react' })).toBeInTheDocument();
});
