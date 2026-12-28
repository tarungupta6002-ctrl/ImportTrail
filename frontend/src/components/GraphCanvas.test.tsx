import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { report } from '../test/fixture';
import { GraphCanvas } from './GraphCanvas';

beforeAll(() => {
  if (typeof globalThis.ResizeObserver === 'undefined') {
    globalThis.ResizeObserver = class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  }
});

afterEach(() => {
  Object.defineProperty(window, 'innerWidth', { value: 1024, configurable: true });
});

describe('GraphCanvas Phase 3.4d UX', () => {
  it('shows selected node neighborhood bar with one-click caller/dependency jumps', async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(<GraphCanvas report={report} selectedId="a.ts" onSelect={onSelect} />);

    const bar = screen.getByLabelText('Selected node connections');
    expect(bar).toHaveTextContent('a.ts');
    expect(bar).toHaveTextContent('1 caller');
    expect(bar).toHaveTextContent('2 deps');

    const jumpBtn = screen.getByRole('button', { name: '→ package:react' });
    await user.click(jumpBtn);
    expect(onSelect).toHaveBeenCalledWith('package:react');
  });

  it('collapses secondary filters into a Filters popover on mobile viewports and closes on Escape', async () => {
    Object.defineProperty(window, 'innerWidth', { value: 390, configurable: true });
    const user = userEvent.setup();
    render(<GraphCanvas report={report} selectedId="a.ts" onSelect={vi.fn()} />);

    const toggle = screen.getByRole('button', { name: /Filters/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('checkbox', { name: 'Cycles only' })).not.toBeInTheDocument();

    await user.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    await user.click(screen.getByRole('checkbox', { name: 'Cycles only' }));
    expect(screen.getByRole('button', { name: /Filters \(1\)/i })).toBeInTheDocument();

    await user.keyboard('{Escape}');
    expect(screen.queryByRole('checkbox', { name: 'Cycles only' })).not.toBeInTheDocument();
  });
});
