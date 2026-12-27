import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import {
  bestMatchRegionIndex,
  CodeSnippet,
  findMatchRegions,
  selectCompactWindow,
} from './CodeSnippet';

describe('CodeSnippet smart compact preview', () => {
  it('keeps short snippets intact without omission markers', () => {
    const code = 'export function add(a: number, b: number) {\n  return a + b;\n}';
    render(<CodeSnippet code={code} startLine={10} highlightLines={[11]} compact maxCompactLines={14} />);
    expect(screen.queryByText(/earlier line/)).not.toBeInTheDocument();
    expect(screen.queryByText(/more line/)).not.toBeInTheDocument();
    expect(screen.getByText('11')).toHaveClass('code-line-no-match');
  });

  it('centers compact preview around deep matching lines and preserves original line numbers', () => {
    const lines = Array.from({ length: 90 }, (_, idx) => {
      const ln = 305 + idx;
      if (ln === 365) return '  const subtotal = items.reduce((sum, x) => sum + x.price, 0);';
      if (ln === 366) return '  const trustedCheckoutTotal = subtotal + shipping - discount;';
      return `  const step${ln} = ${ln};`;
    });
    const code = lines.join('\n');
    const win = selectCompactWindow(code, 305, [365, 366], 14);
    expect(win.isWindowed).toBe(true);
    expect(win.startLine).toBeLessThanOrEqual(365);
    expect(win.endLine).toBeGreaterThanOrEqual(366);
    expect(win.omittedBefore).toBeGreaterThan(0);
    expect(win.omittedAfter).toBeGreaterThan(0);

    const { container } = render(
      <CodeSnippet code={code} startLine={305} highlightLines={[365, 366]} compact maxCompactLines={14} />,
    );
    expect(container.querySelector('[data-line="365"]')).toHaveClass('code-line-match');
    expect(container.querySelector('[data-line="366"]')).toHaveClass('code-line-match');
    expect(screen.getByText(/earlier lines/)).toBeInTheDocument();
    expect(screen.getByText(/more lines/)).toBeInTheDocument();
    // Copy-paste safety: <code> contains no line number gutter.
    expect(container.querySelector('.code-line-gutter')).toBeInTheDocument();
    expect(container.querySelector('code')?.textContent).not.toContain('\n365\n');
  });

  it('prefers denser non-comment match regions over an earlier comment-only match', () => {
    const lines = Array.from({ length: 60 }, (_, idx) => {
      const ln = 1 + idx;
      if (ln === 4) return '  // calculate checkout totals later';
      if (ln === 40) return '  const subtotal = computeSubtotal(items);';
      if (ln === 41) return '  const checkoutTotal = subtotal + tax;';
      return `  const x${ln} = ${ln};`;
    });
    const code = lines.join('\n');
    const regions = findMatchRegions(code, 1, [4, 40, 41]);
    expect(regions).toHaveLength(2);
    expect(bestMatchRegionIndex(regions)).toBe(1);
    expect(bestMatchRegionIndex(regions, 4)).toBe(0);
    const win = selectCompactWindow(code, 1, [4, 40, 41], 14);
    expect(win.startLine).toBeLessThanOrEqual(40);
    expect(win.endLine).toBeGreaterThanOrEqual(41);
  });

  it('falls back cleanly to top of chunk when no lines are highlighted', () => {
    const code = Array.from({ length: 40 }, (_, i) => `const line${i + 1} = ${i};`).join('\n');
    const win = selectCompactWindow(code, 100, [], 14);
    expect(win.startLine).toBe(100);
    expect(win.endLine).toBe(113);
    expect(win.omittedBefore).toBe(0);
    expect(win.omittedAfter).toBe(26);
  });

  it('copies pure code, copies file path with lines, handles clipboard errors, and toggles line wrap', async () => {
    const user = userEvent.setup();
    const code = 'export function add(a: number, b: number) {\n  return a + b;\n}';
    const { container } = render(
      <CodeSnippet code={code} filePath="src/math.ts" startLine={10} />,
    );

    const copyCodeBtn = screen.getByRole('button', { name: 'Copy code' });
    await user.click(copyCodeBtn);
    expect(await navigator.clipboard.readText()).toBe(code);
    expect(copyCodeBtn).toHaveTextContent('Copied');

    const copyPathBtn = screen.getByRole('button', { name: 'Copy path src/math.ts:L10-L12' });
    await user.click(copyPathBtn);
    expect(await navigator.clipboard.readText()).toBe('src/math.ts:L10-L12');
    expect(copyPathBtn).toHaveTextContent('Path copied');

    const wrapBtn = screen.getByRole('button', { name: 'Wrap' });
    expect(wrapBtn).toHaveAttribute('aria-pressed', 'false');
    await user.click(wrapBtn);
    expect(wrapBtn).toHaveAttribute('aria-pressed', 'true');
    expect(wrapBtn).toHaveTextContent('Wrapped');
    expect(container.querySelector('.code-snippet-lines')).toHaveClass('code-wrap');

    const writeSpy = vi.spyOn(navigator.clipboard, 'writeText').mockRejectedValueOnce(new Error('Denied'));
    try {
      await user.click(copyCodeBtn);
      expect(await screen.findByText(/Copy failed — select manually/)).toBeInTheDocument();
    } finally {
      writeSpy.mockRestore();
    }
  });

  it('enables line wrapping by default on small mobile viewports and lets users toggle horizontal scroll', async () => {
    const prevWidth = window.innerWidth;
    Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: 390 });
    try {
      const user = userEvent.setup();
      const { container } = render(
        <CodeSnippet code="const longLine = 'abcdefghijklmnopqrstuvwxyz';" filePath="src/mobile.ts" startLine={1} />,
      );
      const wrapBtn = screen.getByRole('button', { name: 'Wrapped' });
      expect(wrapBtn).toHaveAttribute('aria-pressed', 'true');
      expect(container.querySelector('.code-snippet-lines')).toHaveClass('code-wrap');

      await user.click(wrapBtn);
      expect(wrapBtn).toHaveAttribute('aria-pressed', 'false');
      expect(wrapBtn).toHaveTextContent('Wrap');
      expect(container.querySelector('.code-snippet-lines')).not.toHaveClass('code-wrap');
    } finally {
      Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: prevWidth });
    }
  });

  it('preserves exact non-contiguous source line numbers for packed excerpts', async () => {
    const user = userEvent.setup();
    const packed = [
      'export function checkout(a: number) {',
      '  const x = a;',
      '... (L12-L39 omitted) ...',
      '  const total = x + 5;',
      '  return total;',
      '}',
    ].join('\n');
    const ranges: [number, number][] = [[10, 11], [40, 42]];
    const { container } = render(
      <CodeSnippet code={packed} filePath="src/checkout.ts" startLine={10} excerptRanges={ranges} />,
    );
    expect(container.querySelector('[data-line="10"]')).toBeInTheDocument();
    expect(container.querySelector('[data-line="11"]')).toBeInTheDocument();
    expect(container.querySelector('[data-line="40"]')).toBeInTheDocument();
    expect(container.querySelector('[data-line="42"]')).toBeInTheDocument();
    expect(container.querySelector('[data-line="12"]')).not.toBeInTheDocument();
    const copyPathBtn = screen.getByRole('button', { name: 'Copy path src/checkout.ts:L10-L11, L40-L42' });
    await user.click(copyPathBtn);
    expect(await navigator.clipboard.readText()).toBe('src/checkout.ts:L10-L11, L40-L42');
  });
});
