import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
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
});
