import { act, render } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { report } from '../test/fixture';
import { DiagnosticsPanel } from './DiagnosticsPanel';

afterEach(() => {
  window.location.hash = '';
});

describe('DiagnosticsPanel disclosure', () => {
  it('starts collapsed with issue count and severity summary', () => {
    const { container } = render(<DiagnosticsPanel report={report} />);
    const details = container.querySelector('details.diagnostics-disclosure');
    expect(details).toBeInTheDocument();
    expect(details).not.toHaveAttribute('open');
    expect(container.querySelector('.diagnostics-summary')).toHaveTextContent('Diagnostics & cycles');
    expect(container.querySelector('.diagnostics-summary')).toHaveTextContent('1 cycle');
  });

  it('auto-expands when openSignal increments or hash navigates to diagnostics', () => {
    const { container, rerender } = render(<DiagnosticsPanel report={report} openSignal={0} />);
    const details = container.querySelector('details.diagnostics-disclosure');
    expect(details).not.toHaveAttribute('open');

    rerender(<DiagnosticsPanel report={report} openSignal={1} />);
    expect(details).toHaveAttribute('open');

    const fresh = render(<DiagnosticsPanel report={report} openSignal={0} />);
    const freshDetails = fresh.container.querySelector('details.diagnostics-disclosure');
    expect(freshDetails).not.toHaveAttribute('open');
    act(() => {
      window.location.hash = '#studio-diagnostics';
      window.dispatchEvent(new HashChangeEvent('hashchange'));
    });
    expect(freshDetails).toHaveAttribute('open');
  });
});
