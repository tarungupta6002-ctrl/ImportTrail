import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it, vi } from 'vitest';
import { StudioPage as App } from './StudioPage';

afterEach(() => vi.unstubAllGlobals());

it('shows a backend validation error in the page', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: false, status: 422, json: async () => ({ detail: 'Invalid repository path' }),
  }));
  const user = userEvent.setup();
  render(<App />);

  await user.type(screen.getByLabelText('Local repository path'), 'C:\\bad');
  await user.click(screen.getByRole('button', { name: 'Analyze repository' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Invalid repository path');
});
