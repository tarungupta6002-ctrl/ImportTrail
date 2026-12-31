import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { SourceTree } from './SourceTree';

describe('SourceTree', () => {
  it('distinguishes duplicate filenames inside collapsible folders and selects the exact path', async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(
      <SourceTree
        files={['src/app/index.ts', 'src/lib/index.ts', 'src/lib/util.ts']}
        selectedId="src/lib/index.ts"
        onSelect={onSelect}
      />,
    );

    const appIndex = screen.getByTitle('src/app/index.ts');
    const libIndex = screen.getByTitle('src/lib/index.ts');
    expect(appIndex).toBeInTheDocument();
    expect(libIndex).toHaveAttribute('aria-current', 'true');

    await user.click(appIndex);
    expect(onSelect).toHaveBeenCalledWith('src/app/index.ts');

    // Collapsing folder hides its files cleanly and reopening restores them.
    const libFolder = screen.getByTitle('src/lib');
    await user.click(libFolder);
    expect(screen.queryByTitle('src/lib/util.ts')).not.toBeInTheDocument();
    await user.click(libFolder);
    expect(screen.getByTitle('src/lib/util.ts')).toBeInTheDocument();
  });
});
