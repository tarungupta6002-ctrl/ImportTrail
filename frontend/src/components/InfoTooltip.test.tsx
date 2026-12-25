import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { InfoTooltip } from './InfoTooltip';

describe('InfoTooltip', () => {
  it('opens on hover, closes on mouseleave when unpinned, and links aria-describedby', async () => {
    render(<InfoTooltip label="About score" text="Higher means closer." />);
    const trigger = screen.getByRole('button', { name: 'About score' });
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();

    fireEvent.mouseEnter(trigger.parentElement!);
    const tip = screen.getByRole('tooltip');
    expect(tip).toHaveTextContent('Higher means closer.');
    expect(trigger).toHaveAttribute('aria-expanded', 'true');
    expect(trigger).toHaveAttribute('aria-describedby', tip.id);

    fireEvent.mouseLeave(trigger.parentElement!);
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
  });

  it('opens on keyboard focus and closes on Escape', async () => {
    const user = userEvent.setup();
    render(<InfoTooltip label="About groups" text="How many groups to create." />);
    const trigger = screen.getByRole('button', { name: 'About groups' });

    await user.tab();
    expect(trigger).toHaveFocus();
    expect(screen.getByRole('tooltip')).toHaveTextContent('How many groups to create.');

    await user.keyboard('{Escape}');
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
  });

  it('pins open on tap/click and closes on outside pointerdown', async () => {
    const user = userEvent.setup();
    render(
      <div>
        <InfoTooltip label="About similarity" text="Shared unusual words." />
        <button type="button">Outside</button>
      </div>,
    );
    const trigger = screen.getByRole('button', { name: 'About similarity' });
    await user.click(trigger);
    expect(screen.getByRole('tooltip')).toBeInTheDocument();

    // Moving mouse away should not dismiss a tapped/pinned tooltip.
    fireEvent.mouseLeave(trigger.parentElement!);
    expect(screen.getByRole('tooltip')).toBeInTheDocument();

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Outside' }));
    expect(screen.queryByRole('tooltip')).not.toBeInTheDocument();
  });

  it('renders in a document.body portal with a directional arrow', async () => {
    const user = userEvent.setup();
    const { container } = render(<InfoTooltip label="About portal" text="Positioned outside overflow clipping." />);
    const trigger = screen.getByRole('button', { name: 'About portal' });

    await user.click(trigger);
    const tip = screen.getByRole('tooltip');
    expect(container.contains(tip)).toBe(false);
    expect(document.body.contains(tip)).toBe(true);
    expect(tip.querySelector('.info-tip-arrow')).not.toBeNull();
    expect(tip.className).toMatch(/info-tip-(right|left|top|bottom)/);
  });
});
