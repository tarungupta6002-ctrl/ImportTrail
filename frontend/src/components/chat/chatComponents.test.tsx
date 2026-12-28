import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createRef } from 'react';
import { describe, expect, it, vi } from 'vitest';
import { ChatComposer } from './ChatComposer';
import { ChatSettingsDrawer } from './ChatSettingsDrawer';
import { STARTER_QUESTIONS } from './chatFormatting';

describe('ChatComposer', () => {
  it('submits on Enter, inserts newline on Shift+Enter, and fills starter pills', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const onSubmit = vi.fn();
    const onClear = vi.fn();

    const { rerender } = render(
      <ChatComposer
        value=""
        onChange={onChange}
        onSubmit={onSubmit}
        onClear={onClear}
        disabled={false}
        busy={false}
        busyAction={null}
        maxLength={500}
        showSearchButton={false}
        showPreviewButton={true}
        requiresPreviewFirst={true}
        hasPreview={false}
        askDisabled={false}
        clearLabel="Clear conversation"
        showStarters={true}
      />,
    );

    await user.click(screen.getByRole('button', { name: STARTER_QUESTIONS[0] }));
    expect(onChange).toHaveBeenCalledWith(STARTER_QUESTIONS[0]);

    rerender(
      <ChatComposer
        value="How does auth work?"
        onChange={onChange}
        onSubmit={onSubmit}
        onClear={onClear}
        disabled={false}
        busy={false}
        busyAction={null}
        maxLength={500}
        showSearchButton={false}
        showPreviewButton={true}
        requiresPreviewFirst={true}
        hasPreview={false}
        askDisabled={false}
        clearLabel="Clear conversation"
        showStarters={false}
      />,
    );

    const textarea = screen.getByLabelText('Codebase question');
    expect(screen.getByText('19/500 chars')).toBeInTheDocument();
    await user.type(textarea, '{Shift>}{Enter}{/Shift}');
    expect(onSubmit).not.toHaveBeenCalled();
    await user.type(textarea, '{Enter}');
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });
});

describe('ChatSettingsDrawer', () => {
  it('closes on Escape and emits Graph traversal direction changes', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onDirectionChange = vi.fn();
    const consentInputRef = createRef<HTMLInputElement>();

    render(
      <ChatSettingsDrawer
        open={true}
        onToggleOpen={vi.fn()}
        onClose={onClose}
        groundingText="GraphRAG (keyword + dependencies)"
        useLexicalForChat={true}
        browserSemanticActive={false}
        browserSemanticCount={0}
        browserFallbackNotice={null}
        historyCount={2}
        maxHistoryTurns={6}
        hosted={true}
        provider="gemini"
        chosenModel="gemini-2.0-flash"
        model="gemini-2.0-flash"
        providers={null}
        chatConfig={{
          hosted: true,
          enabled: true,
          providers: [
            { id: 'gemini', state: 'configured', models: ['gemini-2.0-flash'], remote: true, requires_allowlist: true },
          ],
          limits: {
            session_daily: 10,
            ip_daily: 20,
            global_daily: 200,
            max_concurrent: 4,
            timeout_seconds: 25,
            max_question_chars: 1000,
            max_context_chars: 8000,
            max_history_turns: 6,
            max_output_chars: 4000,
          },
        }}
        providerUsable={true}
        mustPickAllowlisted={true}
        allowlistedModels={['gemini-2.0-flash']}
        useGraph={true}
        direction={null}
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
        onGraphChange={vi.fn()}
        onDirectionChange={onDirectionChange}
        isRemoteProvider={true}
        maxContextChars={8000}
        consent={false}
        needsConsentRetry={false}
        consentInputRef={consentInputRef}
        onConsentChange={vi.fn()}
      />,
    );

    await user.selectOptions(screen.getByLabelText('Graph traversal direction'), 'dependents');
    expect(onDirectionChange).toHaveBeenCalledWith('dependents');

    await user.keyboard('{Escape}');
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
