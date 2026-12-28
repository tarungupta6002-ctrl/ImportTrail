/** Auto-growing conversational composer with Enter-to-submit, Shift+Enter newline, and starter pills. */
import { useEffect, useRef } from 'react';
import { STARTER_QUESTIONS } from './chatFormatting';

interface Props {
  value: string;
  onChange: (next: string) => void;
  onSubmit: () => void;
  onCancel?: () => void;
  onClear: () => void;
  onSearch?: () => void;
  onPreview?: () => void;
  disabled: boolean;
  busy: boolean;
  busyAction: 'index' | 'search' | 'preview' | 'ask' | null;
  maxLength: number;
  showSearchButton: boolean;
  showPreviewButton: boolean;
  requiresPreviewFirst: boolean;
  hasPreview: boolean;
  askDisabled: boolean;
  clearLabel: string;
  showStarters: boolean;
  inputRef?: React.RefObject<HTMLTextAreaElement | null>;
}

export function ChatComposer({
  value, onChange, onSubmit, onCancel, onClear, onSearch, onPreview,
  disabled, busy, busyAction, maxLength, showSearchButton, showPreviewButton,
  requiresPreviewFirst, hasPreview, askDisabled, clearLabel, showStarters, inputRef,
}: Props) {
  const localRef = useRef<HTMLTextAreaElement | null>(null);
  const ref = inputRef ?? localRef;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 132)}px`;
  }, [ref, value]);

  return (
    <div className="chat-composer-shell">
      {showStarters && !value && (
        <div className="chat-starters" aria-label="Suggested questions">
          {STARTER_QUESTIONS.map((q) => (
            <button
              key={q}
              type="button"
              className="chat-starter-pill"
              disabled={disabled || busy}
              onClick={() => {
                onChange(q);
                ref.current?.focus();
              }}
            >
              {q}
            </button>
          ))}
        </div>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          onSubmit();
        }}
        className="chat-composer-form"
      >
        <textarea
          ref={ref}
          rows={1}
          aria-label="Codebase question"
          value={value}
          maxLength={maxLength}
          disabled={disabled || busy}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              if (!busy && !disabled && value.trim()) onSubmit();
            }
          }}
          placeholder="Ask a question about this codebase… (Enter to submit, Shift+Enter for new line)"
          className="input chat-composer-input"
        />
        <div className="chat-composer-footer">
          <span className="chat-char-count" aria-live="off">
            {value.length > 0 ? `${value.length}/${maxLength} chars` : 'Enter to send · Shift+Enter newline'}
          </span>
          <div className="chat-composer-actions">
            {showSearchButton && onSearch && (
              <button type="button" onClick={onSearch} disabled={busy || disabled} className="button button-secondary">
                Search
              </button>
            )}
            {requiresPreviewFirst ? (
              <button type="submit" disabled={askDisabled || !value.trim()} className="button button-primary">
                {hasPreview ? 'Refresh preview' : 'Preview evidence'}
              </button>
            ) : (
              <>
                {showPreviewButton && onPreview && (
                  <button
                    type="button"
                    disabled={busy || disabled || !value.trim()}
                    onClick={onPreview}
                    className="button button-secondary"
                  >
                    Preview evidence
                  </button>
                )}
                <button type="submit" disabled={askDisabled} className="button button-primary">
                  {showPreviewButton ? 'Ask AI' : 'Ask'}
                </button>
              </>
            )}
            {busy && busyAction !== 'index' && onCancel && (
              <button type="button" onClick={onCancel} className="button button-secondary">
                Cancel
              </button>
            )}
            <button type="button" disabled={busy} onClick={onClear} className="button button-ghost">
              {clearLabel}
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
