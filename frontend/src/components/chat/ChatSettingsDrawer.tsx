/** Collapsible single-line settings bar for AI Chat provider, model, and GraphRAG options. */
import { useEffect } from 'react';
import type { ChatConfig, ChatProvider, ProviderDetail, TraversalDirection } from '../../api/types';
import { ChevronDownIcon, ChevronRightIcon } from '../Icons';
import { InfoTooltip } from '../InfoTooltip';
import { STATE_LABEL } from './chatFormatting';

const ALL_PROVIDERS: ChatProvider[] = ['ollama', 'gemini', 'openai', 'groq', 'openrouter'];

interface Props {
  open: boolean;
  onToggleOpen: () => void;
  onClose: () => void;
  groundingText: string;
  useLexicalForChat: boolean;
  browserSemanticActive: boolean;
  browserSemanticCount: number;
  browserFallbackNotice: string | null;
  historyCount: number;
  maxHistoryTurns: number;
  hosted: boolean;
  provider: ChatProvider;
  chosenModel: string;
  model: string;
  providers: Record<ChatProvider, ProviderDetail> | null;
  chatConfig: ChatConfig | null;
  providerUsable: boolean;
  mustPickAllowlisted: boolean;
  allowlistedModels: string[];
  useGraph: boolean;
  direction: TraversalDirection | null;
  onProviderChange: (next: ChatProvider) => void;
  onModelChange: (next: string) => void;
  onGraphChange: (next: boolean) => void;
  onDirectionChange: (next: TraversalDirection | null) => void;
  isRemoteProvider: boolean;
  maxContextChars: number;
  consent: boolean;
  needsConsentRetry: boolean;
  consentInputRef: React.RefObject<HTMLInputElement | null>;
  onConsentChange: (checked: boolean) => void;
  semanticSlot?: React.ReactNode;
}

export function ChatSettingsDrawer({
  open, onToggleOpen, onClose, groundingText, useLexicalForChat,
  browserSemanticActive, browserSemanticCount, browserFallbackNotice,
  historyCount, maxHistoryTurns, hosted, provider, chosenModel, model,
  providers, chatConfig, providerUsable, mustPickAllowlisted, allowlistedModels,
  useGraph, direction, onProviderChange, onModelChange, onGraphChange, onDirectionChange,
  isRemoteProvider, maxContextChars, consent, needsConsentRetry, consentInputRef, onConsentChange,
  semanticSlot,
}: Props) {
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, open]);

  return (
    <div className="chat-settings-shell">
      <div className="chat-settings-bar">
        <div className="chat-settings-summary">
          <span className="chat-grounding-pill">
            <span className="chat-grounding-text">
              <strong>{groundingText}</strong>
            </span>
            {useLexicalForChat && (
              <InfoTooltip
                label="About grounding mode"
                text={browserSemanticActive
                  ? `Reusing ${browserSemanticCount} local meaning-search snippets already loaded in ML Insights, combined with code import/call links. No extra download occurs.`
                  : 'GraphRAG searches code keywords and follows verified import/call links between files so answers include connected code. Optional: load browser semantic search in ML Insights.'}
              />
            )}
          </span>
          <span className="chat-meta-chip">
            {provider}{chosenModel ? ` · ${chosenModel}` : ''}
          </span>
          {useLexicalForChat && (
            <span className="chat-history-badge info-label-inline" aria-label="Conversation history count">
              <span>History: {historyCount}/{maxHistoryTurns} turns</span>
              <InfoTooltip
                label="About conversation history"
                text="Recent questions and answers kept so follow-up questions make sense. Any shared turns are always disclosed in Evidence Preview before sending."
              />
            </span>
          )}
        </div>
        <button
          type="button"
          className="chat-settings-toggle"
          aria-expanded={open}
          aria-controls="chat-settings-panel"
          onClick={onToggleOpen}
        >
          {open ? <ChevronDownIcon width={14} height={14} /> : <ChevronRightIcon width={14} height={14} />}
          <span>Settings</span>
        </button>
      </div>

      {semanticSlot}

      {browserFallbackNotice && (
        <p className="chat-fallback-note" role="status">{browserFallbackNotice}</p>
      )}

      {!useLexicalForChat && isRemoteProvider && (
        <label className={`chat-consent-inline${needsConsentRetry && !consent ? ' chat-consent-attn' : ''}`}>
          <input
            ref={consentInputRef}
            type="checkbox"
            checked={consent}
            onChange={(event) => onConsentChange(event.target.checked)}
          />
          <span>
            I consent to send up to 6 retrieved code excerpts (up to {maxContextChars} chars) from this repository to {provider} for this question.
            {needsConsentRetry && !consent && ' (Re-confirm consent to retry your last question.)'}
          </span>
        </label>
      )}

      {open && (
        <div id="chat-settings-panel" className="chat-settings-panel">
          {useLexicalForChat && !browserSemanticActive && (
            <p className="chat-browser-hint">
              Using keyword GraphRAG (no embedding model downloaded automatically). Load browser semantic search in <strong>ML Insights</strong> if you want hybrid meaning + keyword retrieval.
            </p>
          )}
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <label className="text-sm">Provider
              <select
                aria-label="Provider"
                value={provider}
                onChange={(event) => onProviderChange(event.target.value as ChatProvider)}
                className="input mt-1 w-full"
              >
                {ALL_PROVIDERS.map((item) => {
                  const cfgItem = useLexicalForChat ? chatConfig?.providers.find((entry) => entry.id === item) : undefined;
                  const detail = cfgItem ? { state: cfgItem.state } : providers?.[item];
                  const disabled = Boolean(detail && detail.state !== 'available' && detail.state !== 'configured');
                  const label = detail
                    ? STATE_LABEL[detail.state]
                    : (item === 'ollama' ? (hosted ? 'Local setup required' : 'Checking…') : 'Checking…');
                  return <option key={item} value={item} disabled={disabled}>{item} · {label}</option>;
                })}
              </select>
            </label>
            <label className="text-sm sm:col-span-1 lg:col-span-2">Chat model
              {mustPickAllowlisted && allowlistedModels.length > 0 ? (
                <select
                  aria-label="Chat model"
                  value={allowlistedModels.includes(model) ? model : allowlistedModels[0]}
                  disabled={!providerUsable}
                  onChange={(event) => onModelChange(event.target.value)}
                  className="input mt-1 w-full"
                >
                  {allowlistedModels.map((entry) => <option key={entry} value={entry}>{entry}</option>)}
                </select>
              ) : (
                <input
                  aria-label="Chat model"
                  value={model}
                  disabled={(!providerUsable && Boolean(providers || chatConfig)) || mustPickAllowlisted}
                  onChange={(event) => onModelChange(event.target.value)}
                  placeholder={mustPickAllowlisted ? 'Server allowlist required' : 'Model available in the selected service'}
                  className="input mt-1 w-full"
                />
              )}
            </label>
          </div>
          {useLexicalForChat && (
            <div className="chat-settings-row">
              <label className="chat-graph-toggle">
                <input
                  type="checkbox"
                  checked={useGraph}
                  onChange={(event) => onGraphChange(event.target.checked)}
                />
                <span>Include related callers &amp; dependencies (GraphRAG)</span>
              </label>
              {useGraph && (
                <label className="chat-direction-label">
                  <span>Traversal</span>
                  <select
                    aria-label="Graph traversal direction"
                    className="input chat-direction-select"
                    value={direction ?? 'auto'}
                    onChange={(event) => {
                      const val = event.target.value;
                      onDirectionChange(val === 'auto' ? null : (val as TraversalDirection));
                    }}
                  >
                    <option value="auto">Auto (from question)</option>
                    <option value="dependencies">Dependencies (callees)</option>
                    <option value="dependents">Dependents (callers)</option>
                    <option value="both">Both directions</option>
                  </select>
                </label>
              )}
            </div>
          )}
          {(useLexicalForChat ? Boolean(chatConfig) : Boolean(providers)) && !providerUsable && (
            <p className="chat-warning-note" role="status">
              {hosted
                ? 'No hosted AI chat provider and model allowlist are currently configured. Keyword search works without API keys.'
                : 'Selected provider is unavailable. Start Ollama locally or configure a provider API key.'}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
