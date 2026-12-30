/** Collapsible evidence preview drawer with exact redacted excerpts and digest-bound consent. */
import type { ChatProvider, ChatTurn, EvidencePreviewResponse, GitHubSnapshot } from '../../api/types';
import { githubSource } from '../../api/client';
import { CodeSnippet } from '../CodeSnippet';
import { ChevronDownIcon, ChevronRightIcon } from '../Icons';
import { InfoTooltip } from '../InfoTooltip';
import { ABSTENTION_LABEL, CONFIDENCE_LABEL, RETRIEVAL_LABEL, SEMANTIC_FALLBACK_LABEL, formatLineRanges, friendlyReason } from './chatFormatting';

interface Props {
  preview: EvidencePreviewResponse;
  previewIsFresh: boolean;
  previewReady: boolean;
  requiresPreviewFirst: boolean;
  conflictNotice: string | null;
  boundedHistory: ChatTurn[];
  showPreviewHistory: boolean;
  onToggleHistory: () => void;
  expandedIds: Record<string, boolean>;
  onToggleItem: (id: string) => void;
  provider: ChatProvider;
  chosenModel: string;
  isRemoteProvider: boolean;
  providerUsable: boolean;
  consent: boolean;
  needsConsentRetry: boolean;
  consentInputRef: React.RefObject<HTMLInputElement | null>;
  onConsentChange: (checked: boolean) => void;
  busy: boolean;
  onSend: () => void;
  /** Leave semantic mode and preview the same question with keyword search. */
  onUseKeywordOnly?: () => void;
  github?: GitHubSnapshot | null;
  sourceFiles: string[];
  onFocusFile: (path: string) => void;
  cardRef?: React.RefObject<HTMLDivElement | null>;
}

export function EvidencePreviewDrawer({
  preview, previewIsFresh, previewReady, requiresPreviewFirst, conflictNotice,
  boundedHistory, showPreviewHistory, onToggleHistory, expandedIds, onToggleItem,
  provider, chosenModel, isRemoteProvider, providerUsable, consent, needsConsentRetry,
  consentInputRef, onConsentChange, busy, onSend, onUseKeywordOnly, github, sourceFiles, onFocusFile, cardRef,
}: Props) {
  const semantic = preview.semantic;
  const confidence = semantic?.confidence ? CONFIDENCE_LABEL[semantic.confidence] : null;
  const isWeak = semantic?.confidence === 'weak' && preview.evidence.length > 0;
  const suggestions = (
    <ul className="chat-suggestions">
      <li>Ask about one specific behaviour instead of a broad topic.</li>
      <li>Name a function, class or variable you expect to be involved.</li>
      <li>Name a file or folder, for example <code>src/auth</code>.</li>
    </ul>
  );
  const keywordButton = semantic?.applied && onUseKeywordOnly && (
    <div className="chat-inline-actions">
      <button type="button" className="button button-secondary" disabled={busy} onClick={onUseKeywordOnly}>
        Use keyword search instead
      </button>
    </div>
  );
  return (
    <>
      {!previewIsFresh && (
        <div className="chat-stale-preview-banner" role="status">
          <span>
            Inputs changed since this preview. Consent was cleared — click{' '}
            <strong>{requiresPreviewFirst ? 'Refresh preview' : 'Preview evidence'}</strong> to inspect the updated excerpts before sending.
          </span>
        </div>
      )}
      <div ref={cardRef} className="chat-preview-card" aria-label="Evidence preview">
        <div className="chat-preview-head">
          <div>
            <p className="eyebrow">EVIDENCE PREVIEW · ZERO AI CALLS</p>
            <h3 className="font-semibold">{isWeak ? 'Possibly related code' : 'Review what will be shared'}</h3>
          </div>
          <div className="chat-preview-chips">
            <span className="chat-meta-chip">{RETRIEVAL_LABEL[preview.retrieval] ?? preview.retrieval}</span>
            {preview.direction && <span className="chat-meta-chip">Traversal: {preview.direction}</span>}
            <span className="chat-meta-chip">{provider}{chosenModel ? ` · ${chosenModel}` : ''}</span>
            <span className="chat-meta-chip info-label-inline">
              <span>~{preview.input_tokens_estimate.toLocaleString()} input tokens</span>
              <InfoTooltip
                label="About input tokens"
                text="Conservative size estimate (with a safety margin, not a guaranteed provider tokenizer count). Actual billed tokens may differ slightly by model."
              />
            </span>
            {preview.hints_accepted > 0 && (
              <span className="chat-meta-chip chat-meta-chip-accent">
                {preview.hints_accepted} browser hint{preview.hints_accepted === 1 ? '' : 's'} used
              </span>
            )}
            {preview.hints_rejected > 0 && (
              <span className="chat-meta-chip">{preview.hints_rejected} hint{preview.hints_rejected === 1 ? '' : 's'} ignored</span>
            )}
          </div>
        </div>
        {conflictNotice && (
          <div className="chat-conflict-banner" role="alert">{conflictNotice}</div>
        )}
        {confidence && (
          <div className="info-label-inline">
            <span className={`chat-confidence ${confidence.chip}`}>{confidence.title}</span>
            <InfoTooltip label="About evidence confidence" text={confidence.help} />
          </div>
        )}
        {semantic?.fallback_reason && (
          <p className="chat-fallback-note" role="status">{SEMANTIC_FALLBACK_LABEL[semantic.fallback_reason]}</p>
        )}
        {isWeak && (
          <div className="chat-insufficient-box" role="status">
            <strong>This evidence is incomplete</strong>
            <p>The code below may be related, but it is not enough to support an answer. Nothing was sent to {provider}, and it cannot be sent to an AI from here. You can read the code yourself, or try a clearer question:</p>
            {suggestions}
            {keywordButton}
          </div>
        )}
        {preview.stale_files.length > 0 && (
          <p className="chat-warning-note">Stale files excluded: {preview.stale_files.join(', ')}. Refresh index for up-to-date results.</p>
        )}
        {boundedHistory.length > 0 && (
          <div className="chat-history-disclosure">
            <button
              type="button"
              className="chat-disclosure-toggle"
              aria-expanded={showPreviewHistory}
              onClick={onToggleHistory}
            >
              {showPreviewHistory ? <ChevronDownIcon width={14} height={14} /> : <ChevronRightIcon width={14} height={14} />}
              <span>Also sharing {boundedHistory.length} prior conversation {boundedHistory.length === 1 ? 'turn' : 'turns'} as untrusted context</span>
            </button>
            {showPreviewHistory && (
              <ul className="chat-history-preview-list">
                {boundedHistory.map((turn, idx) => (
                  <li key={idx}>
                    <strong>{turn.role === 'user' ? 'You' : 'Assistant'}:</strong>{' '}
                    <span>{turn.content.length > 260 ? `${turn.content.slice(0, 260)}…` : turn.content}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
        {preview.status === 'insufficient_evidence' && !isWeak ? (
          <div className="chat-insufficient-box" role="status">
            <strong>Not enough code evidence found</strong>
            <p>{preview.message || ABSTENTION_LABEL[preview.abstention_reason ?? 'no_evidence']}</p>
            {semantic?.applied ? <>
              <p>Nothing was sent to {provider}. To get a better match:</p>
              {suggestions}
              {keywordButton}
            </> : <p className="text-xs">Nothing was sent to {provider}. Try mentioning a specific file, function, or concept.</p>}
          </div>
        ) : preview.status === 'retrieval_error' ? (
          <div className="chat-error-box" role="alert">
            <strong>Preview unavailable</strong>
            <p>{preview.message || 'Could not retrieve evidence from the index.'}</p>
          </div>
        ) : (
          <>
            <ul className="chat-evidence-list">
              {preview.evidence.map((item) => {
                const isOpen = Boolean(expandedIds[item.id]);
                const rangeText = formatLineRanges(item.start_line, item.end_line, item.excerpt_ranges);
                return (
                  <li key={item.id} className="chat-evidence-item">
                    <div className="chat-evidence-header">
                      <div className="chat-evidence-title">
                        <span className="chat-ev-id">{item.id}</span>
                        {github && sourceFiles.includes(item.path) ? (
                          <a className="citation-link font-mono text-xs" href={githubSource(github, item.path, item.start_line, item.end_line)} target="_blank" rel="noopener noreferrer">
                            {item.path}:{rangeText} ↗
                          </a>
                        ) : (
                          <button type="button" className="citation-link font-mono text-xs" onClick={() => onFocusFile(item.path)}>
                            {item.path}:{rangeText}
                          </button>
                        )}
                        {item.symbol_name && <span className="chat-symbol-tag">{item.symbol_name}</span>}
                        <span className="chat-reason-tag">{friendlyReason(item.reason)}</span>
                      </div>
                      <div className="chat-evidence-actions">
                        {sourceFiles.includes(item.path) && (
                          <button type="button" className="citation-link text-xs" onClick={() => onFocusFile(item.path)}>
                            Show in graph
                          </button>
                        )}
                        <button
                          type="button"
                          className="ml-expand-btn"
                          aria-expanded={isOpen}
                          onClick={() => onToggleItem(item.id)}
                        >
                          {isOpen ? 'Hide excerpt' : 'Show excerpt'}
                        </button>
                      </div>
                    </div>
                    {item.graph_evidence && item.graph_evidence.length > 0 && (
                      <div className="chat-graph-steps">
                        {item.graph_evidence.slice(0, 3).map((step, sIdx) => (
                          <span key={sIdx} className="chat-graph-step">
                            {step.dependency_source}:{step.line} → {step.dependency_target} ({step.specifier})
                          </span>
                        ))}
                      </div>
                    )}
                    {item.call_edges && item.call_edges.length > 0 && (
                      <p className="chat-call-summary">
                        Calls: {item.call_edges.slice(0, 4).map((edge) => edge.via_symbol).join(', ')}
                      </p>
                    )}
                    {isOpen && (
                      <CodeSnippet
                        code={item.code}
                        filePath={item.path}
                        startLine={item.start_line}
                        excerptRanges={item.excerpt_ranges}
                        compact={false}
                      />
                    )}
                  </li>
                );
              })}
            </ul>
            {preview.route_facts && (
              <div className="chat-wiki-context">
                <strong>Also sent: full request addresses computed from the code</strong>
                {preview.route_facts.map((fact) => <p key={fact}><code>{fact}</code></p>)}
              </div>
            )}
            {preview.wiki_context && (
              <div className="chat-wiki-context">
                <strong>Also sent: wiki summaries (AI-written background, not evidence)</strong>
                {preview.wiki_context.map((text) => <p key={text}>{text}</p>)}
              </div>
            )}
            {isRemoteProvider && !isWeak && (
              <div className="chat-consent-footer">
                <label className={`chat-consent-label${needsConsentRetry && !consent ? ' chat-consent-attn' : ''}`}>
                  <input
                    ref={consentInputRef}
                    type="checkbox"
                    checked={consent}
                    disabled={!previewReady || busy}
                    onChange={(event) => onConsentChange(event.target.checked)}
                  />
                  <span>
                    I confirm sending the {preview.evidence_count} redacted {preview.evidence_count === 1 ? 'excerpt' : 'excerpts'} above
                    {' '}(~{preview.input_tokens_estimate.toLocaleString()} tokens
                    {boundedHistory.length > 0 ? `, plus ${boundedHistory.length} prior ${boundedHistory.length === 1 ? 'turn' : 'turns'}` : ''})
                    {' '}to <strong>{provider}</strong>{chosenModel ? ` (${chosenModel})` : ''} for this question only.
                  </span>
                </label>
                <button
                  type="button"
                  className="button button-primary"
                  disabled={busy || !previewReady || !consent || !providerUsable || !chosenModel}
                  onClick={onSend}
                >
                  Send question to AI
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </>
  );
}
