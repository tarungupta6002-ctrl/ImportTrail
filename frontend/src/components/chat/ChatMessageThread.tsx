/** Conversational AI message thread with safe JSX Markdown, clickable citation pills,
 * auto-collapsed shared evidence, intelligent auto-scroll, and Edit & Resubmit. */
import { useEffect, useMemo, useRef, useState } from 'react';
import type { AnswerCitation, AnswerResponse, EvidenceItem, GitHubSnapshot } from '../../api/types';
import { githubSource } from '../../api/client';
import { CodeSnippet } from '../CodeSnippet';
import { ChevronDownIcon, ChevronRightIcon } from '../Icons';
import { InfoTooltip } from '../InfoTooltip';
import {
  ABSTENTION_LABEL,
  CONFIDENCE_LABEL,
  ERROR_CODE_FRIENDLY,
  RETRIEVAL_LABEL,
  buildCitationLookup,
  compactCitationLabel,
  formatLineRanges,
  friendlyProviderError,
  friendlyReason,
  parseInlineSegments,
  parseMarkdownBlocks,
  uniqueCitations,
} from './chatFormatting';

export interface AnswerRecord {
  response: AnswerResponse;
  evidenceById: Record<string, EvidenceItem>;
  usedBrowserHints: boolean;
}

interface Props {
  answers: AnswerRecord[];
  expandedCitationIds: Record<string, boolean>;
  onToggleCitation: (citeKey: string) => void;
  onExpandCitation: (citeKey: string) => void;
  github?: GitHubSnapshot | null;
  sourceFiles: string[];
  onFocusFile: (path: string) => void;
  busy: boolean;
  requiresPreviewFirst: boolean;
  onRetryQuestion: (question: string) => void;
  onEditResubmit: (question: string) => void;
  liveSlot?: React.ReactNode;
}

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to execCommand fallback.
  }
  try {
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}

function SafeInlineText({
  text,
  lookup,
  onCitationClick,
}: {
  text: string;
  lookup: Map<string, AnswerCitation>;
  onCitationClick: (citation: AnswerCitation) => void;
}) {
  const segments = parseInlineSegments(text, lookup);
  return (
    <>
      {segments.map((seg, idx) => {
        if (seg.kind === 'bold') return <strong key={idx}>{seg.value}</strong>;
        if (seg.kind === 'code') return <code key={idx} className="chat-inline-code">{seg.value}</code>;
        if (seg.kind === 'citation') {
          const fullRange = formatLineRanges(seg.citation.start_line, seg.citation.end_line, seg.citation.excerpt_ranges);
          return (
            <button
              key={idx}
              type="button"
              className="chat-cite-pill"
              title={`${seg.citation.path}:${fullRange}`}
              onClick={() => onCitationClick(seg.citation)}
            >
              {compactCitationLabel(seg.citation)}
            </button>
          );
        }
        return <span key={idx}>{seg.value}</span>;
      })}
    </>
  );
}

function SafeCodeBlock({ lang, code }: { lang: string; code: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle');
  return (
    <div className="chat-md-codeblock">
      <div className="chat-md-codehead">
        <span>{lang || 'code'}</span>
        <button
          type="button"
          className="code-action-btn"
          onClick={() => {
            void copyText(code).then((ok) => {
              setStatus(ok ? 'copied' : 'failed');
              window.setTimeout(() => setStatus('idle'), 1800);
            });
          }}
        >
          {status === 'copied' ? 'Copied' : status === 'failed' ? 'Copy failed' : 'Copy'}
        </button>
      </div>
      <pre className="chat-md-pre"><code>{code}</code></pre>
    </div>
  );
}

function SafeMarkdownBody({
  text,
  citations,
  onCitationClick,
}: {
  text: string;
  citations: AnswerCitation[];
  onCitationClick: (citation: AnswerCitation) => void;
}) {
  const lookup = useMemo(() => buildCitationLookup(citations), [citations]);
  const blocks = useMemo(() => parseMarkdownBlocks(text), [text]);
  return (
    <div className="chat-md-body">
      {blocks.map((block, idx) => {
        if (block.kind === 'codeblock') {
          return <SafeCodeBlock key={idx} lang={block.lang} code={block.code} />;
        }
        if (block.kind === 'list') {
          return (
            <ul key={idx} className="chat-md-list">
              {block.items.map((item, liIdx) => (
                <li key={liIdx}>
                  <SafeInlineText text={item} lookup={lookup} onCitationClick={onCitationClick} />
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={idx} className="chat-response">
            {block.lines.map((line, lIdx) => (
              <span key={lIdx}>
                {lIdx > 0 && <br />}
                <SafeInlineText text={line} lookup={lookup} onCitationClick={onCitationClick} />
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}

export function ChatMessageThread({
  answers,
  expandedCitationIds,
  onToggleCitation,
  onExpandCitation,
  github,
  sourceFiles,
  onFocusFile,
  busy,
  onRetryQuestion,
  onEditResubmit,
  liveSlot,
}: Props) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null);
  const [evidenceOpenByIdx, setEvidenceOpenByIdx] = useState<Record<number, boolean>>({});
  const [copyStateByIdx, setCopyStateByIdx] = useState<Record<number, 'copied' | 'failed' | undefined>>({});

  function updateScrollState() {
    const el = scrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = distance <= 72;
    stickToBottomRef.current = nearBottom;
    setShowScrollBottom(!nearBottom && el.scrollHeight > el.clientHeight + 40);
  }

  function scrollToBottom(smooth = true) {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottomRef.current = true;
    setShowScrollBottom(false);
    if (typeof el.scrollTo === 'function') {
      el.scrollTo({ top: el.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
    } else {
      el.scrollTop = el.scrollHeight;
    }
  }

  useEffect(() => {
    if (!stickToBottomRef.current) {
      updateScrollState();
      return;
    }
    const el = scrollRef.current;
    if (!el) return;
    if (typeof el.scrollTo === 'function') {
      el.scrollTo({ top: el.scrollHeight, behavior: 'auto' });
    } else {
      el.scrollTop = el.scrollHeight;
    }
    setShowScrollBottom(false);
  }, [answers.length, liveSlot]);

  function citationLink(path: string, start: number, end: number, label?: string, ranges?: [number, number][]) {
    const text = label ?? `${path}:${formatLineRanges(start, end, ranges)}`;
    return github && sourceFiles.includes(path) ? (
      <a className="citation-link" href={githubSource(github, path, start, end)} target="_blank" rel="noopener noreferrer">
        {text} ↗
      </a>
    ) : sourceFiles.includes(path) ? (
      <button type="button" className="citation-link" onClick={() => onFocusFile(path)}>{text}</button>
    ) : (
      <span>{text}</span>
    );
  }

  function handleInlineCitationClick(index: number, citation: AnswerCitation) {
    const citeKey = `${index}:${citation.id}:${citation.path}:${citation.start_line}`;
    onExpandCitation(citeKey);
    setHighlightedKey(citeKey);
    window.setTimeout(() => {
      const target = document.getElementById(`cite-${citeKey.replace(/[^A-Za-z0-9_-]/g, '-')}`);
      if (target && typeof target.scrollIntoView === 'function') {
        target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }, 30);
    window.setTimeout(() => {
      setHighlightedKey((current) => (current === citeKey ? null : current));
    }, 2000);
  }

  return (
    <div className="chat-thread-shell">
      <div
        ref={scrollRef}
        className="chat-thread"
        aria-label="Conversation"
        onScroll={updateScrollState}
      >
        {answers.map((record, index) => {
          const answer = record.response;
          const isInsufficient = answer.status === 'insufficient_evidence';
          const isError = answer.status === 'provider_error' || answer.status === 'retrieval_error';
          const retrievalLabel = answer.retrieval === 'lexical'
            ? 'grounded on keyword search (FTS5 · BM25)'
            : (RETRIEVAL_LABEL[answer.retrieval] ?? answer.retrieval);
          const sharedEvidence = Object.values(record.evidenceById);
          const isEvidenceOpen = Boolean(evidenceOpenByIdx[index]);
          const copyState = copyStateByIdx[index];
          const dedupedCitations = uniqueCitations(answer.citations);

          return (
            <div key={index} className="chat-exchange">
              <div className="chat-bubble chat-bubble-user">
                <span className="chat-bubble-role">You</span>
                <p className="chat-question">{answer.question}</p>
              </div>
              <article className={`chat-bubble chat-bubble-assistant${isInsufficient ? ' chat-bubble-insufficient' : isError ? ' chat-bubble-error' : ''}`}>
                <div className="chat-assistant-meta">
                  <span className="chat-bubble-role">
                    {isInsufficient ? 'Insufficient evidence' : isError ? 'Could not answer' : 'Assistant'}
                  </span>
                  {answer.semantic?.confidence && (
                    <span className="info-label-inline">
                      <span className={`chat-confidence ${CONFIDENCE_LABEL[answer.semantic.confidence].chip}`}>
                        {CONFIDENCE_LABEL[answer.semantic.confidence].title}
                      </span>
                      <InfoTooltip label="About evidence confidence" text={CONFIDENCE_LABEL[answer.semantic.confidence].help} />
                    </span>
                  )}
                  <span className="chat-meta-sub info-label-inline">
                    <span>
                      AI answer · {retrievalLabel}
                      {' · '}{answer.provider}{answer.model ? `/${answer.model}` : ''}
                      {answer.input_tokens_estimate ? ` · ~${answer.input_tokens_estimate.toLocaleString()} tokens` : ''}
                    </span>
                    {answer.input_tokens_estimate ? (
                      <InfoTooltip
                        label="About token estimate"
                        text="Conservative size estimate (not a guaranteed provider tokenizer count) of the shared code and context sent to the AI provider."
                      />
                    ) : null}
                  </span>
                </div>
                {isInsufficient ? (
                  <div className="chat-insufficient-body">
                    <p className="chat-response whitespace-pre-wrap">{answer.answer}</p>
                    <p className="text-xs chat-muted-text">
                      {answer.message || ABSTENTION_LABEL[answer.abstention_reason ?? 'no_evidence']}
                    </p>
                    {!busy && (
                      <div className="chat-inline-actions">
                        <button
                          type="button"
                          className="button button-secondary"
                          onClick={() => onEditResubmit(answer.question)}
                        >
                          Edit &amp; resubmit
                        </button>
                      </div>
                    )}
                  </div>
                ) : isError ? (
                  <div className="chat-error-body">
                    <p className="chat-response">
                      {friendlyProviderError(answer.error_code, answer.message)}
                    </p>
                    {answer.message && answer.error_code && answer.message !== ERROR_CODE_FRIENDLY[answer.error_code] && (
                      <p className="text-xs chat-muted-text">Details: {answer.message}</p>
                    )}
                    {!busy && (
                      <div className="chat-inline-actions">
                        <button
                          type="button"
                          className="button button-secondary"
                          onClick={() => onRetryQuestion(answer.question)}
                        >
                          Retry question
                        </button>
                        <button
                          type="button"
                          className="button button-ghost"
                          onClick={() => onEditResubmit(answer.question)}
                        >
                          Edit &amp; resubmit
                        </button>
                      </div>
                    )}
                  </div>
                ) : (
                  <SafeMarkdownBody
                    text={answer.answer}
                    citations={answer.citations}
                    onCitationClick={(cit) => {
                      const matched = dedupedCitations.find((c) => c.id === cit.id) ?? cit;
                      handleInlineCitationClick(index, matched);
                    }}
                  />
                )}
                {answer.stale_files.length > 0 && (
                  <p className="chat-warning-note text-xs">Stale files: {answer.stale_files.join(', ')}</p>
                )}
                {!isError && (
                  <div className="chat-answer-toolbar">
                    {!isInsufficient && answer.answer && (
                      <button
                        type="button"
                        className="chat-tool-btn"
                        onClick={() => {
                          void copyText(answer.answer).then((ok) => {
                            setCopyStateByIdx((prev) => ({ ...prev, [index]: ok ? 'copied' : 'failed' }));
                            window.setTimeout(() => {
                              setCopyStateByIdx((prev) => ({ ...prev, [index]: undefined }));
                            }, 1800);
                          });
                        }}
                      >
                        {copyState === 'copied' ? 'Copied answer' : copyState === 'failed' ? 'Copy failed' : 'Copy answer'}
                      </button>
                    )}
                    {sharedEvidence.length > 0 && (
                      <button
                        type="button"
                        className="chat-disclosure-toggle"
                        aria-expanded={isEvidenceOpen}
                        onClick={() => setEvidenceOpenByIdx((prev) => ({ ...prev, [index]: !prev[index] }))}
                      >
                        {isEvidenceOpen ? <ChevronDownIcon width={14} height={14} /> : <ChevronRightIcon width={14} height={14} />}
                        <span>{isEvidenceOpen ? 'Hide evidence shared' : `Show evidence shared (${sharedEvidence.length})`}</span>
                      </button>
                    )}
                  </div>
                )}
                {isEvidenceOpen && sharedEvidence.length > 0 && (
                  <ul className="chat-shared-evidence-list" aria-label="Evidence shared for this answer">
                    {sharedEvidence.map((item) => (
                      <li key={item.id} className="chat-evidence-item">
                        <div className="chat-evidence-header">
                          <div className="chat-evidence-title">
                            <span className="chat-ev-id">{item.id}</span>
                            <span className="font-mono text-xs chat-muted-text">
                              {item.path}:{formatLineRanges(item.start_line, item.end_line, item.excerpt_ranges)}
                            </span>
                            {item.symbol_name && <span className="chat-symbol-tag">{item.symbol_name}</span>}
                          </div>
                        </div>
                        <CodeSnippet
                          code={item.code}
                          filePath={item.path}
                          startLine={item.start_line}
                          excerptRanges={item.excerpt_ranges}
                          compact={false}
                        />
                      </li>
                    ))}
                  </ul>
                )}
                {dedupedCitations.length > 0 && (
                  <div className="chat-citations-section">
                    <div className="chat-citations-heading info-label-inline">
                      <span>Sources ({dedupedCitations.length})</span>
                      <InfoTooltip
                        label="About citation spans"
                        text="Each citation points to exact lines shared with the AI. Labels like '2 spans' mean two separate line ranges from that file — skipped lines are never claimed as shared."
                      />
                    </div>
                    <ul className="citation-list space-y-2">
                    {dedupedCitations.map((item) => {
                      const citeKey = `${index}:${item.id}:${item.path}:${item.start_line}`;
                      const domId = `cite-${citeKey.replace(/[^A-Za-z0-9_-]/g, '-')}`;
                      const excerpt = record.evidenceById[item.id];
                      const isExpanded = Boolean(expandedCitationIds[citeKey]);
                      const isHighlighted = highlightedKey === citeKey;
                      const rangeLabel = formatLineRanges(item.start_line, item.end_line, item.excerpt_ranges);
                      return (
                        <li
                          id={domId}
                          key={citeKey}
                          className={`chat-citation-item${isHighlighted ? ' chat-citation-highlight' : ''}`}
                        >
                          <div className="chat-citation-row">
                            <div className="chat-citation-main">
                              {citationLink(item.path, item.start_line, item.end_line, item.id, item.excerpt_ranges)}
                              <span className="font-mono text-xs chat-muted-text">{item.path}:{rangeLabel}</span>
                              {item.symbol_name && <span className="chat-symbol-tag">{item.symbol_name}</span>}
                              <span className="chat-reason-tag">{friendlyReason(item.reason)}</span>
                            </div>
                            <div className="chat-citation-actions">
                              {sourceFiles.includes(item.path) && (
                                <button type="button" className="citation-link text-xs" onClick={() => onFocusFile(item.path)}>
                                  Show in graph
                                </button>
                              )}
                              {excerpt && (
                                <button
                                  type="button"
                                  className="ml-expand-btn"
                                  aria-expanded={isExpanded}
                                  onClick={() => onToggleCitation(citeKey)}
                                >
                                  {isExpanded ? 'Hide excerpt' : 'View excerpt'}
                                </button>
                              )}
                            </div>
                          </div>
                          {item.graph_evidence.length > 0 && (
                            <div className="chat-graph-steps">
                              {item.graph_evidence.map((step, stepIndex) => (
                                <span key={stepIndex} className="chat-graph-step">
                                  {step.dependency_source}:{step.line} → {step.dependency_target} ({step.specifier})
                                </span>
                              ))}
                            </div>
                          )}
                          {isExpanded && excerpt && (
                            <CodeSnippet
                              code={excerpt.code}
                              filePath={excerpt.path}
                              startLine={excerpt.start_line}
                              excerptRanges={excerpt.excerpt_ranges}
                              compact={false}
                            />
                          )}
                        </li>
                      );
                    })}
                    </ul>
                  </div>
                )}
              </article>
            </div>
          );
        })}
        {liveSlot}
      </div>
      {showScrollBottom && (
        <button
          type="button"
          className="chat-scroll-bottom-btn"
          aria-label="Scroll to bottom"
          onClick={() => scrollToBottom(true)}
        >
          Scroll to bottom ↓
        </button>
      )}
    </div>
  );
}
