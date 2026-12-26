/** Repository-scoped search and cited codebase conversation. */
import { useEffect, useRef, useState } from 'react';
import { lexicalAsk, lexicalChatConfig, lexicalIndex, lexicalSearch, lexicalStatus,
  providerDetails, providerStatus, ragAsk, ragIndex, ragSearch, ragStatus } from '../api/client';
import type { AnswerResponse, ChatConfig, ChatProvider, ChatTurn, GitHubSnapshot, IndexStatus,
  LexicalSearchResponse, LexicalStatus,
  ProviderDetail, ProviderAvailabilityState, SearchResponse } from '../api/types';
import { githubSource } from '../api/client';
import { CodeSnippet } from './CodeSnippet';
import { SearchSkeleton } from './Skeletons';

type SearchMode = 'keyword' | 'semantic';

interface Props {
  root: string;
  sourceFiles: string[];
  onSelectFile: (path: string) => void;
  github?: GitHubSnapshot | null;
  serverMode?: 'loading' | 'local' | 'hosted' | 'unavailable';
  sharedLexicalStatus?: LexicalStatus | null;
  sharedLexicalBusy?: boolean;
  sharedLexicalVersion?: number;
  onRunLexicalIndex?: (root: string) => Promise<LexicalStatus>;
  onLexicalStatusChange?: (root: string, status: LexicalStatus | null) => void;
}
const ALL_PROVIDERS: ChatProvider[] = ['ollama', 'gemini', 'openai', 'groq', 'openrouter'];
const REMOTE: ChatProvider[] = ['gemini', 'openai', 'groq', 'openrouter'];
const STATE_LABEL: Record<ProviderAvailabilityState, string> = {
  available: 'Available',
  configured: 'Configured (unverified)',
  not_configured: 'Not configured',
  unavailable: 'Unavailable',
  local_only: 'Local setup required',
};

function isProviderSelectable(detail: ProviderDetail | undefined): boolean {
  if (!detail) return false;
  return detail.state === 'available' || detail.state === 'configured';
}
function uniqueCitations(citations: AnswerResponse['citations']) {
  const unique = new Map<string, AnswerResponse['citations'][number]>();
  for (const item of citations) {
    const key = `${item.path}\0${item.start_line}\0${item.end_line}`;
    if (!unique.has(key)) unique.set(key, item);
  }
  return [...unique.values()];
}

interface GroupedHit {
  key: string;
  path: string;
  start_line: number;
  end_line: number;
  count: number;
  reasons: string[];
  evidence: NonNullable<SearchResponse['hits'][number]['evidence']>;
}

function groupSearchHits(hits: SearchResponse['hits']): GroupedHit[] {
  const sorted = [...hits].sort((left, right) =>
    left.chunk.path.localeCompare(right.chunk.path) || left.chunk.start_line - right.chunk.start_line);
  const groups: GroupedHit[] = [];
  for (const hit of sorted) {
    const last = groups[groups.length - 1];
    if (last && last.path === hit.chunk.path && hit.chunk.start_line <= last.end_line) {
      last.end_line = Math.max(last.end_line, hit.chunk.end_line);
      last.count += 1;
      if (hit.reason && !last.reasons.includes(hit.reason)) last.reasons.push(hit.reason);
      for (const step of hit.evidence ?? []) {
        const exists = last.evidence.some((item) =>
          item.dependency_source === step.dependency_source &&
          item.dependency_target === step.dependency_target &&
          item.line === step.line);
        if (!exists) last.evidence.push(step);
      }
    } else {
      groups.push({
        key: hit.chunk.id,
        path: hit.chunk.path,
        start_line: hit.chunk.start_line,
        end_line: hit.chunk.end_line,
        count: 1,
        reasons: hit.reason ? [hit.reason] : [],
        evidence: [...(hit.evidence ?? [])],
      });
    }
  }
  return groups;
}

export function CodebaseChat({
  root, sourceFiles, onSelectFile, github, serverMode = 'local',
  sharedLexicalStatus, sharedLexicalBusy = false, sharedLexicalVersion = 0,
  onRunLexicalIndex, onLexicalStatusChange,
}: Props) {
  const usesSharedLexical = Boolean(onRunLexicalIndex);
  const hosted = serverMode === 'hosted';
  const [searchMode, setSearchMode] = useState<SearchMode>(hosted ? 'keyword' : 'semantic');
  const modeChosen = useRef(false);
  const [status, setStatus] = useState<IndexStatus | null>(null);
  const [localLexStatus, setLocalLexStatus] = useState<LexicalStatus | null>(null);
  const lexStatus = usesSharedLexical ? (sharedLexicalStatus ?? null) : localLexStatus;
  const [chatConfig, setChatConfig] = useState<ChatConfig | null>(null);
  const [providers, setProviders] = useState<Record<ChatProvider, ProviderDetail> | null>(null);
  const [provider, setProvider] = useState<ChatProvider>('ollama');
  const [model, setModel] = useState('');
  const [consent, setConsent] = useState(false);
  const [needsConsentRetry, setNeedsConsentRetry] = useState(false);
  const [question, setQuestion] = useState('');
  const [lastFailedQuestion, setLastFailedQuestion] = useState<string | null>(null);
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [answers, setAnswers] = useState<AnswerResponse[]>([]);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [lexSearch, setLexSearch] = useState<LexicalSearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyAction, setBusyAction] = useState<'index' | 'search' | 'ask' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedLexIds, setExpandedLexIds] = useState<Record<string, boolean>>({});
  const [showAllLexHits, setShowAllLexHits] = useState(false);
  const statusRequest = useRef(0);
  const lexStatusRequest = useRef(0);
  const requestSeq = useRef(0);
  const consentInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let active = true;
    modeChosen.current = false;
    setSearchMode(hosted ? 'keyword' : 'semantic');
    const request = ++statusRequest.current;
    const lexRequest = ++lexStatusRequest.current;
    requestSeq.current += 1;
    setBusy(false); setBusyAction(null);
    setStatus(null); if (!usesSharedLexical) setLocalLexStatus(null); setProviders(null); setError(null);
    setSearch(null); setLexSearch(null); setAnswers([]); setHistory([]);
    setExpandedLexIds({}); setShowAllLexHits(false);
    setLastFailedQuestion(null); setConsent(false); setNeedsConsentRetry(false);
    if (!usesSharedLexical) {
      void lexicalStatus(root).then((nextLex) => {
        if (active && lexRequest === lexStatusRequest.current) setLocalLexStatus(nextLex);
      }).catch(() => {
        // Keep semantic/provider UI usable if lexical status fails transiently.
      });
    }
    if (typeof lexicalChatConfig === 'function') {
      void lexicalChatConfig().then((cfg) => {
        if (!active) return;
        setChatConfig(cfg);
        const firstUsable = cfg.providers.find(
          (item) => item.state === 'available' || item.state === 'configured',
        );
        if (firstUsable) {
          setProvider((current) => {
            const match = cfg.providers.find((item) => item.id === current);
            return match && (match.state === 'available' || match.state === 'configured')
              ? current : firstUsable.id;
          });
          if (firstUsable.models.length > 0) {
            setModel((current) => (current && firstUsable.models.includes(current))
              ? current : firstUsable.models[0]);
          }
        }
      }).catch(() => {
        // Leave chat config null if endpoint is unavailable; keyword search still works.
      });
    }
    void ragStatus(root).then((nextStatus) => {
      if (active && request === statusRequest.current) {
        setStatus(nextStatus);
        if (!modeChosen.current) {
          setSearchMode(hosted || nextStatus.model_ready === false ? 'keyword' : 'semantic');
        }
      }
    }).catch((cause: unknown) => {
      if (active && request === statusRequest.current)
        setError(cause instanceof Error ? cause.message : 'Index status unavailable.');
    });
    const loadProviders = typeof providerDetails === 'function'
      ? providerDetails()
      : providerStatus().then((legacy) => {
        const mapped = {} as Record<ChatProvider, ProviderDetail>;
        for (const item of ALL_PROVIDERS) {
          const ok = Boolean(legacy[item]);
          mapped[item] = item === 'ollama'
            ? { configured: ok, available: ok, state: hosted ? 'local_only' : (ok ? 'available' : 'unavailable') }
            : { configured: ok, available: ok ? null : false, state: ok ? 'configured' : 'not_configured' };
        }
        return mapped;
      });
    void loadProviders.then((nextProviders) => {
      if (!active) return;
      setProviders(nextProviders);
      if (!hosted) {
        setProvider((current) => {
          if (isProviderSelectable(nextProviders[current])) return current;
          const fallback = ALL_PROVIDERS.find((item) => isProviderSelectable(nextProviders[item]));
          return fallback ?? current;
        });
      }
    }).catch((cause: unknown) => {
      if (active) setError(cause instanceof Error ? cause.message : 'Provider status unavailable.');
    });
    return () => { active = false; };
  }, [hosted, root, usesSharedLexical]);

  useEffect(() => {
    if (!usesSharedLexical || sharedLexicalVersion === 0) return;
    requestSeq.current += 1;
    setLexSearch(null);
    setAnswers([]);
    setHistory([]);
    setLastFailedQuestion(null);
  }, [sharedLexicalVersion, usesSharedLexical]);

  const modelReady = status ? status.model_ready !== false : false;
  const semanticIndexUsable = Boolean(status?.indexed && modelReady);
  const lexicalReady = Boolean(lexStatus?.lexical_ready);
  const lexicalIndexUsable = Boolean(lexStatus?.indexed && lexicalReady);
  const isKeyword = searchMode === 'keyword';
  const useLexicalForChat = !semanticIndexUsable && lexicalIndexUsable;
  const targetsLexical = isKeyword || useLexicalForChat || (!modelReady && lexicalReady);
  const indexUsable = isKeyword ? lexicalIndexUsable : (semanticIndexUsable || lexicalIndexUsable);
  const canIndex = isKeyword ? lexicalReady : Boolean((status && modelReady) || lexicalReady);
  const selectedDetail = providers?.[provider];
  const configProvider = chatConfig?.providers.find((item) => item.id === provider);
  const allowlistedModels = configProvider?.models ?? [];
  const mustPickAllowlisted = Boolean(useLexicalForChat && hosted && chatConfig);
  const providerUsable = useLexicalForChat && chatConfig
    ? Boolean(chatConfig.enabled && configProvider &&
        (configProvider.state === 'available' || configProvider.state === 'configured'))
    : (providers ? isProviderSelectable(selectedDetail) : false);
  const maxContextChars = chatConfig?.limits.max_context_chars ?? (hosted ? 8000 : 12000);
  const maxHistoryTurns = chatConfig?.limits.max_history_turns ?? (hosted ? 6 : 20);
  const maxQuestionChars = chatConfig?.limits.max_question_chars ?? 4096;

  const indexSummary = (() => {
    if (targetsLexical) {
      if (!lexStatus) return '';
      if (lexStatus.state === 'empty') return 'Search index is empty (0 usable chunks).';
      if (lexStatus.state === 'failed') return 'Existing search index could not be read.';
      if (lexStatus.indexed) return `${lexStatus.file_count} indexed files · ${lexStatus.chunk_count} chunks`;
      return 'No keyword index yet.';
    }
    if (!status) return '';
    if (status.state === 'empty') return 'Index is empty (0 usable chunks).';
    if (status.state === 'failed') return 'Existing index could not be read.';
    if (status.indexed) return `${status.file_count} indexed files · ${status.chunk_count} chunks`;
    return 'No index yet.';
  })();

  async function refreshIndex() {
    if (busy || (targetsLexical && usesSharedLexical && sharedLexicalBusy)) return;
    const seq = ++requestSeq.current;
    setBusy(true); setBusyAction('index'); setError(null);
    if (targetsLexical) {
      const request = ++lexStatusRequest.current;
      try {
        const nextLex = onRunLexicalIndex ? await onRunLexicalIndex(root) : await lexicalIndex(root);
        if (seq !== requestSeq.current) return;
        if (!usesSharedLexical && request === lexStatusRequest.current) setLocalLexStatus(nextLex);
        else onLexicalStatusChange?.(root, nextLex);
        setLexSearch(null); setAnswers([]); setHistory([]); setLastFailedQuestion(null); setNeedsConsentRetry(false);
      } catch (cause) {
        if (seq !== requestSeq.current) return;
        setError(cause instanceof Error ? cause.message : 'Keyword indexing failed.');
        if (!usesSharedLexical) {
          try {
            const currentLex = await lexicalStatus(root);
            if (request === lexStatusRequest.current) setLocalLexStatus(currentLex);
          } catch {
            // Keep the indexing error visible if status recovery also fails.
          }
        }
      } finally {
        if (seq === requestSeq.current) { setBusy(false); setBusyAction(null); }
      }
      return;
    }
    const request = ++statusRequest.current;
    try {
      await ragIndex(root);
      const nextStatus = await ragStatus(root);
      if (seq !== requestSeq.current) return;
      setStatus(nextStatus);
      setSearch(null); setAnswers([]); setHistory([]);
    } catch (cause) {
      if (seq !== requestSeq.current) return;
      setError(cause instanceof Error ? cause.message : 'Indexing failed.');
      try {
        const currentStatus = await ragStatus(root);
        if (request === statusRequest.current) setStatus(currentStatus);
      } catch {
        // Keep the indexing error visible if status recovery also fails.
      }
    } finally {
      if (seq === requestSeq.current) { setBusy(false); setBusyAction(null); }
    }
  }

  async function submit(action: 'search' | 'ask', overrideQuery?: string) {
    const query = (overrideQuery ?? question).trim();
    if (!query) return;
    if (action === 'search' && isKeyword) {
      if (!lexicalIndexUsable) {
        setError('No usable keyword index is available.'); return;
      }
      const seq = ++requestSeq.current;
      // Hide previous results immediately so stale hits never linger.
      setLexSearch(null); setExpandedLexIds({}); setShowAllLexHits(false);
      setBusy(true); setBusyAction('search'); setError(null);
      try {
        const result = await lexicalSearch(root, query);
        if (seq !== requestSeq.current) return;
        setLexSearch(result);
      } catch (cause) {
        if (seq !== requestSeq.current) return;
        setError(cause instanceof Error ? cause.message : 'Keyword search failed.');
      } finally {
        if (seq === requestSeq.current) { setBusy(false); setBusyAction(null); }
      }
      return;
    }
    if (action === 'ask' && (isKeyword || useLexicalForChat)) {
      if (!lexicalIndexUsable) {
        setError('No usable keyword index is available.'); return;
      }
      if (!providerUsable) {
        const stateLabel = configProvider ? STATE_LABEL[configProvider.state] : 'Unavailable';
        setError(`${provider} is not available (${stateLabel}).`); return;
      }
      if (REMOTE.includes(provider) && !consent) {
        if (overrideQuery !== undefined) {
          setNeedsConsentRetry(true);
          setError('Please re-confirm source sharing above, then click Retry question.');
          consentInputRef.current?.focus();
          return;
        }
        setError('Confirm source sharing before using a remote provider.'); return;
      }
      const chosenModel = mustPickAllowlisted ? (allowlistedModels.includes(model) ? model : allowlistedModels[0] ?? '') : model.trim();
      if (!chosenModel) {
        setError(mustPickAllowlisted ? 'No allowlisted model is configured for this provider.' : 'Enter a chat model name.'); return;
      }
      const seq = ++requestSeq.current;
      setBusy(true); setBusyAction('ask'); setError(null); setLastFailedQuestion(null); setNeedsConsentRetry(false);
      try {
        const boundedHistory = history.slice(-Math.max(0, maxHistoryTurns));
        const result = await lexicalAsk(root, query, provider, chosenModel, boundedHistory, consent);
        if (seq !== requestSeq.current) return;
        setAnswers((previous) => [...previous, result]);
        if (result.status === 'answered' && result.answer.length <= 4096 && maxHistoryTurns > 0) {
          setHistory((previous) => [...previous, { role: 'user' as const, content: query },
            { role: 'assistant' as const, content: result.answer }].slice(-maxHistoryTurns));
        }
        setQuestion('');
      } catch (cause) {
        if (seq !== requestSeq.current) return;
        setLastFailedQuestion(query);
        if (REMOTE.includes(provider)) setNeedsConsentRetry(true);
        setError(cause instanceof Error ? cause.message : 'AI chat request failed.');
      } finally {
        if (REMOTE.includes(provider)) setConsent(false);
        if (seq === requestSeq.current) { setBusy(false); setBusyAction(null); }
      }
      return;
    }
    if (!semanticIndexUsable) {
      setError('No usable repository index is available.'); return;
    }
    if (action === 'ask' && providers && !providerUsable) {
      setError(`${provider} is not available (${selectedDetail ? STATE_LABEL[selectedDetail.state] : 'Unavailable'}).`); return;
    }
    if (action === 'ask' && REMOTE.includes(provider) && !consent) {
      if (overrideQuery !== undefined) {
        setNeedsConsentRetry(true);
        setError('Please re-confirm source sharing above, then click Retry question.');
        consentInputRef.current?.focus();
        return;
      }
      setError('Confirm source sharing before using a remote provider.'); return;
    }
    if (action === 'ask' && !model.trim()) {
      setError('Enter a chat model name.'); return;
    }
    const seq = ++requestSeq.current;
    if (action === 'search') setSearch(null);
    setBusy(true); setBusyAction(action); setError(null); setLastFailedQuestion(null); setNeedsConsentRetry(false);
    try {
      if (action === 'search') {
        const result = await ragSearch(root, query);
        if (seq !== requestSeq.current) return;
        setSearch(result);
      } else {
        const result = await ragAsk(root, query, provider, model.trim(), history, consent);
        if (seq !== requestSeq.current) return;
        setAnswers((previous) => [...previous, result]);
        if (result.status === 'answered' && result.answer.length <= 4096) {
          setHistory((previous) => [...previous, { role: 'user' as const, content: query },
            { role: 'assistant' as const, content: result.answer }].slice(-20));
        }
      }
      setQuestion('');
    } catch (cause) {
      if (seq !== requestSeq.current) return;
      if (action === 'ask') {
        setLastFailedQuestion(query);
        if (REMOTE.includes(provider)) setNeedsConsentRetry(true);
      }
      setError(cause instanceof Error ? cause.message : 'Request failed.');
    } finally {
      if (action === 'ask' && REMOTE.includes(provider)) setConsent(false);
      if (seq === requestSeq.current) { setBusy(false); setBusyAction(null); }
    }
  }

  function citation(path: string, start: number, end: number, label?: string) {
    const text = label ?? `${path}:L${start}${end === start ? '' : `-L${end}`}`;
    return github && sourceFiles.includes(path) ?
      <a className="citation-link" href={githubSource(github, path, start, end)} target="_blank" rel="noopener noreferrer">{text} ↗</a> :
      sourceFiles.includes(path) ?
      <button type="button" className="citation-link" onClick={() => onSelectFile(path)}>{text}</button> :
      <span>{text}</span>;
  }

  const lexicalHits = lexSearch?.hits ?? [];
  const visibleLexHits = showAllLexHits ? lexicalHits : lexicalHits.slice(0, 3);
  const hiddenLexCount = Math.max(0, lexicalHits.length - 3);

  return <section className="panel chat-panel space-y-4 p-4" aria-label="Codebase chat">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div>
        <p className="eyebrow">EVIDENCE WORKSPACE</p>
        <h2 className="text-lg font-semibold">Codebase search &amp; AI chat</h2>
        <p className="chat-mode-note">{isKeyword
          ? 'Fast symbol and keyword lookup across this repository — no AI provider or API key needed.'
          : 'Ask questions and inspect source citations grounded in retrieved repository code.'}</p>
      </div>
      {(indexUsable || !canIndex) && (
        <button type="button" onClick={() => void refreshIndex()} disabled={busy || (targetsLexical && sharedLexicalBusy) || !canIndex}
          className="button button-secondary">
          {(targetsLexical ? lexStatus?.indexed : status?.indexed) ? 'Refresh index' : 'Index repository'}</button>
      )}
    </div>
    <div className="ml-tabs" role="tablist" aria-label="Workspace mode">
      <button type="button" role="tab" aria-selected={isKeyword}
        onClick={() => { modeChosen.current = true; setSearchMode('keyword'); setError(null); }}>
        Keyword search</button>
      <button type="button" role="tab" aria-selected={!isKeyword}
        onClick={() => { modeChosen.current = true; setSearchMode('semantic'); setError(null); }}>
        AI chat</button>
    </div>
    {(isKeyword ? !lexStatus : (!status && !lexStatus)) && !error && <p role="status">Checking index…</p>}
    {(isKeyword ? lexStatus : (status || lexStatus)) && <p className="text-sm text-slate-600">
      {indexSummary}
      {(isKeyword ? lexStatus?.configuration_stale : status?.configuration_stale) && ' · Model or parser changed; refresh the index.'}
      {!isKeyword && !semanticIndexUsable && status?.availability_reason && ` · ${status.availability_reason}`}
    </p>}
    {!indexUsable && canIndex && (isKeyword ? Boolean(lexStatus) : Boolean(status || lexStatus)) && (
      <div className="empty-index-card" role="status">
        <div className="empty-index-copy">
          <strong>Index this repository to start {isKeyword ? 'searching' : 'asking questions'}</strong>
          <p>{isKeyword
            ? 'The search bar and Search button stay disabled until this repository is indexed once.'
            : 'Ask AI stays disabled until ImportTrail builds an index of this repository’s code.'}</p>
        </div>
        <button type="button" className="button button-primary"
          disabled={busy || (targetsLexical && sharedLexicalBusy)}
          onClick={() => void refreshIndex()}>
          {busy || (targetsLexical && sharedLexicalBusy) ? 'Indexing…' : 'Index repository'}
        </button>
      </div>
    )}
    {isKeyword ? (
      <form onSubmit={(event) => { event.preventDefault(); void submit('search'); }} className="chat-search-form">
        <input aria-label="Codebase question" value={question} maxLength={maxQuestionChars} disabled={busy || !indexUsable}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Search a function name, symbol, or phrase…"
          className="input min-w-0 flex-1" />
        <button type="submit" disabled={busy || !indexUsable} className="button button-primary">Search</button>
        <button type="button" disabled={busy}
          onClick={() => {
            requestSeq.current += 1;
            setLexSearch(null); setExpandedLexIds({}); setShowAllLexHits(false);
            setQuestion(''); setError(null);
          }}
          className="button button-ghost">Clear</button>
      </form>
    ) : (
      <>
        <div className="chat-ai-config">
          <div className="chat-ai-retrieval">
            <span>Grounding: <strong>{semanticIndexUsable ? 'Semantic / GraphRAG index' : useLexicalForChat ? 'Keyword index (FTS5 · BM25)' : 'No index ready'}</strong></span>
            <span>Remote code sharing always requires per-question consent.</span>
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            <label className="text-sm">Provider
              <select aria-label="Provider" value={provider} onChange={(event) => {
                const next = event.target.value as ChatProvider;
                setProvider(next); setConsent(false); setNeedsConsentRetry(false);
                const nextCfg = chatConfig?.providers.find((item) => item.id === next);
                setModel(nextCfg && nextCfg.models.length > 0 ? nextCfg.models[0] : '');
              }} className="input mt-1 w-full">
                {ALL_PROVIDERS.map((item) => {
                  const cfgItem = useLexicalForChat ? chatConfig?.providers.find((entry) => entry.id === item) : undefined;
                  const detail = cfgItem ? { state: cfgItem.state } : providers?.[item];
                  const disabled = Boolean(detail && detail.state !== 'available' && detail.state !== 'configured');
                  const label = detail
                    ? STATE_LABEL[detail.state]
                    : (item === 'ollama' ? (hosted ? 'Local setup required' : 'Checking…') : 'Checking…');
                  return <option key={item} value={item} disabled={disabled}>{item} · {label}</option>;
                })}</select>
            </label>
            <label className="text-sm sm:col-span-2">Chat model
              {mustPickAllowlisted && allowlistedModels.length > 0 ? (
                <select aria-label="Chat model" value={allowlistedModels.includes(model) ? model : allowlistedModels[0]}
                  disabled={!providerUsable} onChange={(event) => setModel(event.target.value)}
                  className="input mt-1 w-full">
                  {allowlistedModels.map((entry) => <option key={entry} value={entry}>{entry}</option>)}
                </select>
              ) : (
                <input aria-label="Chat model" value={model} disabled={(!providerUsable && Boolean(providers || chatConfig)) || mustPickAllowlisted}
                  onChange={(event) => setModel(event.target.value)}
                  placeholder={mustPickAllowlisted ? 'Server allowlist required' : 'Model available in the selected service'}
                  className="input mt-1 w-full" />
              )}</label>
          </div>
          {(useLexicalForChat ? Boolean(chatConfig) : Boolean(providers)) && !providerUsable && <p className="text-sm text-amber-700" role="status">
            {hosted
              ? 'No hosted AI chat provider and model allowlist are currently configured. Keyword search works without API keys.'
              : 'Selected provider is unavailable. Start Ollama locally or configure a provider API key.'}
          </p>}
          {REMOTE.includes(provider) && <label className={`flex gap-2 text-sm${needsConsentRetry && !consent ? ' text-amber-700 font-medium' : ''}`}>
            <input ref={consentInputRef} type="checkbox" checked={consent}
              onChange={(event) => {
                setConsent(event.target.checked);
                if (event.target.checked) setNeedsConsentRetry(false);
              }} />
            <span>
              I consent to send up to 6 retrieved code excerpts (up to {maxContextChars} chars) from this repository to {provider} for this question.
              {needsConsentRetry && !consent && ' (Re-confirm consent to retry your last question.)'}
            </span>
          </label>}
        </div>
        <form onSubmit={(event) => { event.preventDefault(); void submit('ask'); }} className="chat-search-form">
          <input aria-label="Codebase question" value={question} maxLength={maxQuestionChars} disabled={busy || !indexUsable}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Ask a question about this codebase"
            className="input min-w-0 flex-1" />
          <button type="button" onClick={() => void submit('search')}
            disabled={busy || !semanticIndexUsable} className="button button-secondary">Search</button>
          <button type="submit"
            disabled={busy || !indexUsable || ((useLexicalForChat ? Boolean(chatConfig) : Boolean(providers)) && !providerUsable)}
            className="button button-primary">{useLexicalForChat ? 'Ask AI' : 'Ask'}</button>
          <button type="button" disabled={busy}
            onClick={() => {
              requestSeq.current += 1;
              setAnswers([]); setHistory([]); setSearch(null); setLexSearch(null);
              setQuestion(''); setLastFailedQuestion(null); setError(null);
            }}
            className="button button-ghost">Reset conversation</button>
        </form>
      </>
    )}
    {busy && <SearchSkeleton
      count={busyAction === 'ask' ? 1 : 2}
      label={busyAction === 'search' ? 'Searching repository…' : busyAction === 'ask' ? 'Generating cited answer…' : 'Indexing repository…'}
    />}
    {error && <div role="alert" className="text-red-700 flex flex-wrap items-center gap-2">
      <span>{error}</span>
      {lastFailedQuestion && !busy && <button type="button" className="button button-secondary"
        onClick={() => void submit('ask', lastFailedQuestion)}>Retry question</button>}
    </div>}
    {isKeyword && lexSearch && <div className="chat-results">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
        <h3 className="font-semibold">Keyword search results <span className="text-sm font-normal text-slate-600">· {lexicalHits.length} {lexicalHits.length === 1 ? 'match' : 'matches'}</span></h3>
      </div>
      {lexSearch.configuration_stale && <p className="text-amber-700">Index configuration changed. Refresh index.</p>}
      {lexSearch.stale_files.length > 0 && <p className="text-amber-700">Stale files excluded: {lexSearch.stale_files.join(', ')}. Refresh index.</p>}
      {lexicalHits.length === 0 && <p>No matching code found.</p>}
      <ul className="chat-result-list space-y-2">{visibleLexHits.map((hit, idx) => {
        const expanded = Boolean(expandedLexIds[hit.chunk.id]);
        const totalLines = hit.chunk.text.split(/\r?\n/).length;
        const isLong = totalLines > 12 || hit.chunk.text.length > 1000;
        const isExactDef = Boolean(hit.match_reasons?.includes('Exact symbol definition'));
        const isTop = idx === 0;
        return (
          <li key={hit.chunk.id} className={isTop ? 'chat-hit-card chat-hit-top' : 'chat-hit-card'}>
            <div className="chat-hit-meta">
              <strong>#{hit.rank}</strong>
              <strong>{hit.chunk.name || hit.chunk.kind}</strong>
              {isExactDef && <span className="chat-hit-badge">Exact definition</span>}
              {!isExactDef && isTop && <span className="chat-hit-badge">Top match</span>}
              {hit.lexical_score !== null && <span className="chat-hit-score">score {hit.lexical_score.toFixed(2)}</span>}
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {citation(hit.chunk.path, hit.chunk.start_line, hit.chunk.end_line)}
              {github && sourceFiles.includes(hit.chunk.path) &&
                <button type="button" className="citation-link" onClick={() => onSelectFile(hit.chunk.path)}>Show in graph</button>}
            </div>
            <CodeSnippet
              code={hit.chunk.text.slice(0, 4000)}
              filePath={hit.chunk.path}
              startLine={hit.chunk.start_line}
              highlightLines={hit.matched_lines}
              compact={!expanded}
              maxCompactLines={12}
            />
            {isLong && (
              <button
                type="button"
                className="ml-expand-btn self-start"
                onClick={() => setExpandedLexIds((prev) => ({ ...prev, [hit.chunk.id]: !prev[hit.chunk.id] }))}
              >
                {expanded ? 'Show compact snippet' : 'View full code'}
              </button>
            )}
          </li>
        );
      })}</ul>
      {hiddenLexCount > 0 && (
        <button
          type="button"
          className="button button-secondary chat-more-btn"
          aria-expanded={showAllLexHits}
          onClick={() => setShowAllLexHits((prev) => !prev)}
        >
          {showAllLexHits ? 'Show fewer results' : `Show ${hiddenLexCount} more ${hiddenLexCount === 1 ? 'result' : 'results'}`}
        </button>
      )}
    </div>}
    {!isKeyword && search && <div className="chat-results"><h3 className="font-semibold">Search results</h3>
      {search.configuration_stale && <p className="text-amber-700">Index configuration changed. Refresh index.</p>}
      {search.stale_files.length > 0 && <p className="text-amber-700">Stale files: {search.stale_files.join(', ')}</p>}
      {search.hits.length === 0 && <p>No matching indexed chunks.</p>}
      <ul>{groupSearchHits(search.hits).map((group) => <li key={group.key} className="border-t py-2 text-sm">
        {citation(group.path, group.start_line, group.end_line)}
        {group.reasons.length > 0 && <span> · {group.reasons.join(', ')}</span>}
        {group.count > 1 && <span className="text-slate-600"> · {group.count} overlapping spans</span>}
        {group.evidence.map((step, index) => <p key={index} className="text-slate-600">
          {step.dependency_source}:{step.line} → {step.dependency_target} ({step.specifier})</p>)}
      </li>)}</ul></div>}
    {answers.map((answer, index) => <article key={index} className="chat-answer text-sm">
      <p className="text-xs uppercase tracking-wide text-slate-500">
        {answer.retrieval === 'lexical' ? 'AI answer · grounded on keyword search (FTS5 · BM25)' : `AI answer · ${answer.retrieval}`}
        {' · '}{answer.provider}{answer.model ? `/${answer.model}` : ''}
      </p>
      <p className="chat-question">{answer.question}</p><p className="chat-response whitespace-pre-wrap">{answer.answer}</p>
      {answer.message && <p className="text-amber-700">{answer.message}</p>}
      {answer.stale_files.length > 0 && <p className="text-amber-700">Stale files: {answer.stale_files.join(', ')}</p>}
      <ul className="citation-list mt-2 space-y-1">{uniqueCitations(answer.citations).map((item) => <li key={`${item.path}:${item.start_line}:${item.end_line}`}>
        {citation(item.path, item.start_line, item.end_line, item.id)} · {item.reason}
        {item.graph_evidence.map((step, stepIndex) => <p key={stepIndex} className="text-slate-600">
          {step.dependency_source}:{step.line} → {step.dependency_target} ({step.specifier})</p>)}
      </li>)}</ul>
    </article>)}
  </section>;
}
