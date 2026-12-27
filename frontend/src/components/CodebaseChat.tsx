/** Repository-scoped keyword search, evidence preview, and cited AI codebase chat. */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ApiError,
  githubSource,
  lexicalAsk,
  lexicalChatConfig,
  lexicalIndex,
  lexicalPreview,
  lexicalSearch,
  lexicalStatus,
  providerDetails,
  providerStatus,
  ragAsk,
  ragIndex,
  ragSearch,
  ragStatus,
} from '../api/client';
import type {
  AnswerCitation,
  AnswerResponse,
  ChatConfig,
  ChatProvider,
  ChatTurn,
  EvidenceItem,
  EvidencePreviewResponse,
  GitHubSnapshot,
  IndexStatus,
  LexicalSearchResponse,
  LexicalStatus,
  ProviderAvailabilityState,
  ProviderDetail,
  RetrievalMode,
  SearchResponse,
} from '../api/types';
import { rankHybridResults } from '../ml/hybridRank';
import { CodeSnippet } from './CodeSnippet';
import { ChevronDownIcon, ChevronRightIcon } from './Icons';
import { InfoTooltip } from './InfoTooltip';
import { SearchSkeleton } from './Skeletons';
import type { SharedBrowserSemanticState } from './ml/MLDashboard';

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
  browserSemantic?: SharedBrowserSemanticState | null;
}

interface AnswerRecord {
  response: AnswerResponse;
  evidenceById: Record<string, EvidenceItem>;
  usedBrowserHints: boolean;
}

const ALL_PROVIDERS: ChatProvider[] = ['ollama', 'gemini', 'openai', 'groq', 'openrouter'];
const REMOTE: ChatProvider[] = ['gemini', 'openai', 'groq', 'openrouter'];
const MAX_HINT_IDS = 20;

const STATE_LABEL: Record<ProviderAvailabilityState, string> = {
  available: 'Available',
  configured: 'Configured (unverified)',
  not_configured: 'Not configured',
  unavailable: 'Unavailable',
  local_only: 'Local setup required',
};

const RETRIEVAL_LABEL: Record<RetrievalMode, string> = {
  lexical: 'Keyword search (FTS5 · BM25)',
  lexical_graph: 'GraphRAG (keyword + dependencies)',
  browser_hybrid_graph: 'Browser hybrid + GraphRAG',
  hybrid: 'Semantic hybrid search',
  graph: 'Semantic GraphRAG',
};

const REASON_LABEL: Record<string, string> = {
  lexical_match: 'Keyword match',
  hybrid_seed: 'Direct match',
  graph_context: 'Connected via imports',
  graph_caller: 'Calls this code',
  graph_callee: 'Called by this code',
  graph_dependency: 'Dependency',
  graph_dependent: 'Dependent',
  graph_test: 'Related test',
  graph_declaration: 'Type declaration',
};

const ABSTENTION_LABEL: Record<string, string> = {
  no_evidence: 'No matching source code was found in the current index.',
  low_relevance: 'Retrieved matches were not strong enough to support an answer.',
  model_abstained: 'The AI model reported that the shared code excerpts do not answer this question.',
  invalid_citations: 'The AI response did not include verifiable citations to the shared excerpts, so it was not shown as verified.',
};

const ERROR_CODE_FRIENDLY: Record<string, string> = {
  rate_limited: 'The AI provider is temporarily rate-limiting requests. Wait a moment before trying again.',
  auth_error: 'The AI provider rejected server credentials. Check server configuration or choose another provider.',
  timeout: 'The request timed out before the AI provider responded. Try again with a shorter question.',
  provider_unavailable: 'The AI provider returned a gateway error and may or may not have processed this request. Check before retrying to avoid duplicate charges.',
  quota_exceeded: 'Daily usage limit reached for this session or server. Keyword search remains available.',
  context_too_large: 'The selected code excerpts exceeded the provider context limit. Try a narrower question.',
  invalid_response: 'The AI provider returned an unexpected or oversized response.',
  retrieval_error: 'Could not read the repository index. Try refreshing the index and retrying.',
};

function isProviderSelectable(detail: ProviderDetail | undefined): boolean {
  if (!detail) return false;
  return detail.state === 'available' || detail.state === 'configured';
}

function isAbortError(cause: unknown): boolean {
  return cause instanceof DOMException && cause.name === 'AbortError';
}

function formatLineRanges(start: number, end: number, ranges?: [number, number][]): string {
  if (ranges && ranges.length > 1) {
    return ranges.map(([s, e]) => (s === e ? `L${s}` : `L${s}-L${e}`)).join(', ');
  }
  return start === end ? `L${start}` : `L${start}-L${end}`;
}

function uniqueCitations(citations: AnswerCitation[]) {
  const unique = new Map<string, AnswerCitation>();
  for (const item of citations) {
    const key = `${item.path}\0${item.start_line}\0${item.end_line}`;
    if (!unique.has(key)) unique.set(key, item);
  }
  return [...unique.values()];
}

function friendlyReason(reason: string): string {
  return REASON_LABEL[reason] ?? reason.replace(/_/g, ' ');
}

function friendlyProviderError(errorCode?: string | null, fallback?: string | null): string {
  if (errorCode && ERROR_CODE_FRIENDLY[errorCode]) {
    return ERROR_CODE_FRIENDLY[errorCode];
  }
  return fallback || 'The AI provider could not complete this request.';
}

function isLocalBrowserFallbackSafe(err: unknown): boolean {
  return !(err instanceof Error && err.name === 'AbortError');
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
  onRunLexicalIndex, onLexicalStatusChange, browserSemantic,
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
  const [useGraph, setUseGraph] = useState(true);
  const [consent, setConsent] = useState(false);
  const [needsConsentRetry, setNeedsConsentRetry] = useState(false);
  const [question, setQuestion] = useState('');
  const [lastFailedQuestion, setLastFailedQuestion] = useState<string | null>(null);
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [answers, setAnswers] = useState<AnswerRecord[]>([]);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [lexSearch, setLexSearch] = useState<LexicalSearchResponse | null>(null);
  const [preview, setPreview] = useState<EvidencePreviewResponse | null>(null);
  const [previewSignature, setPreviewSignature] = useState<string | null>(null);
  const [previewHintIds, setPreviewHintIds] = useState<string[]>([]);
  const [previewExpandedIds, setPreviewExpandedIds] = useState<Record<string, boolean>>({});
  const [showPreviewHistory, setShowPreviewHistory] = useState(false);
  const [expandedCitationIds, setExpandedCitationIds] = useState<Record<string, boolean>>({});
  const [conflictNotice, setConflictNotice] = useState<string | null>(null);
  const [browserFallbackNotice, setBrowserFallbackNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyAction, setBusyAction] = useState<'index' | 'search' | 'preview' | 'ask' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedLexIds, setExpandedLexIds] = useState<Record<string, boolean>>({});
  const [showAllLexHits, setShowAllLexHits] = useState(false);
  const statusRequest = useRef(0);
  const lexStatusRequest = useRef(0);
  const requestSeq = useRef(0);
  const activeAbortRef = useRef<AbortController | null>(null);
  const consentInputRef = useRef<HTMLInputElement | null>(null);
  const previewCardRef = useRef<HTMLDivElement | null>(null);

  const browserSemanticActive = Boolean(
    browserSemantic && browserSemantic.root === root && browserSemantic.ready && browserSemantic.engine,
  );

  function abortInFlight() {
    if (activeAbortRef.current) {
      activeAbortRef.current.abort();
      activeAbortRef.current = null;
    }
  }

  function clearPreviewAndConsent() {
    setPreview(null);
    setPreviewSignature(null);
    setPreviewHintIds([]);
    setPreviewExpandedIds({});
    setShowPreviewHistory(false);
    setConsent(false);
    setNeedsConsentRetry(false);
    setConflictNotice(null);
  }

  useEffect(() => {
    let active = true;
    abortInFlight();
    modeChosen.current = false;
    setSearchMode(hosted ? 'keyword' : 'semantic');
    const request = ++statusRequest.current;
    const lexRequest = ++lexStatusRequest.current;
    requestSeq.current += 1;
    setBusy(false); setBusyAction(null);
    setStatus(null); if (!usesSharedLexical) setLocalLexStatus(null); setProviders(null); setError(null);
    setSearch(null); setLexSearch(null); setAnswers([]); setHistory([]);
    setExpandedLexIds({}); setShowAllLexHits(false);
    setExpandedCitationIds({});
    setLastFailedQuestion(null);
    setBrowserFallbackNotice(null);
    clearPreviewAndConsent();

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
    return () => {
      active = false;
      abortInFlight();
    };
  }, [hosted, root, usesSharedLexical]);

  useEffect(() => {
    if (!usesSharedLexical || sharedLexicalVersion === 0) return;
    abortInFlight();
    requestSeq.current += 1;
    setLexSearch(null);
    setAnswers([]);
    setHistory([]);
    setExpandedCitationIds({});
    setLastFailedQuestion(null);
    clearPreviewAndConsent();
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
  const isRemoteProvider = REMOTE.includes(provider);
  const requiresPreviewFirst = Boolean(useLexicalForChat && isRemoteProvider);
  const chosenModel = mustPickAllowlisted
    ? (allowlistedModels.includes(model) ? model : allowlistedModels[0] ?? '')
    : model.trim();
  const boundedHistory = useMemo(
    () => history.slice(-Math.max(0, maxHistoryTurns)),
    [history, maxHistoryTurns],
  );

  // Deterministic signature tying consent and preview strictly to the exact request inputs.
  const currentSignature = useMemo(() => JSON.stringify({
    root,
    question: question.trim(),
    provider,
    model: chosenModel,
    graph: useGraph,
    history: boundedHistory,
    lexicalVersion: sharedLexicalVersion,
    browserReady: browserSemanticActive,
  }), [root, question, provider, chosenModel, useGraph, boundedHistory, sharedLexicalVersion, browserSemanticActive]);

  const previewIsFresh = Boolean(preview && previewSignature === currentSignature);
  const previewReady = Boolean(previewIsFresh && preview?.status === 'ready');

  // Immediately revoke consent if any input tied to the preview changes.
  useEffect(() => {
    if (preview && previewSignature !== currentSignature) {
      setConsent(false);
    }
  }, [currentSignature, preview, previewSignature]);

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

  function focusFileInGraph(path: string) {
    onSelectFile(path);
    document.getElementById('studio-graph')?.scrollIntoView({ behavior: 'smooth' });
  }

  function cancelActiveRequest() {
    if (!busy || busyAction === 'index') return;
    abortInFlight();
    requestSeq.current += 1;
    setBusy(false);
    setBusyAction(null);
    setError('Request cancelled.');
  }

  async function collectBrowserHintIds(queryText: string, signal: AbortSignal): Promise<string[]> {
    if (!useGraph || !browserSemanticActive || !browserSemantic?.engine) {
      setBrowserFallbackNotice(null);
      return [];
    }
    try {
      const [semResult, lexResult] = await Promise.all([
        browserSemantic.engine.search(root, queryText, MAX_HINT_IDS),
        lexicalIndexUsable && typeof lexicalSearch === 'function'
          ? lexicalSearch(root, queryText, MAX_HINT_IDS, signal).catch(() => null)
          : Promise.resolve(null),
      ]);
      if (signal.aborted) return [];
      const fused = rankHybridResults(queryText, semResult.hits, lexResult?.hits ?? [], MAX_HINT_IDS);
      const ids: string[] = [];
      const seen = new Set<string>();
      for (const item of fused.hits) {
        if (item.chunk.id && !seen.has(item.chunk.id)) {
          seen.add(item.chunk.id);
          ids.push(item.chunk.id);
        }
      }
      if (ids.length === 0) {
        for (const hit of semResult.hits) {
          if (hit.chunk.id && !seen.has(hit.chunk.id)) {
            seen.add(hit.chunk.id);
            ids.push(hit.chunk.id);
            if (ids.length >= MAX_HINT_IDS) break;
          }
        }
      }
      setBrowserFallbackNotice(null);
      return ids;
    } catch (cause) {
      if (signal.aborted || !isLocalBrowserFallbackSafe(cause)) return [];
      setBrowserFallbackNotice('Browser semantic engine was unavailable for this query — fell back to keyword GraphRAG.');
      return [];
    }
  }

  async function refreshIndex() {
    if (busy || (targetsLexical && usesSharedLexical && sharedLexicalBusy)) return;
    abortInFlight();
    const seq = ++requestSeq.current;
    setBusy(true); setBusyAction('index'); setError(null);
    if (targetsLexical) {
      const request = ++lexStatusRequest.current;
      try {
        const nextLex = onRunLexicalIndex ? await onRunLexicalIndex(root) : await lexicalIndex(root);
        if (seq !== requestSeq.current) return;
        if (!usesSharedLexical && request === lexStatusRequest.current) setLocalLexStatus(nextLex);
        else onLexicalStatusChange?.(root, nextLex);
        setLexSearch(null); setAnswers([]); setHistory([]); setExpandedCitationIds({});
        setLastFailedQuestion(null);
        clearPreviewAndConsent();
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
      setSearch(null); setAnswers([]); setHistory([]); setExpandedCitationIds({});
      clearPreviewAndConsent();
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

  async function runPreview(overrideQuery?: string, conflictReason?: string) {
    const queryText = (overrideQuery ?? question).trim();
    if (!queryText) return;
    if (!lexicalIndexUsable) {
      setError('No usable keyword index is available.');
      return;
    }
    if (overrideQuery !== undefined && overrideQuery !== question) {
      setQuestion(overrideQuery);
    }
    abortInFlight();
    const controller = new AbortController();
    activeAbortRef.current = controller;
    const seq = ++requestSeq.current;
    const sigAtStart = JSON.stringify({
      root,
      question: queryText,
      provider,
      model: chosenModel,
      graph: useGraph,
      history: boundedHistory,
      lexicalVersion: sharedLexicalVersion,
      browserReady: browserSemanticActive,
    });
    setBusy(true);
    setBusyAction('preview');
    setError(null);
    setConflictNotice(conflictReason ?? null);
    setConsent(false);
    setNeedsConsentRetry(false);
    setPreview(null);
    setPreviewSignature(null);
    setPreviewHintIds([]);
    setPreviewExpandedIds({});
    setShowPreviewHistory(false);
    try {
      const hintIds = await collectBrowserHintIds(queryText, controller.signal);
      if (seq !== requestSeq.current || controller.signal.aborted) return;
      const nextPreview = await lexicalPreview({
        path: root,
        question: queryText,
        provider,
        model: chosenModel || undefined,
        limit: 6,
        graph: useGraph,
        hintChunkIds: hintIds,
        history: boundedHistory,
        signal: controller.signal,
      });
      if (seq !== requestSeq.current || controller.signal.aborted) return;
      setPreview(nextPreview);
      setPreviewSignature(sigAtStart);
      setPreviewHintIds(hintIds);
      const firstId = nextPreview.evidence[0]?.id;
      setPreviewExpandedIds(firstId ? { [firstId]: true } : {});
      if (conflictReason) {
        window.setTimeout(() => previewCardRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 50);
      }
    } catch (cause) {
      if (seq !== requestSeq.current || isAbortError(cause)) return;
      setError(cause instanceof Error ? cause.message : 'Could not preview code evidence.');
    } finally {
      if (activeAbortRef.current === controller) activeAbortRef.current = null;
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
      abortInFlight();
      const controller = new AbortController();
      activeAbortRef.current = controller;
      const seq = ++requestSeq.current;
      // Hide previous results immediately so stale hits never linger.
      setLexSearch(null); setExpandedLexIds({}); setShowAllLexHits(false);
      setBusy(true); setBusyAction('search'); setError(null);
      try {
        const result = await lexicalSearch(root, query, 10, controller.signal);
        if (seq !== requestSeq.current || controller.signal.aborted) return;
        setLexSearch(result);
      } catch (cause) {
        if (seq !== requestSeq.current || isAbortError(cause)) return;
        setError(cause instanceof Error ? cause.message : 'Keyword search failed.');
      } finally {
        if (activeAbortRef.current === controller) activeAbortRef.current = null;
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
      if (!chosenModel) {
        setError(mustPickAllowlisted ? 'No allowlisted model is configured for this provider.' : 'Enter a chat model name.'); return;
      }
      if (isRemoteProvider) {
        if (!previewReady || !preview) {
          if (overrideQuery !== undefined) {
            await runPreview(overrideQuery);
            return;
          }
          setError('Preview the code evidence before sending to a remote AI provider.');
          return;
        }
        if (!consent) {
          if (overrideQuery !== undefined) {
            setNeedsConsentRetry(true);
            setError('Please re-confirm source sharing above, then click Send question to AI.');
            consentInputRef.current?.focus();
            return;
          }
          setError('Confirm source sharing before using a remote provider.');
          consentInputRef.current?.focus();
          return;
        }
      }

      abortInFlight();
      const controller = new AbortController();
      activeAbortRef.current = controller;
      const seq = ++requestSeq.current;
      const evidenceMap: Record<string, EvidenceItem> = {};
      if (previewIsFresh && preview) {
        for (const item of preview.evidence) evidenceMap[item.id] = item;
      }
      const submittedHintIds = isRemoteProvider && previewReady ? previewHintIds : [];
      const usedHints = submittedHintIds.length > 0;
      const snapId = previewReady && preview ? preview.snapshot_id : null;
      const evDigest = previewReady && preview ? preview.evidence_digest : null;
      const consentDigest = previewReady && preview ? preview.consent_digest : null;

      setBusy(true); setBusyAction('ask'); setError(null); setConflictNotice(null);
      setLastFailedQuestion(null); setNeedsConsentRetry(false);
      try {
        const hintIds = isRemoteProvider
          ? submittedHintIds
          : await collectBrowserHintIds(query, controller.signal);
        if (seq !== requestSeq.current || controller.signal.aborted) return;

        const result = await lexicalAsk(
          root, query, provider, chosenModel, boundedHistory, consent, 6,
          {
            graph: useGraph,
            hintChunkIds: hintIds,
            expectedSnapshotId: snapId,
            expectedEvidenceDigest: evDigest,
            expectedConsentDigest: consentDigest,
            signal: controller.signal,
          },
        );
        if (seq !== requestSeq.current || controller.signal.aborted) return;
        setAnswers((previous) => [...previous, {
          response: result,
          evidenceById: evidenceMap,
          usedBrowserHints: usedHints || result.retrieval === 'browser_hybrid_graph',
        }]);
        if (result.status === 'answered' && result.answer.length <= 4096 && maxHistoryTurns > 0) {
          setHistory((previous) => [...previous, { role: 'user' as const, content: query },
            { role: 'assistant' as const, content: result.answer }].slice(-maxHistoryTurns));
        } else if (result.status === 'provider_error') {
          setLastFailedQuestion(query);
        }
        setQuestion('');
        setPreview(null);
        setPreviewSignature(null);
        setPreviewHintIds([]);
        setPreviewExpandedIds({});
        setShowPreviewHistory(false);
      } catch (cause) {
        if (seq !== requestSeq.current || isAbortError(cause)) return;
        if (cause instanceof ApiError && cause.status === 409 && isRemoteProvider) {
          if (activeAbortRef.current === controller) activeAbortRef.current = null;
          await runPreview(
            query,
            'The repository index or evidence changed since your preview. Review the refreshed excerpts below and confirm consent again before sending.',
          );
          return;
        }
        setLastFailedQuestion(query);
        if (isRemoteProvider) setNeedsConsentRetry(true);
        setError(cause instanceof Error ? cause.message : 'AI chat request failed.');
      } finally {
        if (isRemoteProvider) setConsent(false);
        if (activeAbortRef.current === controller) activeAbortRef.current = null;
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
    if (action === 'ask' && isRemoteProvider && !consent) {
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
    abortInFlight();
    const controller = new AbortController();
    activeAbortRef.current = controller;
    const seq = ++requestSeq.current;
    if (action === 'search') setSearch(null);
    setBusy(true); setBusyAction(action); setError(null); setLastFailedQuestion(null); setNeedsConsentRetry(false);
    try {
      if (action === 'search') {
        const result = await ragSearch(root, query);
        if (seq !== requestSeq.current || controller.signal.aborted) return;
        setSearch(result);
      } else {
        const result = await ragAsk(root, query, provider, model.trim(), history, consent);
        if (seq !== requestSeq.current || controller.signal.aborted) return;
        setAnswers((previous) => [...previous, {
          response: result,
          evidenceById: {},
          usedBrowserHints: false,
        }]);
        if (result.status === 'answered' && result.answer.length <= 4096) {
          setHistory((previous) => [...previous, { role: 'user' as const, content: query },
            { role: 'assistant' as const, content: result.answer }].slice(-20));
        }
      }
      setQuestion('');
    } catch (cause) {
      if (seq !== requestSeq.current || isAbortError(cause)) return;
      if (action === 'ask') {
        setLastFailedQuestion(query);
        if (isRemoteProvider) setNeedsConsentRetry(true);
      }
      setError(cause instanceof Error ? cause.message : 'Request failed.');
    } finally {
      if (action === 'ask' && isRemoteProvider) setConsent(false);
      if (activeAbortRef.current === controller) activeAbortRef.current = null;
      if (seq === requestSeq.current) { setBusy(false); setBusyAction(null); }
    }
  }

  function citation(path: string, start: number, end: number, label?: string, ranges?: [number, number][]) {
    const text = label ?? `${path}:${formatLineRanges(start, end, ranges)}`;
    return github && sourceFiles.includes(path) ?
      <a className="citation-link" href={githubSource(github, path, start, end)} target="_blank" rel="noopener noreferrer">{text} ↗</a> :
      sourceFiles.includes(path) ?
      <button type="button" className="citation-link" onClick={() => focusFileInGraph(path)}>{text}</button> :
      <span>{text}</span>;
  }

  const lexicalHits = lexSearch?.hits ?? [];
  const visibleLexHits = showAllLexHits ? lexicalHits : lexicalHits.slice(0, 3);
  const hiddenLexCount = Math.max(0, lexicalHits.length - 3);
  const askDisabled = busy || !indexUsable || ((useLexicalForChat ? Boolean(chatConfig) : Boolean(providers)) && !providerUsable);
  const groundingText = semanticIndexUsable
    ? 'Semantic / GraphRAG index'
    : useLexicalForChat
      ? (browserSemanticActive && useGraph
        ? 'Browser hybrid + GraphRAG'
        : useGraph ? 'GraphRAG (keyword + dependencies)' : 'Keyword index (FTS5 · BM25)')
      : 'No index ready';

  return <section className="panel chat-panel space-y-4 p-4" aria-label="Codebase chat">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div>
        <p className="eyebrow">EVIDENCE WORKSPACE</p>
        <h2 className="text-lg font-semibold">Codebase search &amp; AI chat</h2>
        <p className="chat-mode-note">{isKeyword
          ? 'Fast symbol and keyword lookup across this repository — no AI provider or API key needed.'
          : 'Inspect exact redacted code excerpts before sharing, then read cited answers grounded in this repository.'}</p>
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
            abortInFlight();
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
            <span className="chat-grounding-pill">
              Grounding: <strong>{groundingText}</strong>
              {useLexicalForChat && (
                <InfoTooltip
                  label="About grounding mode"
                  text={browserSemanticActive
                    ? `Reusing ${browserSemantic?.count ?? 0} browser-local embeddings already loaded in ML Insights, combined with backend dependency links. No extra download occurs.`
                    : 'Uses keyword matching plus verified import/call links. Optional: load browser semantic search in ML Insights to combine meaning search.'}
                />
              )}
            </span>
            {useLexicalForChat && (
              <span className="chat-history-badge" aria-label="Conversation history count">
                History: {boundedHistory.length}/{maxHistoryTurns} turns
              </span>
            )}
          </div>
          {useLexicalForChat && !browserSemanticActive && (
            <p className="chat-browser-hint">
              Using keyword GraphRAG (no embedding model downloaded automatically). Load browser semantic search in <strong>ML Insights</strong> if you want hybrid meaning + keyword retrieval.
            </p>
          )}
          {browserFallbackNotice && (
            <p className="chat-fallback-note" role="status">{browserFallbackNotice}</p>
          )}
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <label className="text-sm">Provider
              <select aria-label="Provider" value={provider} onChange={(event) => {
                const next = event.target.value as ChatProvider;
                setProvider(next);
                setConsent(false);
                setNeedsConsentRetry(false);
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
            <label className="text-sm sm:col-span-1 lg:col-span-2">Chat model
              {mustPickAllowlisted && allowlistedModels.length > 0 ? (
                <select aria-label="Chat model" value={allowlistedModels.includes(model) ? model : allowlistedModels[0]}
                  disabled={!providerUsable} onChange={(event) => { setModel(event.target.value); setConsent(false); }}
                  className="input mt-1 w-full">
                  {allowlistedModels.map((entry) => <option key={entry} value={entry}>{entry}</option>)}
                </select>
              ) : (
                <input aria-label="Chat model" value={model} disabled={(!providerUsable && Boolean(providers || chatConfig)) || mustPickAllowlisted}
                  onChange={(event) => { setModel(event.target.value); setConsent(false); }}
                  placeholder={mustPickAllowlisted ? 'Server allowlist required' : 'Model available in the selected service'}
                  className="input mt-1 w-full" />
              )}</label>
          </div>
          {useLexicalForChat && (
            <label className="chat-graph-toggle">
              <input
                type="checkbox"
                checked={useGraph}
                onChange={(event) => { setUseGraph(event.target.checked); setConsent(false); }}
              />
              <span>Include related callers &amp; dependencies (GraphRAG)</span>
            </label>
          )}
          {(useLexicalForChat ? Boolean(chatConfig) : Boolean(providers)) && !providerUsable && (
            <p className="text-sm text-amber-700" role="status">
              {hosted
                ? 'No hosted AI chat provider and model allowlist are currently configured. Keyword search works without API keys.'
                : 'Selected provider is unavailable. Start Ollama locally or configure a provider API key.'}
            </p>
          )}
          {!useLexicalForChat && isRemoteProvider && (
            <label className={`flex gap-2 text-sm${needsConsentRetry && !consent ? ' text-amber-700 font-medium' : ''}`}>
              <input ref={consentInputRef} type="checkbox" checked={consent}
                onChange={(event) => {
                  setConsent(event.target.checked);
                  if (event.target.checked) setNeedsConsentRetry(false);
                }} />
              <span>
                I consent to send up to 6 retrieved code excerpts (up to {maxContextChars} chars) from this repository to {provider} for this question.
                {needsConsentRetry && !consent && ' (Re-confirm consent to retry your last question.)'}
              </span>
            </label>
          )}
        </div>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (requiresPreviewFirst) void runPreview();
            else void submit('ask');
          }}
          className="chat-search-form"
        >
          <input aria-label="Codebase question" value={question} maxLength={maxQuestionChars} disabled={busy || !indexUsable}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Ask a question about this codebase"
            className="input min-w-0 flex-1" />
          {!useLexicalForChat && (
            <button type="button" onClick={() => void submit('search')}
              disabled={busy || !semanticIndexUsable} className="button button-secondary">Search</button>
          )}
          {requiresPreviewFirst ? (
            <button type="submit" disabled={askDisabled || !question.trim()} className="button button-primary">
              {preview ? 'Refresh preview' : 'Preview evidence'}
            </button>
          ) : (
            <>
              {useLexicalForChat && (
                <button type="button" disabled={busy || !lexicalIndexUsable || !question.trim()}
                  onClick={() => void runPreview()} className="button button-secondary">
                  Preview evidence
                </button>
              )}
              <button type="submit" disabled={askDisabled} className="button button-primary">
                {useLexicalForChat ? 'Ask AI' : 'Ask'}
              </button>
            </>
          )}
          {busy && busyAction !== 'index' && (
            <button type="button" onClick={cancelActiveRequest} className="button button-secondary">
              Cancel
            </button>
          )}
          <button type="button" disabled={busy}
            onClick={() => {
              abortInFlight();
              requestSeq.current += 1;
              setAnswers([]); setHistory([]); setSearch(null); setLexSearch(null);
              setExpandedCitationIds({});
              setQuestion(''); setLastFailedQuestion(null); setError(null);
              setBrowserFallbackNotice(null);
              clearPreviewAndConsent();
            }}
            className="button button-ghost">{useLexicalForChat ? 'Clear conversation' : 'Reset conversation'}</button>
        </form>
        {preview && !previewIsFresh && (
          <div className="chat-stale-preview-banner" role="status">
            <span>Inputs changed since this preview. Consent was cleared — click <strong>{requiresPreviewFirst ? 'Refresh preview' : 'Preview evidence'}</strong> to inspect the updated excerpts before sending.</span>
          </div>
        )}
        {preview && (
          <div ref={previewCardRef} className="chat-preview-card" aria-label="Evidence preview">
            <div className="chat-preview-head">
              <div>
                <p className="eyebrow">EVIDENCE PREVIEW · ZERO AI CALLS</p>
                <h3 className="font-semibold">Review what will be shared</h3>
              </div>
              <div className="chat-preview-chips">
                <span className="chat-meta-chip">{RETRIEVAL_LABEL[preview.retrieval] ?? preview.retrieval}</span>
                {preview.direction && <span className="chat-meta-chip">Traversal: {preview.direction}</span>}
                <span className="chat-meta-chip">{provider}{chosenModel ? ` · ${chosenModel}` : ''}</span>
                <span className="chat-meta-chip">~{preview.input_tokens_estimate.toLocaleString()} input tokens</span>
                {preview.hints_accepted > 0 && (
                  <span className="chat-meta-chip chat-meta-chip-accent">{preview.hints_accepted} browser hint{preview.hints_accepted === 1 ? '' : 's'} used</span>
                )}
                {preview.hints_rejected > 0 && (
                  <span className="chat-meta-chip">{preview.hints_rejected} hint{preview.hints_rejected === 1 ? '' : 's'} ignored</span>
                )}
              </div>
            </div>
            {conflictNotice && (
              <div className="chat-conflict-banner" role="alert">{conflictNotice}</div>
            )}
            {preview.stale_files.length > 0 && (
              <p className="text-sm text-amber-700">Stale files excluded: {preview.stale_files.join(', ')}. Refresh index for up-to-date results.</p>
            )}
            {boundedHistory.length > 0 && (
              <div className="chat-history-disclosure">
                <button
                  type="button"
                  className="chat-disclosure-toggle"
                  aria-expanded={showPreviewHistory}
                  onClick={() => setShowPreviewHistory((prev) => !prev)}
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
            {preview.status === 'insufficient_evidence' ? (
              <div className="chat-insufficient-box" role="status">
                <strong>Not enough code evidence found</strong>
                <p>{preview.message || ABSTENTION_LABEL[preview.abstention_reason ?? 'no_evidence']}</p>
                <p className="text-xs">Nothing was sent to {provider}. Try mentioning a specific file, function, or concept.</p>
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
                    const isOpen = Boolean(previewExpandedIds[item.id]);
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
                              <button type="button" className="citation-link font-mono text-xs" onClick={() => focusFileInGraph(item.path)}>
                                {item.path}:{rangeText}
                              </button>
                            )}
                            {item.symbol_name && (
                              <span className="chat-symbol-tag">{item.symbol_name}</span>
                            )}
                            <span className="chat-reason-tag">{friendlyReason(item.reason)}</span>
                          </div>
                          <div className="chat-evidence-actions">
                            {sourceFiles.includes(item.path) && (
                              <button type="button" className="citation-link text-xs" onClick={() => focusFileInGraph(item.path)}>
                                Show in graph
                              </button>
                            )}
                            <button
                              type="button"
                              className="ml-expand-btn"
                              aria-expanded={isOpen}
                              onClick={() => setPreviewExpandedIds((prev) => ({ ...prev, [item.id]: !prev[item.id] }))}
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
                {isRemoteProvider && (
                  <div className="chat-consent-footer">
                    <label className={`chat-consent-label${needsConsentRetry && !consent ? ' chat-consent-attn' : ''}`}>
                      <input
                        ref={consentInputRef}
                        type="checkbox"
                        checked={consent}
                        disabled={!previewReady || busy}
                        onChange={(event) => {
                          setConsent(event.target.checked);
                          if (event.target.checked) setNeedsConsentRetry(false);
                        }}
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
                      onClick={() => void submit('ask')}
                    >
                      Send question to AI
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </>
    )}
    {busy && <SearchSkeleton
      count={busyAction === 'ask' ? 1 : 2}
      label={
        busyAction === 'search'
          ? 'Searching repository…'
          : busyAction === 'preview'
            ? 'Preparing redacted evidence preview…'
            : busyAction === 'ask'
              ? 'Generating cited answer…'
              : 'Indexing repository…'
      }
    />}
    {error && <div role="alert" className="chat-error-banner">
      <span>{error}</span>
      {lastFailedQuestion && !busy && (
        <button
          type="button"
          className="button button-secondary"
          onClick={() => void (requiresPreviewFirst && !previewReady ? runPreview(lastFailedQuestion) : submit('ask', lastFailedQuestion))}
        >
          Retry question
        </button>
      )}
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
                <button type="button" className="citation-link" onClick={() => focusFileInGraph(hit.chunk.path)}>Show in graph</button>}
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
    {answers.length > 0 && (
      <div className="chat-thread" aria-label="Conversation">
        {answers.map((record, index) => {
          const answer = record.response;
          const isInsufficient = answer.status === 'insufficient_evidence';
          const isError = answer.status === 'provider_error' || answer.status === 'retrieval_error';
          const retrievalLabel = answer.retrieval === 'lexical'
            ? 'grounded on keyword search (FTS5 · BM25)'
            : (RETRIEVAL_LABEL[answer.retrieval] ?? answer.retrieval);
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
                  <span className="chat-meta-sub">
                    {answer.retrieval === 'lexical' ? `AI answer · ${retrievalLabel}` : `AI answer · ${retrievalLabel}`}
                    {' · '}{answer.provider}{answer.model ? `/${answer.model}` : ''}
                    {answer.input_tokens_estimate ? ` · ~${answer.input_tokens_estimate.toLocaleString()} tokens` : ''}
                  </span>
                </div>
                {isInsufficient ? (
                  <div className="chat-insufficient-body">
                    <p className="chat-response whitespace-pre-wrap">{answer.answer}</p>
                    <p className="text-xs text-slate-600">
                      {answer.message || ABSTENTION_LABEL[answer.abstention_reason ?? 'no_evidence']}
                    </p>
                  </div>
                ) : isError ? (
                  <div className="chat-error-body">
                    <p className="chat-response">
                      {friendlyProviderError(answer.error_code, answer.message)}
                    </p>
                    {answer.message && answer.error_code && answer.message !== ERROR_CODE_FRIENDLY[answer.error_code] && (
                      <p className="text-xs text-slate-600">Details: {answer.message}</p>
                    )}
                    {!busy && (
                      <button
                        type="button"
                        className="button button-secondary mt-2"
                        onClick={() => void (requiresPreviewFirst ? runPreview(answer.question) : submit('ask', answer.question))}
                      >
                        Retry question
                      </button>
                    )}
                  </div>
                ) : (
                  <p className="chat-response whitespace-pre-wrap">{answer.answer}</p>
                )}
                {answer.stale_files.length > 0 && (
                  <p className="text-amber-700 text-xs">Stale files: {answer.stale_files.join(', ')}</p>
                )}
                {answer.citations.length > 0 && (
                  <ul className="citation-list mt-2 space-y-2">
                    {uniqueCitations(answer.citations).map((item) => {
                      const citeKey = `${index}:${item.id}:${item.path}:${item.start_line}`;
                      const excerpt = record.evidenceById[item.id];
                      const isExpanded = Boolean(expandedCitationIds[citeKey]);
                      const rangeLabel = formatLineRanges(item.start_line, item.end_line, item.excerpt_ranges);
                      return (
                        <li key={citeKey} className="chat-citation-item">
                          <div className="chat-citation-row">
                            <div className="chat-citation-main">
                              {citation(item.path, item.start_line, item.end_line, item.id, item.excerpt_ranges)}
                              <span className="font-mono text-xs text-slate-600">{item.path}:{rangeLabel}</span>
                              {item.symbol_name && <span className="chat-symbol-tag">{item.symbol_name}</span>}
                              <span className="chat-reason-tag">{friendlyReason(item.reason)}</span>
                            </div>
                            <div className="chat-citation-actions">
                              {sourceFiles.includes(item.path) && (
                                <button type="button" className="citation-link text-xs" onClick={() => focusFileInGraph(item.path)}>
                                  Show in graph
                                </button>
                              )}
                              {excerpt && (
                                <button
                                  type="button"
                                  className="ml-expand-btn"
                                  aria-expanded={isExpanded}
                                  onClick={() => setExpandedCitationIds((prev) => ({ ...prev, [citeKey]: !prev[citeKey] }))}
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
                )}
              </article>
            </div>
          );
        })}
      </div>
    )}
  </section>;
}
