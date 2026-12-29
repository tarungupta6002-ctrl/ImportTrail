/** Four repository-scoped ML views with independent readiness, hybrid search, and Best Match UX. */
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import {
  githubSource,
  lexicalIndex,
  lexicalSearch,
  lexicalStatus,
  mlAnomalies,
  mlClusters,
  mlIndex,
  mlLexicalChunks,
  mlLexicalClusters,
  mlLexicalSimilar,
  mlSearch,
  mlSimilar,
  mlStatus,
} from '../../api/client';
import { bestMatchRegionIndex, CodeSnippet, findMatchRegions } from '../CodeSnippet';
import { ChevronDownIcon, SearchIcon, SlidersIcon } from '../Icons';
import { InfoTooltip } from '../InfoTooltip';
import { SearchSkeleton } from '../Skeletons';
import type {
  GitHubSnapshot,
  GraphRankContext,
  LexicalStatus,
  MLAnomalyResult,
  MLChunk,
  MLClusterResult,
  MLSearchResult,
  MLSimilarResult,
  MLStatus,
} from '../../api/types';
import {
  BROWSER_MODEL_ESTIMATED_MB,
  BROWSER_MODEL_ID,
  BROWSER_MODEL_REVISION,
  BrowserSemanticEngine,
  browserSemanticSupported,
  describeBrowserModelError,
} from '../../ml/browserSemantic';
import {
  mergeGraphContexts,
  rankHybridResults,
  type HybridHit,
  type HybridSearchOutcome,
} from '../../ml/hybridRank';

type View = 'search' | 'similar' | 'clusters' | 'anomalies';
export interface SharedBrowserSemanticState {
  root: string;
  ready: boolean;
  count: number;
  engine: BrowserSemanticEngine | null;
  /** Keyword index version the embeddings belong to. */
  snapshotId?: string | null;
  /** Eligible code sections in the index; larger than count when only part was embedded. */
  total?: number;
  phase?: 'unsupported' | 'idle' | 'downloading' | 'indexing' | 'ready' | 'error';
  progress?: number;
  error?: string | null;
  /** Start the model download. Only ever called from an explicit user click. */
  load?: () => void;
  cancel?: () => void;
}

interface Props {
  root: string;
  github?: GitHubSnapshot | null;
  serverMode?: 'loading' | 'local' | 'hosted' | 'unavailable';
  onSelectFile: (path: string) => void;
  sharedLexicalStatus?: LexicalStatus | null;
  sharedLexicalBusy?: boolean;
  sharedLexicalVersion?: number;
  onRunLexicalIndex?: (root: string) => Promise<LexicalStatus>;
  onBrowserSemanticChange?: (state: SharedBrowserSemanticState) => void;
}
const VIEWS: { id: View; label: string }[] = [
  { id: 'search', label: 'Semantic search' },
  { id: 'similar', label: 'Similar code' },
  { id: 'clusters', label: 'Clusters' },
  { id: 'anomalies', label: 'Anomalies' },
];
const PAGE_CHUNK_LIMIT = 2000;
const MAX_TOTAL_BROWSER_CHUNKS = 5000;
const ANOMALIES_PER_PAGE = 25;
const ANOMALY_METRICS = ['all', 'lines', 'branches', 'nesting', 'parameters'] as const;

export function MLDashboard({
  root, github, serverMode = 'local', onSelectFile,
  sharedLexicalStatus, sharedLexicalBusy = false, sharedLexicalVersion = 0, onRunLexicalIndex,
  onBrowserSemanticChange,
}: Props) {
  const onBrowserSemanticChangeRef = useRef(onBrowserSemanticChange);
  onBrowserSemanticChangeRef.current = onBrowserSemanticChange;
  const usesSharedLexical = Boolean(onRunLexicalIndex);
  const hosted = serverMode === 'hosted';
  const [view, setView] = useState<View>('similar');
  const [status, setStatus] = useState<MLStatus | null>(null);
  const [localLexStatus, setLocalLexStatus] = useState<LexicalStatus | null>(null);
  const lexStatus = usesSharedLexical ? (sharedLexicalStatus ?? null) : localLexStatus;
  const [model, setModel] = useState('');
  const [revision, setRevision] = useState('');
  const [query, setQuery] = useState('');
  const [threshold, setThreshold] = useState(0.8);
  const [lexThreshold, setLexThreshold] = useState(0.25);
  const [count, setCount] = useState(3);
  const [metric, setMetric] = useState('all');
  const [selectedPair, setSelectedPair] = useState(0);
  const [selectedChunk, setSelectedChunk] = useState<string | null>(null);
  const [search, setSearch] = useState<MLSearchResult | null>(null);
  const [hybridOutcome, setHybridOutcome] = useState<HybridSearchOutcome | null>(null);
  const [expandedCodeIds, setExpandedCodeIds] = useState<Record<string, boolean>>({});
  const [matchRegionIdx, setMatchRegionIdx] = useState<Record<string, number>>({});
  const [anomalyPage, setAnomalyPage] = useState(1);
  const [showRelated, setShowRelated] = useState(false);
  const [similar, setSimilar] = useState<MLSimilarResult | null>(null);
  const [clusters, setClusters] = useState<MLClusterResult | null>(null);
  const [anomalies, setAnomalies] = useState<MLAnomalyResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyView, setBusyView] = useState<'status' | 'index' | View | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [browserState, setBrowserState] = useState<'idle' | 'downloading' | 'indexing' | 'ready' | 'error'>('idle');
  const [browserProgress, setBrowserProgress] = useState<number | null>(null);
  const [browserFile, setBrowserFile] = useState('');
  const [browserStats, setBrowserStats] = useState<{ done: number; total: number; reused: number; eta: string } | null>(null);
  const [persistentEmbeddings, setPersistentEmbeddings] = useState(false);
  const [browserBackend, setBrowserBackend] = useState('');
  const [backendPreference, setBackendPreference] = useState<'wasm' | 'webgpu'>('wasm');
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const [browserEmbeddedCount, setBrowserEmbeddedCount] = useState(0);
  const [browserTotalAvailable, setBrowserTotalAvailable] = useState(0);
  const [browserDirsCovered, setBrowserDirsCovered] = useState(0);
  const [browserDirsTotal, setBrowserDirsTotal] = useState(0);
  const [browserTruncated, setBrowserTruncated] = useState(false);
  const [browserError, setBrowserError] = useState<string | null>(null);
  const engineRef = useRef<BrowserSemanticEngine | null>(null);
  const chunksAbortRef = useRef<AbortController | null>(null);
  const [browserSnapshotId, setBrowserSnapshotId] = useState<string | null>(null);
  const browserActionsRef = useRef({ load: () => {}, cancel: () => {} });
  const graphSummaryRef = useRef<GraphRankContext | null>(null);
  const statusVersion = useRef(0);
  const lexVersion = useRef(0);
  const browserOpVersion = useRef(0);
  const searchRequestId = useRef(0);
  const actionRequestId = useRef(0);
  const tabChosen = useRef(false);

  function resetBrowserResults() {
    searchRequestId.current += 1;
    setBrowserEmbeddedCount(0);
    setBrowserTotalAvailable(0);
    setBrowserDirsCovered(0);
    setBrowserDirsTotal(0);
    setBrowserTruncated(false);
    setBrowserSnapshotId(null);
    graphSummaryRef.current = null;
    setBrowserError(null);
    setBrowserProgress(null);
    setBrowserFile('');
    setBrowserStats(null);
    setHybridOutcome(null);
    setSearch(null);
    setShowRelated(false);
    setExpandedCodeIds({});
    setMatchRegionIdx({});
  }

  useEffect(() => {
    let active = true;
    const version = statusVersion.current;
    const lVersion = ++lexVersion.current;
    tabChosen.current = false;
    setView(hosted ? 'similar' : 'search');
    setSimilar(null);
    setClusters(null);
    setAnomalies(null);
    setSelectedChunk(null);
    setBusy(false);
    setBusyView(null);
    actionRequestId.current += 1;
    resetBrowserResults();
    browserOpVersion.current += 1;
    chunksAbortRef.current?.abort();
    chunksAbortRef.current = null;
    if (engineRef.current) {
      const old = engineRef.current;
      engineRef.current = null;
      void old.unload();
    }
    setBrowserState('idle');

    if (!usesSharedLexical && typeof lexicalStatus === 'function') {
      void lexicalStatus(root).then((result) => {
        if (active && lVersion === lexVersion.current) setLocalLexStatus(result);
      }).catch(() => {
        // Keep ML status and anomalies usable if lexical status fails transiently.
      });
    }

    void mlStatus(root).then((result) => {
      if (active && version === statusVersion.current) {
        setStatus(result);
        setModel(result.model);
        setRevision(result.revision);
        if (!tabChosen.current) {
          setView(!hosted && result.model_ready !== false ? 'search' : 'similar');
        }
      }
    }).catch((cause: unknown) => {
      if (active && version === statusVersion.current) {
        setError(cause instanceof Error ? cause.message : 'ML status unavailable.');
      }
    });
    return () => { active = false; };
  }, [hosted, root, usesSharedLexical]);

  useEffect(() => {
    if (!usesSharedLexical || sharedLexicalVersion === 0) return;
    setSimilar(null);
    setClusters(null);
    resetBrowserResults();
    browserOpVersion.current += 1;
    chunksAbortRef.current?.abort();
    chunksAbortRef.current = null;
    if (engineRef.current) {
      void engineRef.current.invalidate().catch(() => {});
    }
    setBrowserState('idle');
  }, [sharedLexicalVersion, usesSharedLexical]);

  useEffect(() => {
    return () => {
      browserOpVersion.current += 1;
      chunksAbortRef.current?.abort();
      chunksAbortRef.current = null;
      onBrowserSemanticChangeRef.current?.({ root, ready: false, count: 0, engine: null });
      if (engineRef.current) {
        const old = engineRef.current;
        engineRef.current = null;
        void old.unload();
      }
    };
  }, [root]);

  const modelReady = status ? status.model_ready !== false : false;
  const useLocalPythonML = !hosted && (status === null || modelReady);
  const pythonIndexUsable = Boolean(status?.indexed && modelReady);
  const lexicalIndexUsable = Boolean(lexStatus?.indexed);
  const browserSupported = browserSemanticSupported();
  const browserReady = browserState === 'ready' && browserEmbeddedCount > 0;
  browserActionsRef.current = {
    load: () => void loadAndEmbedInBrowser(),
    cancel: () => void cancelBrowserOperation(),
  };
  // Coarse steps keep the rest of the studio from re-rendering on every progress event.
  const sharedProgress = Math.floor((browserProgress ?? 0) / 5) * 5;
  useEffect(() => {
    onBrowserSemanticChangeRef.current?.({
      root,
      ready: browserReady,
      count: browserReady ? browserEmbeddedCount : 0,
      engine: browserReady ? engineRef.current : null,
      snapshotId: browserSnapshotId,
      total: browserTotalAvailable,
      phase: browserSupported ? browserState : 'unsupported',
      progress: sharedProgress,
      error: browserError,
      load: () => browserActionsRef.current.load(),
      cancel: () => browserActionsRef.current.cancel(),
    });
  }, [root, browserReady, browserEmbeddedCount, browserSnapshotId, browserTotalAvailable,
    browserSupported, browserState, sharedProgress, browserError]);

  const activeThreshold = useLocalPythonML ? threshold : lexThreshold;

  const indexSummary = (() => {
    if (!status) return 'Checking index…';
    if (status.state === 'empty') return 'Index is empty (0 usable chunks).';
    if (status.state === 'failed') return 'Existing index could not be read.';
    if (status.indexed) return `${status.file_count} indexed files · ${status.chunk_count} chunks`;
    return 'No ML index yet.';
  })();

  const lexicalSummary = (() => {
    if (!lexStatus) return 'Checking keyword index…';
    if (lexStatus.state === 'empty') return 'Keyword index is empty (0 usable chunks).';
    if (lexStatus.state === 'failed') return 'Existing keyword index could not be read.';
    if (lexStatus.indexed) return `${lexStatus.file_count} indexed files · ${lexStatus.chunk_count} chunks (FTS5 · BM25)`;
    return 'No keyword index yet.';
  })();

  async function ensureLexicalIndex() {
    if (busy || (usesSharedLexical && sharedLexicalBusy)) return;
    setBusy(true);
    setError(null);
    const lVersion = ++lexVersion.current;
    try {
      const next = onRunLexicalIndex ? await onRunLexicalIndex(root) : await lexicalIndex(root);
      if (!usesSharedLexical && lVersion === lexVersion.current) setLocalLexStatus(next);
      setSimilar(null);
      setClusters(null);
      browserOpVersion.current += 1;
      await engineRef.current?.invalidate();
      resetBrowserResults();
      setBrowserState('idle');
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Keyword indexing failed.');
    } finally {
      setBusy(false);
    }
  }

  async function loadAndEmbedInBrowser() {
    setBrowserError(null);
    setError(null);
    if (!browserSupported) {
      setBrowserState('error');
      setBrowserError('This browser does not support Web Workers and WebAssembly.');
      return;
    }
    if (!lexicalIndexUsable) {
      setBrowserError('Build the keyword index first so source chunks can be embedded in your browser.');
      return;
    }
    if (!engineRef.current) {
      engineRef.current = new BrowserSemanticEngine();
    }
    const engine = engineRef.current;
    const opVersion = ++browserOpVersion.current;
    try {
      setBrowserState('downloading');
      setBrowserProgress(0);
      setBrowserStats(null);
      setBrowserFile('Preparing model files…');
      const modelInfo = await engine.loadModel((progress) => {
        if (opVersion !== browserOpVersion.current) return;
        if (progress.file) setBrowserFile(progress.file);
        if (typeof progress.progress === 'number') {
          setBrowserProgress(Math.max(0, Math.min(100, Math.round(progress.progress))));
        }
      }, backendPreference);
      if (opVersion !== browserOpVersion.current) return;
      setBrowserBackend(String(modelInfo?.backend ?? 'wasm'));
      setBrowserState('indexing');
      setBrowserFile('Loading code chunks…');
      setBrowserStats(null);
      setBrowserProgress(0);
      chunksAbortRef.current?.abort();
      const abortController = new AbortController();
      chunksAbortRef.current = abortController;
      const collected: MLChunk[] = [];
      const seenChunkIds = new Set<string>();
      let offset = 0;
      let expectedSnapshotId: string | undefined;
      let totalAvailable = 0;
      let dirsTotal = 0;
      let hasMore = true;
      const MAX_PAGES = 16;
      for (let pageIndex = 0; hasMore && pageIndex < MAX_PAGES && collected.length < MAX_TOTAL_BROWSER_CHUNKS; pageIndex += 1) {
        const remaining = Math.min(PAGE_CHUNK_LIMIT, MAX_TOTAL_BROWSER_CHUNKS - collected.length);
        const page = await mlLexicalChunks(root, remaining, offset, pageIndex === 0, abortController.signal);
        if (opVersion !== browserOpVersion.current) return;
        if (pageIndex === 0) {
          graphSummaryRef.current = page.graph_summary ?? null;
          expectedSnapshotId = page.snapshot_id;
          setBrowserSnapshotId(page.index_snapshot_id ?? null);
          totalAvailable = page.total_available;
          dirsTotal = page.directories_total ?? 0;
        } else if (expectedSnapshotId && page.snapshot_id && page.snapshot_id !== expectedSnapshotId) {
          throw new Error('The keyword index changed while loading chunks. Retry to load a consistent snapshot.');
        }
        for (const chunk of page.chunks) {
          if (!seenChunkIds.has(chunk.id)) {
            seenChunkIds.add(chunk.id);
            collected.push(chunk);
          }
        }
        setBrowserFile(`Loading code chunks (${collected.length.toLocaleString()} / ${totalAvailable.toLocaleString()})…`);
        const nextOffset = page.next_offset;
        hasMore = Boolean((page.has_more ?? page.truncated) && typeof nextOffset === 'number' && nextOffset > offset && page.chunks.length > 0);
        if (typeof nextOffset === 'number') offset = nextOffset;
      }
      if (chunksAbortRef.current === abortController) chunksAbortRef.current = null;
      const coveredDirs = new Set(collected.map((c) => c.path.split('/')[0])).size;
      setBrowserTruncated(hasMore || collected.length < totalAvailable);
      setBrowserTotalAvailable(totalAvailable);
      setBrowserDirsCovered(coveredDirs);
      setBrowserDirsTotal(dirsTotal);
      if (collected.length === 0) {
        setBrowserState('error');
        setBrowserError('No fresh code chunks are available to embed.');
        return;
      }
      const embedded = await engine.indexChunks(
        root,
        collected,
        (idx) => {
          if (opVersion !== browserOpVersion.current) return;
          const eta = idx.etaMs == null
            ? 'Estimating…'
            : idx.etaMs <= 0
            ? 'Finishing…'
            : `~${Math.ceil(idx.etaMs / 1000)}s left`;
          setBrowserStats({
            done: idx.done,
            total: idx.total,
            reused: idx.reused ?? 0,
            eta,
          });
          setBrowserFile('');
          setBrowserBackend(idx.backend ?? 'wasm');
          setCacheNotice(idx.cacheWarning ?? null);
          setBrowserProgress(Math.round((idx.done / Math.max(1, idx.total)) * 100));
        },
        undefined,
        persistentEmbeddings,
      );
      if (opVersion !== browserOpVersion.current) return;
      setBrowserEmbeddedCount(embedded);
      setBrowserState('ready');
      setBrowserProgress(100);
      setBrowserFile('');
      setBrowserStats(null);
    } catch (cause) {
      if (opVersion !== browserOpVersion.current) return;
      setBrowserState('error');
      setBrowserError(describeBrowserModelError(cause));
    }
  }

  async function clearBrowserCache() {
    browserOpVersion.current += 1;
    setBrowserState('idle');
    resetBrowserResults();
    const existing = engineRef.current;
    const target = existing ?? new BrowserSemanticEngine();
    try {
      await target.clear();
      setCacheNotice('Saved embeddings cleared. Browser model downloads stay managed in your site settings.');
    } catch {
      setCacheNotice('Could not clear saved embeddings. Clear this site’s storage in browser settings.');
    } finally {
      // Never leave a temporary worker running when the user only cleared saved embeddings.
      if (!existing) await target.unload();
    }
  }

  async function cancelBrowserOperation() {
    browserOpVersion.current += 1;
    chunksAbortRef.current?.abort();
    chunksAbortRef.current = null;
    if (engineRef.current) {
      await engineRef.current.cancel();
    }
    setBrowserState('idle');
    setBrowserProgress(null);
    setBrowserFile('');
    setBrowserStats(null);
    setBrowserError('Browser indexing cancelled.');
  }

  async function unloadBrowserModel() {
    browserOpVersion.current += 1;
    chunksAbortRef.current?.abort();
    chunksAbortRef.current = null;
    if (engineRef.current) {
      const old = engineRef.current;
      engineRef.current = null;
      await old.unload();
    }
    setBrowserState('idle');
    resetBrowserResults();
  }

  async function run(action: 'status' | 'index' | View) {
    const reqId = ++actionRequestId.current;
    const sReqId = action === 'search' ? ++searchRequestId.current : searchRequestId.current;
    setBusy(true);
    setBusyView(action);
    setError(null);
    if (action === 'search') {
      // Immediately clear previous results so stale hits never linger during a new search.
      setHybridOutcome(null);
      setSearch(null);
      setShowRelated(false);
      setExpandedCodeIds({});
      setMatchRegionIdx({});
    } else if (action === 'similar') {
      setSimilar(null);
    } else if (action === 'clusters') {
      setClusters(null);
      setSelectedChunk(null);
    } else if (action === 'anomalies') {
      setAnomalies(null);
      setSelectedChunk(null);
    }
    try {
      if (action === 'status') {
        const nextStatus = await mlStatus(root, model, revision);
        if (reqId !== actionRequestId.current) return;
        statusVersion.current += 1;
        setStatus(nextStatus);
      } else if (action === 'index') {
        const nextStatus = await mlIndex(root, model, revision);
        if (reqId !== actionRequestId.current) return;
        statusVersion.current += 1;
        searchRequestId.current += 1;
        setStatus(nextStatus);
        setSearch(null);
        setHybridOutcome(null);
        setSimilar(null);
        setClusters(null);
      } else if (action === 'search') {
        const trimmed = query.trim();
        if (useLocalPythonML) {
          const nextSearch = await mlSearch(root, trimmed, model, revision);
          if (sReqId !== searchRequestId.current) return;
          setHybridOutcome(null);
          setSearch(nextSearch);
        } else if (engineRef.current && browserReady) {
          // Fuse browser-local MiniLM vectors with full-repository FTS5/BM25 lexical hits.
          const [semResult, lexResult] = await Promise.all([
            engineRef.current.search(root, trimmed, 20),
            lexicalIndexUsable && typeof lexicalSearch === 'function'
              ? lexicalSearch(root, trimmed, 20).catch(() => null)
              : Promise.resolve(null),
          ]);
          if (sReqId !== searchRequestId.current) return;
          setSearch(semResult);
          const mergedGraph = mergeGraphContexts(graphSummaryRef.current, lexResult?.graph_context);
          setHybridOutcome(rankHybridResults(trimmed, semResult.hits, lexResult?.hits ?? [], 10, mergedGraph));
        }
      } else if (action === 'similar') {
        const nextSimilar = useLocalPythonML
          ? await mlSimilar(root, threshold, model, revision)
          : await mlLexicalSimilar(root, lexThreshold, 30);
        if (reqId !== actionRequestId.current) return;
        setSimilar(nextSimilar);
        setSelectedPair(0);
      } else if (action === 'clusters') {
        const nextClusters = useLocalPythonML
          ? await mlClusters(root, count, model, revision)
          : await mlLexicalClusters(root, count);
        if (reqId !== actionRequestId.current) return;
        setClusters(nextClusters);
        setSelectedChunk(null);
      } else {
        const nextAnomalies = await mlAnomalies(root);
        if (reqId !== actionRequestId.current) return;
        setAnomalies(nextAnomalies);
        setAnomalyPage(1);
        setSelectedChunk(null);
      }
    } catch (cause) {
      if (action === 'search' ? sReqId !== searchRequestId.current : reqId !== actionRequestId.current) return;
      setError(cause instanceof Error ? cause.message : 'ML operation failed.');
    } finally {
      if (reqId === actionRequestId.current) {
        setBusy(false);
        setBusyView(null);
      }
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void run(view);
  }
  function showFile(path: string) {
    onSelectFile(path);
    document.getElementById('studio-graph')?.scrollIntoView({ behavior: 'smooth' });
  }
  function toggleFullCode(id: string) {
    setExpandedCodeIds((prev) => ({ ...prev, [id]: !prev[id] }));
  }
  function reference(chunk: MLChunk) {
    const label = `${chunk.path}:L${chunk.start_line}-L${chunk.end_line}`;
    return <span className="ml-reference">
      {github ? <a href={githubSource(github, chunk.path, chunk.start_line, chunk.end_line)}
        target="_blank" rel="noopener noreferrer">{label} ↗</a> : <span>{label}</span>}
      <button type="button" onClick={() => showFile(chunk.path)}>Show in graph</button>
    </span>;
  }

  function renderHybridCard(hit: HybridHit, isBest: boolean) {
    const expanded = Boolean(expandedCodeIds[hit.chunk.id]);
    const totalLines = hit.chunk.text.split(/\r?\n/).length;
    const isLong = totalLines > 14 || hit.chunk.text.length > 1200;
    const regions = findMatchRegions(hit.chunk.text, hit.chunk.start_line, hit.matchedLines);
    const defaultRegion = bestMatchRegionIndex(regions, hit.focusLine);
    const rawIdx = matchRegionIdx[hit.chunk.id];
    const activeRegionIdx = regions.length > 0
      ? Math.max(0, Math.min(regions.length - 1, rawIdx ?? defaultRegion))
      : 0;
    const activeRegion = regions[activeRegionIdx];
    const effectiveFocus = activeRegion?.focusLine ?? hit.focusLine ?? undefined;
    const stepRegion = (delta: number) => {
      if (regions.length <= 1) return;
      const next = (activeRegionIdx + delta + regions.length) % regions.length;
      setMatchRegionIdx((prev) => ({ ...prev, [hit.chunk.id]: next }));
    };
    return (
      <article key={hit.chunk.id} className={isBest ? 'ml-best-match' : 'ml-result-row'}>
        <div className="ml-hit-head">
          <div className="ml-hit-title">
            {isBest && <span className="ml-best-badge">Best match</span>}
            <strong>{hit.chunk.name || hit.chunk.kind}</strong>
            <span className={`ml-conf-badge ml-conf-${hit.confidence}`}>{hit.confidence} match</span>
          </div>
          <span className="ml-score-note">
            {hit.semanticScore !== null && (
              <span className="info-label-inline">
                match score {hit.semanticScore.toFixed(3)}
                <InfoTooltip
                  label="About match score"
                  text="How close this code feels to your question (-1 to 1). Higher is closer, not a guarantee it is exact."
                />
              </span>
            )}
            {hit.semanticRank !== null && hit.lexicalRank !== null && ' · '}
            {hit.lexicalRank !== null && `keyword #${hit.lexicalRank}`}
          </span>
        </div>
        {reference(hit.chunk)}
        {hit.reasons.length > 0 && (
          <div className="ml-why" aria-label="Why this matched">
            <span className="ml-why-label">Why this matched:</span>
            <ul>{hit.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
          </div>
        )}
        {regions.length > 1 && (
          <div className="ml-match-nav" aria-label="Match navigation">
            <span>
              Match {activeRegionIdx + 1} of {regions.length} · L{activeRegion.startLine}
              {activeRegion.endLine > activeRegion.startLine ? `–L${activeRegion.endLine}` : ''}
            </span>
            <div className="ml-match-nav-btns">
              <button type="button" onClick={() => stepRegion(-1)} aria-label="Previous match">Prev</button>
              <button type="button" onClick={() => stepRegion(1)} aria-label="Next match">Next</button>
            </div>
          </div>
        )}
        <CodeSnippet
          code={hit.chunk.text}
          filePath={hit.chunk.path}
          startLine={hit.chunk.start_line}
          highlightLines={hit.matchedLines}
          compact={!expanded}
          maxCompactLines={14}
          focusLine={effectiveFocus}
        />
        {isLong && (
          <button type="button" className="ml-expand-btn" onClick={() => toggleFullCode(hit.chunk.id)}>
            {expanded ? 'Show compact snippet' : 'View full code'}
          </button>
        )}
      </article>
    );
  }

  const actionDisabled = (() => {
    if (busy) return true;
    if (view === 'anomalies') return false;
    if (view === 'similar' || view === 'clusters') {
      return useLocalPythonML ? !pythonIndexUsable : !lexicalIndexUsable;
    }
    if (useLocalPythonML) return !pythonIndexUsable || !query.trim();
    return !browserReady || !query.trim();
  })();

  const selected = clusters?.chunks[selectedChunk ?? ''];
  const filteredAnomalies = anomalies?.anomalies.filter((item) => metric === 'all' || item.metric === metric) ?? [];
  const anomalyTotalPages = Math.max(1, Math.ceil(filteredAnomalies.length / ANOMALIES_PER_PAGE));
  const safeAnomalyPage = Math.max(1, Math.min(anomalyPage, anomalyTotalPages));
  const pagedAnomalies = filteredAnomalies.slice(
    (safeAnomalyPage - 1) * ANOMALIES_PER_PAGE,
    safeAnomalyPage * ANOMALIES_PER_PAGE,
  );
  const anomalyCounts = anomalies?.summary?.by_metric ?? anomalies?.anomalies.reduce<Record<string, number>>((acc, item) => {
    acc[item.metric] = (acc[item.metric] ?? 0) + 1;
    return acc;
  }, {}) ?? {};
  const selectMetric = (nextMetric: string) => {
    setMetric(nextMetric);
    setAnomalyPage(1);
  };
  const currentPair = similar?.pairs[selectedPair];
  const stale = view === 'search' ? search?.stale_files
    : view === 'similar' ? similar?.stale_files
    : view === 'clusters' ? clusters?.stale_files : undefined;

  return <section className="ml-workspace" aria-label="ML insights">
    <header className="ml-heading">
      <div>
        <h2>ML insights</h2>
        <p>{useLocalPythonML
          ? 'Search code, find similar functions, group related code, and review syntax hints.'
          : 'Search code privately in your browser, compare similar code, explore groups, and check syntax hints.'}</p>
      </div>
      <span className="ml-model-badge">{useLocalPythonML && status
        ? `${status.model}@${status.revision.slice(0, 12)}`
        : 'Lightweight · No server ML'}</span>
    </header>

    {useLocalPythonML ? <>
      <div className="ml-model-bar">
        <label>Model <input className="input" aria-label="ML model" value={model}
          onChange={(event) => setModel(event.target.value)} /></label>
        <label>Revision <input className="input" aria-label="ML revision" value={revision}
          onChange={(event) => setRevision(event.target.value)} /></label>
        <button type="button" className="button button-secondary" disabled={busy}
          onClick={() => void run('status')}>Check model</button>
        <button type="button" className="button button-primary" disabled={busy || !modelReady}
          onClick={() => void run('index')}>{status?.indexed ? 'Refresh index' : 'Index code'}</button>
      </div>
      <p className="ml-index-state">{indexSummary}
        {status?.configuration_stale && ' Model or parser changed; refresh the index.'}
        {' '}Server model downloads are disabled.</p>
    </> : <>
      <div className="ml-model-bar">
        <span className="ml-index-state" style={{ flex: 1 }}>
          <strong>Keyword index:</strong> {lexicalSummary}
          {lexStatus?.configuration_stale && ' · Parser changed; refresh index.'}
        </span>
        {lexicalIndexUsable && (
          <button type="button" className="button button-secondary" disabled={busy || sharedLexicalBusy}
            onClick={() => void ensureLexicalIndex()}>
            Refresh keyword index</button>
        )}
      </div>
      <p className="ml-notice" role="status">
        <strong>Ready without server models:</strong>{' '}
        <span className="info-label-inline">
          Similar code
          <InfoTooltip
            label="About similar code"
            text="Finds code that shares unusual words and names. It compares text patterns, not deeper meaning."
          />
        </span>, Clusters, and Anomalies run immediately once indexed.
        {hosted
          ? ' Optional browser search keeps code on your device.'
          : ' Use the private browser search below or install local ML extras.'}
      </p>
    </>}

    <div className="ml-tabs" role="tablist" aria-label="ML analysis views">
      {VIEWS.map((item) => <button key={item.id} role="tab" type="button"
        aria-selected={view === item.id} onClick={() => { tabChosen.current = true; setView(item.id); setError(null); }}>
        {item.label}</button>)}
    </div>

    {view === 'search' ? (
      <form className="ml-action-bar ml-search-primary" onSubmit={submit}>
        <label className="ml-grow">Search code
          <div className="ml-search-input-wrap">
            <SearchIcon className="ml-search-icon" width={15} height={15} />
            <input className="input" aria-label="Semantic query" value={query} maxLength={4096}
              disabled={useLocalPythonML ? !pythonIndexUsable : !browserReady}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={useLocalPythonML || browserReady
                ? 'Ask how something works or find a function…'
                : 'Load the private search model below to search'} />
          </div>
        </label>
        <button type="submit" className="button button-primary" disabled={actionDisabled}>
          {busy && busyView === 'search' ? 'Searching…' : 'Search code'}
        </button>
      </form>
    ) : (
      <form className="ml-action-bar" onSubmit={submit}>
        {view === 'similar' && <label>
          <span className="info-label-inline">
            Minimum similarity
            <InfoTooltip
              label="About minimum similarity"
              text={useLocalPythonML
                ? 'Raise this to show only very close matches. Lower it to see more ideas (-1 to 1).'
                : 'Raise this to show only files sharing many of the same names and words (0 to 1).'}
            />
          </span>
          <input className="input" aria-label="Similarity threshold" type="number"
            min={useLocalPythonML ? '-1' : '0'} max="1" step="0.05"
            disabled={useLocalPythonML ? !pythonIndexUsable : !lexicalIndexUsable}
            value={activeThreshold}
            onChange={(event) => useLocalPythonML
              ? setThreshold(Number(event.target.value))
              : setLexThreshold(Number(event.target.value))} /></label>}
        {view === 'clusters' && <label>
          <span className="info-label-inline">
            Cluster count
            <InfoTooltip
              label="About cluster count"
              text="How many groups to sort your code into. Try 3–5 for small repos or more for large ones."
            />
          </span>
          <input className="input" aria-label="Cluster count" type="number" min="2" max="20"
            disabled={useLocalPythonML ? !pythonIndexUsable : !lexicalIndexUsable}
            value={count} onChange={(event) => setCount(Number(event.target.value))} /></label>}
        {view === 'anomalies' && <span>Syntax review hints — no model or index needed.</span>}
        <button type="submit" className="button button-primary" disabled={actionDisabled}>
          {busy ? 'Working…' : view === 'similar' ? 'Find pairs'
            : view === 'clusters' ? 'Group code' : 'Measure code'}
        </button>
      </form>
    )}

    {view === 'search' && !useLocalPythonML && (
      <div className="ml-browser-model" role="region" aria-label="Browser semantic search">
        <div className="ml-browser-summary">
          <p className="ml-browser-copy">
            <strong>Private in-browser search</strong> · one-time model download · code never leaves your device.
          </p>
          <div className="ml-model-bar" style={{ padding: 0, borderTop: 0 }}>
            {browserState !== 'ready' ? (
              <>
                <button type="button" className="button button-primary"
                  disabled={browserState === 'downloading' || browserState === 'indexing' || !lexicalIndexUsable || !browserSupported}
                  onClick={() => void loadAndEmbedInBrowser()}>
                  {browserState === 'downloading' ? `Downloading… ${browserProgress ?? 0}%`
                    : browserState === 'indexing' ? `Embedding… ${browserProgress ?? 0}%`
                    : browserState === 'error' ? `Retry model (${BROWSER_MODEL_ESTIMATED_MB})`
                    : `Download & load model (${BROWSER_MODEL_ESTIMATED_MB})`}
                </button>
                {(browserState === 'downloading' || browserState === 'indexing') && (
                  <button type="button" className="button button-secondary" onClick={() => void cancelBrowserOperation()}>
                    Cancel
                  </button>
                )}
              </>
            ) : (
              <>
                <span className="ml-model-badge">
                  Ready · {browserEmbeddedCount}/{browserTotalAvailable || browserEmbeddedCount} chunks
                  {browserDirsTotal > 0 ? ` (${browserDirsCovered}/${browserDirsTotal} dirs)` : ''}
                </span>
                <button type="button" className="button button-secondary" onClick={() => void loadAndEmbedInBrowser()}>
                  Refresh
                </button>
                <button type="button" className="button button-secondary" onClick={() => void unloadBrowserModel()}>
                  Unload
                </button>
              </>
            )}
          </div>
        </div>
        {(browserState === 'downloading' || browserState === 'indexing') && (
          <div className="ml-progress-card" role="status" aria-live="polite">
            <div className="ml-progress-header">
              <strong>{browserState === 'downloading' ? 'Downloading search model' : 'Indexing code locally'}</strong>
              <span className="ml-progress-pct">{browserProgress ?? 0}%</span>
            </div>
            <progress value={browserProgress ?? 0} max={100} aria-label="Model loading progress" />
            <div className="ml-progress-meta">
              {browserStats ? (
                <>
                  <span>{browserStats.done} / {browserStats.total} chunks</span>
                  <span>{browserStats.reused} reused</span>
                  <span>{browserStats.eta}</span>
                </>
              ) : (
                <span>{browserFile || 'Starting…'}</span>
              )}
            </div>
          </div>
        )}
        <details className="ml-advanced">
          <summary>
            <SlidersIcon width={14} height={14} />
            <span>Advanced settings</span>
            <ChevronDownIcon className="disclosure-chevron" width={14} height={14} />
          </summary>
          <div className="ml-advanced-body">
            <div className="ml-browser-options">
              <label className="ml-browser-field">
                <span>Search engine</span>
                <select className="input ml-browser-select" aria-label="Embedding backend" value={backendPreference}
                  disabled={browserState === 'downloading' || browserState === 'indexing'}
                  onChange={event => {
                    browserOpVersion.current += 1;
                    void engineRef.current?.cancel();
                    engineRef.current = null;
                    resetBrowserResults();
                    setBrowserState('idle');
                    setBackendPreference(event.target.value as 'wasm' | 'webgpu');
                  }}>
                  <option value="wasm">CPU · WASM (recommended)</option>
                  <option value="webgpu">GPU · WebGPU (experimental)</option>
                </select>
              </label>
              <button type="button" className="button button-secondary ml-clear-cache-btn"
                disabled={browserState === 'downloading' || browserState === 'indexing'}
                onClick={() => void clearBrowserCache()}>Clear saved embeddings</button>
            </div>
            <label className="ml-checkbox-row">
              <input type="checkbox" checked={persistentEmbeddings}
                disabled={browserState === 'downloading' || browserState === 'indexing'}
                onChange={event => setPersistentEmbeddings(event.target.checked)} />
              <span>Save embeddings on this device for faster reloads (off by default).</span>
            </label>
            <p className="ml-advanced-meta">
              Model: <code>{BROWSER_MODEL_ID}</code> · {BROWSER_MODEL_REVISION}
              {browserBackend && ` · Engine: ${browserBackend.toUpperCase()}`}
            </p>
            {lexStatus && lexStatus.chunk_count > 300 && (
              <p className="ml-notice" style={{ margin: 0 }}>
                Large repositories typically take ~1–3 minutes on desktop browsers. Keyword search stays usable while indexing runs.
              </p>
            )}
          </div>
        </details>
        {cacheNotice && <p className="ml-notice" role="status">{cacheNotice}</p>}
        {browserTruncated && (
          <p className="ml-notice">
            Partial browser coverage: {browserEmbeddedCount} of {browserTotalAvailable} eligible chunks embedded across directories. Keyword search covers the full repository.
          </p>
        )}
        {!browserSupported && (
          <p className="ml-error">Web Workers or WebAssembly are unavailable. Use Keyword search in the Evidence workspace below.</p>
        )}
        {!lexicalIndexUsable && Boolean(lexStatus) && (
          <div className="empty-index-card" role="status">
            <div className="empty-index-copy">
              <strong>Index this repository to unlock search</strong>
              <p>The search input and model download stay disabled until code is indexed once.</p>
            </div>
            <button type="button" className="button button-primary" disabled={busy || sharedLexicalBusy}
              onClick={() => void ensureLexicalIndex()}>
              {busy || sharedLexicalBusy ? 'Indexing…' : 'Index repository'}
            </button>
          </div>
        )}
        {browserError && (
          <p role="alert" className="ml-error">
            {browserError} Use Keyword search in the Evidence workspace below as a fallback.
          </p>
        )}
      </div>
    )}

    {!useLocalPythonML && !lexicalIndexUsable && Boolean(lexStatus) && view !== 'search' && view !== 'anomalies' && (
      <div className="ml-results">
        <div className="empty-index-card" role="status">
          <div className="empty-index-copy">
            <strong>Index required before running {view === 'similar' ? 'Similar code' : 'Clusters'}</strong>
            <p>Action buttons stay disabled until ImportTrail builds a lightweight text index of this repository.</p>
          </div>
          <button type="button" className="button button-primary" disabled={busy || sharedLexicalBusy}
            onClick={() => void ensureLexicalIndex()}>
            {busy || sharedLexicalBusy ? 'Indexing…' : 'Index repository'}
          </button>
        </div>
      </div>
    )}

    {busy && busyView === 'search' && <div className="ml-results"><SearchSkeleton count={2} label="Searching code…" /></div>}
    {busy && busyView !== 'search' && busyView !== null && <div className="ml-results"><SearchSkeleton count={1} label="Processing repository…" /></div>}
    {error && <p role="alert" className="ml-error">{error}</p>}
    {stale && stale.length > 0 && <p className="ml-notice">Stale files excluded: {stale.join(', ')}. Refresh the index.</p>}

    {view === 'search' && hybridOutcome && <div className="ml-results">
      <p className="ml-result-meta">
        {hybridOutcome.mode === 'hybrid' ? 'Hybrid (Semantic + Keyword RRF)' : 'Browser Semantic'} · {hybridOutcome.hits.length} ranked matches · {BROWSER_MODEL_ID}
      </p>
      {hybridOutcome.bestMatch ? (
        <>
          {renderHybridCard(hybridOutcome.bestMatch, true)}
          {hybridOutcome.related.length > 0 && (
            <div className="ml-related-section">
              <button type="button" className="button button-secondary ml-related-toggle"
                aria-expanded={showRelated} onClick={() => setShowRelated((v) => !v)}>
                {showRelated ? 'Hide related results' : `Related results (${hybridOutcome.related.length}) — Show more`}
              </button>
              {showRelated && (
                <div className="ml-related-list">
                  {hybridOutcome.related.map((hit) => renderHybridCard(hit, false))}
                </div>
              )}
            </div>
          )}
        </>
      ) : (
        <>
          <p className="ml-no-strong" role="status">
            <strong>{hybridOutcome.message ?? 'No strong match found.'}</strong>
          </p>
          {hybridOutcome.related.length > 0 && (
            <div className="ml-related-section">
              <button type="button" className="button button-secondary ml-related-toggle"
                aria-expanded={showRelated} onClick={() => setShowRelated((v) => !v)}>
                {showRelated ? 'Hide weak matches' : `Show weak candidates (${hybridOutcome.related.length})`}
              </button>
              {showRelated && (
                <div className="ml-related-list">
                  {hybridOutcome.related.map((hit) => renderHybridCard(hit, false))}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>}

    {view === 'search' && !hybridOutcome && search && <div className="ml-results">
      <p className="ml-result-meta">{search.hits.length} matches · {search.model}@{search.revision}</p>
      {search.hits.length === 0 && <p>No matching chunks.</p>}
      <ol>{search.hits.map((hit) => <li key={hit.chunk.id} className="ml-result-row">
        <div><strong>{hit.chunk.name || hit.chunk.kind}</strong>{' '}
          <span className="info-label-inline">
            cosine {hit.score.toFixed(3)}
            <InfoTooltip
              label="About similarity score"
              text="How close this code feels to your question (-1 to 1). Higher is closer, not a guarantee it is exact."
            />
          </span></div>
        {reference(hit.chunk)}
        {hit.graph_context.imports.length + hit.graph_context.dependents.length > 0 && (
          <p>{hit.graph_context.imports.length} imports · {hit.graph_context.dependents.length} dependents</p>
        )}
        <CodeSnippet code={hit.chunk.text.slice(0, 1600)} filePath={hit.chunk.path} startLine={hit.chunk.start_line} />
      </li>)}</ol>
    </div>}

    {view === 'similar' && similar && <div className="ml-results">
      <p className="ml-result-meta">
        {similar.mode === 'lexical_tfidf' ? 'Lexical similarity (TF-IDF) · ' : ''}
        {similar.pairs.length} candidate pairs · {similar.model}@{similar.revision}
        {similar.coverage && ` · ${similar.coverage.analyzed_chunks}/${similar.coverage.total_chunks} chunks${similar.coverage.truncated ? ' (partial)' : ''}`}
      </p>
      <p className="ml-notice">{similar.warning}</p>
      {similar.pairs.length === 0 && <p>No pairs meet this threshold.</p>}
      {currentPair && <><div className="ml-pair-list">{similar.pairs.map((pair, index) =>
        <button type="button" key={`${pair.left.id}\0${pair.right.id}`} aria-pressed={selectedPair === index}
          onClick={() => setSelectedPair(index)}>{pair.left.name || pair.left.path} ↔ {pair.right.name || pair.right.path}
          <strong>{pair.score.toFixed(3)}</strong></button>)}</div>
        <div className="ml-compare">{([currentPair.left, currentPair.right] as const).map((chunk) =>
          <article key={chunk.id}><h3>{chunk.name || chunk.kind}</h3>{reference(chunk)}
            <CodeSnippet code={chunk.text.slice(0, 4000)} filePath={chunk.path} startLine={chunk.start_line} /></article>)}</div>
        <p className="ml-notice">{currentPair.exact_text ? 'Exact text match.' : 'Different source text.'}</p></>}
    </div>}

    {view === 'clusters' && clusters && <div className="ml-results">
      <p className="ml-result-meta">
        {clusters.mode === 'lexical_tfidf' ? 'Lexical clusters (sparse TF-IDF) · ' : ''}
        {clusters.clusters.length} groups · {clusters.model}@{clusters.revision}
        {clusters.silhouette !== null && (
          <>
            {' · '}
            <span className="info-label-inline">
              group quality {clusters.silhouette.toFixed(3)}
              <InfoTooltip
                label="About group quality"
                text="How neatly the groups separate (-1 to 1). Higher means code inside each group is more alike."
              />
            </span>
            {clusters.silhouette_sampled && clusters.silhouette_sample_size
              ? ` (sampled ${clusters.silhouette_sample_size})` : ''}
          </>
        )}
        {clusters.coverage && ` · ${clusters.coverage.analyzed_chunks}/${clusters.coverage.total_chunks} chunks${clusters.coverage.truncated ? ' (partial)' : ''}`}
      </p>
      {clusters.insufficient_data && (
        <p className="ml-notice">{clusters.message ?? 'Insufficient indexed chunks for clustering.'}</p>
      )}
      <div className="ml-cluster-map">{clusters.clusters.map((group) => <section key={group.id}>
        <h3>{group.label ? group.label : `Group ${group.id + 1}`} <span>{group.chunk_ids.length} chunks</span></h3>
        {group.chunk_ids.map((id) => {
          const item = clusters.chunks[id];
          const label = item?.name || item?.path || id;
          const range = item ? `L${item.start_line}–${item.end_line}` : null;
          return <button type="button" key={id}
            aria-pressed={selectedChunk === id} onClick={() => setSelectedChunk(id)}>
            <span>{label}</span>
            {range && <span className="ml-chunk-range"> {range}</span>}
            {id === group.representative_id && (
              <small title="Chunk closest to this cluster’s center."> representative</small>
            )}</button>;
        })}
      </section>)}</div>
      {selected && <div className="ml-selected-chunk"><h3>{selected.name || selected.kind}</h3>
        {reference(selected)}<CodeSnippet code={selected.text.slice(0, 4000)} filePath={selected.path} startLine={selected.start_line} /></div>}
    </div>}

    {view === 'anomalies' && anomalies && <div className="ml-results">
      <div className="ml-anomaly-toolbar">
        <label className="ml-metric-filter">Metric <select className="input" aria-label="Metric filter" value={metric}
          onChange={(event) => selectMetric(event.target.value)}>
          {ANOMALY_METRICS.map((item) =>
            <option key={item} value={item}>{item}</option>)}</select></label>
        <div className="ml-metric-chips" role="group" aria-label="Filter anomalies by metric">
          {ANOMALY_METRICS.map((item) => {
            const countForMetric = item === 'all' ? anomalies.anomalies.length : (anomalyCounts[item] ?? 0);
            return (
              <button
                key={item}
                type="button"
                className={metric === item ? 'ml-chip ml-chip-active' : 'ml-chip'}
                aria-pressed={metric === item}
                onClick={() => selectMetric(item)}
              >
                {item} <span>{countForMetric}</span>
              </button>
            );
          })}
        </div>
      </div>
      <p className="ml-result-meta">
        {anomalies.summary
          ? `${anomalies.summary.total} review hints · ${anomalies.summary.declarations_measured} declarations across ${anomalies.summary.files_analyzed} files`
          : `${anomalies.anomalies.length} review hints`}
      </p>
      <p className="ml-notice">Experimental syntax review hints — not confirmed bugs.</p>
      {filteredAnomalies.length === 0 && <p>No findings for this metric.</p>}
      <ul className="ml-anomaly-list">{pagedAnomalies.map((item) => {
        const chunk = anomalies.chunks[item.chunk_id];
        const symbol = item.name || chunk?.name || item.kind || chunk?.kind || 'declaration';
        const kind = item.kind || chunk?.kind || 'function';
        const startLine = item.start_line ?? chunk?.start_line;
        const endLine = item.end_line ?? chunk?.end_line;
        const refLabel = startLine !== undefined && endLine !== undefined
          ? `${item.path}:L${startLine}-L${endLine}`
          : item.path;
        return (
          <li className="ml-anomaly-row ml-anomaly-card" key={`${item.chunk_id}\0${item.metric}`}>
            <div className="ml-anomaly-head">
              <div className="ml-hit-title">
                <strong>{symbol}</strong>
                <span className="ml-kind-badge">{kind}</span>
              </div>
              <span className="ml-anomaly-metric">
                <strong>{item.metric}: {item.value}</strong> <span>threshold {item.threshold}</span>
              </span>
            </div>
            <span className="ml-reference">
              {github && startLine !== undefined && endLine !== undefined
                ? <a href={githubSource(github, item.path, startLine, endLine)} target="_blank" rel="noopener noreferrer">{refLabel} ↗</a>
                : <span>{refLabel}</span>}
              <button type="button" onClick={() => showFile(item.path)}>Show in graph</button>
            </span>
            {item.reason && <p className="ml-anomaly-reason">{item.reason}</p>}
            {item.suggestion && <p className="ml-anomaly-suggestion">Suggestion: {item.suggestion}</p>}
          </li>
        );
      })}</ul>
      {filteredAnomalies.length > ANOMALIES_PER_PAGE && (
        <div className="ml-pagination" aria-label="Anomaly pagination">
          <button
            type="button"
            className="button button-secondary"
            disabled={safeAnomalyPage <= 1}
            onClick={() => setAnomalyPage((p) => Math.max(1, p - 1))}
          >
            Previous
          </button>
          <span>
            Showing {(safeAnomalyPage - 1) * ANOMALIES_PER_PAGE + 1}–{Math.min(safeAnomalyPage * ANOMALIES_PER_PAGE, filteredAnomalies.length)} of {filteredAnomalies.length}
          </span>
          <button
            type="button"
            className="button button-secondary"
            disabled={safeAnomalyPage >= anomalyTotalPages}
            onClick={() => setAnomalyPage((p) => Math.min(anomalyTotalPages, p + 1))}
          >
            Next
          </button>
        </div>
      )}
    </div>}
  </section>;
}
