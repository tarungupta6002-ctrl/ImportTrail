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
import type {
  GitHubSnapshot,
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
} from '../../ml/browserSemantic';
import { rankHybridResults, type HybridHit, type HybridSearchOutcome } from '../../ml/hybridRank';

type View = 'search' | 'similar' | 'clusters' | 'anomalies';
interface Props {
  root: string;
  github?: GitHubSnapshot | null;
  serverMode?: 'loading' | 'local' | 'hosted' | 'unavailable';
  onSelectFile: (path: string) => void;
  sharedLexicalStatus?: LexicalStatus | null;
  sharedLexicalBusy?: boolean;
  sharedLexicalVersion?: number;
  onRunLexicalIndex?: (root: string) => Promise<LexicalStatus>;
}
const VIEWS: { id: View; label: string }[] = [
  { id: 'search', label: 'Semantic search' },
  { id: 'similar', label: 'Similar code' },
  { id: 'clusters', label: 'Clusters' },
  { id: 'anomalies', label: 'Anomalies' },
];
const MAX_BROWSER_CHUNKS = 2000;
const ANOMALIES_PER_PAGE = 25;
const ANOMALY_METRICS = ['all', 'lines', 'branches', 'nesting', 'parameters'] as const;

export function MLDashboard({
  root, github, serverMode = 'local', onSelectFile,
  sharedLexicalStatus, sharedLexicalBusy = false, sharedLexicalVersion = 0, onRunLexicalIndex,
}: Props) {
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
  const [error, setError] = useState<string | null>(null);
  const [browserState, setBrowserState] = useState<'idle' | 'downloading' | 'indexing' | 'ready' | 'error'>('idle');
  const [browserProgress, setBrowserProgress] = useState<number | null>(null);
  const [browserFile, setBrowserFile] = useState('');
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
  const statusVersion = useRef(0);
  const lexVersion = useRef(0);
  const browserOpVersion = useRef(0);
  const tabChosen = useRef(false);

  function resetBrowserResults() {
    setBrowserEmbeddedCount(0);
    setBrowserTotalAvailable(0);
    setBrowserDirsCovered(0);
    setBrowserDirsTotal(0);
    setBrowserTruncated(false);
    setBrowserError(null);
    setBrowserProgress(null);
    setBrowserFile('');
    setHybridOutcome(null);
    setSearch(null);
    setShowRelated(false);
    setExpandedCodeIds({});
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
    resetBrowserResults();
    browserOpVersion.current += 1;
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
    if (engineRef.current) {
      void engineRef.current.invalidate().catch(() => {});
    }
    setBrowserState('idle');
  }, [sharedLexicalVersion, usesSharedLexical]);

  useEffect(() => {
    return () => {
      browserOpVersion.current += 1;
      if (engineRef.current) {
        const old = engineRef.current;
        engineRef.current = null;
        void old.unload();
      }
    };
  }, []);

  const modelReady = status ? status.model_ready !== false : false;
  const useLocalPythonML = !hosted && (status === null || modelReady);
  const pythonIndexUsable = Boolean(status?.indexed && modelReady);
  const lexicalIndexUsable = Boolean(lexStatus?.indexed);
  const browserSupported = browserSemanticSupported();
  const browserReady = browserState === 'ready' && browserEmbeddedCount > 0;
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
      setBrowserFile('Initializing model…');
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
      setBrowserFile('Fetching directory-stratified code chunks…');
      setBrowserProgress(0);
      const chunkPayload = await mlLexicalChunks(root, MAX_BROWSER_CHUNKS);
      if (opVersion !== browserOpVersion.current) return;
      setBrowserTruncated(chunkPayload.truncated);
      setBrowserTotalAvailable(chunkPayload.total_available);
      setBrowserDirsCovered(chunkPayload.directories_covered ?? 0);
      setBrowserDirsTotal(chunkPayload.directories_total ?? 0);
      if (chunkPayload.chunks.length === 0) {
        setBrowserState('error');
        setBrowserError('No fresh code chunks are available to embed.');
        return;
      }
      const embedded = await engine.indexChunks(
        root,
        chunkPayload.chunks,
        (idx) => {
          if (opVersion !== browserOpVersion.current) return;
          const eta = idx.etaMs == null
            ? 'Estimating…'
            : idx.etaMs <= 0
            ? 'Finishing…'
            : `about ${Math.ceil(idx.etaMs / 1000)}s left`;
          setBrowserFile(`${idx.done} / ${idx.total} chunks · ${idx.reused ?? 0} reused · ${eta}`);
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
    } catch (cause) {
      if (opVersion !== browserOpVersion.current) return;
      setBrowserState('error');
      setBrowserError(cause instanceof Error ? cause.message : 'Browser semantic model failed to load.');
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
    if (engineRef.current) {
      await engineRef.current.cancel();
    }
    setBrowserState('idle');
    setBrowserProgress(null);
    setBrowserFile('');
    setBrowserError('Browser indexing cancelled.');
  }

  async function unloadBrowserModel() {
    browserOpVersion.current += 1;
    if (engineRef.current) {
      const old = engineRef.current;
      engineRef.current = null;
      await old.unload();
    }
    setBrowserState('idle');
    resetBrowserResults();
  }

  async function run(action: 'status' | 'index' | View) {
    setBusy(true);
    setError(null);
    try {
      if (action === 'status') {
        const nextStatus = await mlStatus(root, model, revision);
        statusVersion.current += 1;
        setStatus(nextStatus);
      } else if (action === 'index') {
        const nextStatus = await mlIndex(root, model, revision);
        statusVersion.current += 1;
        setStatus(nextStatus);
        setSearch(null);
        setHybridOutcome(null);
        setSimilar(null);
        setClusters(null);
      } else if (action === 'search') {
        const trimmed = query.trim();
        setShowRelated(false);
        setExpandedCodeIds({});
        setMatchRegionIdx({});
        if (useLocalPythonML) {
          setHybridOutcome(null);
          setSearch(await mlSearch(root, trimmed, model, revision));
        } else if (engineRef.current && browserReady) {
          // Fuse browser-local MiniLM vectors with full-repository FTS5/BM25 lexical hits.
          const [semResult, lexResult] = await Promise.all([
            engineRef.current.search(root, trimmed, 20),
            lexicalIndexUsable && typeof lexicalSearch === 'function'
              ? lexicalSearch(root, trimmed, 20).catch(() => null)
              : Promise.resolve(null),
          ]);
          setSearch(semResult);
          setHybridOutcome(rankHybridResults(trimmed, semResult.hits, lexResult?.hits ?? [], 10));
        }
      } else if (action === 'similar') {
        setSimilar(useLocalPythonML
          ? await mlSimilar(root, threshold, model, revision)
          : await mlLexicalSimilar(root, lexThreshold, 30));
        setSelectedPair(0);
      } else if (action === 'clusters') {
        setClusters(useLocalPythonML
          ? await mlClusters(root, count, model, revision)
          : await mlLexicalClusters(root, count));
        setSelectedChunk(null);
      } else {
        setAnomalies(await mlAnomalies(root));
        setAnomalyPage(1);
        setSelectedChunk(null);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'ML operation failed.');
    } finally {
      setBusy(false);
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
              <abbr className="ml-tip" title="Vector similarity from -1 to 1. Not an accuracy percentage or correctness guarantee.">
                cosine {hit.semanticScore.toFixed(3)}
              </abbr>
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
          ? 'Explore code patterns from this repository’s AST chunks.'
          : 'Scalable lexical similarity, clustering, syntax anomalies, and optional browser-local hybrid search.'}</p>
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
        <button type="button" className="button button-primary" disabled={busy || sharedLexicalBusy}
          onClick={() => void ensureLexicalIndex()}>
          {lexStatus?.indexed ? 'Refresh keyword index' : 'Index repository'}</button>
      </div>
      <p className="ml-notice" role="status">
        <strong>Independent readiness:</strong> Similar code (<abbr className="ml-tip" title="Term Frequency–Inverse Document Frequency: compares shared rare code tokens, not semantic meaning.">TF-IDF</abbr>), Clusters, and Anomalies run without server ML models or API keys.
        {hosted
          ? ' Hybrid search fuses full-repo keyword hits with optional browser-local Transformer embeddings.'
          : ' Local Python ML is unavailable; install optional ML deps locally or use browser-local semantic search below.'}
      </p>
    </>}

    <div className="ml-tabs" role="tablist" aria-label="ML analysis views">
      {VIEWS.map((item) => <button key={item.id} role="tab" type="button"
        aria-selected={view === item.id} onClick={() => { tabChosen.current = true; setView(item.id); setError(null); }}>
        {item.label}</button>)}
    </div>

    {view === 'search' && !useLocalPythonML && (
      <div className="ml-browser-model" role="region" aria-label="Browser semantic search">
        <p className="ml-notice">
          <strong><abbr className="ml-tip" title="Combines SQLite FTS5/BM25 keyword retrieval with browser-local MiniLM embeddings via Reciprocal Rank Fusion.">Hybrid search</abbr></strong>
          {' '}runs a small search model ({BROWSER_MODEL_ESTIMATED_MB} one-time download) privately inside your browser.
          {' '}Your code is never sent to an external embedding service.
          {' '}<code>{BROWSER_MODEL_ID}</code> · {BROWSER_MODEL_REVISION}
          {lexStatus && lexStatus.chunk_count > 300 && (
            <> Large repos take ~1–3 minutes on multi-thread desktop browsers (keyword search remains available while it runs).</>
          )}
        </p>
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
          <span>Save embeddings on this device for faster reloads (off by default; unchecking keeps existing saved data until cleared).</span>
        </label>
        {cacheNotice && <p className="ml-notice" role="status">{cacheNotice}</p>}
        {browserBackend && <p className="ml-result-meta ml-backend-meta">Active engine: {browserBackend.toUpperCase()}</p>}
        <div className="ml-model-bar">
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
                Ready · {browserEmbeddedCount} / {browserTotalAvailable || browserEmbeddedCount} eligible chunks
                {browserDirsTotal > 0 ? ` (${browserDirsCovered}/${browserDirsTotal} dirs)` : ''} in browser memory
              </span>
              <button type="button" className="button button-secondary" onClick={() => void loadAndEmbedInBrowser()}>
                Refresh embeddings
              </button>
              <button type="button" className="button button-secondary" onClick={() => void unloadBrowserModel()}>
                Unload model
              </button>
            </>
          )}
        </div>
        {(browserState === 'downloading' || browserState === 'indexing') && (
          <div className="ml-progress" role="status">
            <progress value={browserProgress ?? 0} max={100} aria-label="Model loading progress" />
            <span>{browserFile}</span>
          </div>
        )}
        {browserTruncated && (
          <p className="ml-notice">
            Partial browser coverage: embedded {browserEmbeddedCount} of {browserTotalAvailable} eligible chunks (directory-stratified to avoid alphabetical bias). Keyword index still covers the full repository.
          </p>
        )}
        {!browserSupported && (
          <p className="ml-error">Web Workers or WebAssembly are unavailable. Use Keyword search (FTS5 · BM25) in the Evidence workspace below.</p>
        )}
        {!lexicalIndexUsable && (
          <p className="ml-notice">Build the keyword index above before enabling browser semantic search.</p>
        )}
        {browserError && (
          <p role="alert" className="ml-error">
            {browserError} Use Keyword search (FTS5 · BM25) in the Evidence workspace below as a fallback.
          </p>
        )}
      </div>
    )}

    <form className="ml-action-bar" onSubmit={submit}>
      {view === 'search' && <label className="ml-grow">Question
        <input className="input" aria-label="Semantic query" value={query} maxLength={4096}
          disabled={useLocalPythonML ? !pythonIndexUsable : !browserReady}
          onChange={(event) => setQuery(event.target.value)} placeholder="Find code that validates a path" /></label>}
      {view === 'similar' && <label>
        <abbr className="ml-tip" title={useLocalPythonML
          ? 'Minimum vector cosine similarity (-1 to 1) required to surface a pair.'
          : 'Minimum sparse TF-IDF token similarity (0 to 1) required to surface a pair.'}>
          Minimum {useLocalPythonML ? 'cosine' : 'TF-IDF'} score
        </abbr>
        <input className="input" aria-label="Similarity threshold" type="number"
          min={useLocalPythonML ? '-1' : '0'} max="1" step="0.05"
          disabled={useLocalPythonML ? !pythonIndexUsable : !lexicalIndexUsable}
          value={activeThreshold}
          onChange={(event) => useLocalPythonML
            ? setThreshold(Number(event.target.value))
            : setLexThreshold(Number(event.target.value))} /></label>}
      {view === 'clusters' && <label>
        <abbr className="ml-tip" title="Target number of groups formed by deterministic spherical K-means clustering.">
          Cluster count
        </abbr>
        <input className="input" aria-label="Cluster count" type="number" min="2" max="20"
          disabled={useLocalPythonML ? !pythonIndexUsable : !lexicalIndexUsable}
          value={count} onChange={(event) => setCount(Number(event.target.value))} /></label>}
      {view === 'anomalies' && <span>Experimental syntax metrics; no model or index needed.</span>}
      <button type="submit" className="button button-primary" disabled={actionDisabled}>
        {busy ? 'Working…' : view === 'search' ? 'Search code'
          : view === 'similar' ? 'Find pairs'
          : view === 'clusters' ? 'Group code' : 'Measure code'}
      </button>
    </form>

    {busy && <p role="status" className="ml-notice">Processing this repository…</p>}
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
          <abbr className="ml-tip" title="Vector similarity from -1 to 1. Not an accuracy percentage.">
            cosine {hit.score.toFixed(3)}
          </abbr></div>
        {reference(hit.chunk)}
        {hit.graph_context.imports.length + hit.graph_context.dependents.length > 0 && (
          <p>{hit.graph_context.imports.length} imports · {hit.graph_context.dependents.length} dependents</p>
        )}
        <CodeSnippet code={hit.chunk.text.slice(0, 1600)} startLine={hit.chunk.start_line} />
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
            <CodeSnippet code={chunk.text.slice(0, 4000)} startLine={chunk.start_line} /></article>)}</div>
        <p className="ml-notice">{currentPair.exact_text ? 'Exact text match.' : 'Different source text.'}</p></>}
    </div>}

    {view === 'clusters' && clusters && <div className="ml-results">
      <p className="ml-result-meta">
        {clusters.mode === 'lexical_tfidf' ? 'Lexical clusters (sparse TF-IDF) · ' : ''}
        {clusters.clusters.length} groups · {clusters.model}@{clusters.revision}
        {clusters.silhouette !== null && (
          <>
            {' · '}
            <abbr className="ml-tip" title="Cluster cohesion vs separation (-1 to 1). Higher indicates tighter, better-separated groups.">
              silhouette {clusters.silhouette.toFixed(3)}
            </abbr>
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
        {reference(selected)}<CodeSnippet code={selected.text.slice(0, 4000)} startLine={selected.start_line} /></div>}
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
