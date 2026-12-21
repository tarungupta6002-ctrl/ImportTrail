/** Four repository-scoped ML views with independent readiness across local and hosted modes. */
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import {
  githubSource,
  lexicalIndex,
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
import { CodeSnippet } from '../CodeSnippet';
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
  const [similar, setSimilar] = useState<MLSimilarResult | null>(null);
  const [clusters, setClusters] = useState<MLClusterResult | null>(null);
  const [anomalies, setAnomalies] = useState<MLAnomalyResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [browserState, setBrowserState] = useState<'idle' | 'downloading' | 'indexing' | 'ready' | 'error'>('idle');
  const [browserProgress, setBrowserProgress] = useState<number | null>(null);
  const [browserFile, setBrowserFile] = useState('');
  const [browserEmbeddedCount, setBrowserEmbeddedCount] = useState(0);
  const [browserTruncated, setBrowserTruncated] = useState(false);
  const [browserError, setBrowserError] = useState<string | null>(null);
  const engineRef = useRef<BrowserSemanticEngine | null>(null);
  const statusVersion = useRef(0);
  const lexVersion = useRef(0);
  const browserOpVersion = useRef(0);
  const tabChosen = useRef(false);

  useEffect(() => {
    let active = true;
    const version = statusVersion.current;
    const lVersion = ++lexVersion.current;
    tabChosen.current = false;
    setView(hosted ? 'similar' : 'search');
    setSearch(null);
    setSimilar(null);
    setClusters(null);
    setAnomalies(null);
    setSelectedChunk(null);
    setBrowserEmbeddedCount(0);
    setBrowserTruncated(false);
    setBrowserError(null);
    setBrowserProgress(null);
    setBrowserFile('');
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
    // Invalidate derived lexical outputs & browser embeddings when either panel re-indexes.
    setSimilar(null);
    setClusters(null);
    setBrowserEmbeddedCount(0);
    setBrowserTruncated(false);
    setBrowserError(null);
    setBrowserProgress(null);
    setBrowserFile('');
    browserOpVersion.current += 1;
    if (engineRef.current) {
      const old = engineRef.current;
      engineRef.current = null;
      void old.unload();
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
      setBrowserEmbeddedCount(0);
      setBrowserState((prev) => (prev === 'ready' ? 'idle' : prev));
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
      await engine.loadModel((progress) => {
        if (opVersion !== browserOpVersion.current) return;
        if (progress.file) setBrowserFile(progress.file);
        if (typeof progress.progress === 'number') {
          setBrowserProgress(Math.max(0, Math.min(100, Math.round(progress.progress))));
        }
      });
      if (opVersion !== browserOpVersion.current) return;
      setBrowserState('indexing');
      setBrowserFile('Fetching bounded code chunks…');
      setBrowserProgress(0);
      const chunkPayload = await mlLexicalChunks(root, 300);
      if (opVersion !== browserOpVersion.current) return;
      setBrowserTruncated(chunkPayload.truncated);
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
          setBrowserFile(`Embedding chunk ${idx.done} / ${idx.total} in browser…`);
          setBrowserProgress(Math.round((idx.done / Math.max(1, idx.total)) * 100));
        },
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

  async function unloadBrowserModel() {
    browserOpVersion.current += 1;
    if (engineRef.current) {
      const old = engineRef.current;
      engineRef.current = null;
      await old.unload();
    }
    setBrowserState('idle');
    setBrowserProgress(null);
    setBrowserFile('');
    setBrowserEmbeddedCount(0);
    setBrowserTruncated(false);
    setBrowserError(null);
    setSearch(null);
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
        setSimilar(null);
        setClusters(null);
      } else if (action === 'search') {
        if (useLocalPythonML) {
          setSearch(await mlSearch(root, query.trim(), model, revision));
        } else if (engineRef.current && browserReady) {
          setSearch(await engineRef.current.search(root, query.trim(), 10));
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
  function reference(chunk: MLChunk) {
    const label = `${chunk.path}:L${chunk.start_line}-L${chunk.end_line}`;
    return <span className="ml-reference">
      {github ? <a href={githubSource(github, chunk.path, chunk.start_line, chunk.end_line)}
        target="_blank" rel="noopener noreferrer">{label} ↗</a> : <span>{label}</span>}
      <button type="button" onClick={() => showFile(chunk.path)}>Show in graph</button>
    </span>;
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
          : 'Hosted-ready lexical similarity, clustering, syntax anomalies, and optional browser-local semantic search.'}</p>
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
        <strong>Independent readiness:</strong> Similar code (lexical TF-IDF), Clusters (sparse TF-IDF), and Anomalies run without server ML models or API keys.
        {hosted
          ? ' Semantic search can optionally run locally inside your browser via Transformers.js.'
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
          <strong>Browser-local semantic search</strong> uses <code>{BROWSER_MODEL_ID}</code> ({BROWSER_MODEL_REVISION}, {BROWSER_MODEL_ESTIMATED_MB} download) inside a Web Worker.
          {' '}Source code and embeddings stay in browser memory only — nothing is sent to an external embedding provider.
        </p>
        <div className="ml-model-bar">
          {browserState !== 'ready' ? (
            <button type="button" className="button button-primary"
              disabled={browserState === 'downloading' || browserState === 'indexing' || !lexicalIndexUsable || !browserSupported}
              onClick={() => void loadAndEmbedInBrowser()}>
              {browserState === 'downloading' ? `Downloading… ${browserProgress ?? 0}%`
                : browserState === 'indexing' ? `Embedding… ${browserProgress ?? 0}%`
                : `Download & load model (${BROWSER_MODEL_ESTIMATED_MB})`}
            </button>
          ) : (
            <>
              <span className="ml-model-badge">Ready · {browserEmbeddedCount} chunks in browser memory</span>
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
          <p className="ml-notice">Embedded a bounded subset of repository chunks to protect browser memory.</p>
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
      {view === 'similar' && <label>Minimum {useLocalPythonML ? 'cosine' : 'TF-IDF'} score
        <input className="input" aria-label="Similarity threshold" type="number"
          min={useLocalPythonML ? '-1' : '0'} max="1" step="0.05"
          disabled={useLocalPythonML ? !pythonIndexUsable : !lexicalIndexUsable}
          value={activeThreshold}
          onChange={(event) => useLocalPythonML
            ? setThreshold(Number(event.target.value))
            : setLexThreshold(Number(event.target.value))} /></label>}
      {view === 'clusters' && <label>Cluster count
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

    {view === 'search' && search && <div className="ml-results">
      <p className="ml-result-meta">{search.hits.length} matches · {search.model}@{search.revision}</p>
      {search.hits.length === 0 && <p>No matching chunks.</p>}
      <ol>{search.hits.map((hit) => <li key={hit.chunk.id} className="ml-result-row">
        <div><strong>{hit.chunk.name || hit.chunk.kind}</strong> <span>cosine {hit.score.toFixed(3)}</span></div>
        {reference(hit.chunk)}
        {hit.graph_context.imports.length + hit.graph_context.dependents.length > 0 && (
          <p>{hit.graph_context.imports.length} imports · {hit.graph_context.dependents.length} dependents</p>
        )}
        <CodeSnippet code={hit.chunk.text.slice(0, 1600)} />
      </li>)}</ol>
    </div>}

    {view === 'similar' && similar && <div className="ml-results">
      <p className="ml-result-meta">
        {similar.mode === 'lexical_tfidf' ? 'Lexical similarity (TF-IDF) · ' : ''}
        {similar.pairs.length} candidate pairs · {similar.model}@{similar.revision}
      </p>
      <p className="ml-notice">{similar.warning}</p>
      {similar.pairs.length === 0 && <p>No pairs meet this threshold.</p>}
      {currentPair && <><div className="ml-pair-list">{similar.pairs.map((pair, index) =>
        <button type="button" key={`${pair.left.id}\0${pair.right.id}`} aria-pressed={selectedPair === index}
          onClick={() => setSelectedPair(index)}>{pair.left.name || pair.left.path} ↔ {pair.right.name || pair.right.path}
          <strong>{pair.score.toFixed(3)}</strong></button>)}</div>
        <div className="ml-compare">{([currentPair.left, currentPair.right] as const).map((chunk) =>
          <article key={chunk.id}><h3>{chunk.name || chunk.kind}</h3>{reference(chunk)}
            <CodeSnippet code={chunk.text.slice(0, 4000)} /></article>)}</div>
        <p className="ml-notice">{currentPair.exact_text ? 'Exact text match.' : 'Different source text.'}</p></>}
    </div>}

    {view === 'clusters' && clusters && <div className="ml-results">
      <p className="ml-result-meta">
        {clusters.mode === 'lexical_tfidf' ? 'Lexical clusters (sparse TF-IDF) · ' : ''}
        {clusters.clusters.length} groups · {clusters.model}@{clusters.revision}
        {clusters.silhouette !== null && ` · silhouette ${clusters.silhouette.toFixed(3)}`}
      </p>
      {clusters.insufficient_data && (
        <p className="ml-notice">{clusters.message ?? 'Insufficient indexed chunks for clustering.'}</p>
      )}
      <div className="ml-cluster-map">{clusters.clusters.map((group) => <section key={group.id}>
        <h3>{group.label ? group.label : `Group ${group.id + 1}`} <span>{group.chunk_ids.length} chunks</span></h3>
        {group.chunk_ids.map((id) => <button type="button" key={id}
          aria-pressed={selectedChunk === id} onClick={() => setSelectedChunk(id)}>
          {clusters.chunks[id]?.name || clusters.chunks[id]?.path || id}
          {id === group.representative_id && <small> representative</small>}</button>)}
      </section>)}</div>
      {selected && <div className="ml-selected-chunk"><h3>{selected.name || selected.kind}</h3>
        {reference(selected)}<CodeSnippet code={selected.text.slice(0, 4000)} /></div>}
    </div>}

    {view === 'anomalies' && anomalies && <div className="ml-results">
      <label className="ml-metric-filter">Metric <select className="input" value={metric}
        onChange={(event) => setMetric(event.target.value)}>
        {['all', 'lines', 'branches', 'nesting', 'parameters'].map((item) =>
          <option key={item} value={item}>{item}</option>)}</select></label>
      <p className="ml-notice">Experimental review hints from measured syntax; these are not defect findings.</p>
      {filteredAnomalies.length === 0 && <p>No findings for this metric.</p>}
      <ul>{filteredAnomalies.map((item) => <li className="ml-anomaly-row"
        key={`${item.chunk_id}\0${item.metric}`}>
        <strong>{item.metric}: {item.value} <span>threshold {item.threshold}</span></strong>
        {reference(anomalies.chunks[item.chunk_id])}
      </li>)}</ul>
    </div>}
  </section>;
}
