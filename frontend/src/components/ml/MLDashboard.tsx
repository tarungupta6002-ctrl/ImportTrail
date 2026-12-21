/** Four repository-scoped ML views over real indexed chunks and measured metrics. */
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { githubSource, mlAnomalies, mlClusters, mlIndex, mlSearch, mlSimilar, mlStatus } from '../../api/client';
import { CodeSnippet } from '../CodeSnippet';
import type { GitHubSnapshot, MLAnomalyResult, MLChunk, MLClusterResult, MLSearchResult,
  MLSimilarResult, MLStatus } from '../../api/types';

type View = 'search' | 'similar' | 'clusters' | 'anomalies';
interface Props {
  root: string;
  github?: GitHubSnapshot | null;
  serverMode?: 'loading' | 'local' | 'hosted' | 'unavailable';
  onSelectFile: (path: string) => void;
}
const VIEWS: { id: View; label: string }[] = [
  { id: 'search', label: 'Semantic search' }, { id: 'similar', label: 'Similar code' },
  { id: 'clusters', label: 'Clusters' }, { id: 'anomalies', label: 'Anomalies' },
];

export function MLDashboard({ root, github, serverMode = 'local', onSelectFile }: Props) {
  const hosted = serverMode === 'hosted';
  const [view, setView] = useState<View>('search');
  const [status, setStatus] = useState<MLStatus | null>(null);
  const [model, setModel] = useState('');
  const [revision, setRevision] = useState('');
  const [query, setQuery] = useState('');
  const [threshold, setThreshold] = useState(0.8);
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
  const statusVersion = useRef(0);

  useEffect(() => {
    let active = true;
    const version = statusVersion.current;
    void mlStatus(root).then((result) => {
      if (active && version === statusVersion.current) {
        setStatus(result); setModel(result.model); setRevision(result.revision);
      }
    }).catch((cause: unknown) => {
      if (active && version === statusVersion.current) {
        setError(cause instanceof Error ? cause.message : 'ML status unavailable.');
      }
    });
    return () => { active = false; };
  }, [root]);

  const modelReady = status ? status.model_ready !== false : false;
  const indexUsable = Boolean(status?.indexed && modelReady);
  const availabilityNote = (() => {
    if (!status) return '';
    if (status.availability_reason) return ` ${status.availability_reason}`;
    if (!status.ml_extra_installed) {
      return hosted
        ? ' Embedding features are not enabled on this hosted server.'
        : ' Optional ML dependencies are not installed locally.';
    }
    if (status.model_cached === false) {
      return hosted
        ? ' Embedding model is not available on this hosted server.'
        : ' Selected model is not in the local cache.';
    }
    return '';
  })();
  const indexSummary = (() => {
    if (!status) return 'Checking index…';
    if (status.state === 'empty') return 'Index is empty (0 usable chunks).';
    if (status.state === 'failed') return 'Existing index could not be read.';
    if (status.indexed) return `${status.file_count} indexed files · ${status.chunk_count} chunks`;
    return 'No ML index yet.';
  })();

  async function run(action: 'status' | 'index' | View) {
    setBusy(true); setError(null);
    try {
      if (action === 'status') {
        const nextStatus = await mlStatus(root, model, revision);
        statusVersion.current += 1;
        setStatus(nextStatus);
      } else if (action === 'index') {
        const nextStatus = await mlIndex(root, model, revision);
        statusVersion.current += 1;
        setStatus(nextStatus);
        setSearch(null); setSimilar(null); setClusters(null);
      } else if (action === 'search') {
        setSearch(await mlSearch(root, query.trim(), model, revision));
      } else if (action === 'similar') {
        setSimilar(await mlSimilar(root, threshold, model, revision)); setSelectedPair(0);
      } else if (action === 'clusters') {
        setClusters(await mlClusters(root, count, model, revision)); setSelectedChunk(null);
      } else {
        setAnomalies(await mlAnomalies(root)); setSelectedChunk(null);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'ML operation failed.');
    } finally { setBusy(false); }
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
  const selected = clusters?.chunks[selectedChunk ?? ''];
  const filteredAnomalies = anomalies?.anomalies.filter((item) => metric === 'all' || item.metric === metric) ?? [];
  const currentPair = similar?.pairs[selectedPair];
  const stale = view === 'search' ? search?.stale_files : view === 'similar' ?
    similar?.stale_files : view === 'clusters' ? clusters?.stale_files : undefined;

  return <section className="ml-workspace" aria-label="ML insights">
    <header className="ml-heading">
      <div><h2>ML insights</h2><p>Explore code patterns from this repository’s AST chunks.</p></div>
      <span className="ml-model-badge">{status ? `${status.model}@${status.revision.slice(0, 12)}` : 'Checking model…'}</span>
    </header>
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
      {availabilityNote}
      {' '}Model downloads are disabled.</p>
    {status && !modelReady && <p className="ml-notice" role="status">
      {hosted
        ? 'Semantic embedding search, similar code, and clusters are unavailable on this hosted server. Keyword search (FTS5 · BM25) and syntax-based Anomalies remain available.'
        : 'Model-backed views are disabled until optional ML dependencies and a cached model are ready. Keyword search (FTS5 · BM25) and syntax-based Anomalies remain available.'}
    </p>}
    <div className="ml-tabs" role="tablist" aria-label="ML analysis views">
      {VIEWS.map((item) => <button key={item.id} role="tab" type="button"
        aria-selected={view === item.id} onClick={() => { setView(item.id); setError(null); }}>
        {item.label}</button>)}
    </div>
    <form className="ml-action-bar" onSubmit={submit}>
      {view === 'search' && <label className="ml-grow">Question
        <input className="input" aria-label="Semantic query" value={query} maxLength={4096}
          disabled={!indexUsable}
          onChange={(event) => setQuery(event.target.value)} placeholder="Find code that validates a path" /></label>}
      {view === 'similar' && <label>Minimum cosine score
        <input className="input" aria-label="Similarity threshold" type="number" min="-1" max="1" step="0.05"
          disabled={!indexUsable}
          value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /></label>}
      {view === 'clusters' && <label>Cluster count
        <input className="input" aria-label="Cluster count" type="number" min="2" max="20"
          disabled={!indexUsable}
          value={count} onChange={(event) => setCount(Number(event.target.value))} /></label>}
      {view === 'anomalies' && <span>Experimental syntax metrics; no model needed.</span>}
      <button type="submit" className="button button-primary" disabled={busy || (view !== 'anomalies' && !indexUsable) ||
        (view === 'search' && !query.trim())}>{busy ? 'Working…' : view === 'search' ? 'Search code' :
        view === 'similar' ? 'Find pairs' : view === 'clusters' ? 'Group code' : 'Measure code'}</button>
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
        <p>{hit.graph_context.imports.length} imports · {hit.graph_context.dependents.length} dependents</p>
        <CodeSnippet code={hit.chunk.text.slice(0, 1600)} />
      </li>)}</ol>
    </div>}

    {view === 'similar' && similar && <div className="ml-results">
      <p className="ml-result-meta">{similar.pairs.length} candidate pairs · {similar.model}@{similar.revision}</p>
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
      <p className="ml-result-meta">{clusters.clusters.length} groups · {clusters.model}@{clusters.revision}
        {clusters.silhouette !== null && ` · silhouette ${clusters.silhouette.toFixed(3)}`}</p>
      <div className="ml-cluster-map">{clusters.clusters.map((group) => <section key={group.id}>
        <h3>Group {group.id + 1} <span>{group.chunk_ids.length} chunks</span></h3>
        {group.chunk_ids.map((id) => <button type="button" key={id}
          aria-pressed={selectedChunk === id} onClick={() => setSelectedChunk(id)}>
          {clusters.chunks[id]?.name || clusters.chunks[id]?.path || id}
          {id === group.representative_id && <small> representative</small>}</button>)}
      </section>)}</div>
      {selected && <div className="ml-selected-chunk"><h3>{selected.name || selected.kind}</h3>
        {reference(selected)}<pre><code>{selected.text.slice(0, 4000)}</code></pre></div>}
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
