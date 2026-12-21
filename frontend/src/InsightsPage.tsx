import type { ServerMode } from './RootApp';

/** Explain the model-backed workspace and open the live Studio tools. */
export function InsightsPage({ onOpenStudio, serverMode = 'local' }: {
  onOpenStudio: () => void; serverMode?: ServerMode;
}) {
  const hosted = serverMode === 'hosted';
  return <main className="content-page">
    <p className="eyebrow">ML insights</p>
    <h1>Explore code beyond imports.</h1>
    <p className="page-lede">{hosted
      ? 'Syntax anomaly metrics work on this hosted server. Embedding search, similarity comparison, and clustering depend on server ML availability or a local installation.'
      : 'Search actual AST chunks, compare similar code, inspect clusters, and review explainable syntax metrics.'}</p>
    <div className="doc-grid">
      <article className="doc-card"><span>{hosted ? 'SERVER OR LOCAL EXTRA' : 'OPTIONAL PYTHON EXTRA'}</span><h2>Code embeddings</h2><p>{hosted
        ? 'Semantic search, similarity, and clusters require optional ML support enabled on the server, or run ImportTrail locally with pip install "importtrail[ml]".'
        : 'Select a cached model and index the current repository. Model downloads are never automatic.'}</p></article>
      <article className="doc-card"><span>INTERPRET WITH CARE</span><h2>Similarity and clusters</h2><p>Scores help locate related code; they do not prove functional equivalence.</p></article>
      <article className="doc-card"><span>ALWAYS AVAILABLE</span><h2>Anomaly metrics</h2><p>Measured syntax offers review hints without requiring an embedding model or index.</p></article>
    </div>
    <div className="page-callout">
      <div><h2>Use real results in Studio</h2><p>{hosted
        ? 'Open Studio to review your active workspace or analyze a public GitHub repository.'
        : 'Analyze a local or public GitHub repository, then open its ML insights section.'}</p></div>
      <button className="button button-primary" onClick={onOpenStudio}>Open Studio</button>
    </div>
  </main>;
}
