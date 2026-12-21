import type { ServerMode } from './RootApp';

/** Links to the maintained setup and API guides. */
const BASE = 'https://github.com/tarungupta6002-ctrl/ImportTrail/blob/main/';
export function DocsPage({ onOpenStudio, serverMode = 'local' }: {
  onOpenStudio: () => void; serverMode?: ServerMode;
}) {
  const hosted = serverMode === 'hosted';
  const guides = [
    ['Getting started', 'README.md', 'Install from PyPI, run Studio locally, or analyze a repository.'],
    ['Python SDK', 'docs/sdk.md', 'Typed analysis, impact, exports, and RAG examples.'],
    ['CLI reference', 'docs/cli.md', 'Commands, arguments, output formats, and exit codes.'],
    ['RAG and GraphRAG', 'docs/rag.md', 'Repository indexing, retrieval, provider configuration, and consent.'],
  ];
  return <main className="content-page">
    <p className="eyebrow">DOCUMENTATION</p>
    <h1>Build with a clear map.</h1>
    <p className="page-lede">{hosted
      ? 'This hosted deployment analyzes public GitHub repositories on the server. Install ImportTrail locally for private local paths and optional ML extras.'
      : 'ImportTrail is a local Python package with a loopback Studio. These guides document the current implementation.'}</p>
    <div className="doc-grid">{guides.map(([title, path, description]) =>
      <a className="doc-card" href={BASE + path} key={path} target="_blank" rel="noreferrer">
        <span>{path}</span><h2>{title} ↗</h2><p>{description}</p>
      </a>)}</div>
    <div className="page-callout">
      <div><h2>Ready to explore?</h2><p>{hosted
        ? 'Open Studio to analyze a public GitHub repository snapshot.'
        : 'Start the backend locally, then open a repository in Studio.'}</p></div>
      <button className="button button-primary" onClick={onOpenStudio}>Open Studio ↗</button>
    </div>
  </main>;
}
