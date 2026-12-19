/** Public pages and local analysis workspace. */
import { lazy, Suspense, useEffect, useState } from 'react';
import type { AnalysisResponse, GitHubSnapshot } from './api/types';
import { Brand } from './components/Brand';
import { LandingPage } from './LandingPage';

const StudioPage = lazy(() => import('./StudioPage').then((module) => ({ default: module.StudioPage })));
const DocsPage = lazy(() => import('./DocsPage').then((module) => ({ default: module.DocsPage })));
const InsightsPage = lazy(() => import('./InsightsPage').then((module) => ({ default: module.InsightsPage })));

type Page = 'home' | 'studio' | 'docs' | 'insights';
type Theme = 'dark' | 'light';
const PAGES: Page[] = ['home', 'studio', 'docs', 'insights'];
function pageFromHash(): Page {
  const hash = window.location.hash;
  if (hash.startsWith('#studio-')) return 'studio';
  const value = hash.slice(2);
  return PAGES.includes(value as Page) ? value as Page : 'home';
}

export default function RootApp() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [theme, setTheme] = useState<Theme>(() =>
    window.localStorage.getItem('importtrail-theme') === 'dark' ? 'dark' : 'light');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [studioPath, setStudioPath] = useState('');
  const [previewReport, setPreviewReport] = useState<AnalysisResponse | null>(null);
  const [previewGitHub, setPreviewGitHub] = useState<GitHubSnapshot | null>(null);
  const [studioReady, setStudioReady] = useState(false);
  const [studioSession, setStudioSession] = useState(0);

  useEffect(() => {
    const sync = () => setPage(pageFromHash());
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);
  useEffect(() => {
    window.localStorage.setItem('importtrail-theme', theme);
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  function navigate(next: Page) {
    window.location.hash = `/${next}`;
    setPage(next);
    window.scrollTo(0, 0);
  }
  function openStudio(path = '', report: AnalysisResponse | null = null, github: GitHubSnapshot | null = null) {
    setStudioPath(path); setPreviewReport(report); setPreviewGitHub(github); setStudioReady(Boolean(report));
    setStudioSession((previous) => previous + 1); navigate('studio');
  }
  function updateStudioWorkspace(state: {
    path: string; report: AnalysisResponse | null; github: GitHubSnapshot | null;
  }) {
    setStudioPath(state.path); setPreviewReport(state.report); setPreviewGitHub(state.github);
    setStudioReady(Boolean(state.report));
  }
  const nav = (['studio', 'docs', 'insights'] as const).map((item) =>
    <button key={item} type="button" className={page === item ? 'nav-link active' : 'nav-link'}
      aria-current={page === item ? 'page' : undefined}
      onClick={() => navigate(item)}>
      {item === 'insights' ? 'ML insights' : item === 'docs' ? 'Documentation' : 'Studio'}
    </button>);

  return <div className="app-shell" data-theme={theme}>
    <header className="topbar">
      <button type="button" className="brand-button" onClick={() => navigate('home')} aria-label="ImportTrail home"><Brand /></button>
      <nav className="top-nav" aria-label="Main navigation">{nav}</nav>
      <div className="top-actions">
        <button type="button" className="icon-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>{theme === 'dark' ? '☀' : '☾'}</button>
        <button type="button" className="button button-primary top-studio" onClick={() => openStudio()}>Open Studio ↗</button>
      </div>
    </header>
    {page === 'home' && <LandingPage onOpenStudio={openStudio} onNavigate={navigate} />}
    {page === 'studio' && <div className="studio-shell">
      <aside className={sidebarOpen ? 'studio-sidebar' : 'studio-sidebar collapsed'} aria-label="Studio navigation">
        <button type="button" className="sidebar-toggle" onClick={() => setSidebarOpen(!sidebarOpen)}
          aria-label={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'} aria-expanded={sidebarOpen}>
          {sidebarOpen ? '‹' : '›'}</button>
        {sidebarOpen && <><p className="sidebar-label">WORKSPACE</p>
          {([['#studio-graph', '⌘', 'Dependency graph'], ['#studio-impact', '◇', 'Change impact'],
            ['#studio-ml', '◈', 'ML insights'], ['#studio-chat', '✧', 'AI chat'],
            ['#studio-diagnostics', '⚑', 'Diagnostics']] as const)
            .map(([href, icon, label]) => studioReady ?
              <a href={href} key={href}>{icon} <span>{label}</span></a> :
              <span className="sidebar-disabled" aria-disabled="true" key={href}>{icon} <span>{label}</span></span>)}
          <div className="sidebar-note">Local analysis. Source leaves your machine only with explicit remote AI consent.</div>
        </>}
      </aside>
      <Suspense fallback={<p role="status" className="panel p-6 text-sm">Loading Studio…</p>}>
        <StudioPage key={studioSession} initialPath={studioPath} initialReport={previewReport} initialGitHub={previewGitHub}
          onReportChange={setStudioReady} onWorkspaceChange={updateStudioWorkspace} />
      </Suspense>
    </div>}
    {page === 'docs' && <Suspense fallback={<p role="status" className="panel p-6 text-sm">Loading documentation…</p>}>
      <DocsPage onOpenStudio={() => openStudio()} />
    </Suspense>}
    {page === 'insights' && <Suspense fallback={<p role="status" className="panel p-6 text-sm">Loading ML insights…</p>}>
      <InsightsPage onOpenStudio={() => openStudio()} />
    </Suspense>}
    <footer className="site-footer"><Brand compact /><span>Understand what your code depends on.</span><span>Local-first · JavaScript &amp; TypeScript</span></footer>
  </div>;
}
