/** Public pages and local analysis workspace. */
import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { serverHealth } from './api/client';
import { wikiConfig } from './api/wiki';
import type { AnalysisResponse, GitHubSnapshot, ImpactResponse } from './api/types';
import { Brand } from './components/Brand';
import {
  AlertIcon, BookOpenIcon, ChatIcon, ChevronLeftIcon, ChevronRightIcon, GraphIcon,
  ImpactIcon, MoonIcon, SparkIcon, SunIcon,
} from './components/Icons';
import { PanelSkeleton } from './components/Skeletons';
import { LandingPage } from './LandingPage';

const StudioPage = lazy(() => import('./StudioPage').then((module) => ({ default: module.StudioPage })));
const DocsPage = lazy(() => import('./DocsPage').then((module) => ({ default: module.DocsPage })));
const InsightsPage = lazy(() => import('./InsightsPage').then((module) => ({ default: module.InsightsPage })));

type Page = 'home' | 'studio' | 'docs' | 'insights';
type Theme = 'dark' | 'light';
export type ServerMode = 'loading' | 'local' | 'hosted' | 'unavailable';
export interface WorkspaceState {
  path: string;
  report: AnalysisResponse | null;
  github: GitHubSnapshot | null;
  selectedId: string | null;
  impact: ImpactResponse | null;
}
const PAGES: Page[] = ['home', 'studio', 'docs', 'insights'];
function pageFromHash(): Page {
  const hash = window.location.hash;
  if (hash.startsWith('#studio-') || hash.startsWith('#wiki/')) return 'studio';
  const value = hash.slice(2);
  return PAGES.includes(value as Page) ? value as Page : 'home';
}

export default function RootApp() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [theme, setTheme] = useState<Theme>(() =>
    window.localStorage.getItem('importtrail-theme') === 'dark' ? 'dark' : 'light');
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth > 1024);
  const [studioPath, setStudioPath] = useState('');
  const [previewReport, setPreviewReport] = useState<AnalysisResponse | null>(null);
  const [previewGitHub, setPreviewGitHub] = useState<GitHubSnapshot | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [impact, setImpact] = useState<ImpactResponse | null>(null);
  const [studioReady, setStudioReady] = useState(false);
  const [studioSession, setStudioSession] = useState(0);
  const [serverMode, setServerMode] = useState<ServerMode>('loading');
  const [healthAttempt, setHealthAttempt] = useState(0);
  const [activeSection, setActiveSection] = useState<string>('studio-graph');
  const [diagnosticsOpenSignal, setDiagnosticsOpenSignal] = useState(0);
  const [chatOpenSignal, setChatOpenSignal] = useState(0);
  const [wikiEnabled, setWikiEnabled] = useState(false);

  useEffect(() => {
    let active = true;
    if (typeof wikiConfig === 'function') {
      void wikiConfig().then((cfg) => {
        if (active) setWikiEnabled(Boolean(cfg?.enabled));
      }).catch(() => undefined);
    }
    return () => { active = false; };
  }, [healthAttempt]);

  const retryHealth = useCallback(() => {
    setServerMode('loading');
    setHealthAttempt((previous) => previous + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    void serverHealth(controller.signal).then((health) => {
      if (active) setServerMode(health.hosted ? 'hosted' : 'local');
    }).catch(() => {
      if (active) setServerMode('unavailable');
    });
    return () => { active = false; controller.abort(); };
  }, [healthAttempt]);

  useEffect(() => {
    const sync = () => setPage(pageFromHash());
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);
  useEffect(() => {
    let wasCompact = window.innerWidth <= 1024;
    const onResize = () => {
      const compact = window.innerWidth <= 1024;
      if (compact && !wasCompact) setSidebarOpen(false);
      wasCompact = compact;
    };
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('orientationchange', onResize);
    };
  }, []);
  useEffect(() => {
    window.localStorage.setItem('importtrail-theme', theme);
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    if (page !== 'studio' || !studioReady) return;
    const ids = ['studio-graph', 'studio-wiki', 'studio-impact', 'studio-ml', 'studio-chat', 'studio-diagnostics'];
    let raf = 0;

    const syncActiveSection = () => {
      raf = 0;
      const elements = ids
        .map((id) => document.getElementById(id))
        .filter((el): el is HTMLElement => Boolean(el));
      if (elements.length === 0) return;

      const vh = window.innerHeight || 900;
      const anchorY = vh * 0.28;
      // 1. Prefer the section crossing the 28% reading line.
      const crossing = elements.find((el) => {
        const rect = el.getBoundingClientRect();
        return rect.top <= anchorY && rect.bottom > anchorY;
      });
      // 2. Near bottom of document, prefer the visible section occupying the most viewport height
      //    so AI chat stays highlighted even when collapsed Diagnostics sits below it.
      const nearBottom = window.scrollY + vh >= document.documentElement.scrollHeight - 24;
      if (nearBottom) {
        let bestId = elements[elements.length - 1].id;
        let bestHeight = -1;
        for (const el of elements) {
          const rect = el.getBoundingClientRect();
          const visH = Math.max(0, Math.min(rect.bottom, vh) - Math.max(rect.top, 0));
          if (visH > bestHeight) {
            bestHeight = visH;
            bestId = el.id;
          }
        }
        setActiveSection(bestId);
        return;
      }
      if (crossing) {
        setActiveSection(crossing.id);
        return;
      }
      // 3. Fallback: nearest section whose top is above or closest to the anchor line.
      let fallback = elements[0];
      for (const el of elements) {
        if (el.getBoundingClientRect().top <= anchorY) fallback = el;
      }
      setActiveSection(fallback.id);
    };

    const onScroll = () => {
      if (!raf) raf = window.requestAnimationFrame(syncActiveSection);
    };
    syncActiveSection();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      if (raf) window.cancelAnimationFrame(raf);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, [page, studioReady, studioSession]);

  function navigate(next: Page) {
    window.location.hash = `/${next}`;
    setPage(next);
    window.scrollTo(0, 0);
  }
  function openStudio(path?: string, report?: AnalysisResponse | null, github?: GitHubSnapshot | null) {
    if (path !== undefined || report !== undefined || github !== undefined) {
      setStudioPath(path ?? '');
      setPreviewReport(report ?? null);
      setPreviewGitHub(github ?? null);
      setSelectedId(null);
      setImpact(null);
      setStudioReady(Boolean(report));
      setStudioSession((previous) => previous + 1);
    }
    navigate('studio');
  }
  const updateStudioWorkspace = useCallback((state: WorkspaceState) => {
    setStudioPath(state.path);
    setPreviewReport(state.report);
    setPreviewGitHub(state.github);
    setSelectedId(state.selectedId);
    setImpact(state.impact);
    setStudioReady(Boolean(state.report));
  }, []);
  const resetWorkspace = useCallback(() => {
    setStudioPath('');
    setPreviewReport(null);
    setPreviewGitHub(null);
    setSelectedId(null);
    setImpact(null);
    setStudioReady(false);
    setStudioSession((previous) => previous + 1);
  }, []);
  const nav = (['studio', 'docs', 'insights'] as const).map((item) =>
    <button key={item} type="button" className={page === item ? 'nav-link active' : 'nav-link'}
      aria-current={page === item ? 'page' : undefined}
      onClick={() => navigate(item)}>
      {item === 'insights' ? 'ML insights' : item === 'docs' ? 'Documentation' : 'Studio'}
    </button>);

  const sidebarNote = serverMode === 'hosted'
    ? 'Hosted mode: public GitHub repositories are processed on this server. Remote AI requires explicit per-question consent.'
    : 'Local analysis. Source leaves your machine only with explicit remote AI consent.';

  return <div className="app-shell" data-theme={theme}>
    <header className="topbar">
      <button type="button" className="brand-button" onClick={() => navigate('home')} aria-label="ImportTrail home"><Brand /></button>
      <nav className="top-nav" aria-label="Main navigation">{nav}</nav>
      <div className="top-actions">
        <button type="button" className="icon-button" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          {theme === 'dark' ? <SunIcon width={18} height={18} /> : <MoonIcon width={18} height={18} />}
        </button>
        <button type="button" className="button button-primary top-studio" onClick={() => openStudio()}>Open Studio ↗</button>
      </div>
    </header>
    {serverMode === 'unavailable' && <div className="health-banner" role="alert">
      <span>Backend status unavailable. Wait briefly if the hosted server is starting, or start importtrail-serve locally and retry.</span>
      <button type="button" className="button button-secondary" onClick={retryHealth}>Retry connection</button>
    </div>}
    {page === 'home' && <LandingPage onOpenStudio={openStudio} onNavigate={navigate}
      serverMode={serverMode} onRetryHealth={retryHealth} />}
    {page === 'studio' && <div className="studio-shell">
      <aside className={sidebarOpen ? 'studio-sidebar' : 'studio-sidebar collapsed'} aria-label="Studio navigation">
        <button type="button" className="sidebar-toggle" onClick={() => setSidebarOpen(!sidebarOpen)}
          aria-label={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'} aria-expanded={sidebarOpen}>
          {sidebarOpen ? <ChevronLeftIcon width={16} height={16} /> : <ChevronRightIcon width={16} height={16} />}</button>
        {sidebarOpen && <><p className="sidebar-label">WORKSPACE</p>
          {([
            ['#studio-graph', GraphIcon, 'Dependency graph', false],
            ...(wikiEnabled ? [['#studio-wiki', BookOpenIcon, 'Repository wiki', true] as const] : []),
            ['#studio-impact', ImpactIcon, 'Change impact', false],
            ['#studio-ml', SparkIcon, 'ML insights', false],
            ['#studio-chat', ChatIcon, 'AI chat', false],
            ['#studio-diagnostics', AlertIcon, 'Diagnostics', false],
          ] as const).map(([href, Icon, label, isBeta]) => {
            const id = href.slice(1);
            return studioReady ? (
              <a
                href={href}
                key={href}
                className={activeSection === id ? 'active' : undefined}
                aria-current={activeSection === id ? 'location' : undefined}
                onClick={() => {
                  setActiveSection(id);
                  if (id === 'studio-diagnostics') setDiagnosticsOpenSignal((n) => n + 1);
                  if (id === 'studio-chat') setChatOpenSignal((n) => n + 1);
                }}
              >
                <Icon width={15} height={15} />
                <span>{label}</span>
                {isBeta && <span className="sidebar-beta-pill">Beta</span>}
              </a>
            ) : (
              <span className="sidebar-disabled" aria-disabled="true" key={href}>
                <Icon width={15} height={15} />
                <span>{label}</span>
                {isBeta && <span className="sidebar-beta-pill">Beta</span>}
              </span>
            );
          })}
          <div className="sidebar-note">{sidebarNote}</div>
        </>}
      </aside>
      <Suspense fallback={<div className="studio-main"><PanelSkeleton label="Loading Studio…" lines={4} /></div>}>
        <StudioPage key={studioSession} initialPath={studioPath} initialReport={previewReport}
          initialGitHub={previewGitHub} initialSelectedId={selectedId} initialImpact={impact}
          serverMode={serverMode} onRetryHealth={retryHealth}
          diagnosticsOpenSignal={diagnosticsOpenSignal}
          chatOpenSignal={chatOpenSignal}
          onReportChange={setStudioReady} onWorkspaceChange={updateStudioWorkspace}
          onResetWorkspace={resetWorkspace} />
      </Suspense>
    </div>}
    {page === 'docs' && <Suspense fallback={<main className="content-page"><PanelSkeleton label="Loading documentation…" lines={4} /></main>}>
      <DocsPage serverMode={serverMode} onOpenStudio={() => openStudio()} />
    </Suspense>}
    {page === 'insights' && <Suspense fallback={<main className="content-page"><PanelSkeleton label="Loading ML insights…" lines={4} /></main>}>
      <InsightsPage serverMode={serverMode} onOpenStudio={() => openStudio()} />
    </Suspense>}
    <footer className="site-footer"><Brand compact /><span>Understand what your code depends on.</span><span>{serverMode === 'hosted' ? 'Hosted mode · Public GitHub snapshots processed on server' : 'Local-first · JavaScript & TypeScript'}</span></footer>
  </div>;
}
