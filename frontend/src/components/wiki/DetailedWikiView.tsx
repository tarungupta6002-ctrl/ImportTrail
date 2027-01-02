/** Phase DW-6 Detailed Wiki (Beta): documentation-grade layout, scroll-safe navigation, and portal Reader mode. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { AnswerCitation } from '../../api/types';
import {
  generateDetailedBatch,
  generateDetailedSection,
  previewDetailedWiki,
  readDetailedWiki,
  type DetailedWiki,
  type DetailedWikiPage,
  type DetailedWikiPreview,
  type WikiCitation,
} from '../../api/wiki';
import { SafeMarkdownBody } from '../chat/Markdown';
import { DiagramIrView } from './DiagramIrView';
import { shortLabel, SourceView } from './source';
import { StructuredTables } from './StructuredTables';
import { WikiSidebar } from './WikiSidebar';
import { WikiToc } from './WikiToc';

interface Props {
  root: string;
  displayName?: string;
  model: string | null;
  reason: string | null;
  onRunLexicalIndex: (root: string) => Promise<unknown>;
  onSelectFile?: (path: string) => void;
}

const asAnswerCitations = (citations: WikiCitation[]): AnswerCitation[] =>
  citations.map((item) => ({ ...item, chunk_id: item.id, reason: '', graph_evidence: [] }));

function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined'
    && Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
}

function repoShortName(root: string, displayName?: string): string {
  if (displayName && displayName.trim()) return displayName.trim();
  const clean = root.replace(/\\/g, '/').replace(/\/+$/, '');
  const parts = clean.split('/').filter(Boolean);
  if (parts.length >= 2 && root.startsWith('http')) return `${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
  if (/^gh:[a-f0-9]{12,}$/i.test(clean)) return 'Public Repository';
  return parts[parts.length - 1] || 'Repository Wiki';
}

export function DetailedWikiView({ root, displayName, model, reason, onRunLexicalIndex, onSelectFile }: Props) {
  const [wiki, setWiki] = useState<DetailedWiki | null>(null);
  const [pageId, setPageId] = useState('overview');
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [includeSubfeatures, setIncludeSubfeatures] = useState(false);
  const [readerMode, setReaderMode] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [mobileTocOpen, setMobileTocOpen] = useState(false);
  const [genMenuOpen, setGenMenuOpen] = useState(false);
  const [infoOpen, setInfoOpen] = useState(false);
  const [activeSectionId, setActiveSectionId] = useState<string>('');
  const [preview, setPreview] = useState<DetailedWikiPreview | null>(null);
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState('');
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [source, setSource] = useState<{ citation: WikiCitation; excerpts: WikiCitation[] } | null>(null);

  const cancelRef = useRef(false);
  const liveRef = useRef(true);
  const subRef = useRef(false);
  const scopeRef = useRef<string[] | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const articleRef = useRef<HTMLElement>(null);
  const readerScrollRef = useRef<HTMLDivElement>(null);
  const readerBtnRef = useRef<HTMLButtonElement>(null);
  const mobileNavBtnRef = useRef<HTMLButtonElement>(null);
  const mobileTocBtnRef = useRef<HTMLButtonElement>(null);
  const mobileNavDrawerRef = useRef<HTMLDivElement>(null);
  const mobileTocDrawerRef = useRef<HTMLDivElement>(null);
  const consentRef = useRef<HTMLElement>(null);
  const prevMobileNavRef = useRef(false);
  const prevMobileTocRef = useRef(false);
  const genMenuRef = useRef<HTMLDivElement>(null);
  const infoMenuRef = useRef<HTMLDivElement>(null);
  const pendingSectionRef = useRef<string | null>(null);
  const savedStudioScrollRef = useRef<number | null>(null);
  const prevReaderModeRef = useRef(false);
  const navVersionRef = useRef(0);
  const userNavigatedRef = useRef(false);

  useEffect(() => {
    liveRef.current = true;
    return () => {
      liveRef.current = false;
      cancelRef.current = true;
    };
  }, []);

  // Initialize expanded groups when wiki data loads (preserve existing expansion on refreshes).
  useEffect(() => {
    if (!wiki) return;
    setExpanded((prev) => {
      if (prev.size > 0) return prev;
      return new Set(wiki.pages.filter((p) => p.level <= 2).map((p) => p.page_id));
    });
  }, [wiki]);

  // Lock background document scroll when Reader mode portal is active & restore on exit/unmount.
  useEffect(() => {
    if (!readerMode) {
      if (prevReaderModeRef.current) {
        prevReaderModeRef.current = false;
        const restoreY = savedStudioScrollRef.current;
        savedStudioScrollRef.current = null;
        if (restoreY !== null) {
          window.requestAnimationFrame(() => {
            window.scrollTo?.({ top: restoreY, behavior: 'auto' });
            readerBtnRef.current?.focus({ preventScroll: true });
          });
        }
      }
      return;
    }

    prevReaderModeRef.current = true;
    const prevBodyOverflow = document.body.style.overflow;
    const prevDocOverflow = document.documentElement.style.overflow;
    document.body.style.overflow = 'hidden';
    document.documentElement.style.overflow = 'hidden';
    if (readerScrollRef.current) readerScrollRef.current.scrollTop = 0;

    return () => {
      document.body.style.overflow = prevBodyOverflow;
      document.documentElement.style.overflow = prevDocOverflow;
    };
  }, [readerMode]);

  // Move focus into mobile drawers on open and restore focus to trigger button on close.
  useEffect(() => {
    if (mobileNavOpen) {
      prevMobileNavRef.current = true;
      window.requestAnimationFrame(() => {
        const focusable = mobileNavDrawerRef.current?.querySelector<HTMLElement>('input, button');
        focusable?.focus({ preventScroll: true });
      });
    } else if (prevMobileNavRef.current) {
      prevMobileNavRef.current = false;
      mobileNavBtnRef.current?.focus({ preventScroll: true });
    }
  }, [mobileNavOpen]);

  useEffect(() => {
    if (mobileTocOpen) {
      prevMobileTocRef.current = true;
      window.requestAnimationFrame(() => {
        const focusable = mobileTocDrawerRef.current?.querySelector<HTMLElement>('button');
        focusable?.focus({ preventScroll: true });
      });
    } else if (prevMobileTocRef.current) {
      prevMobileTocRef.current = false;
      mobileTocBtnRef.current?.focus({ preventScroll: true });
    }
  }, [mobileTocOpen]);

  // Bring freshly opened consent preview into view cleanly below the sticky toolbar.
  useEffect(() => {
    if (!preview || !consentRef.current) return;
    const motion: ScrollBehavior = prefersReducedMotion() ? 'auto' : 'smooth';
    consentRef.current.scrollIntoView?.({ behavior: motion, block: 'start' });
  }, [preview]);

  // Close menus/drawers/Reader mode cleanly on Escape.
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key !== 'Escape') return;
      if (genMenuOpen) {
        setGenMenuOpen(false);
        return;
      }
      if (infoOpen) {
        setInfoOpen(false);
        return;
      }
      if (mobileNavOpen) {
        setMobileNavOpen(false);
        return;
      }
      if (mobileTocOpen) {
        setMobileTocOpen(false);
        return;
      }
      // Do not exit Reader mode if a native fullscreen diagram <dialog> is open on top!
      if (document.querySelector('dialog.wiki-diagram-full[open]')) return;
      if (readerMode) setReaderMode(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [genMenuOpen, infoOpen, mobileNavOpen, mobileTocOpen, readerMode]);

  // Close dropdown popovers on outside click.
  useEffect(() => {
    if (!genMenuOpen && !infoOpen) return;
    const onPointer = (ev: MouseEvent) => {
      const target = ev.target as Node;
      if (genMenuOpen && genMenuRef.current && !genMenuRef.current.contains(target)) setGenMenuOpen(false);
      if (infoOpen && infoMenuRef.current && !infoMenuRef.current.contains(target)) setInfoOpen(false);
    };
    document.addEventListener('mousedown', onPointer);
    return () => document.removeEventListener('mousedown', onPointer);
  }, [genMenuOpen, infoOpen]);

  const scrollArticleIntoReadingPosition = useCallback((behavior: ScrollBehavior) => {
    if (readerMode && readerScrollRef.current) {
      readerScrollRef.current.scrollTo?.({ top: 0, behavior });
      return;
    }
    const articleEl = articleRef.current;
    if (!articleEl) return;
    // Never reset the full Studio window to document top (y = 0)!
    // Only adjust if the article's top edge is scrolled above the sticky toolbar.
    const toolbarH = rootRef.current?.querySelector('.dw6-toolbar')?.getBoundingClientRect().height ?? 56;
    const rect = articleEl.getBoundingClientRect();
    const targetY = Math.max(0, Math.round(window.scrollY + rect.top - toolbarH - 16));
    if (rect.top < toolbarH + 8 || rect.top > window.innerHeight * 0.65) {
      if (Math.abs(targetY - window.scrollY) > 4) {
        window.scrollTo?.({ top: targetY, behavior });
      }
    }
  }, [readerMode]);

  // React lifecycle deep-link & back/forward sync (ZERO arbitrary setTimeout!).
  useEffect(() => {
    if (!wiki) return;
    const applyHash = () => {
      const m = window.location.hash.match(/^#wiki\/([^/]+)(?:\/(.+))?$/);
      if (!m) return;
      const targetPage = decodeURIComponent(m[1]);
      if (!wiki.pages.some((p) => p.page_id === targetPage)) return;
      setPageId(targetPage);
      const target = wiki.pages.find((p) => p.page_id === targetPage);
      if (target?.parent_id) {
        setExpanded((prev) => {
          if (prev.has(target.parent_id!)) return prev;
          const next = new Set(prev);
          next.add(target.parent_id!);
          return next;
        });
      }
      if (m[2]) {
        pendingSectionRef.current = decodeURIComponent(m[2]);
      } else {
        pendingSectionRef.current = null;
      }
    };
    applyHash();
    window.addEventListener('hashchange', applyHash);
    window.addEventListener('popstate', applyHash);
    return () => {
      window.removeEventListener('hashchange', applyHash);
      window.removeEventListener('popstate', applyHash);
    };
  }, [wiki]);

  const activeIdx = wiki?.pages.findIndex((p) => p.page_id === pageId) ?? -1;
  const activePage: DetailedWikiPage | undefined =
    (activeIdx >= 0 ? wiki?.pages[activeIdx] : undefined) ?? wiki?.pages[0];
  const prevPage = wiki && activeIdx > 0 ? wiki.pages[activeIdx - 1] : null;
  const nextPage = wiki && activeIdx >= 0 && activeIdx < wiki.pages.length - 1 ? wiki.pages[activeIdx + 1] : null;
  const parentPage = activePage?.parent_id ? wiki?.pages.find((p) => p.page_id === activePage.parent_id) ?? null : null;

  // Execute pending section scroll or article-top positioning strictly after activePage commits.
  useEffect(() => {
    if (!activePage) return;
    const motion: ScrollBehavior = prefersReducedMotion() ? 'auto' : 'smooth';
    const pendingSec = pendingSectionRef.current;
    if (pendingSec) {
      const el = document.getElementById(`dw-sec-${pendingSec}`);
      if (el) {
        pendingSectionRef.current = null;
        setActiveSectionId(pendingSec);
        el.scrollIntoView?.({ behavior: motion, block: 'start' });
        return;
      }
    }
    setActiveSectionId(activePage.sections[0]?.section_id ?? '');
    if (userNavigatedRef.current) {
      userNavigatedRef.current = false;
      scrollArticleIntoReadingPosition(motion);
    }
  }, [activePage, scrollArticleIntoReadingPosition]);

  // Active section scroll-spy inside the active scroll container.
  useEffect(() => {
    if (!activePage || typeof IntersectionObserver === 'undefined') return;
    const rootEl = readerMode ? readerScrollRef.current : null;
    const nodes = activePage.sections
      .map((s) => document.getElementById(`dw-sec-${s.section_id}`))
      .filter((el): el is HTMLElement => Boolean(el));
    if (nodes.length === 0) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          const id = visible[0].target.id.replace(/^dw-sec-/, '');
          setActiveSectionId(id);
        }
      },
      { root: rootEl, rootMargin: '-12% 0px -65% 0px', threshold: 0 },
    );
    nodes.forEach((n) => observer.observe(n));
    return () => observer.disconnect();
  }, [activePage, readerMode]);

  const selectPage = useCallback((nextId: string) => {
    navVersionRef.current += 1;
    userNavigatedRef.current = true;
    pendingSectionRef.current = null;
    setSource(null);
    setPageId(nextId);
    const target = wiki?.pages.find((p) => p.page_id === nextId);
    if (target?.parent_id) {
      setExpanded((prev) => {
        if (prev.has(target.parent_id!)) return prev;
        const next = new Set(prev);
        next.add(target.parent_id!);
        return next;
      });
    }
    const nextHash = `#wiki/${encodeURIComponent(nextId)}`;
    if (window.location.hash !== nextHash) {
      window.history?.pushState?.(null, '', nextHash);
    }
  }, [wiki]);

  const toggleExpand = useCallback((id: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const enterReaderMode = useCallback(() => {
    savedStudioScrollRef.current = window.scrollY;
    setGenMenuOpen(false);
    setInfoOpen(false);
    setReaderMode(true);
  }, []);

  const exitReaderMode = useCallback(() => {
    setGenMenuOpen(false);
    setInfoOpen(false);
    setMobileNavOpen(false);
    setMobileTocOpen(false);
    setReaderMode(false);
  }, []);

  const openSourcePath = useCallback((path: string, line?: number) => {
    onSelectFile?.(path);
    const matching: WikiCitation[] = [];
    if (activePage) {
      for (const sec of activePage.sections) {
        for (const c of sec.content?.citations ?? []) {
          if (c.path === path) matching.push(c);
        }
        for (const d of sec.diagrams) {
          for (const c of d.citations) {
            if (c.path === path) matching.push(c);
          }
        }
      }
    }
    const chosen = matching.find((c) => line !== undefined && line >= c.start_line && line <= c.end_line)
      ?? matching[0]
      ?? { id: 'SRC', path, start_line: line ?? 1, end_line: line ?? 1, excerpt_ranges: [[line ?? 1, line ?? 1]], code: '' };
    setSource({ citation: chosen, excerpts: matching.length ? matching : [chosen] });
  }, [activePage, onSelectFile]);

  const loadDetailed = async (forceRefresh = false) => {
    setBusy(forceRefresh ? 'Rebuilding fresh Wiki structure…' : 'Loading Detailed Wiki (checking cache)…');
    setError('');
    try {
      await onRunLexicalIndex(root);
      const data = await readDetailedWiki(root, forceRefresh);
      if (!liveRef.current) return;
      setWiki(data);
      setExpanded((prev) => (prev.size > 0 ? prev : new Set(data.pages.filter((p) => p.level <= 2).map((p) => p.page_id))));
      if (!data.pages.some((p) => p.page_id === pageId)) {
        setPageId(data.pages[0]?.page_id ?? 'overview');
      }
    } catch (err) {
      if (liveRef.current) setError(err instanceof Error ? err.message : 'Failed to load Detailed Wiki.');
    } finally {
      if (liveRef.current) setBusy('');
    }
  };

  const openPreview = async (scope: 'current' | 'selected' | 'all') => {
    setGenMenuOpen(false);
    setBusy('Calculating exact evidence preview and cost…');
    setError('');
    setAgreed(false);
    try {
      const featureIds =
        scope === 'current'
          ? (activePage ? [activePage.page_id] : null)
          : scope === 'selected'
            ? [...selectedIds]
            : null;
      if (scope === 'selected' && (!featureIds || featureIds.length === 0)) {
        setError('Select at least one feature in the sidebar first.');
        setBusy('');
        return;
      }
      const next = await previewDetailedWiki(root, featureIds, includeSubfeatures);
      if (liveRef.current) {
        setPreview(next);
        scopeRef.current = featureIds;
        subRef.current = includeSubfeatures;
      }
    } catch (err) {
      if (liveRef.current) setError(err instanceof Error ? err.message : 'Preview failed.');
    } finally {
      if (liveRef.current) setBusy('');
    }
  };

  const runGeneration = async (approved: DetailedWikiPreview) => {
    cancelRef.current = false;
    setPreview(null);
    setError('');
    const batches = approved.batches && approved.batches.length > 0 ? approved.batches : null;
    const total = batches ? batches.length : approved.sections.length;
    setProgress({ done: 0, total });
    setBusy(`Generating 0/${total} ${batches ? 'batch(es)' : 'sections'}…`);
    let done = 0;
    try {
      if (batches) {
        for (const batch of batches) {
          if (!liveRef.current || cancelRef.current) break;
          setBusy(`Generating batch ${done + 1}/${total}: ${batch.page_title} (${batch.section_ids.length} sections)…`);
          await generateDetailedBatch(
            root,
            batch.section_ids,
            approved.consent_digest,
            approved.shared,
            scopeRef.current,
            subRef.current,
          );
          done += 1;
          if (liveRef.current) setProgress({ done, total });
        }
      } else {
        for (const item of approved.sections) {
          if (!liveRef.current || cancelRef.current) break;
          setBusy(`Generating ${done + 1}/${total}: ${item.section_title}…`);
          await generateDetailedSection(
            root,
            item.section_id,
            approved.consent_digest,
            approved.shared,
            scopeRef.current,
            subRef.current,
          );
          done += 1;
          if (liveRef.current) setProgress({ done, total });
        }
      }
      if (liveRef.current) {
        const refreshed = await readDetailedWiki(root);
        if (liveRef.current) setWiki(refreshed);
      }
    } catch (err) {
      if (liveRef.current) setError(err instanceof Error ? err.message : 'Generation paused due to an error.');
    } finally {
      if (liveRef.current) {
        setBusy('');
        setProgress(null);
      }
    }
  };

  const toggleFeature = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const jumpToSection = (sectionId: string) => {
    setActiveSectionId(sectionId);
    if (activePage) {
      const nextHash = `#wiki/${encodeURIComponent(activePage.page_id)}/${encodeURIComponent(sectionId)}`;
      window.history?.replaceState?.(null, '', nextHash);
    }
    const motion: ScrollBehavior = prefersReducedMotion() ? 'auto' : 'smooth';
    document.getElementById(`dw-sec-${sectionId}`)?.scrollIntoView?.({ behavior: motion, block: 'start' });
  };

  const askAboutPage = () => {
    if (readerMode) exitReaderMode();
    window.location.hash = '#studio-chat';
    document.getElementById('studio-chat')?.scrollIntoView?.({
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      block: 'start',
    });
  };

  const copyShareLink = () => {
    if (!activePage) return;
    const url = `${window.location.origin}${window.location.pathname}#wiki/${encodeURIComponent(activePage.page_id)}`;
    void navigator.clipboard?.writeText?.(url);
    setCopied(true);
    window.setTimeout(() => { if (liveRef.current) setCopied(false); }, 1800);
  };

  const pageAiStats = useMemo(() => {
    if (!activePage) return { total: 0, done: 0 };
    const aiSecs = activePage.sections.filter((s) => s.requires_ai);
    const done = aiSecs.filter((s) => s.content !== null).length;
    return { total: aiSecs.length, done };
  }, [activePage]);

  const titleLabel = useMemo(() => repoShortName(root, displayName), [root, displayName]);
  const cacheBadge = useMemo(() => {
    const c = wiki?.cache;
    if (!c) return '';
    const dur = c.build_ms >= 1000 ? `${(c.build_ms / 1000).toFixed(1)}s` : `${Math.round(c.build_ms)}ms`;
    if (c.status === 'hit') return `Cached · ${dur}`;
    if (c.status === 'refreshed') return `Refreshed · ${dur}`;
    return `Fresh · ${dur}`;
  }, [wiki?.cache]);

  const workspace = (
    <div
      ref={readerMode ? undefined : rootRef}
      className={`dw6-shell${readerMode ? ' is-reader' : ''}${sidebarCollapsed ? ' is-sidebar-collapsed' : ''}${source ? ' has-source' : ''}`}
      role={readerMode ? 'region' : undefined}
      aria-label={readerMode ? 'Detailed Wiki reader mode' : undefined}
    >
      <header className="dw6-toolbar">
        <div className="dw6-toolbar-left">
          {wiki && (
            <>
              <button
                type="button"
                className="button button-ghost dw6-tb-btn dw6-desktop-only"
                aria-label={sidebarCollapsed ? 'Show sidebar' : 'Hide sidebar'}
                aria-pressed={!sidebarCollapsed}
                onClick={() => setSidebarCollapsed((v) => !v)}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <rect x="3" y="4" width="18" height="16" rx="2" />
                  <path d="M9 4v16" />
                </svg>
                <span className="dw6-tb-text">{sidebarCollapsed ? 'Sidebar' : 'Hide'}</span>
              </button>
              <button
                ref={mobileNavBtnRef}
                type="button"
                className="button button-ghost dw6-tb-btn dw6-mobile-only"
                aria-label="Open feature navigation"
                aria-expanded={mobileNavOpen}
                onClick={() => setMobileNavOpen(true)}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <path d="M4 6h16M4 12h16M4 18h10" />
                </svg>
                <span>Features</span>
              </button>
            </>
          )}
          <div className="dw6-identity" title={root}>
            <span className="dw6-identity-name">{titleLabel}</span>
            {wiki && (
              <div ref={infoMenuRef} className="dw6-popover-anchor">
                <button
                  type="button"
                  className="dw6-info-trigger"
                  aria-label="Wiki details"
                  aria-expanded={infoOpen}
                  onClick={() => setInfoOpen((v) => !v)}
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <circle cx="12" cy="12" r="9" />
                    <path d="M12 11v5M12 8h.01" />
                  </svg>
                </button>
                {infoOpen && (
                  <div className="dw6-popover" role="dialog" aria-label="Repository wiki metadata">
                    <dl className="dw6-info-dl">
                      <div><dt>Pages</dt><dd>{wiki.pages.length}</dd></div>
                      <div><dt>AI sections</dt><dd>{wiki.progress.cached_sections}/{wiki.progress.total_ai_sections} cached</dd></div>
                      <div><dt>Archetypes</dt><dd>{wiki.archetypes.labels.join(', ') || 'general'}</dd></div>
                      <div><dt>Snapshot</dt><dd><code>{wiki.commit.slice(0, 10)}</code></dd></div>
                      {wiki.cache && (
                        <div>
                          <dt>Cache</dt>
                          <dd>
                            {wiki.cache.status === 'hit' ? 'Hit' : wiki.cache.status === 'refreshed' ? 'Refreshed' : 'Built fresh'}
                            {' '}({wiki.cache.source}, {wiki.cache.build_ms >= 1000 ? `${(wiki.cache.build_ms / 1000).toFixed(1)}s` : `${Math.round(wiki.cache.build_ms)}ms`})
                          </dd>
                        </div>
                      )}
                    </dl>
                  </div>
                )}
              </div>
            )}
          </div>
          {wiki && (
            <span className="dw6-compact-stat" title={cacheBadge || undefined}>
              {wiki.pages.length} pages · {wiki.progress.cached_sections}/{wiki.progress.total_ai_sections} AI
              {cacheBadge ? ` · ${cacheBadge}` : ''}
            </span>
          )}
        </div>

        <div className="dw6-toolbar-right">
          {!wiki ? (
            <button type="button" className="button button-primary dw6-tb-btn" disabled={Boolean(busy)} onClick={() => void loadDetailed(false)}>
              Load Detailed Wiki
            </button>
          ) : (
            <>
              <button
                ref={mobileTocBtnRef}
                type="button"
                className="button button-ghost dw6-tb-btn dw6-mobile-toc-btn"
                aria-label="Open table of contents"
                aria-expanded={mobileTocOpen}
                onClick={() => setMobileTocOpen(true)}
              >
                Sections
              </button>
              <button
                type="button"
                className="button button-ghost dw6-tb-btn dw6-hide-xs"
                disabled={Boolean(busy)}
                onClick={() => void loadDetailed(true)}
                title="Force rebuild deterministic structure and diagrams (keeps valid AI explanations)"
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <path d="M21 12a9 9 0 1 1-2.64-6.36" />
                  <path d="M21 3v6h-6" />
                </svg>
                <span className="dw6-tb-text">Refresh structure</span>
              </button>

              {model && (
                <div ref={genMenuRef} className="dw6-popover-anchor">
                  <button
                    type="button"
                    className="button button-secondary dw6-tb-btn"
                    aria-haspopup="menu"
                    aria-expanded={genMenuOpen}
                    disabled={Boolean(busy)}
                    onClick={() => setGenMenuOpen((v) => !v)}
                  >
                    Generate
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
                      <path d="m6 9 6 6 6-6" />
                    </svg>
                  </button>
                  {genMenuOpen && (
                    <div className="dw6-popover dw6-gen-menu" role="menu" aria-label="Generation options">
                      <button
                        type="button"
                        role="menuitem"
                        disabled={!activePage}
                        onClick={() => void openPreview('current')}
                      >
                        Generate current feature
                      </button>
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => {
                          setGenMenuOpen(false);
                          setSelectionMode(true);
                          setSidebarCollapsed(false);
                          if (window.innerWidth <= 900) setMobileNavOpen(true);
                        }}
                      >
                        Select multiple features
                      </button>
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => void openPreview('all')}
                      >
                        Generate all
                      </button>
                      <div className="dw6-menu-divider" />
                      <label className="dw6-menu-check" title="Include child subfeatures in generation preview (off by default to minimize requests)">
                        <input
                          type="checkbox"
                          checked={includeSubfeatures}
                          disabled={Boolean(busy)}
                          onChange={(e) => setIncludeSubfeatures(e.target.checked)}
                        />
                        Include subfeatures
                      </label>
                    </div>
                  )}
                </div>
              )}

              <button
                ref={readerMode ? undefined : readerBtnRef}
                type="button"
                className={`button ${readerMode ? 'button-primary' : 'button-ghost'} dw6-tb-btn`}
                aria-label={readerMode ? 'Return to Studio' : 'Reader mode'}
                onClick={readerMode ? exitReaderMode : enterReaderMode}
              >
                {readerMode ? (
                  <>
                    <span className="dw6-desktop-label">← Return to Studio</span>
                    <span className="dw6-mobile-label">← Studio</span>
                  </>
                ) : (
                  <>
                    <span className="dw6-desktop-label">Reader mode</span>
                    <span className="dw6-mobile-label">Reader</span>
                  </>
                )}
              </button>
            </>
          )}
        </div>
      </header>

      {selectionMode && wiki && (
        <div className="dw6-bulk-bar" role="region" aria-label="Bulk feature selection">
          <span><strong>{selectedIds.size}</strong> feature{selectedIds.size === 1 ? '' : 's'} selected</span>
          <div className="dw6-bulk-actions">
            <button
              type="button"
              className="button button-primary wiki-mini-btn"
              disabled={Boolean(busy) || selectedIds.size === 0}
              onClick={() => void openPreview('selected')}
            >
              Generate selected ({selectedIds.size})
            </button>
            <button
              type="button"
              className="button button-ghost wiki-mini-btn"
              disabled={selectedIds.size === 0}
              onClick={() => setSelectedIds(new Set())}
            >
              Clear
            </button>
            <button
              type="button"
              className="button button-ghost wiki-mini-btn"
              onClick={() => {
                setSelectionMode(false);
                setSelectedIds(new Set());
              }}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {busy && (
        <div className="dw6-progress" role="status">
          <span>{busy}</span>
          {progress && progress.total > 0 && (
            <progress value={progress.done} max={progress.total} aria-label="Generation progress" />
          )}
          {progress && (
            <button type="button" className="button button-ghost wiki-mini-btn" onClick={() => { cancelRef.current = true; }}>
              Stop
            </button>
          )}
        </div>
      )}

      {error && <p className="banner banner-error dw6-banner" role="alert">{error}</p>}

      {wiki && !model && reason && <p className="dw6-note-bar">{reason}</p>}

      {preview && (
        <section ref={consentRef} className="wiki-consent dw6-consent" aria-label="Detailed Wiki consent preview">
          <h4>Review evidence &amp; cost before sharing with {preview.model}</h4>
          <p>
            <strong>{preview.requests}</strong> batched request(s)
            {preview.unbatched_requests && preview.unbatched_requests > preview.requests
              ? ` (combines ${preview.unbatched_requests} sections)`
              : ''}
            {' '}· <strong>{preview.reused}</strong> cached &amp; reused ·{' '}
            ~<strong>{preview.input_tokens_estimate.toLocaleString()}</strong> input tokens
            {preview.dedup_saved_tokens && preview.dedup_saved_tokens > 0
              ? ` (saved ${preview.dedup_saved_tokens.toLocaleString()} dedup tokens)`
              : ''}
            {' '}· max <strong>{preview.max_output_tokens.toLocaleString()}</strong> output tokens ·{' '}
            est. <strong>${preview.estimated_cost_usd.toFixed(4)}</strong> (max <strong>${preview.max_cost_usd.toFixed(4)}</strong>).
          </p>
          <p className="wiki-note">
            Only the redacted excerpts below are sent. Consent digest: <code>{preview.consent_digest.slice(0, 12)}…</code>
            {preview.shared ? ' · Public repository cache stores citation references only (zero raw source code).' : ' · Local repository stays private.'}
          </p>
          <details>
            <summary>Inspect sections &amp; excerpts ({preview.sections.length})</summary>
            <ul>
              {preview.sections.slice(0, 20).map((sec) => (
                <li key={sec.section_id}>
                  <strong>{sec.page_title} → {sec.section_title}</strong> ({sec.tokens} tokens, {sec.evidence.length} excerpts)
                </li>
              ))}
            </ul>
          </details>
          <label className="wiki-v2-consent-check">
            <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
            I approve sending these redacted source excerpts to {preview.model} for {preview.requests} request(s).
          </label>
          <div className="wiki-v2-consent-btns">
            <button type="button" className="button button-primary" disabled={!agreed || preview.requests === 0} onClick={() => void runGeneration(preview)}>
              Confirm &amp; Generate
            </button>
            <button type="button" className="button button-ghost" onClick={() => setPreview(null)}>
              Cancel
            </button>
          </div>
        </section>
      )}

      {!wiki && !busy && (
        <div className="dw6-empty-start">
          <strong>Detailed repository documentation</strong>
          <p>Build a hierarchical feature map, execution workflows, API references, and source-grounded diagrams with zero AI calls.</p>
          <button type="button" className="button button-primary" onClick={() => void loadDetailed(false)}>
            Load Detailed Wiki
          </button>
        </div>
      )}

      {wiki && activePage && (
        <div className="dw6-body">
          {!sidebarCollapsed && (
            <div className="dw6-sidebar-col">
              <WikiSidebar
                pages={wiki.pages}
                activePageId={activePage.page_id}
                selectionMode={selectionMode}
                selectedIds={selectedIds}
                expanded={expanded}
                onToggleExpand={toggleExpand}
                onSelectPage={selectPage}
                onToggleFeature={toggleFeature}
              />
            </div>
          )}

          <div ref={readerScrollRef} className="dw6-article-scroll">
            <article ref={articleRef} className="dw6-article">
              <nav className="dw6-breadcrumbs" aria-label="Breadcrumb">
                <button type="button" className="wiki-crumb-btn" onClick={() => selectPage('overview')}>Wiki</button>
                <span aria-hidden="true">/</span>
                <span>{activePage.domain}</span>
                {parentPage && (
                  <>
                    <span aria-hidden="true">/</span>
                    <button type="button" className="wiki-crumb-btn" onClick={() => selectPage(parentPage.page_id)}>
                      {parentPage.title}
                    </button>
                  </>
                )}
                <span aria-hidden="true">/</span>
                <span aria-current="page" className="dw6-crumb-current">{activePage.title}</span>
                <div className="dw6-article-actions">
                  <button type="button" className="button button-ghost wiki-mini-btn" onClick={copyShareLink}>
                    {copied ? 'Copied' : 'Copy link'}
                  </button>
                  <button type="button" className="button button-ghost wiki-mini-btn" onClick={askAboutPage}>
                    Ask AI
                  </button>
                </div>
              </nav>

              <header className="dw6-article-header">
                <h3>{activePage.title}</h3>
                <p className="dw6-lede">
                  <span>{activePage.files.length} file{activePage.files.length === 1 ? '' : 's'}</span>
                  {activePage.shared_files.length > 0 && (
                    <span> · {activePage.shared_files.length} shared dep{activePage.shared_files.length === 1 ? '' : 's'}</span>
                  )}
                  {activePage.routes.length > 0 && (
                    <span> · {activePage.routes.length} route{activePage.routes.length === 1 ? '' : 's'}</span>
                  )}
                  {pageAiStats.total > 0 && (
                    <span> · {pageAiStats.done}/{pageAiStats.total} AI sections</span>
                  )}
                </p>
              </header>

              {pageAiStats.total > 0 && pageAiStats.done === 0 && (
                <div className="dw6-ungenerated-banner">
                  <div>
                    <strong>AI explanations not generated yet</strong>
                    <p>Deterministic diagrams, tables, and source references are ready below. Preview exact excerpts and cost before any AI call.</p>
                  </div>
                  {model && (
                    <button
                      type="button"
                      className="button button-secondary wiki-mini-btn"
                      disabled={Boolean(busy)}
                      onClick={() => void openPreview('current')}
                    >
                      Generate explanation
                    </button>
                  )}
                </div>
              )}

              {activePage.sections.map((sec) => {
                const isPendingAi = sec.requires_ai && !sec.content;
                return (
                  <section key={sec.section_id} id={`dw-sec-${sec.section_id}`} className="dw6-section">
                    <div className="dw6-section-head">
                      {sec.level >= 3 ? <h5>{sec.title}</h5> : <h4>{sec.title}</h4>}
                      {isPendingAi && pageAiStats.done > 0 && (
                        <span className="dw6-pending-tag">Pending AI</span>
                      )}
                    </div>

                    {sec.content ? (
                      <div className="dw6-prose">
                        {sec.content.summary ? (
                          <div className="wiki-summary">
                            <SafeMarkdownBody
                              text={sec.content.summary}
                              citations={asAnswerCitations(sec.content.citations)}
                              onCitationClick={(c) => openSourcePath(c.path, c.start_line)}
                              label={shortLabel}
                            />
                          </div>
                        ) : sec.content.paragraphs.length === 0 ? (
                          <p className="wiki-note">No verified prose could be confirmed from the cited code.</p>
                        ) : null}
                        {sec.content.paragraphs.map((para, i) => (
                          <SafeMarkdownBody
                            key={i}
                            text={para}
                            citations={asAnswerCitations(sec.content!.citations)}
                            onCitationClick={(c) => openSourcePath(c.path, c.start_line)}
                            label={shortLabel}
                          />
                        ))}
                      </div>
                    ) : isPendingAi && pageAiStats.done > 0 && model ? (
                      <p className="dw6-inline-pending">
                        Not yet generated.{' '}
                        <button type="button" className="dw6-inline-link" disabled={Boolean(busy)} onClick={() => void openPreview('current')}>
                          Preview feature generation
                        </button>
                      </p>
                    ) : null}

                    {sec.table && (
                      <StructuredTables
                        kind={sec.kind}
                        table={sec.table}
                        onSource={openSourcePath}
                        onSelectPage={selectPage}
                      />
                    )}

                    {sec.diagrams.map((diag) => (
                      <div key={diag.id} className="dw6-diagram-slot">
                        <DiagramIrView diagram={diag} onSource={openSourcePath} />
                      </div>
                    ))}
                  </section>
                );
              })}

              <nav className="dw6-prevnext" aria-label="Page pagination">
                {prevPage ? (
                  <button type="button" className="dw6-pager-btn" onClick={() => selectPage(prevPage.page_id)}>
                    <small>← Previous</small>
                    <strong>{prevPage.title}</strong>
                  </button>
                ) : <span />}
                {nextPage ? (
                  <button type="button" className="dw6-pager-btn is-next" onClick={() => selectPage(nextPage.page_id)}>
                    <small>Next →</small>
                    <strong>{nextPage.title}</strong>
                  </button>
                ) : <span />}
              </nav>
            </article>
          </div>

          <div className="dw6-right-col">
            {source ? (
              <SourceView
                citation={source.citation}
                excerpts={source.excerpts}
                close={() => setSource(null)}
              />
            ) : (
              <WikiToc
                sections={activePage.sections}
                activeSectionId={activeSectionId}
                onJump={jumpToSection}
              />
            )}
          </div>
        </div>
      )}

      {mobileNavOpen && wiki && activePage && (
        <div className="dw6-drawer-backdrop" onClick={() => setMobileNavOpen(false)}>
          <div ref={mobileNavDrawerRef} className="dw6-drawer is-left" role="dialog" aria-modal="true" aria-label="Feature navigation" onClick={(e) => e.stopPropagation()}>
            <WikiSidebar
              pages={wiki.pages}
              activePageId={activePage.page_id}
              selectionMode={selectionMode}
              selectedIds={selectedIds}
              expanded={expanded}
              onToggleExpand={toggleExpand}
              onSelectPage={selectPage}
              onToggleFeature={toggleFeature}
              onCloseDrawer={() => setMobileNavOpen(false)}
            />
          </div>
        </div>
      )}

      {mobileTocOpen && activePage && (
        <div className="dw6-drawer-backdrop" onClick={() => setMobileTocOpen(false)}>
          <div ref={mobileTocDrawerRef} className="dw6-drawer is-right" role="dialog" aria-modal="true" aria-label="On this page" onClick={(e) => e.stopPropagation()}>
            <WikiToc
              sections={activePage.sections}
              activeSectionId={activeSectionId}
              onJump={jumpToSection}
              onClose={() => setMobileTocOpen(false)}
            />
          </div>
        </div>
      )}
    </div>
  );

  // Render Reader mode in a top-level body portal to eliminate ALL ancestor margins, gaps & stacking bugs.
  if (readerMode && typeof document !== 'undefined') {
    return (
      <>
        <div ref={rootRef} className="dw6-reader-placeholder" aria-hidden="true">
          <span>Reading {activePage?.title ?? 'Detailed Wiki'} in fullscreen Reader mode…</span>
        </div>
        {createPortal(workspace, document.body)}
      </>
    );
  }
  return workspace;
}
