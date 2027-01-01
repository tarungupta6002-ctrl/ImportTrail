/** Searchable, collapsible hierarchical Detailed Wiki navigation sidebar with optional bulk-select mode. */
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import type { DetailedWikiPage } from '../../api/wiki';

interface Props {
  pages: DetailedWikiPage[];
  activePageId: string;
  selectionMode: boolean;
  selectedIds: Set<string>;
  expanded: Set<string>;
  onToggleExpand: (pageId: string) => void;
  onSelectPage: (pageId: string) => void;
  onToggleFeature: (pageId: string) => void;
  onCloseDrawer?: () => void;
}

function collectPageSearchMeta(page: DetailedWikiPage): { text: string; symbols: string[] } {
  const symbols: string[] = [];
  for (const sec of page.sections) {
    if (sec.kind === 'symbols' && sec.table?.rows) {
      for (const row of sec.table.rows) {
        const sym = row.symbol;
        if (typeof sym === 'string' && sym) symbols.push(sym);
      }
    }
  }
  const haystack = [
    page.title,
    page.domain,
    ...page.files,
    ...page.routes,
    ...symbols,
  ]
    .join(' ')
    .toLowerCase();
  return { text: haystack, symbols };
}

function highlightMatch(text: string, query: string): ReactNode {
  const needle = query.trim();
  if (!needle) return text;
  const idx = text.toLowerCase().indexOf(needle.toLowerCase());
  if (idx === -1) return text;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="dw6-match">{text.slice(idx, idx + needle.length)}</mark>
      {text.slice(idx + needle.length)}
    </>
  );
}

function pageStatus(page: DetailedWikiPage): { kind: 'static' | 'done' | 'partial' | 'empty'; label: string } {
  const aiSecs = page.sections.filter((s) => s.requires_ai);
  if (!aiSecs.length) return { kind: 'static', label: 'Static' };
  const done = aiSecs.filter((s) => s.content !== null).length;
  if (done === aiSecs.length) return { kind: 'done', label: `${done}/${aiSecs.length}` };
  if (done > 0) return { kind: 'partial', label: `${done}/${aiSecs.length}` };
  return { kind: 'empty', label: `0/${aiSecs.length}` };
}

export function WikiSidebar({
  pages,
  activePageId,
  selectionMode,
  selectedIds,
  expanded,
  onToggleExpand,
  onSelectPage,
  onToggleFeature,
  onCloseDrawer,
}: Props) {
  const [query, setQuery] = useState('');
  const scrollRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const searchInputRef = useRef<HTMLInputElement>(null);

  const metaById = useMemo(() => {
    const map = new Map<string, { text: string; symbols: string[] }>();
    for (const page of pages) map.set(page.page_id, collectPageSearchMeta(page));
    return map;
  }, [pages]);

  const childrenByParent = useMemo(() => {
    const map = new Map<string, DetailedWikiPage[]>();
    for (const page of pages) {
      if (page.parent_id) {
        const list = map.get(page.parent_id) ?? [];
        list.push(page);
        map.set(page.parent_id, list);
      }
    }
    return map;
  }, [pages]);

  const needle = query.trim().toLowerCase();
  const isSearching = needle.length > 0;

  const { visibleDomains, matchedCount, flatOrder } = useMemo(() => {
    const topPages = pages.filter((p) => p.parent_id === null);
    const matchesPage = (p: DetailedWikiPage) => {
      if (!isSearching) return true;
      return (metaById.get(p.page_id)?.text ?? '').includes(needle);
    };

    const domains = new Map<string, { page: DetailedWikiPage; kids: DetailedWikiPage[]; matchedSelf: boolean }[]>();
    const order: string[] = [];
    let count = 0;

    for (const parent of topPages) {
      const allKids = childrenByParent.get(parent.page_id) ?? [];
      const selfOk = matchesPage(parent);
      const visibleKids = isSearching ? allKids.filter(matchesPage) : allKids;
      if (!selfOk && visibleKids.length === 0) continue;

      if (selfOk) count += 1;
      count += visibleKids.length;

      const list = domains.get(parent.domain) ?? [];
      list.push({ page: parent, kids: isSearching ? visibleKids : allKids, matchedSelf: selfOk });
      domains.set(parent.domain, list);

      order.push(parent.page_id);
      if (isSearching || expanded.has(parent.page_id)) {
        for (const kid of (isSearching ? visibleKids : allKids)) {
          order.push(kid.page_id);
        }
      }
    }
    return { visibleDomains: domains, matchedCount: count, flatOrder: order };
  }, [pages, childrenByParent, expanded, isSearching, metaById, needle]);

  // Keep active page visible inside the sidebar's OWN scroll container without touching window scroll!
  useEffect(() => {
    const btn = itemRefs.current.get(activePageId);
    const scroller = scrollRef.current;
    if (!btn || !scroller) return;
    const sRect = scroller.getBoundingClientRect();
    const bRect = btn.getBoundingClientRect();
    if (bRect.top < sRect.top) {
      scroller.scrollTop -= sRect.top - bRect.top + 8;
    } else if (bRect.bottom > sRect.bottom) {
      scroller.scrollTop += bRect.bottom - sRect.bottom + 8;
    }
  }, [activePageId]);

  const handleKeyNav = (event: KeyboardEvent<HTMLElement>, currentId?: string) => {
    if (event.key === 'Escape' && isSearching) {
      event.stopPropagation();
      setQuery('');
      return;
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    if (flatOrder.length === 0) return;
    const idx = currentId ? flatOrder.indexOf(currentId) : -1;
    let nextIdx: number;
    if (event.key === 'ArrowDown') {
      nextIdx = idx < flatOrder.length - 1 ? idx + 1 : 0;
    } else {
      nextIdx = idx > 0 ? idx - 1 : flatOrder.length - 1;
    }
    event.preventDefault();
    itemRefs.current.get(flatOrder[nextIdx])?.focus();
  };

  const setItemRef = (id: string) => (el: HTMLButtonElement | null) => {
    if (el) itemRefs.current.set(id, el);
    else itemRefs.current.delete(id);
  };

  const matchHint = (page: DetailedWikiPage): string | null => {
    if (!isSearching) return null;
    if (page.title.toLowerCase().includes(needle)) return null;
    const fileHit = page.files.find((f) => f.toLowerCase().includes(needle));
    if (fileHit) return fileHit;
    const symHit = metaById.get(page.page_id)?.symbols.find((s) => s.toLowerCase().includes(needle));
    if (symHit) return `symbol: ${symHit}`;
    const routeHit = page.routes.find((r) => r.toLowerCase().includes(needle));
    return routeHit ?? null;
  };

  return (
    <aside className="dw6-sidebar" aria-label="Detailed Wiki navigation">
      <div className="dw6-sidebar-head">
        <div className="dw6-search-wrap">
          <svg className="dw6-search-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-3.5-3.5" />
          </svg>
          <input
            ref={searchInputRef}
            type="search"
            className="dw6-search-input"
            placeholder="Filter features, files, symbols…"
            aria-label="Search wiki navigation"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowDown' && flatOrder.length > 0) {
                e.preventDefault();
                itemRefs.current.get(flatOrder[0])?.focus();
              } else if (e.key === 'Escape' && isSearching) {
                e.stopPropagation();
                setQuery('');
              }
            }}
          />
          {isSearching && (
            <button
              type="button"
              className="dw6-search-clear"
              aria-label="Clear search"
              onClick={() => {
                setQuery('');
                searchInputRef.current?.focus();
              }}
            >
              ×
            </button>
          )}
        </div>
        {onCloseDrawer && (
          <button type="button" className="dw6-icon-btn dw6-drawer-close" aria-label="Close navigation" onClick={onCloseDrawer}>
            ×
          </button>
        )}
      </div>

      {isSearching && (
        <div className="dw6-search-meta" role="status">
          {matchedCount === 0 ? 'No matching pages' : `${matchedCount} matching page${matchedCount === 1 ? '' : 's'}`}
        </div>
      )}

      <div ref={scrollRef} className="dw6-sidebar-scroll" onKeyDown={(e) => handleKeyNav(e)}>
        {visibleDomains.size === 0 ? (
          <div className="dw6-nav-empty">
            <p>No features, files, or symbols match “{query.trim()}”.</p>
            <button type="button" className="button button-ghost wiki-mini-btn" onClick={() => setQuery('')}>
              Clear filter
            </button>
          </div>
        ) : (
          [...visibleDomains.entries()].map(([domain, entries]) => (
            <div key={domain} className="dw6-domain">
              <h4 className="dw6-domain-title">{domain}</h4>
              <ul className="dw6-tree-list">
                {entries.map(({ page, kids }) => {
                  const isOpen = isSearching || expanded.has(page.page_id);
                  const checked = selectedIds.has(page.page_id);
                  const status = pageStatus(page);
                  const hint = matchHint(page);
                  return (
                    <li key={page.page_id} className="dw6-tree-item">
                      <div className={`dw6-tree-row${page.page_id === activePageId ? ' is-active' : ''}`}>
                        {selectionMode && (
                          <input
                            type="checkbox"
                            className="dw6-select-check"
                            checked={checked}
                            aria-label={`Select ${page.title} for generation`}
                            onChange={() => onToggleFeature(page.page_id)}
                          />
                        )}
                        {kids.length > 0 ? (
                          <button
                            type="button"
                            className="dw6-caret"
                            aria-label={isOpen ? `Collapse ${page.title}` : `Expand ${page.title}`}
                            aria-expanded={isOpen}
                            onClick={() => onToggleExpand(page.page_id)}
                          >
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
                              {isOpen ? <path d="m6 9 6 6 6-6" /> : <path d="m9 6 6 6-6 6" />}
                            </svg>
                          </button>
                        ) : (
                          <span className="dw6-caret-spacer" aria-hidden="true" />
                        )}
                        <button
                          ref={setItemRef(page.page_id)}
                          type="button"
                          className="dw6-nav-link"
                          aria-current={page.page_id === activePageId ? 'page' : undefined}
                          onKeyDown={(e) => handleKeyNav(e, page.page_id)}
                          onClick={() => {
                            onSelectPage(page.page_id);
                            onCloseDrawer?.();
                          }}
                        >
                          <span className="dw6-nav-label">{highlightMatch(page.title, query)}</span>
                          <span className="dw6-nav-meta">
                            <span
                              className="dw6-file-count"
                              title={`${page.files.length} file${page.files.length === 1 ? '' : 's'}`}
                              aria-label={`${page.files.length} file${page.files.length === 1 ? '' : 's'}`}
                            >
                              {page.files.length}f
                            </span>
                            <span
                              className={`dw6-status-dot status-${status.kind}`}
                              title={status.kind === 'static' ? 'Deterministic documentation (no AI required)' : `${status.label} AI sections generated`}
                              aria-label={status.kind === 'static' ? 'Deterministic documentation' : `${status.label} AI sections generated`}
                            />
                          </span>
                        </button>
                      </div>
                      {hint && <div className="dw6-match-hint">{highlightMatch(hint, query)}</div>}
                      {kids.length > 0 && isOpen && (
                        <ul className="dw6-sublist">
                          {kids.map((child) => {
                            const childStatus = pageStatus(child);
                            const childHint = matchHint(child);
                            return (
                              <li key={child.page_id}>
                                <div className={`dw6-tree-row dw6-child-row${child.page_id === activePageId ? ' is-active' : ''}`}>
                                  {selectionMode && (
                                    <input
                                      type="checkbox"
                                      className="dw6-select-check"
                                      checked={selectedIds.has(child.page_id)}
                                      aria-label={`Select ${child.title} for generation`}
                                      onChange={() => onToggleFeature(child.page_id)}
                                    />
                                  )}
                                  <button
                                    ref={setItemRef(child.page_id)}
                                    type="button"
                                    className="dw6-nav-link dw6-child-link"
                                    aria-current={child.page_id === activePageId ? 'page' : undefined}
                                    onKeyDown={(e) => handleKeyNav(e, child.page_id)}
                                    onClick={() => {
                                      onSelectPage(child.page_id);
                                      onCloseDrawer?.();
                                    }}
                                  >
                                    <span className="dw6-nav-label">{highlightMatch(child.title, query)}</span>
                                    <span className="dw6-nav-meta">
                                      <span
                                        className="dw6-file-count"
                                        title={`${child.files.length} file${child.files.length === 1 ? '' : 's'}`}
                                        aria-label={`${child.files.length} file${child.files.length === 1 ? '' : 's'}`}
                                      >
                                        {child.files.length}f
                                      </span>
                                      <span
                                        className={`dw6-status-dot status-${childStatus.kind}`}
                                        title={childStatus.kind === 'static' ? 'Deterministic documentation (no AI required)' : `${childStatus.label} AI sections generated`}
                                        aria-label={childStatus.kind === 'static' ? 'Deterministic documentation' : `${childStatus.label} AI sections generated`}
                                      />
                                    </span>
                                  </button>
                                </div>
                                {childHint && <div className="dw6-match-hint dw6-child-hint">{highlightMatch(childHint, query)}</div>}
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
