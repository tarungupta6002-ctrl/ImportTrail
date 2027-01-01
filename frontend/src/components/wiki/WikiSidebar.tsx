/** Expandable 3-level hierarchical Detailed Wiki navigation tree with selection checkboxes. */
import { useState } from 'react';
import type { DetailedWikiPage } from '../../api/wiki';

interface Props {
  pages: DetailedWikiPage[];
  activePageId: string;
  selectedIds: Set<string>;
  onSelectPage: (pageId: string) => void;
  onToggleFeature: (pageId: string) => void;
}

export function WikiSidebar({ pages, activePageId, selectedIds, onSelectPage, onToggleFeature }: Props) {
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set(pages.filter((p) => p.level <= 2).map((p) => p.page_id)));

  const topPages = pages.filter((p) => p.parent_id === null);
  const childrenByParent = new Map<string, DetailedWikiPage[]>();
  for (const page of pages) {
    if (page.parent_id) {
      const list = childrenByParent.get(page.parent_id) ?? [];
      list.push(page);
      childrenByParent.set(page.parent_id, list);
    }
  }

  const domains = new Map<string, DetailedWikiPage[]>();
  for (const page of topPages) {
    const list = domains.get(page.domain) ?? [];
    list.push(page);
    domains.set(page.domain, list);
  }

  const toggleExpand = (id: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const progressText = (page: DetailedWikiPage) => {
    const aiSecs = page.sections.filter((s) => s.requires_ai);
    if (!aiSecs.length) return 'static';
    const done = aiSecs.filter((s) => s.content !== null).length;
    return `${done}/${aiSecs.length}`;
  };

  return (
    <aside className="wiki-v2-sidebar" aria-label="Detailed Wiki navigation">
      <select
        className="wiki-v2-mobile-select"
        aria-label="Jump to wiki page"
        value={activePageId}
        onChange={(e) => onSelectPage(e.target.value)}
      >
        {pages.map((p) => (
          <option key={p.page_id} value={p.page_id}>
            {p.parent_id ? `  └ ${p.title}` : `${p.domain}: ${p.title}`}
          </option>
        ))}
      </select>

      <div className="wiki-tree">
        {[...domains.entries()].map(([domain, items]) => (
          <div key={domain} className="wiki-v2-domain">
            <h4>{domain}</h4>
            <ul>
              {items.map((page) => {
                const kids = childrenByParent.get(page.page_id) ?? [];
                const isOpen = expanded.has(page.page_id);
                const checked = selectedIds.has(page.page_id);
                return (
                  <li key={page.page_id}>
                    <div className="wiki-v2-tree-row">
                      <input
                        type="checkbox"
                        checked={checked}
                        aria-label={`Select ${page.title} for generation`}
                        onChange={() => onToggleFeature(page.page_id)}
                      />
                      {kids.length > 0 && (
                        <button
                          type="button"
                          className="wiki-v2-caret"
                          aria-label={isOpen ? `Collapse ${page.title}` : `Expand ${page.title}`}
                          aria-expanded={isOpen}
                          onClick={() => toggleExpand(page.page_id)}
                        >
                          {isOpen ? '▾' : '▸'}
                        </button>
                      )}
                      <button
                        type="button"
                        className="wiki-topic"
                        aria-current={page.page_id === activePageId ? 'page' : undefined}
                        onClick={() => onSelectPage(page.page_id)}
                      >
                        <span>{page.title}</span>
                        <small>{page.files.length}f · {progressText(page)}</small>
                      </button>
                    </div>
                    {kids.length > 0 && isOpen && (
                      <ul className="wiki-subtopics">
                        {kids.map((child) => (
                          <li key={child.page_id}>
                            <button
                              type="button"
                              aria-current={child.page_id === activePageId ? 'page' : undefined}
                              onClick={() => onSelectPage(child.page_id)}
                            >
                              {child.title} <small>({child.files.length}f)</small>
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
    </aside>
  );
}
