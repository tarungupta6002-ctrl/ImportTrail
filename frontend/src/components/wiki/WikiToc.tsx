/** Sticky nested "On this page" table of contents with active section highlighting. */
import type { DetailedWikiSection } from '../../api/wiki';

interface Props {
  sections: DetailedWikiSection[];
  activeSectionId?: string;
  onJump: (sectionId: string) => void;
  onClose?: () => void;
}

export function WikiToc({ sections, activeSectionId, onJump, onClose }: Props) {
  if (sections.length === 0) return null;
  return (
    <aside className="dw6-toc" aria-label="On this page">
      <div className="dw6-toc-head">
        <h4>On this page</h4>
        {onClose && (
          <button type="button" className="dw6-icon-btn dw6-drawer-close" aria-label="Close table of contents" onClick={onClose}>
            ×
          </button>
        )}
      </div>
      <ul>
        {sections.map((sec) => {
          const active = sec.section_id === activeSectionId;
          return (
            <li key={sec.section_id} className={sec.level >= 3 ? 'dw6-toc-sub' : undefined}>
              <button
                type="button"
                className={active ? 'is-active' : undefined}
                aria-current={active ? 'location' : undefined}
                onClick={() => {
                  onJump(sec.section_id);
                  onClose?.();
                }}
              >
                {sec.title}
              </button>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}
