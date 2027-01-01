/** Sticky nested Table of Contents for Detailed Wiki pages. */
import type { DetailedWikiSection } from '../../api/wiki';

interface Props {
  sections: DetailedWikiSection[];
  onJump: (sectionId: string) => void;
}

export function WikiToc({ sections, onJump }: Props) {
  if (sections.length === 0) return null;
  return (
    <aside className="wiki-toc" aria-label="On this page">
      <h4>On this page</h4>
      <ul>
        {sections.map((sec) => (
          <li key={sec.section_id} className={sec.level >= 3 ? 'wiki-toc-sub' : undefined}>
            <button type="button" onClick={() => onJump(sec.section_id)}>
              {sec.title}
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
