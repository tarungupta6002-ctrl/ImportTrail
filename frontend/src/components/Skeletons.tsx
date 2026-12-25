/** Lightweight Neo-Brutalist loading skeletons honoring prefers-reduced-motion. */

export function SearchSkeleton({ count = 2, label = 'Searching repository…' }: { count?: number; label?: string }) {
  return (
    <div className="skeleton-stack" role="status" aria-live="polite" aria-label={label}>
      <span className="sr-only">{label}</span>
      {Array.from({ length: count }, (_, idx) => (
        <div className="skeleton-card" key={idx} aria-hidden="true">
          <span className="skeleton-line skeleton-title" />
          <span className="skeleton-line skeleton-short" />
          <span className="skeleton-line skeleton-code" />
        </div>
      ))}
    </div>
  );
}

export function PanelSkeleton({ label = 'Loading…', lines = 3 }: { label?: string; lines?: number }) {
  return (
    <div className="panel p-5" role="status" aria-live="polite" aria-label={label}>
      <div className="skeleton-stack" aria-hidden="true">
        <span className="skeleton-line skeleton-title" />
        {Array.from({ length: Math.max(1, lines - 1) }, (_, idx) => (
          <span className={idx === lines - 2 ? 'skeleton-line skeleton-short' : 'skeleton-line'} key={idx} />
        ))}
      </div>
      <span className="sr-only">{label}</span>
    </div>
  );
}
