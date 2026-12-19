/** ImportTrail's original path-and-node mark. */
export function Brand({ compact = false }: { compact?: boolean }) {
  return <span className="brand-lockup">
    <svg className="brand-mark" viewBox="0 0 42 42" role="img" aria-label="ImportTrail logo">
      <rect x="1" y="1" width="40" height="40" rx="11" fill="currentColor" opacity=".12" />
      <path d="M10 29h9V13h12M19 21h12" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="10" cy="29" r="3.1" fill="currentColor" /><circle cx="19" cy="13" r="3.1" fill="currentColor" />
      <circle cx="31" cy="13" r="3.1" fill="currentColor" /><circle cx="31" cy="21" r="3.1" fill="currentColor" />
    </svg>
    {!compact && <span className="brand-name">Import<span>Trail</span></span>}
  </span>;
}
