/** Metadata-only live SSE stage stepper (never displays unvalidated answer prose). */
export type StreamStageKey =
  | 'retrieving_graph'
  | 'retrieving_lexical'
  | 'packing_evidence'
  | 'validating_consent'
  | 'calling_provider'
  | 'validating_citations';

export interface LiveStreamState {
  stage: StreamStageKey | null;
  elapsedMs: number;
  charsReceived: number;
  evidenceCount?: number;
}

const STEPS: { id: string; label: string; stages: StreamStageKey[] }[] = [
  { id: 'retrieve', label: 'Evidence ready', stages: ['retrieving_graph', 'retrieving_lexical', 'packing_evidence'] },
  { id: 'consent', label: 'Consent checked', stages: ['validating_consent'] },
  { id: 'provider', label: 'Waiting for AI', stages: ['calling_provider'] },
  { id: 'verify', label: 'Verifying citations', stages: ['validating_citations'] },
];

function stepIndexFor(stage: StreamStageKey | null): number {
  if (!stage) return 0;
  const idx = STEPS.findIndex((s) => s.stages.includes(stage));
  return idx >= 0 ? idx : 0;
}

export function LiveProgressBar({
  state,
  onCancel,
}: {
  state: LiveStreamState;
  onCancel: () => void;
}) {
  const activeIdx = stepIndexFor(state.stage);
  const seconds = (state.elapsedMs / 1000).toFixed(1);

  return (
    <div className="chat-progress-card" role="status" aria-live="polite" aria-label="Answer generation progress">
      <ol className="chat-progress-steps">
        {STEPS.map((step, idx) => {
          const status = idx < activeIdx ? 'done' : idx === activeIdx ? 'active' : 'pending';
          return (
            <li key={step.id} className={`chat-progress-step chat-progress-${status}`}>
              <span className="chat-progress-dot" aria-hidden="true">
                {status === 'done' ? '✓' : status === 'active' ? '●' : '○'}
              </span>
              <span>{step.label}</span>
            </li>
          );
        })}
      </ol>
      <div className="chat-progress-meta">
        <span>
          {seconds}s elapsed
          {state.evidenceCount ? ` · ${state.evidenceCount} excerpts` : ''}
          {state.charsReceived > 0 ? ` · ${state.charsReceived.toLocaleString()} chars buffered` : ''}
        </span>
        <button type="button" className="button button-secondary chat-progress-cancel" onClick={onCancel}>
          Cancel
        </button>
      </div>
      <p className="chat-progress-note">
        Answer text is held until citations are verified. Cancelling stops local streaming; already-dispatched remote requests may still count toward provider quota.
      </p>
    </div>
  );
}
