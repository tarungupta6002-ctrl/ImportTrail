/** Opt-in switch and plain-language status for semantic search in AI chat. */
import { InfoTooltip } from '../InfoTooltip';
import type { SharedBrowserSemanticState } from '../ml/MLDashboard';

interface Props {
  enabled: boolean;
  onEnabledChange: (enabled: boolean) => void;
  semantic: SharedBrowserSemanticState | null;
  disabled: boolean;
}

export function SemanticModeBar({ enabled, onEnabledChange, semantic, disabled }: Props) {
  const phase = semantic?.phase ?? (semantic?.ready ? 'ready' : 'idle');
  const loading = phase === 'downloading' || phase === 'indexing';
  const progress = semantic?.progress ?? 0;
  const partial = Boolean(semantic?.total && semantic.total > semantic.count);

  return (
    <div className="chat-semantic-bar" role="group" aria-label="Semantic search">
      <div className="chat-semantic-head">
        <span className="info-label-inline">
          <label className="chat-semantic-switch">
            <input type="checkbox" checked={enabled} disabled={disabled}
              onChange={(event) => onEnabledChange(event.target.checked)} />
            <span>Semantic search (optional)</span>
          </label>
          <InfoTooltip
            label="About semantic search"
            text="Finds code by meaning, not only by matching words. A small model runs in your browser, then the server checks the results itself and rates the evidence as strong, weak or none. Only strong evidence can be sent to an AI provider. Dependency expansion is not used in this mode."
          />
        </span>
        {enabled && semantic?.load && (phase === 'idle' || phase === 'error') && (
          <button type="button" className="button button-secondary" onClick={semantic.load}>
            {phase === 'error' ? 'Retry semantic search' : 'Download model (28–51 MB)'}
          </button>
        )}
        {enabled && loading && semantic?.cancel && (
          <button type="button" className="button button-secondary" onClick={semantic.cancel}>Cancel</button>
        )}
      </div>
      {!enabled && <p className="chat-semantic-status">Off. Chat uses keyword search and code links.</p>}
      {enabled && (
        <div role="status">
          {phase === 'unsupported' && <p className="chat-semantic-status chat-semantic-status-error">
            This browser cannot run semantic search. Chat uses keyword search instead.</p>}
          {phase === 'idle' && <p className="chat-semantic-status">
            {semantic?.error ?? 'Not loaded yet. The model downloads once, and your code is indexed on this device.'}
            {' '}Until it is ready, chat uses keyword search.</p>}
          {phase === 'error' && <p className="chat-semantic-status chat-semantic-status-error">
            {semantic?.error ?? 'Semantic search could not start.'} Chat uses keyword search for now.</p>}
          {loading && <p className="chat-semantic-status">
            {phase === 'downloading' ? 'Step 1 of 2: downloading the search model.' : 'Step 2 of 2: indexing your code on this device.'}
            {' '}You can keep using keyword search.</p>}
          {phase === 'ready' && <p className="chat-semantic-status chat-semantic-status-ready">
            {partial
              ? `Ready. ${semantic!.count.toLocaleString()} of ${semantic!.total!.toLocaleString()} code sections are searchable by meaning; the rest by keyword only.`
              : `Ready. ${(semantic?.count ?? 0).toLocaleString()} code sections are searchable by meaning.`}</p>}
        </div>
      )}
      {enabled && loading && (
        <div className="chat-semantic-progress">
          <progress value={progress} max={100}
            aria-label={phase === 'downloading' ? 'Model download progress' : 'Code indexing progress'} />
          <span aria-hidden="true">{progress}%</span>
        </div>
      )}
    </div>
  );
}
