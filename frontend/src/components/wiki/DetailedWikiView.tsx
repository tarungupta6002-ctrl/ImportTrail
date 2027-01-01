/** Complete Detailed Wiki (Beta) experience: hierarchy, adaptive sections, inline diagrams & resumable consent. */
import { useCallback, useEffect, useRef, useState } from 'react';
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
import { SafeMarkdownBody } from './../chat/Markdown';
import { DiagramIrView } from './DiagramIrView';
import { shortLabel, SourceView } from './source';
import { StructuredTables } from './StructuredTables';
import { WikiSidebar } from './WikiSidebar';
import { WikiToc } from './WikiToc';

interface Props {
  root: string;
  model: string | null;
  reason: string | null;
  onRunLexicalIndex: (root: string) => Promise<unknown>;
  onSelectFile?: (path: string) => void;
}

const asAnswerCitations = (citations: WikiCitation[]): AnswerCitation[] =>
  citations.map((item) => ({ ...item, chunk_id: item.id, reason: '', graph_evidence: [] }));

export function DetailedWikiView({ root, model, reason, onRunLexicalIndex, onSelectFile }: Props) {
  const [wiki, setWiki] = useState<DetailedWiki | null>(null);
  const [pageId, setPageId] = useState('overview');
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [includeSubfeatures, setIncludeSubfeatures] = useState(false);
  const [preview, setPreview] = useState<DetailedWikiPreview | null>(null);
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState('');
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState('');
  const [source, setSource] = useState<{ citation: WikiCitation; excerpts: WikiCitation[] } | null>(null);
  const cancelRef = useRef(false);
  const liveRef = useRef(true);
  const subRef = useRef(false);

  useEffect(() => {
    liveRef.current = true;
    return () => {
      liveRef.current = false;
      cancelRef.current = true;
    };
  }, []);

  const activePage: DetailedWikiPage | undefined =
    wiki?.pages.find((p) => p.page_id === pageId) ?? wiki?.pages[0];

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

  const loadDetailed = async () => {
    setBusy('Building detailed hierarchy and diagrams…');
    setError('');
    try {
      await onRunLexicalIndex(root);
      const data = await readDetailedWiki(root);
      if (!liveRef.current) return;
      setWiki(data);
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
        setError('Select at least one feature checkbox in the sidebar first.');
        setBusy('');
        return;
      }
      const next = await previewDetailedWiki(root, featureIds, includeSubfeatures);
      if (liveRef.current) {
        setPreview(next);
        // Save scope so multi-batch resumable generation uses the exact approved digest.
        scopeRef.current = featureIds;
        subRef.current = includeSubfeatures;
      }
    } catch (err) {
      if (liveRef.current) setError(err instanceof Error ? err.message : 'Preview failed.');
    } finally {
      if (liveRef.current) setBusy('');
    }
  };
  const scopeRef = useRef<string[] | null>(null);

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
    document.getElementById(`dw-sec-${sectionId}`)?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="wiki-v2-root">
      <div className="wiki-v2-toolbar">
        <div className="wiki-v2-meta">
          <button type="button" className="button button-primary" disabled={Boolean(busy)} onClick={loadDetailed}>
            {wiki ? 'Refresh structure' : 'Load Detailed Wiki'}
          </button>
          {wiki && (
            <span className="wiki-note">
              Archetypes: <strong>{wiki.archetypes.labels.join(', ')}</strong> · {wiki.pages.length} pages · {wiki.progress.cached_sections}/{wiki.progress.total_ai_sections} AI sections cached
            </span>
          )}
        </div>
        {wiki && model && (
          <div className="wiki-v2-gen-actions">
            <label className="wiki-v2-sub-toggle" title="Include child subfeatures in generation preview (off by default to minimize requests)">
              <input
                type="checkbox"
                checked={includeSubfeatures}
                disabled={Boolean(busy)}
                onChange={(e) => setIncludeSubfeatures(e.target.checked)}
              />
              Include subfeatures
            </label>
            <button type="button" className="button button-ghost" disabled={Boolean(busy) || !activePage} onClick={() => openPreview('current')}>
              Generate feature
            </button>
            <button type="button" className="button button-ghost" disabled={Boolean(busy) || selectedIds.size === 0} onClick={() => openPreview('selected')}>
              Generate selected ({selectedIds.size})
            </button>
            <button type="button" className="button button-ghost" disabled={Boolean(busy)} onClick={() => openPreview('all')}>
              Generate all
            </button>
          </div>
        )}
        {wiki && !model && reason && <span className="wiki-note">{reason}</span>}
      </div>

      {busy && (
        <div className="wiki-v2-progress" role="status">
          <span>{busy}</span>
          {progress && progress.total > 0 && (
            <progress value={progress.done} max={progress.total} aria-label="Generation progress" />
          )}
          {progress && (
            <button type="button" className="button button-ghost" onClick={() => { cancelRef.current = true; }}>
              Stop
            </button>
          )}
        </div>
      )}

      {error && <p className="banner banner-error" role="alert">{error}</p>}

      {preview && (
        <section className="wiki-consent" aria-label="Detailed Wiki consent preview">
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
            <button type="button" className="button button-primary" disabled={!agreed || preview.requests === 0} onClick={() => runGeneration(preview)}>
              Confirm &amp; Generate
            </button>
            <button type="button" className="button button-ghost" onClick={() => setPreview(null)}>
              Cancel
            </button>
          </div>
        </section>
      )}

      {wiki && activePage && (
        <div className={`wiki-columns${source ? ' with-source' : ''}`}>
          <WikiSidebar
            pages={wiki.pages}
            activePageId={activePage.page_id}
            selectedIds={selectedIds}
            onSelectPage={setPageId}
            onToggleFeature={toggleFeature}
          />

          <article>
            <p className="wiki-crumb">{activePage.domain} · Level {activePage.level}</p>
            <h3>{activePage.title}</h3>
            <p className="wiki-lede">
              {activePage.files.length} files
              {activePage.shared_files.length > 0 ? ` · ${activePage.shared_files.length} shared dependencies` : ''}
              {activePage.routes.length > 0 ? ` · ${activePage.routes.length} routes` : ''}
            </p>

            {activePage.sections.map((sec) => (
              <section key={sec.section_id} id={`dw-sec-${sec.section_id}`}>
                {sec.level >= 3 ? <h5>{sec.title}</h5> : <h4>{sec.title}</h4>}
                {sec.content ? (
                  <div className="wiki-v2-prose">
                    {sec.content.summary && (
                      <div className="wiki-summary">
                        <SafeMarkdownBody
                          text={sec.content.summary}
                          citations={asAnswerCitations(sec.content.citations)}
                          onCitationClick={(c) => openSourcePath(c.path, c.start_line)}
                          label={shortLabel}
                        />
                      </div>
                    )}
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
                ) : sec.requires_ai ? (
                  <p className="wiki-note">AI explanation not yet generated. Deterministic tables and grounded diagrams below require zero AI calls.</p>
                ) : null}

                {sec.table && (
                  <StructuredTables
                    kind={sec.kind}
                    table={sec.table}
                    onSource={openSourcePath}
                    onSelectPage={setPageId}
                  />
                )}

                {sec.diagrams.map((diag) => (
                  <DiagramIrView key={diag.id} diagram={diag} onSource={openSourcePath} />
                ))}
              </section>
            ))}
          </article>

          {source ? (
            <SourceView
              citation={source.citation}
              excerpts={source.excerpts}
              close={() => setSource(null)}
            />
          ) : (
            <WikiToc sections={activePage.sections} onJump={jumpToSection} />
          )}
        </div>
      )}
    </div>
  );
}
