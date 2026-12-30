/** Follow-up questions inside the wiki. Same consent path as AI chat: preview, confirm, send. */
import { useEffect, useState, type FormEvent } from 'react';
import { lexicalAsk, lexicalChatConfig, lexicalPreview } from '../../api/client';
import type {
  AnswerCitation, AnswerResponse, ChatConfig, ChatProvider, ChatTurn, EvidencePreviewResponse,
} from '../../api/types';
import type { WikiCitation } from '../../api/wiki';
import { buildCitationLookup, parseInlineSegments } from '../chat/chatFormatting';
import { SafeMarkdownBody } from '../chat/Markdown';
import { fileNumbers, sectionSources, shortLabel } from './source';

interface Exchange { answer: AnswerResponse; evidence: WikiCitation[] }

function Answer({ exchange, open }: { exchange: Exchange; open: (citation: AnswerCitation) => void }) {
  const text = exchange.answer.answer;
  const cited = exchange.answer.citations.map((item) => ({
    ...item, excerpt_ranges: item.excerpt_ranges ?? [[item.start_line, item.end_line] as [number, number]],
  }));
  const lookup = buildCitationLookup(cited);
  const ids = parseInlineSegments(text.replace(/\n/g, ' '), lookup)
    .flatMap((segment) => (segment.kind === 'citation' ? [segment.citation.id] : []));
  const numbers = fileNumbers(ids, cited);
  return <>
    <SafeMarkdownBody text={text} citations={cited} onCitationClick={open} label={shortLabel}
      marker={(item) => String(numbers.get(item.path) ?? '•')} />
    {numbers.size > 0 && <p className="wiki-sources">Sources:{' '}
      {sectionSources(ids, cited).map((item) => <button key={item.path} type="button" className="chat-cite-pill"
        title={item.path} aria-label={shortLabel(item)} onClick={() => open(item)}>
        <b>{numbers.get(item.path)}</b> {shortLabel(item)}</button>)}
    </p>}
  </>;
}

export function WikiAsk({ root, page, fallbackModel, onOpen }: {
  root: string; page: string; fallbackModel?: string | null;
  onOpen: (citation: WikiCitation, excerpts: WikiCitation[]) => void;
}) {
  const [config, setConfig] = useState<ChatConfig | null>(null);
  const [provider, setProvider] = useState<ChatProvider | ''>('');
  const [model, setModel] = useState('');
  const [question, setQuestion] = useState('');
  const [preview, setPreview] = useState<EvidencePreviewResponse | null>(null);
  const [agreed, setAgreed] = useState(false);
  const [thread, setThread] = useState<Exchange[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let live = true;
    lexicalChatConfig().then((value) => {
      if (!live) return;
      const usable = value.providers.filter((item) => item.state === 'available' || item.state === 'configured');
      setConfig({ ...value, providers: usable });
      // Prefer a provider the server has a model for, so the reader does not have to type one.
      const first = usable.find((item) => item.models.length > 0)
        ?? usable.find((item) => item.id === 'gemini') ?? usable[0];
      setProvider(first?.id ?? '');
      setModel(first?.models[0] ?? (first?.id === 'gemini' ? fallbackModel ?? '' : ''));
    }).catch(() => undefined);
    return () => { live = false; };
  }, [fallbackModel]);

  if (!config?.enabled || !provider) return null;
  const chosen = config.providers.find((item) => item.id === provider);
  const history: ChatTurn[] = thread.filter((item) => item.answer.status === 'answered' && item.answer.answer.length <= 4096)
    .flatMap((item) => [{ role: 'user' as const, content: item.answer.question },
      { role: 'assistant' as const, content: item.answer.answer }]).slice(-config.limits.max_history_turns);

  async function run(work: () => Promise<void>) {
    setBusy(true);
    setError('');
    try { await work(); } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The question could not be answered.');
    } finally { setBusy(false); }
  }

  function review(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || !model.trim() || busy) return;
    setAgreed(false);
    void run(async () => {
      setPreview(await lexicalPreview({ path: root, question: question.trim(), provider: provider as ChatProvider, model: model.trim(), history }));
    });
  }

  const send = (shown: EvidencePreviewResponse) => run(async () => {
    setAgreed(false);
    setPreview(null);
    let answer;
    try {
      answer = await lexicalAsk(root, shown.question, provider as ChatProvider, model.trim(), history, true, 6, {
        expectedSnapshotId: shown.snapshot_id ?? undefined,
        expectedEvidenceDigest: shown.evidence_digest ?? undefined,
        expectedConsentDigest: shown.consent_digest ?? undefined,
      });
    } catch (cause) {
      setPreview(shown); // nothing is resent until the reader agrees again
      throw cause;
    }
    if (answer.status === 'provider_error') {
      setPreview(shown);
      throw new Error(`${answer.message || 'The model service did not respond.'} You can agree again to retry; a request that timed out may be billed twice.`);
    }
    const evidence = shown.evidence.map((item) => ({
      id: item.id, path: item.path, start_line: item.start_line, end_line: item.end_line,
      excerpt_ranges: item.excerpt_ranges ?? [[item.start_line, item.end_line] as [number, number]], code: item.code,
    }));
    setThread((previous) => [...previous, { answer, evidence }]);
    setQuestion('');
  });

  function open(exchange: Exchange, citation: AnswerCitation) {
    const found = exchange.evidence.find((item) => item.id === citation.id)
      ?? exchange.evidence.find((item) => item.path === citation.path);
    // A joined marker carries several ranges of one file: keep them all highlighted.
    if (found) onOpen({ ...found, start_line: citation.start_line, end_line: citation.end_line,
      excerpt_ranges: citation.excerpt_ranges ?? found.excerpt_ranges }, exchange.evidence);
  }

  return (
    <section className="wiki-ask" aria-label="Ask about this repository">
      {thread.map((exchange, position) => <div key={position} className="wiki-exchange">
        <p className="wiki-question">{exchange.answer.question}</p>
        {exchange.answer.status === 'answered'
          ? <Answer exchange={exchange} open={(citation) => open(exchange, citation)} />
          : <p>{exchange.answer.message || exchange.answer.answer || 'No answer was returned.'}</p>}
      </div>)}
      {preview && (preview.status !== 'ready'
        ? <p role="status">{preview.message || 'Not enough matching code, so nothing would be sent.'}</p>
        : <div className="wiki-consent">
          <strong>Review before anything is sent</strong>
          <details>
            <summary>{preview.evidence_count} code excerpts (about {preview.input_tokens_estimate.toLocaleString()} tokens)</summary>
            {preview.evidence.map((item) => <div key={item.id}>
              <strong>{item.path} L{item.start_line}-{item.end_line}</strong>
              <pre>{item.code}</pre>
            </div>)}
            {preview.route_facts && <p>Full request addresses also sent: {preview.route_facts.join('; ')}</p>}
            {preview.wiki_context && <p>Wiki summaries also sent: {preview.wiki_context.join(' ')}</p>}
            {history.length > 0 && <p>Also sent: your {history.length} earlier turn(s) on this page.</p>}
          </details>
          <label>
            <input type="checkbox" checked={agreed} onChange={(event) => setAgreed(event.target.checked)} />
            {` Send this to ${provider} (${model}) for this question only.`}
          </label>
          <div>
            <button type="button" className="button button-primary" disabled={!agreed || busy} onClick={() => void send(preview)}>Send question</button>
            <button type="button" className="button button-ghost" onClick={() => setPreview(null)}>Cancel</button>
          </div>
        </div>)}
      {error && <p role="alert" className="studio-error-banner">{error}</p>}
      <form onSubmit={review} className="wiki-ask-bar">
        <input className="input" aria-label="Ask a follow-up question" value={question} disabled={busy}
          maxLength={config.limits.max_question_chars}
          placeholder={thread.length ? 'Ask a follow-up question' : `Ask about ${page} or anything in this repository`}
          onChange={(event) => { setQuestion(event.target.value); setPreview(null); }} />
        {config.providers.length > 1 && <select className="input" aria-label="Answer provider" value={provider}
          onChange={(event) => {
            const next = event.target.value as ChatProvider;
            setProvider(next);
            setModel(config.providers.find((item) => item.id === next)?.models[0] ?? '');
            setPreview(null);
          }}>
          {config.providers.map((item) => <option key={item.id} value={item.id}>{item.id}</option>)}
        </select>}
        {!chosen?.models.length && <input className="input" aria-label="Answer model" placeholder="model name" value={model}
          onChange={(event) => { setModel(event.target.value); setPreview(null); }} />}
        <button type="submit" className="button button-primary" disabled={busy || !question.trim() || !model.trim()}>
          {busy ? 'Working…' : 'Review'}
        </button>
      </form>
    </section>
  );
}
