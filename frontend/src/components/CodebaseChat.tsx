/** Repository-scoped search and cited codebase conversation. */
import { useEffect, useRef, useState } from 'react';
import { providerStatus, ragAsk, ragIndex, ragSearch, ragStatus } from '../api/client';
import type { AnswerResponse, ChatProvider, ChatTurn, GitHubSnapshot, IndexStatus, SearchResponse } from '../api/types';
import { githubSource } from '../api/client';

interface Props { root: string; sourceFiles: string[]; onSelectFile: (path: string) => void; github?: GitHubSnapshot | null }
const REMOTE: ChatProvider[] = ['gemini', 'openai', 'groq', 'openrouter'];
function uniqueCitations(citations: AnswerResponse['citations']) {
  const unique = new Map<string, AnswerResponse['citations'][number]>();
  for (const item of citations) {
    const key = `${item.path}\0${item.start_line}\0${item.end_line}`;
    if (!unique.has(key)) unique.set(key, item);
  }
  return [...unique.values()];
}

interface GroupedHit {
  key: string;
  path: string;
  start_line: number;
  end_line: number;
  count: number;
  reasons: string[];
  evidence: NonNullable<SearchResponse['hits'][number]['evidence']>;
}

function groupSearchHits(hits: SearchResponse['hits']): GroupedHit[] {
  const sorted = [...hits].sort((left, right) =>
    left.chunk.path.localeCompare(right.chunk.path) || left.chunk.start_line - right.chunk.start_line);
  const groups: GroupedHit[] = [];
  for (const hit of sorted) {
    const last = groups[groups.length - 1];
    if (last && last.path === hit.chunk.path && hit.chunk.start_line <= last.end_line) {
      last.end_line = Math.max(last.end_line, hit.chunk.end_line);
      last.count += 1;
      if (hit.reason && !last.reasons.includes(hit.reason)) last.reasons.push(hit.reason);
      for (const step of hit.evidence ?? []) {
        const exists = last.evidence.some((item) =>
          item.dependency_source === step.dependency_source &&
          item.dependency_target === step.dependency_target &&
          item.line === step.line);
        if (!exists) last.evidence.push(step);
      }
    } else {
      groups.push({
        key: hit.chunk.id,
        path: hit.chunk.path,
        start_line: hit.chunk.start_line,
        end_line: hit.chunk.end_line,
        count: 1,
        reasons: hit.reason ? [hit.reason] : [],
        evidence: [...(hit.evidence ?? [])],
      });
    }
  }
  return groups;
}

export function CodebaseChat({ root, sourceFiles, onSelectFile, github }: Props) {
  const [status, setStatus] = useState<IndexStatus | null>(null);
  const [providers, setProviders] = useState<Record<ChatProvider, boolean> | null>(null);
  const [provider, setProvider] = useState<ChatProvider>('ollama');
  const [model, setModel] = useState('');
  const [consent, setConsent] = useState(false);
  const [question, setQuestion] = useState('');
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [answers, setAnswers] = useState<AnswerResponse[]>([]);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const statusRequest = useRef(0);

  useEffect(() => {
    let active = true;
    const request = ++statusRequest.current;
    setStatus(null); setProviders(null); setError(null);
    void ragStatus(root).then((nextStatus) => {
      if (active && request === statusRequest.current) setStatus(nextStatus);
    }).catch((cause: unknown) => {
      if (active && request === statusRequest.current)
        setError(cause instanceof Error ? cause.message : 'Index status unavailable.');
    });
    void providerStatus().then((nextProviders) => {
      if (active) setProviders(nextProviders);
    }).catch((cause: unknown) => {
      if (active) setError(cause instanceof Error ? cause.message : 'Provider status unavailable.');
    });
    return () => { active = false; };
  }, [root]);

  async function refreshIndex() {
    const request = ++statusRequest.current;
    setBusy(true); setError(null);
    try {
      await ragIndex(root);
      setStatus(await ragStatus(root));
      setSearch(null); setAnswers([]); setHistory([]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Indexing failed.');
      try {
        const currentStatus = await ragStatus(root);
        if (request === statusRequest.current) setStatus(currentStatus);
      } catch {
        // Keep the indexing error visible if status recovery also fails.
      }
    } finally { setBusy(false); }
  }

  async function submit(action: 'search' | 'ask') {
    const query = question.trim();
    if (!query) return;
    if (action === 'ask' && providers && !providers[provider]) {
      setError(`${provider} is not configured on the backend.`); return;
    }
    if (action === 'ask' && REMOTE.includes(provider) && !consent) {
      setError('Confirm source sharing before using a remote provider.'); return;
    }
    if (action === 'ask' && !model.trim()) {
      setError('Enter a chat model name.'); return;
    }
    setBusy(true); setError(null);
    try {
      if (action === 'search') {
        setSearch(await ragSearch(root, query));
      } else {
        const result = await ragAsk(root, query, provider, model.trim(), history, consent);
        setAnswers((previous) => [...previous, result]);
        if (result.status === 'answered' && result.answer.length <= 4096) {
          setHistory((previous) => [...previous, { role: 'user' as const, content: query },
            { role: 'assistant' as const, content: result.answer }].slice(-20));
        }
      }
      setQuestion('');
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Request failed.');
    } finally {
      if (action === 'ask' && REMOTE.includes(provider)) setConsent(false);
      setBusy(false);
    }
  }

  function citation(path: string, start: number, end: number, label?: string) {
    const text = label ?? `${path}:L${start}${end === start ? '' : `-L${end}`}`;
    return github && sourceFiles.includes(path) ?
      <a className="citation-link" href={githubSource(github, path, start, end)} target="_blank" rel="noopener noreferrer">{text} ↗</a> :
      sourceFiles.includes(path) ?
      <button type="button" className="citation-link" onClick={() => onSelectFile(path)}>{text}</button> :
      <span>{text}</span>;
  }

  return <section className="panel chat-panel space-y-4 p-5" aria-label="Codebase chat">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div><p className="eyebrow">EVIDENCE WORKSPACE</p><h2 className="text-lg font-semibold">Codebase search and chat</h2>
        <p className="text-sm text-slate-600">Answers use indexed source evidence from this repository.</p></div>
      <button type="button" onClick={() => void refreshIndex()} disabled={busy}
        className="button button-secondary">
        {status?.indexed ? 'Refresh index' : 'Index repository'}</button>
    </div>
    {!status && !error && <p role="status">Checking index…</p>}
    {status && <p className="text-sm text-slate-600">
      {status.indexed ? `${status.file_count} indexed files · ${status.chunk_count} chunks` : 'No index yet.'}
      {status.configuration_stale && ' · Model or parser changed; refresh the index.'}
    </p>}
    <div className="grid gap-3 sm:grid-cols-3">
      <label className="text-sm">Provider
        <select aria-label="Provider" value={provider} onChange={(event) => {
          setProvider(event.target.value as ChatProvider); setConsent(false);
        }} className="input mt-1 w-full">
          {(['ollama', ...REMOTE] as ChatProvider[]).map((item) =>
            <option key={item} value={item}>{item} {item === 'ollama' ? '· local' :
              providers && (providers[item] ? '· configured' : '· key missing')}</option>)}</select>
      </label>
      <label className="text-sm sm:col-span-2">Chat model
        <input aria-label="Chat model" value={model} onChange={(event) => setModel(event.target.value)}
          placeholder="Model available in the selected service" className="input mt-1 w-full" /></label>
    </div>
    {REMOTE.includes(provider) && <label className="flex gap-2 text-sm">
      <input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} />
      I consent to send retrieved source code to {provider} for this question.
    </label>}
    <form onSubmit={(event) => { event.preventDefault(); void submit('ask'); }} className="flex flex-wrap gap-2">
      <input aria-label="Codebase question" value={question} maxLength={4096} disabled={busy}
        onChange={(event) => setQuestion(event.target.value)}
        placeholder="Ask about this codebase" className="input min-w-0 flex-1" />
      <button type="button" onClick={() => void submit('search')}
        disabled={busy || !status?.indexed} className="button button-secondary">Search</button>
      <button type="submit" disabled={busy || !status?.indexed}
        className="button button-primary">Ask</button>
      <button type="button" disabled={busy}
        onClick={() => { setAnswers([]); setHistory([]); setSearch(null); setQuestion(''); }}
        className="button button-ghost">Reset conversation</button>
    </form>
    {busy && <p role="status">Working with the local index…</p>}
    {error && <p role="alert" className="text-red-700">{error}</p>}
    {search && <div className="chat-results"><h3 className="font-semibold">Search results</h3>
      {search.configuration_stale && <p className="text-amber-700">Index configuration changed. Refresh index.</p>}
      {search.stale_files.length > 0 && <p className="text-amber-700">Stale files: {search.stale_files.join(', ')}</p>}
      {search.hits.length === 0 && <p>No matching indexed chunks.</p>}
      <ul>{groupSearchHits(search.hits).map((group) => <li key={group.key} className="border-t py-2 text-sm">
        {citation(group.path, group.start_line, group.end_line)}
        {group.reasons.length > 0 && <span> · {group.reasons.join(', ')}</span>}
        {group.count > 1 && <span className="text-slate-600"> · {group.count} overlapping spans</span>}
        {group.evidence.map((step, index) => <p key={index} className="text-slate-600">
          {step.dependency_source}:{step.line} → {step.dependency_target} ({step.specifier})</p>)}
      </li>)}</ul></div>}
    {answers.map((answer, index) => <article key={index} className="chat-answer text-sm">
      <p className="chat-question">{answer.question}</p><p className="chat-response whitespace-pre-wrap">{answer.answer}</p>
      {answer.message && <p className="text-amber-700">{answer.message}</p>}
      {answer.stale_files.length > 0 && <p className="text-amber-700">Stale files: {answer.stale_files.join(', ')}</p>}
      <ul className="citation-list mt-2 space-y-1">{uniqueCitations(answer.citations).map((item) => <li key={`${item.path}:${item.start_line}:${item.end_line}`}>
        {citation(item.path, item.start_line, item.end_line, item.id)} · {item.reason}
        {item.graph_evidence.map((step, stepIndex) => <p key={stepIndex} className="text-slate-600">
          {step.dependency_source}:{step.line} → {step.dependency_target} ({step.specifier})</p>)}
      </li>)}</ul>
    </article>)}
  </section>;
}
