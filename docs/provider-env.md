# Local Gemini and Groq configuration

ImportTrail reads a `.env` file from the directory where you start the CLI or
backend. Copy `.env.example` to `.env`, then put your real keys in `.env` using
the exact names `GEMINI_API_KEY` and `GROQ_API_KEY`. The repository's
`.gitignore` excludes `.env` and `.env.*` while keeping `.env.example`
trackable. Do not paste keys into chat, shell command arguments, Git, or the
browser. Existing nonempty process environment variables take precedence.

The loader reads only recognized provider key names; it does not evaluate
shell expressions or expand variables. The website's provider endpoint returns
configuration booleans, never key values. Check without printing credentials:

```powershell
.venv\Scripts\python.exe -c "from importtrail.rag.service import provider_status; s=provider_status(); print({'gemini': s['gemini'], 'groq': s['groq']})"
```

Restart the backend after editing `.env`. Run it from `D:\ImportTrail` so the
loader reads that directory's `.env`. A direct Python SDK call also loads the
local file when a remote provider generates an answer. If you start ImportTrail
from another directory, use a `.env` in that working directory or set the
process environment variables there.

## Prepared non-sensitive sample

An ignored temporary repository is prepared at
`D:\ImportTrail\.pytest_cache\live_llm_sample`. It contains:

```typescript
// math.ts, line 1
export function add(a: number, b: number): number { return a + b; }
```

```javascript
// main.js, lines 1–2
import { add } from './math';
export const total = add(2, 3);
```

The local index contains two files and three AST chunks. Offline graph search
for “Where is the add function defined?” returns `math.ts` first, without
stale files. The expected answer is that `add` is defined in `math.ts` on
line 1 and returns the sum of its two arguments. A supported answer should
cite `math.ts:L1`; `main.js` imports and calls it. The sample has no private
repository content.

## Live test procedure — requires separate approval

These commands send retrieved sample source to the selected provider. They
are prepared here but must not be executed until you explicitly approve that
source sharing and have filled the local `.env` file. From `D:\ImportTrail`:

```powershell
$env:LOCALAPPDATA = Join-Path (Get-Location) '.pytest_cache\live_llm_cache'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.venv\Scripts\python.exe -m importtrail.sdk_cli.app rag ask .pytest_cache\live_llm_sample "Which file defines the add function, and what does it return?" --provider gemini --model gemini-3.8-flash --share-source
.venv\Scripts\python.exe -m importtrail.sdk_cli.app rag ask .pytest_cache\live_llm_sample "Which file defines the add function, and what does it return?" --provider groq --model llama-3.1-8b-instant --share-source
```

The model IDs above are examples from the current [Gemini model list](https://ai.google.dev/gemini-api/docs/models)
and [Groq model list](https://console.groq.com/docs/models); account access and
availability may differ. Choose a model available to your account if needed.
Inspect each returned `status`, `answer`, and `citations`. A verified answer
must cite an actual `math.ts` line containing `add` and must describe addition
accurately. If a provider returns `insufficient_evidence`, `provider_error`,
or an uncited answer, record that result rather than claiming success.
Citation checks prove the file span exists; they do not prove every generated
claim is correct. No live Gemini or Groq request has been made yet.
