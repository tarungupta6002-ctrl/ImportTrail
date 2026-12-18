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

## Prepare the non-sensitive sample locally

From `D:\ImportTrail`, create an ignored temporary repository. This step is
local only and does not contact Gemini or Groq:

```powershell
New-Item -ItemType Directory -Force -Path .pytest_cache\live_llm_sample | Out-Null
Set-Content -LiteralPath .pytest_cache\live_llm_sample\math.ts -Encoding ascii -Value 'export function add(a: number, b: number): number { return a + b; }'
Set-Content -LiteralPath .pytest_cache\live_llm_sample\main.js -Encoding ascii -Value @("import { add } from './math';", 'export const total = add(2, 3);')
$env:LOCALAPPDATA = Join-Path (Get-Location) '.pytest_cache\live_llm_cache'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.venv\Scripts\python.exe -m importtrail.sdk_cli.app rag index .pytest_cache\live_llm_sample
```

Indexing requires the selected embedding model to be cached already; it will
not download one. The two files contain:

```typescript
// math.ts, line 1
export function add(a: number, b: number): number { return a + b; }
```

```javascript
// main.js, lines 1–2
import { add } from './math';
export const total = add(2, 3);
```

After indexing, the local index contains two files and three AST chunks. Offline graph search
for “Where is the add function defined?” returns `math.ts` first, without
stale files. The expected answer is that `add` is defined in `math.ts` on
line 1 and returns the sum of its two arguments. A supported answer should
cite `math.ts:L1`; `main.js` imports and calls it. The sample has no private
repository content.

## Live test procedure — requires separate approval

Only after the local preparation above, these commands send retrieved sample
source to the selected provider. Do not execute them until you explicitly
approve source sharing and have filled the local `.env` file. From
`D:\ImportTrail` in the same PowerShell session:

```powershell
.venv\Scripts\python.exe -m importtrail.sdk_cli.app rag ask .pytest_cache\live_llm_sample "Which file defines the add function, and what does it return?" --provider gemini --model gemini-3.5-flash-lite --share-source
.venv\Scripts\python.exe -m importtrail.sdk_cli.app rag ask .pytest_cache\live_llm_sample "Which file defines the add function, and what does it return?" --provider groq --model openai/gpt-oss-20b --share-source
```

The model IDs above are examples from the current [Gemini model list](https://ai.google.dev/gemini-api/docs/models)
and [Groq model list](https://console.groq.com/docs/models); account access and
availability may differ. Choose a model available to your account if needed.
Inspect each returned `status`, `answer`, and `citations`. A verified answer
must cite an actual `math.ts` line containing `add` and must describe addition
accurately. If a provider returns `insufficient_evidence`, `provider_error`,
or an uncited answer, record that result rather than claiming success.
Citation checks prove the file span exists; they do not prove every generated
claim is correct.

## Approved live sample result

With explicit user approval, both providers were called using only the two
sample files above. The local embedding model was warmed before timing. In one
successful run, Gemini `gemini-3.5-flash-lite` answered in **7.455 seconds**;
Groq `openai/gpt-oss-20b` answered in **0.699 seconds**. Both correctly said
that `add` is defined in `math.ts` and returns `a + b`. Both answers cited the
real `math.ts:L1` span. Each model cited two overlapping chunks at that same
line, so the rendered answer repeats the line citation. These are individual
observations, not stable latency benchmarks or a broad answer-quality study.

Earlier attempts exposed provider and formatting issues: Gemini timed out
once at 60 seconds and returned HTTP 503 once; no HTTP 429 rate limit was
observed. Groq returned HTTP 403 with urllib's default request headers, then
HTTP 404 for a model absent from this account's available-model list. A normal
`User-Agent` and `Accept: application/json` header allowed Groq requests, and
`openai/gpt-oss-20b` was available. Gemini sometimes wrapped otherwise valid
JSON in a Markdown fence and grouped citation IDs; the answer validator now
normalizes those forms while still checking every ID against actual indexed
chunks. No key values were printed or committed, and no ImportTrail project
source was sent.
