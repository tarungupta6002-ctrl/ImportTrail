# Configure optional AI providers

Dependency analysis, keyword search, lexical evidence preview and Wiki structure work without a provider key. For local Studio, place only the keys you use in the ignored `.env` file in the directory where you start the backend. Remove unused placeholder assignments. An existing nonempty environment variable takes precedence.

| Provider | Server-side key | Supported use |
| --- | --- | --- |
| Gemini | `GEMINI_API_KEY` | AI chat and optional Wiki generation |
| Groq | `GROQ_API_KEY` | AI chat |
| OpenAI | `OPENAI_API_KEY` | AI chat |
| OpenRouter | `OPENROUTER_API_KEY` | AI chat |

The built-in loader reads only these key names. Set feature switches, database URLs and model names in the process environment. Never put a real key in Git, a browser variable, a shell command or a screenshot. On hosted deployments, inject secrets on the backend.

## Enable models for Studio

Configure the provider and model IDs supported by your account. This PowerShell example uses the same Gemini model for chat and Wiki explanations. Run it in the terminal that starts the backend.

```powershell
$env:IMPORTTRAIL_CHAT_MODELS = "gemini:gemini-3.1-flash-lite"
$env:IMPORTTRAIL_WIKI_MODEL = "gemini-3.1-flash-lite"
```

Restart the backend. Check `GET /api/rag/providers` for key presence, `GET /api/lexical/chat/config` for available chat options and `GET /api/wiki/config` for Wiki flags, model and any disabled reason. These checks do not validate billing or issue generation requests. To enable the Wiki views, see [source setup](../README.md#run-from-source-or-docker).

For a local check in an activated virtual environment, run this from the directory containing your `.env`.

```powershell
python -c "from importtrail.rag.service import provider_status; s=provider_status(); print({'gemini': s['gemini'], 'groq': s['groq']})"
```

## Prepare the non-sensitive sample locally

From the checkout root, create an ignored temporary repository. This step is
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

## Optional live test

Only after the local preparation above, these commands send retrieved sample
source to the selected provider. Do not execute them until you explicitly
approve source sharing and have filled the local `.env` file. From
the checkout root in the same PowerShell session:

```powershell
.venv\Scripts\python.exe -m importtrail.sdk_cli.app rag ask .pytest_cache\live_llm_sample "Which file defines the add function, and what does it return?" --provider gemini --model gemini-3.1-flash-lite --share-source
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

## Historical live sample result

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
