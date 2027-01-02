# Repository Wiki

Use the Wiki to find where a feature lives before you change it. ImportTrail builds the map from indexed JavaScript and TypeScript. Reading the map, opening a diagram and refreshing the structure make **zero AI generation requests**. Writing explanations is optional.

## Start with a question

Suppose you need to change how a shopping cart updates quantities. In [Studio](https://importtrail.onrender.com/), analyze a public repository such as `https://github.com/vercel/commerce`. Check the displayed commit first. Page names and counts depend on that snapshot.

| In Repository wiki | What to do |
| --- | --- |
| **Quick Wiki** | Click **Build wiki** for an overview of topics, files and connections. Start here if you are new to the project. |
| **Detailed Wiki** | Click **Load Detailed Wiki**, search for `cart`, then select a matching feature. Search also matches filenames and symbols. |
| **On this page** | Find a workflow, function table, data model or API route if the analyzer identified one. Follow a source reference to check the implementation. |
| **Diagrams** | Select a group to explore its files. Read the legend to distinguish calls from imports. Use **Full screen** for larger diagrams. |
| **Reader mode** | Use **Features** and **Sections** on narrow screens. Escape closes the active dialog first. **Return to Studio** takes you back to your workspace. |

Look for the action that changes the quantity and the code that stores the updated state. An import shows a static dependency. Even a verified call edge does not show which branch executed at runtime. For a follow-up, use **Ask AI** or open [AI chat](rag.md#ask-in-english-or-hinglish) and preview the evidence.

## What gets saved

The structure and the AI explanations have separate caches. A cached structure can have zero AI text. For example, `8 pages · 0/17 AI · Cached · 635ms` means ImportTrail reused an eight-page map, loaded none of its 17 optional AI sections and spent 635 ms on the backend read. Indexing, network transfer and browser rendering can add time.

| Indicator | Meaning |
| --- | --- |
| **Fresh** | No compatible structure was found. ImportTrail built the map and attempted to cache it. |
| **Cached** | The indexed files match a compatible stored structure. The server also checks for available AI sections and diagrams. |
| **Refreshed** | **Refresh structure** forced a rebuild. Compatible explanations can still be reused. This action does not fetch a newer GitHub commit. |

To reopen a Wiki, analyze the same repository and revision, then choose **Load Detailed Wiki**. A new browser session can reuse a server cache. To analyze new commits, refresh the branch or import the desired revision first. For a local edit, refresh the keyword index before inspecting the updated map.

- **Structure** includes the feature hierarchy, source references, tables and diagrams. A change to indexed content can invalidate it. A commit that only changes an unindexed file can still reuse it.
- **Generated sections** can be reused when the evidence, relevant relationships, model, prompt version and settings still match. A changed section may need a new preview. Cached AI diagrams are validated before display.
- **Storage** defaults to SQLite. With PostgreSQL configured, the server can retain Wiki data across container replacements. Detailed Wiki removes citation code from persisted entries and reads the cited lines from the active snapshot. Search indexes and local snapshots are separate.
- **Lifetime** depends on storage, retention and size limits. An oversized structure may display successfully without being cached. See [deployment settings](deployment.md#detailed-wiki-cache).

## Review before generation

1. In Quick Wiki, choose **Explain with AI**. In Detailed Wiki, use **Generate → Generate current feature** for the smallest feature scope, **Select multiple features** for a subset or **Generate all** for the repository. Check whether child features are included.
2. Review the model, requests and token estimates. Detailed Wiki can group multiple sections into one request and skip cached sections. A cost estimate is not a billing guarantee.
3. Quick Wiki lets you expand the code excerpts. Detailed Wiki currently lists up to 20 section summaries with excerpt counts. To inspect the redacted code before approval, open the browser's Network panel, start the preview and inspect `sections[].evidence` in the `/api/wiki/v2/preview` response. Treat that response as sensitive.
4. Confirm only if the content and scope are appropriate. **Confirm & Generate** sends selected evidence to Gemini. Choose **Cancel** to stop before generation. For a verified public GitHub commit, generated material can be shared with other visitors. Local-folder entries are scoped to the local repository.

The server requires consent and a matching preview digest. Public generation also requires sharing consent. If the input changes, preview it again. Check citations before relying on generated explanations.

## Enable the Wiki locally

Follow the [source setup](../README.md#run-from-source-or-docker). Set `IMPORTTRAIL_WIKI=1` in the backend environment for Quick Wiki. Also set `IMPORTTRAIL_WIKI_DETAILED=1` for Detailed Wiki. Restart the backend after changing flags. Both switches default to off.

To add explanations, configure a server-side `GEMINI_API_KEY` and `IMPORTTRAIL_WIKI_MODEL` or an allowlisted Gemini model. Keep `IMPORTTRAIL_CHAT_ENABLED` enabled. The server reads keys from the [provider configuration](provider-env.md), while feature flags and model names belong in the process environment. You can leave all provider keys unset to explore the structure.

## Check the API without generating text

With a local backend on port 8000, run this Python example from a JS/TS project directory. It indexes the folder and reads the same structure twice. It may write local cache entries. It never calls a generation endpoint.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000/api"
root = str(Path.cwd().resolve())

def api(route, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(base + route, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)

config = api("/wiki/config")
if not config["detailed_enabled"]:
    raise SystemExit("Enable both Wiki flags and restart the local backend.")
api("/lexical/index", {"path": root})
for _ in range(2):
    wiki = api("/wiki/v2", {"path": root})
    print(len(wiki["pages"]), wiki["cache"]["status"], wiki["cache"]["source"])
```

An empty cache normally gives `miss` followed by `hit`. A warm cache can give two hits. Set `"refresh": True` in the Python request body to force `refreshed`. Hosted requests must use the session's imported GitHub repository ID and cookie. They cannot read your local path.

| Symptom | Check |
| --- | --- |
| Wiki missing or HTTP 404 | Check `GET /api/wiki/config` for `enabled` and `detailed_enabled`. Check which source version the backend runs. |
| Structure visible, generation unavailable | Check `model` and `reason` in the same response. Verify the backend key and model. |
| HTTP 409 | Read the error. Build the index if missing, check the model or repeat an outdated preview. |
| HTTP 403 | Check repository visibility, session ownership and consent for the requested operation. |
| HTTP 429 or 503 | Respect `Retry-After` when present. Check quotas, provider availability and configured storage. |

[Deployment](deployment.md) · [Quick Wiki design history](wiki-plan.md) · [Back to ImportTrail](../README.md)
