# Public GitHub repository snapshots

Studio has **Local repository** and **GitHub repository** modes. In GitHub mode,
enter a public `https://github.com/owner/repository` URL and optionally a
branch name or full commit SHA. ImportTrail resolves the selection to a commit
and pins every displayed source link to it. **Refresh branch** resolves the
original selection again; a commit selection stays at that commit.

The landing-page demo imports [sindresorhus/js-types](https://github.com/sindresorhus/js-types),
a small MIT-licensed JavaScript repository. It uses the same live import API as
Studio. GitHub availability and API rate limits can prevent a
fresh demo import; the UI reports the error rather than showing invented data.

## GitHub API limits

Without a token, GitHub counts requests against the server's outbound IP.
For a public deployment, create a dedicated fine-grained personal access
token with an expiration, **Public repositories (read-only)** and no added
permissions. All visitors share its API quota. A dedicated service account
can keep this usage separate from your personal GitHub API usage.

On Render, open the web service's **Environment** page, add
`IMPORTTRAIL_GITHUB_TOKEN` as a secret environment variable, then save and
redeploy. Never put the value in Git, Docker build arguments, frontend
variables, screenshots, logs, or chat. Remove the variable and restart to
return to anonymous requests. Rotate or revoke the token on GitHub as needed.
The backend reads this variable at startup and ignores `GITHUB_TOKEN` and
`GH_TOKEN`. It sends the credential only to `api.github.com` and rejects
redirects. Private and internal repositories are rejected before reading files.

An initial import needs requests for metadata, the commit, the file tree,
and each distinct selected blob. An unchanged snapshot in the same session
needs only the first two checks. A different session must also fetch the tree.
It can reuse verified bytes for the same public repository and blob SHA from
a process-local cache (up to 512 entries and 8 MB). Files, snapshot IDs, and
session cookies remain separate. Restarting the process clears the byte cache.

When GitHub provides a usable reset time or retry delay, the backend returns
HTTP 429 with a `Retry-After` date and pauses new GitHub requests until then.
Studio and the demo show this time in the browser's local time zone.
A rejected credential (HTTP 401 from GitHub) requires operator attention.
Check the token's expiration and repository access before retrying.

## How imports work

The backend requests GitHub metadata, commit, tree, and blob records over HTTPS.
It only requests URLs it constructs for `api.github.com`; redirects and proxy
discovery are disabled. It never runs Git, Node, package scripts, downloaded
source, or an archive extractor. Every downloaded blob is checked against its
Git blob SHA-1 and declared size before being written to a temporary directory.
The complete snapshot is then published in the local cache. The existing
scanner, dependency engine, impact analysis, and optional ML/RAG/GraphRAG use
that snapshot without changes to their public APIs.

Imports reject unsafe paths, Windows device names, case-insensitive collisions,
symlinks, submodules, incomplete trees, and files outside the supported
source/asset types. Current limits are 10,000 tree entries, 300 downloaded
source files, 256 KB per source file, 8 MB total downloaded source bytes, and
2,000 non-source asset metadata placeholders. Non-source assets (such as
images, CSS, fonts, and JSON) are never downloaded; zero-byte placeholder files
preserve static asset import resolution without consuming download quota or
blocking analysis when an image or binary asset exceeds 256 KB. API responses
have bounded reads and a 15-second request timeout. Snapshots expire after seven
days; cleanup also keeps cache storage below approximately 256 MB.

## Hosted mode

Set `IMPORTTRAIL_HOSTED=1` in the server environment. All client-supplied
local paths then return HTTP 403 on analysis, impact, and RAG endpoints. GitHub
snapshots are addressed by opaque IDs and bound to an HttpOnly, Secure,
SameSite=Strict browser-session cookie. Host the API behind HTTPS so the cookie
is sent. GitHub snapshots are not shared across browser sessions.

The existing AI provider controls still apply: a public GitHub import does not
authorize sending code to a remote AI provider. The user must choose a remote
provider and consent to source sharing for each question.
