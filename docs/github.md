# Public GitHub repository snapshots

Studio has **Local repository** and **GitHub repository** modes. In GitHub mode,
enter a public `https://github.com/owner/repository` URL and optionally a
branch name or full commit SHA. ImportTrail resolves the selection to a commit
and pins every displayed source link to it. **Refresh branch** resolves the
original selection again; a commit selection stays at that commit.

The landing-page demo imports [sindresorhus/js-types](https://github.com/sindresorhus/js-types),
a small MIT-licensed JavaScript repository. It uses the same live import API as
Studio. GitHub availability and unauthenticated API rate limits can prevent a
fresh demo import; the UI reports the error rather than showing invented data.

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
source/asset types. Current limits are 10,000 tree entries, 300 materialized
files, 256 KB per file, and 8 MB total materialized bytes. API responses have
bounded reads and a 15-second request timeout. Snapshots expire after seven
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
