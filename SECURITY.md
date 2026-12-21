# Security Policy

## Supported Version

ImportTrail is currently at version **`0.6.2`** (release preparation on `main`; `0.6.1` is published on PyPI and `0.6.0` was uploaded to TestPyPI only). Security fixes are applied to the `main` branch and released in the latest `0.6.x` version.

## Reporting a Vulnerability

Please report security issues privately using **GitHub Security Advisories** on this repository (do **not** open a public issue with exploit details or sensitive data).

When reporting, include:
- A concise description of the vulnerability and its potential impact.
- Minimal reproduction steps or a proof of concept.
- Whether the issue affects local mode, hosted mode (`IMPORTTRAIL_HOSTED=1`), CLI/SDK, or Docker.

No formal response SLA is guaranteed for this open-source project, though reports are reviewed as time permits.

## Security Model & Known Boundaries

- **Hosted mode (`IMPORTTRAIL_HOSTED=1`):** Local filesystem repository paths are blocked (`HTTP 403`). Only session-isolated, SHA-verified public GitHub snapshots are permitted.
- **No repository code execution:** Static parsing uses Tree-sitter only; imported repositories' scripts, installers, or build commands are never executed.
- **GitHub importer:** Requests only canonical `api.github.com` endpoints with redirects and proxies disabled, bounded file/total byte budgets, and safe path validation.
- **API keys & `.env`:** Only allowlisted provider key names (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) are read from `.env`. Keys are never returned in API responses or baked into Docker images.
- **Prompt injection (defense-in-depth):** System instructions, untrusted-data framing for history/evidence, control-character sanitization, strict citation verification, and secret redaction reduce risk, but **cannot guarantee** immunity against adversarial prompts or model hallucinations.
- **Single-worker runtime:** Rate limiting and snapshot active-reader locks are in-memory per process; `importtrail-serve` enforces `IMPORTTRAIL_WORKERS=1`.
- **Remote AI consent:** Source code is only sent to a remote LLM when the caller explicitly passes consent for that request.
