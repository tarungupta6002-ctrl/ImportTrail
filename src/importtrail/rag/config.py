"""Load only supported provider secrets from a local, ignored dotenv file."""

import os
from pathlib import Path
import re

KEY_VARIABLES = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=\s*(.*)$")


def load_local_env(path: Path | str | None = None) -> None:
    """Read API keys from ``.env`` in the working directory without evaluation.

    Existing nonempty process variables win. Unrecognized names are ignored.
    Values are never returned or logged, and this function makes no network call.
    """
    file = Path(path) if path is not None else Path.cwd() / ".env"
    if not file.exists():
        return
    if not file.is_file():
        raise ValueError("Local .env path must be a file")
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(stripped)
        if match is None or match.group(1) not in KEY_VARIABLES.values():
            continue
        name, value = match.groups()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if value and not os.environ.get(name):
            os.environ[name] = value


def experimental_retrieval_enabled() -> bool:
    """Opt-in flag for wider retrieval and the extra call-graph relationships."""
    return os.environ.get("IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL", "").strip() == "1"


def detailed_wiki_enabled() -> bool:
    """Opt-in flag for multi-stage Detailed Wiki (Quick Wiki remains unaffected)."""
    return os.environ.get("IMPORTTRAIL_WIKI_DETAILED", "").strip() == "1"


def detailed_wiki_hints_enabled() -> bool:
    """Opt-in flag for read-only DW-6.1 Detailed Wiki structure hints inside AI Chat."""
    return os.environ.get("IMPORTTRAIL_WIKI_DETAILED_HINTS", "").strip() == "1"
