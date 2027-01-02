"""Local lexical, semantic, and reciprocal-rank-fused code retrieval."""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib import resources
import json
from math import isfinite, log, sqrt
from pathlib import Path
import re
from stat import S_ISLNK
from typing import Any, Literal

from importtrail.ml.embeddings import EmbeddingProvider, encode_vectors
from importtrail.ml.models import Chunk
from importtrail.rag.models import FileMetadata
from importtrail.rag.storage import SQLiteIndex

RetrievalMode = Literal["lexical", "semantic", "hybrid"]
MatchConfidence = Literal["strong", "moderate", "weak"]
_QUERY_TERMS = re.compile(r"\w+", re.UNICODE)
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")

_RANKING_RULES: dict[str, Any] = json.loads(
    resources.files("importtrail.rag").joinpath("ranking_rules.json").read_text(encoding="utf-8")
)
_STOP_WORDS: frozenset[str] = frozenset(_RANKING_RULES["stop_words"])
# Strictly domain-general software-engineering derivational & abbreviation equivalents.
# Expanded inside a single concept group so coverage requirements are never relaxed.
_CONCEPT_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    k: tuple(v) for k, v in _RANKING_RULES["concept_equivalents"].items()
}
_TEST_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["test_intent_words"])
_TEST_VERB_RE = re.compile(r"\b(?:function|method|helper|matcher|to|can|will|should|would|does|did|do)\s+test\b|\btest\s+(?:whether|if|that|against)\b|\b(?:do|does|did|can|could|will|would|should)(?:\s+[\w.$]+){1,4}\s+test\s+(?!(?:files?|suites?|cases?|runner|setup|cover\w*|check\w*|verif\w*|assert\w*|pass\w*|fail\w*)\b)\w", re.IGNORECASE)
_SCRIPT_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["script_intent_words"])
_CLASS_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["class_intent_words"])
_TYPE_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["type_intent_words"])
_ROUTE_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["route_intent_words"])
_UI_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["ui_intent_words"])
_NON_PROD_INTENT_WORDS: frozenset[str] = frozenset(_RANKING_RULES["non_prod_intent_words"])
_TEST_PATH_SUBSTRINGS: tuple[str, ...] = tuple(_RANKING_RULES["test_path_substrings"])
_TEST_PATH_DIRS: tuple[str, ...] = tuple(_RANKING_RULES["test_path_dirs"])
_TYPE_ONLY_EXTENSIONS: tuple[str, ...] = tuple(_RANKING_RULES["type_only_extensions"])
_TYPE_ONLY_BASENAMES: frozenset[str] = frozenset(_RANKING_RULES["type_only_basenames"])
_TYPE_PATH_DIRS: tuple[str, ...] = tuple(_RANKING_RULES["type_path_dirs"])
_NON_PROD_DIRS: tuple[str, ...] = tuple(_RANKING_RULES["non_prod_dirs"])
_HTTP_ROUTE_BASENAMES: frozenset[str] = frozenset(_RANKING_RULES["http_route_basenames"])
_HTTP_ROUTE_DIRS: tuple[str, ...] = tuple(_RANKING_RULES["http_route_dirs"])
_CORE_LIB_DIRS: tuple[str, ...] = tuple(_RANKING_RULES["core_lib_dirs"])
_ROLE_MULTS: dict[str, float] = {k: float(v) for k, v in _RANKING_RULES["role_multipliers"].items()}
# Query-level abstention thresholds on IDF-weighted concept coverage, calibrated on
# development repositories against questions written for unrelated repositories.
_ANSWERABLE_TOP_HITS = 6
_ANSWERABLE_CHUNK_COVERAGE = 0.45
_ANSWERABLE_MULTI_CONCEPT_COVERAGE = 0.28
_ANSWERABLE_FILE_COVERAGE = 0.65
_ANSWERABLE_NAMED_COVERAGE = 0.35
_KIND_BONUS = {"function": 1.32, "method": 1.30, "class": 1.12, "module": 0.92}


def _stem_token(word: str) -> str:
    """Tiny, deterministic English suffix stemmer for code queries (no external NLP)."""
    if len(word) <= 3:
        return word
    if word.endswith(("ization", "isation")) and len(word) > 8:
        return word[:-5]
    if word.endswith("ation") and len(word) > 6:
        return word[:-3]
    if word.endswith(("ition", "ution", "etion")) and len(word) > 6:
        return word[:-3]
    if word.endswith("tion") and len(word) > 6 and word[-5] not in "aiu":
        return word[:-3]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("izer") and len(word) > 5:
        return word[:-2]
    if word.endswith("ator") and len(word) > 5:
        return word[:-2]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if len(stem) > 3 and stem[-1] == stem[-2]:
            return stem[:-1]
        return stem
    if word.endswith("es") and len(word) > 4 and word[-3] in "sxzho":
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]
    if word.endswith("e") and len(word) > 4:
        return word[:-1]
    return word


def _split_identifier(token: str) -> list[str]:
    """Split camelCase, PascalCase, and snake_case tokens into lowercase words."""
    if not token:
        return []
    if token.islower() and "_" not in token:
        return [token]
    if token.isupper() and "_" not in token:
        return [token.lower()]
    spaced = _CAMEL_BOUNDARY.sub(r"\1\3 \2\4", token)
    parts = [part.lower() for part in spaced.replace("_", " ").split() if part]
    return parts or [token.lower()]


def extract_query_terms(query: str) -> tuple[str, ...]:
    """Extract deduplicated search terms, splitting identifiers and dropping stop words."""
    raw = _QUERY_TERMS.findall(query)
    if not raw:
        return ()
    ordered: list[str] = []
    seen: set[str] = set()
    is_single_ident = bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", query.strip()))
    for token in raw:
        low = token.lower()
        if low in _STOP_WORDS:
            continue
        if len(low) >= 2 and low not in seen:
            seen.add(low)
            ordered.append(token)
        for part in _split_identifier(token):
            if part not in _STOP_WORDS and len(part) >= 2 and part not in seen:
                seen.add(part)
                ordered.append(part)
            stem = _stem_token(part)
            if stem != part and stem not in _STOP_WORDS and len(stem) >= 3 and stem not in seen:
                seen.add(stem)
                ordered.append(stem)
            if not is_single_ident:
                for eq in _CONCEPT_EQUIVALENTS.get(part, ()):
                    if eq not in _STOP_WORDS and eq not in seen:
                        seen.add(eq)
                        ordered.append(eq)
                        if len(ordered) >= 32:
                            break
            if len(ordered) >= 32:
                break
        if len(ordered) >= 32:
            break
    if not ordered:
        return ()
    return tuple(ordered[:32])


def _concept_groups(query: str) -> tuple[list[frozenset[str]], list[str]]:
    """Group query words with their identifier splits and stems without double counting."""
    raw_concepts = tuple(dict.fromkeys(
        tok.lower() for tok in _QUERY_TERMS.findall(query)
        if tok.lower() not in _STOP_WORDS and len(tok) >= 2
    ))
    is_single_ident = bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", query.strip()))
    groups: list[frozenset[str]] = []
    labels: list[str] = []
    for tok in raw_concepts:
        variants: set[str] = {tok, _stem_token(tok)}
        if not is_single_ident:
            for eq in _CONCEPT_EQUIVALENTS.get(tok, ()):
                variants.add(eq)
                variants.add(_stem_token(eq))
        for part in _split_identifier(tok):
            if part not in _STOP_WORDS and len(part) >= 2:
                variants.add(part)
                variants.add(_stem_token(part))
                if not is_single_ident:
                    for eq in _CONCEPT_EQUIVALENTS.get(part, ()):
                        variants.add(eq)
                        variants.add(_stem_token(eq))
        variants -= _STOP_WORDS
        if variants:
            groups.append(frozenset(variants))
            labels.append(tok)
    return groups, labels


@lru_cache(maxsize=32_768)
def _token_forms(raw: str) -> frozenset[str]:
    """Return the lowercase, stemmed, and identifier-split forms of one source token."""
    low = raw.lower()
    forms = {low, _stem_token(low)}
    if not raw.islower() or "_" in raw:
        for part in _split_identifier(raw):
            forms.update((part, _stem_token(part)))
    return frozenset(forms)


# "How does the app know who ...", "stored safely": conversation or a judgement about how well
# something is done, not something the code has to mention.
_FILLER_WORDS = frozenset({"know", "knows", "known", "safely", "securely", "properly", "correctly",
                           "reliably", "actually", "exactly", "nicely", "easily"})

# Questions say where something is "stored"; code hashes, inserts or writes it. A verb the
# repository never uses is then no sign that the question is about something else.
_KEEPING_VERBS = frozenset({"store", "stores", "stored", "save", "saves", "saved", "keep", "keeps", "kept"})


def _without_filler(groups: list[frozenset[str]], labels: list[str]) -> tuple[list[frozenset[str]], list[str]]:
    kept = [(g, label) for g, label in zip(groups, labels) if label not in _FILLER_WORDS]
    if not kept:
        return groups, labels
    return [g for g, _ in kept], [label for _, label in kept]


def _text_token_set(text: str) -> set[str]:
    return set().union(*map(_token_forms, set(_QUERY_TERMS.findall(text))))


# Generic structural terms too common across unrelated codebases to prove domain presence.
_GENERIC_COVERAGE_TERMS = frozenset({
    "api", "app", "application", "code", "component", "components", "config", "configuration",
    "controller", "data", "default", "error", "errors", "file", "files", "function", "functions",
    "handle", "handler", "handles", "hook", "hooks", "http", "index", "info", "input", "item",
    "items", "list", "load", "logic", "main", "manage", "method", "middleware", "model", "module",
    "name", "node", "object", "option", "options", "output", "page", "pages", "parse", "path",
    "process", "query", "render", "request", "requests", "response", "result", "route", "routes",
    "run", "runs", "running", "server", "service", "services", "setup", "side", "source", "state",
    "step", "system", "test", "testing", "tests", "type", "types", "update", "user", "users",
    "util", "utils", "value", "values", "view", "work", "works",
})
# Common Hinglish/Hindi Romanized question words ignored contextually ONLY when absent from
# the repository (df == 0), so real identifiers with the same spelling are always preserved.
_MULTILINGUAL_FILLER = frozenset({
    "kaise", "kaisa", "kaisi", "kaha", "kahan", "kya", "kyu", "kyun", "kaun", "kab",
    "hai", "hain", "hota", "hoti", "hote", "hone", "karta", "karti", "karte", "karna",
    "kare", "karen", "kaam", "aur", "me", "mein", "par", "se", "ko", "ka", "ki", "ke",
    "ye", "yeh", "wo", "woh", "iske", "iska", "iski", "isme", "batao", "bataiye",
    "samjhao", "dikhao", "wala", "wali", "ya", "tak", "naya", "nayi", "naye", "jab",
    "ho", "ja", "jata", "jati", "jate", "dauran", "liye", "baad", "pehle", "raha",
    "rahi", "rahe", "purane", "purani",
})
# Discourse/framing words ignored in the coverage denominator ONLY when absent from the
# repository (corpus df == 0). If a repository actually defines trace(), workflow(), or
# lifecycle(), those terms stay active with full weight.
_DISCOURSE_WORDS = frozenset({
    "trace", "workflow", "lifecycle", "pipeline", "architecture", "architectural",
    "explain", "describe", "summarize", "summary", "detail", "details", "detailed",
    "connect", "connecting", "connects", "their", "them", "they", "through", "down",
    "mechanism", "internally", "underneath", "behind", "behavior", "behaviour",
    "changes", "changing", "changed", "properly", "correctly",
})
# DW-7.5.1 experimental conversational framing words (evaluated separately; default OFF).
# Only excluded contextually when corpus_doc_freq == 0, never quoted, and never capitalized proper nouns.
_NL_FRAMING_WORDS = frozenset({
    "trace", "workflow", "lifecycle", "pipeline", "architecture", "architectural",
    "explain", "describe", "summarize", "summary", "detail", "details", "detailed",
    "connect", "connecting", "connects", "their", "them", "they", "through", "down",
    "mechanism", "internally", "underneath", "behind", "behavior", "behaviour",
    "changes", "changing", "changed", "properly", "correctly",
    "shopper", "customer", "visitor", "browser", "screen", "ui", "ux",
    "flow", "step", "steps", "trigger", "triggers", "triggered", "end",
})
_MID_SENTENCE_PROPER_RE = re.compile(r"(?<!^)(?<![.!?]\s)\b([A-Z][A-Za-z0-9]{2,}(?:\.[A-Za-z0-9]+)?)\b")
_VERBS_AFTER_START = frozenset({"What", "Where", "When", "Which", "How", "Why", "Who", "Does", "Do", "Did", "Can", "Will", "Would", "Could", "Should", "Explain", "Describe", "Show", "Find", "List", "Give", "Tell", "Are", "Is"})
_QUOTED_TERM_RE = re.compile(r"['\"`]([^'\"`]+)['\"`]")

# Internal ablation toggles (zero env var changes).
_ENABLE_SUFFICIENCY_GUARD = True
_ENABLE_DW72_MONOREPO = True
_ENABLE_DW72_DOTTED_PROPER = True
_ENABLE_DW75_MULTILINGUAL = True
_ENABLE_DW75_DISCOURSE = False
_ENABLE_DW751_NL_FRAMING = True
_ENABLE_DW751_PRE_COV_GRAPH = False

# Per-request memoization for disk freshness checks so one query never re-hashes the whole repo 3-4x.
_FRESH_MEMO: ContextVar[dict[tuple[str, int, str, str], tuple[set[str], set[str]]] | None] = ContextVar(
    "_importtrail_fresh_memo", default=None
)


@contextmanager
def fresh_paths_memo() -> Iterator[None]:
    """Share disk freshness verification within a single retrieval/preview request."""
    if _FRESH_MEMO.get() is not None:
        yield
        return
    token = _FRESH_MEMO.set({})
    try:
        yield
    finally:
        _FRESH_MEMO.reset(token)


def _repo_name_tokens(root: Path) -> set[str]:
    names: set[str] = set(_text_token_set(root.name))
    pj = root / "package.json"
    if pj.is_file():
        try:
            raw = pj.read_text(encoding="utf-8", errors="replace")[:2048]
            m = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
            if m:
                names |= _text_token_set(m.group(1))
        except OSError:
            pass
    return names


@lru_cache(maxsize=32_768)
def _unstemmed_token_forms(raw: str) -> frozenset[str]:
    """Return lowercase exact and camelCase/snake_case split parts without stemming."""
    low = raw.lower()
    forms = {low}
    if not raw.islower() or "_" in raw:
        for part in _split_identifier(raw):
            forms.add(part)
    return frozenset(forms)


def _unstemmed_text_tokens(text: str) -> set[str]:
    return set().union(*map(_unstemmed_token_forms, set(_QUERY_TERMS.findall(text))))


def _extract_proper_labels(query: str, root: Path, concept_labels: list[str], doc_freq: Counter[int]) -> tuple[set[str], int]:
    """Extract mid-sentence capitalized proper nouns (excluding start words & repo name)."""
    repo_toks = _repo_name_tokens(root)
    proper_labels: set[str] = set()
    dotted_missing = 0
    stripped = query.strip()
    for match in _MID_SENTENCE_PROPER_RE.finditer(stripped):
        tok = match.group(1)
        if tok in _VERBS_AFTER_START or tok.lower() in _STOP_WORDS or tok.lower() in _MULTILINGUAL_FILLER:
            continue
        if _ENABLE_DW72_DOTTED_PROPER and "." in tok:
            head, _tail = tok.split(".", 1)
            head_low = head.lower()
            if len(head_low) >= 3 and head_low not in repo_toks:
                idx_head = concept_labels.index(head_low) if head_low in concept_labels else -1
                if idx_head >= 0 and doc_freq[idx_head] == 0:
                    dotted_missing += 1
                    proper_labels.add(head_low)
            continue
        low = tok.lower()
        if low in repo_toks:
            continue
        proper_labels.add(low)
    return proper_labels, dotted_missing


def _insufficient_specificity(
    query: str,
    root: Path,
    concept_groups: list[frozenset[str]],
    concept_labels: list[str],
    doc_freq: Counter[int],
    all_chunks_lower_cache: str | None = None,
    *,
    has_exact_name: bool = False,
    exact_proper_present: set[str] | None = None,
) -> bool:
    """Reject queries whose distinctive proper nouns / rare terms have zero repo support.

    Uses purely generic structural signals (mid-sentence capitalization + zero corpus
    frequency + generic-word ratio) — zero hardcoded technology or framework names.
    """
    if not _ENABLE_SUFFICIENCY_GUARD or not concept_groups:
        return False
    repo_toks = _repo_name_tokens(root)
    # Identify mid-sentence capitalized proper nouns (excluding start words & repo name).
    proper_labels, dotted_missing = _extract_proper_labels(query, root, concept_labels, doc_freq)

    def _proper_absent(idx: int, lbl: str) -> bool:
        if exact_proper_present is not None:
            return lbl not in exact_proper_present
        return doc_freq[idx] == 0

    missing_proper = [
        lbl for idx, lbl in enumerate(concept_labels)
        if lbl in proper_labels and _proper_absent(idx, lbl)
    ]
    matched_non_generic = [
        lbl for idx, lbl in enumerate(concept_labels)
        if doc_freq[idx] > 0 and lbl not in _GENERIC_COVERAGE_TERMS and lbl not in _MULTILINGUAL_FILLER and lbl not in repo_toks
    ]
    missing_non_generic = [
        lbl for idx, lbl in enumerate(concept_labels)
        if doc_freq[idx] == 0 and lbl not in _GENERIC_COVERAGE_TERMS and lbl not in _MULTILINGUAL_FILLER and lbl not in repo_toks
    ]
    if len(missing_proper) >= 2:
        return True
    if _ENABLE_DW72_DOTTED_PROPER and dotted_missing >= 1 and len(matched_non_generic) <= 1:
        return True
    # When the query names an exact repository symbol, a single missing capitalized
    # token may legitimately be a language value, protocol, or format (e.g. NaN, JSON).
    # Keep rejecting 2+ absent proper nouns and dotted absent references above.
    if has_exact_name:
        return False
    if len(missing_proper) == 1 and len(matched_non_generic) <= 1:
        return True
    if len(missing_proper) == 1 and len(missing_non_generic) >= 2 and len(matched_non_generic) <= 2:
        return True
    return False


def _min_lexical_matches(raw_term_count: int) -> int:
    """Require strict-majority concept coverage (>50%) for grounded lexical QA."""
    if raw_term_count <= 1:
        return 1
    if raw_term_count <= 3:
        return min(2, raw_term_count)
    return max(3, (raw_term_count + 2) // 2)


def _is_answerable(
    leading: list[tuple[int, float, float]],
    best_file_coverage: float,
) -> bool:
    """Decide once per query whether the repository plausibly covers the question.

    ``leading`` holds ``(informative matches, IDF-weighted coverage, IDF-weighted coverage
    by the symbol or file name alone)`` for the top-ranked hits. Ranking and abstention are
    separate decisions: natural questions routinely use words the implementation does not,
    so filtering every chunk by a word majority hides correct code. An unrelated question
    instead leaves *all* leading hits (and their files) covering little of the query's rare,
    informative vocabulary.
    """
    return best_file_coverage >= _ANSWERABLE_FILE_COVERAGE or any(
        (matched >= 2 and coverage >= _ANSWERABLE_CHUNK_COVERAGE)
        or (matched >= 3 and coverage >= _ANSWERABLE_MULTI_CONCEPT_COVERAGE)
        or named_coverage >= _ANSWERABLE_NAMED_COVERAGE
        for matched, coverage, named_coverage in leading
    )


def _matching_lines(chunk: Chunk, concept_groups: list[frozenset[str]], limit: int = 8) -> list[int]:
    """Identify exact original line numbers inside a chunk containing matched concepts."""
    if not concept_groups:
        return []
    hits: list[int] = []
    for offset, line in enumerate(chunk.text.splitlines()):
        line_tokens = _text_token_set(line)
        if any(group & line_tokens for group in concept_groups):
            hits.append(chunk.start_line + offset)
            if len(hits) >= limit:
                break
    return hits


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    """An actual indexed code span and its component and fused rankings."""

    chunk: Chunk
    rank: int
    score: float
    lexical_rank: int | None
    lexical_score: float | None
    semantic_rank: int | None
    semantic_score: float | None
    confidence: MatchConfidence | None = None
    matched_terms: tuple[str, ...] = ()
    matched_symbols: tuple[str, ...] = ()
    matched_lines: tuple[int, ...] = ()
    match_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe hit including source path, lines, and evidence metadata."""
        payload: dict[str, Any] = {
            "chunk": self.chunk.to_dict(),
            "rank": self.rank,
            "score": self.score,
            "lexical_rank": self.lexical_rank,
            "lexical_score": self.lexical_score,
            "semantic_rank": self.semantic_rank,
            "semantic_score": self.semantic_score,
        }
        if self.confidence is not None:
            payload["confidence"] = self.confidence
        if self.matched_terms:
            payload["matched_terms"] = list(self.matched_terms)
        if self.matched_symbols:
            payload["matched_symbols"] = list(self.matched_symbols)
        if self.matched_lines:
            payload["matched_lines"] = list(self.matched_lines)
        if self.match_reasons:
            payload["match_reasons"] = list(self.match_reasons)
        return payload


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    """Ranked hits and explicit stale-index information."""

    query: str
    mode: RetrievalMode
    hits: tuple[RetrievalHit, ...]
    stale_files: tuple[str, ...]
    configuration_stale: bool
    missing_embeddings: int

    def to_dict(self) -> dict[str, Any]:
        """Return only JSON-native values."""
        return {"query": self.query, "mode": self.mode,
                "hits": [hit.to_dict() for hit in self.hits],
                "stale_files": list(self.stale_files),
                "configuration_stale": self.configuration_stale,
                "missing_embeddings": self.missing_embeddings}


def _fts_query(query: str, *, terms: tuple[str, ...] | None = None) -> str:
    """Turn user text into literal FTS terms, never into FTS syntax."""
    selected = terms if terms is not None else tuple(_QUERY_TERMS.findall(query)[:32])
    return " OR ".join(f'"{term}"' for term in selected[:32])


def _cosine(left: list[float], right: tuple[float, ...]) -> float:
    if (not left or len(left) != len(right)
            or not all(isfinite(value) for value in (*left, *right))):
        raise ValueError("Embedding vectors must be finite and have matching dimensions")
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        raise ValueError("Embedding vectors must have nonzero magnitude")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _fresh_paths(root: Path, files: tuple[FileMetadata, ...]) -> tuple[set[str], set[str]]:
    """Compare current source bytes with the indexed hashes without following escapes."""
    memo = _FRESH_MEMO.get()
    memo_key = (str(root), len(files), files[0].content_hash if files else "", files[-1].content_hash if files else "")
    if memo is not None and memo_key in memo:
        v, s = memo[memo_key]
        return set(v), set(s)
    valid: set[str] = set()
    stale: set[str] = set()
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return valid, {file.path for file in files}
    # A regular file resolves to itself exactly when its directory does, so each directory
    # needs resolving only once per check.
    directory_is_real: dict[Path, bool] = {}
    for file in files:
        path = resolved_root / file.path
        try:
            parent = path.parent
            if parent not in directory_is_real:
                directory_is_real[parent] = parent.resolve(strict=True) == parent
            if (not directory_is_real[parent] or ".." in path.parts
                    or S_ISLNK(path.lstat().st_mode)):
                stale.add(file.path)
                continue
            current_hash = sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError, RuntimeError):
            stale.add(file.path)
            continue
        if current_hash == file.content_hash:
            valid.add(file.path)
        else:
            stale.add(file.path)
    if memo is not None:
        memo[memo_key] = (set(valid), set(stale))
    return valid, stale


def _classify_confidence(
    coverage: float,
    matched_concepts: int,
    total_concepts: int,
    name_hits: int,
    path_hits: int,
    exact_hits: int,
    idf_coverage: float,
) -> MatchConfidence:
    """Calibrate lexical match confidence to avoid false Best Match promotions."""
    if total_concepts == 0 or matched_concepts == 0:
        return "weak"
    if total_concepts == 1:
        return "strong" if (name_hits > 0 or path_hits > 0 or exact_hits > 0) else "moderate"
    if (
        (coverage >= 0.65 and idf_coverage >= 0.60)
        or (matched_concepts >= 2 and (name_hits >= 1 or path_hits >= 1) and idf_coverage >= 0.50)
        or (exact_hits >= 1 and idf_coverage >= 0.65)
    ):
        return "strong"
    if coverage >= 0.40 or (matched_concepts >= 2 and idf_coverage >= 0.35):
        return "moderate"
    return "weak"


_EXPORTED_DECL_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?(?:const|let|var|async\s+function|function\*?|abstract\s+class|class|type|interface|enum)\s+|module\.exports\.)([A-Za-z_][A-Za-z0-9_]*)\b"
)
_COMMENT_LINE_PREFIX = re.compile(r"^\s*(?://|/\*|\*)")


def _is_test_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    if any(sub in low for sub in _TEST_PATH_SUBSTRINGS):
        return True
    return any(low.startswith(f"{d}/") or f"/{d}/" in low for d in _TEST_PATH_DIRS)


def _exact_exported_declaration_line(chunk: Chunk, ident_lower: str) -> int | None:
    """Return the original source line of an exported declaration matching ``ident_lower``."""
    for offset, line in enumerate(chunk.text.splitlines()):
        if _COMMENT_LINE_PREFIX.match(line):
            continue
        match = _EXPORTED_DECL_RE.match(line)
        if match and match.group(1).lower() == ident_lower:
            return chunk.start_line + offset
    return None


def _is_type_only_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    base = low.rsplit("/", 1)[-1]
    return low.endswith(_TYPE_ONLY_EXTENSIONS) or base in _TYPE_ONLY_BASENAMES


def _is_type_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    return _is_type_only_path(low) or any(low.startswith(f"{d}/") or f"/{d}/" in low for d in _TYPE_PATH_DIRS)


def _is_http_route_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    base = low.rsplit("/", 1)[-1]
    if base in _HTTP_ROUTE_BASENAMES:
        return True
    return any(low.startswith(f"{d}/") or f"/{d}/" in low for d in _HTTP_ROUTE_DIRS)


def _is_non_prod_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    if ".min." in low.rsplit("/", 1)[-1]:
        return True
    return any(low.startswith(f"{d}/") or f"/{d}/" in low for d in _NON_PROD_DIRS)


def _is_core_lib_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    return any(low.startswith(f"{d}/") or f"/{d}/" in low for d in _CORE_LIB_DIRS)


def _has_test_intent(query: str, query_words: set[str]) -> bool:
    if query_words & _TEST_INTENT_WORDS:
        return True
    if "test" not in query_words:
        return False
    # Ignore the verb form ("does the function test whether...") while honoring
    # noun/test-suite intent ("where is the authCheck test?").
    return not _TEST_VERB_RE.search(query)


def _file_role_multiplier(path: str, query_words: set[str], *, wants_test: bool | None = None) -> float:
    """Apply intent-aware weighting to test/seed/script/type, HTTP routes, and UI files."""
    low = path.replace("\\", "/").lower()
    if wants_test is None:
        wants_test = bool(query_words & _TEST_INTENT_WORDS)
    wants_script = bool(query_words & _SCRIPT_INTENT_WORDS)
    wants_type = bool(query_words & _TYPE_INTENT_WORDS)
    wants_ui = bool(query_words & _UI_INTENT_WORDS)
    wants_route = bool(query_words & _ROUTE_INTENT_WORDS)
    is_test = _is_test_path(path)
    if wants_test:
        if is_test:
            return _ROLE_MULTS["test_requested"]
        return _ROLE_MULTS["non_test_when_test_requested"]
    if is_test:
        return _ROLE_MULTS["test_unrequested"]
    is_type_only = _is_type_only_path(path)
    is_type = _is_type_path(path)
    if wants_type:
        if is_type:
            return _ROLE_MULTS["type_requested"]
        return _ROLE_MULTS["non_type_when_type_requested"]
    if is_type_only:
        return _ROLE_MULTS["type_unrequested"]
    if _is_non_prod_path(path) and not (query_words & _NON_PROD_INTENT_WORDS):
        return _ROLE_MULTS["non_prod_unrequested"]
    is_cli = low.startswith("bin/") or "/bin/" in low
    is_script = is_cli or low.startswith("scripts/") or "/seed-" in low or low.startswith("seed-")
    if is_script:
        if wants_script:
            return _ROLE_MULTS["cli_requested"] if is_cli else 1.0
        return _ROLE_MULTS["script_unrequested"]
    # Separate HTTP route/endpoint wrappers from core shared library modules unless route intent is explicit.
    if _is_http_route_path(path):
        return _ROLE_MULTS["http_route_requested"] if wants_route else _ROLE_MULTS["http_route_broad"]
    # Prefer core logic modules over UI wrapper components unless the query asks for UI.
    if not wants_ui and _is_core_lib_path(path):
        return _ROLE_MULTS["core_lib"]
    return 1.0


def _prefer_methods_over_parent_classes(
    ranked: list[tuple[str, float]],
    chunks: dict[str, Chunk],
    hit_meta: dict[str, dict[str, Any]],
    query_words: set[str],
) -> list[tuple[str, float]]:
    """Promote a focused method ahead of its enclosing class slice when competitive."""
    if not ranked or (query_words & _CLASS_INTENT_WORDS):
        return ranked
    score_by_id = dict(ranked)
    order = [cid for cid, _ in ranked]
    moved: set[str] = set()
    pos = 0
    while pos < len(order):
        cid = order[pos]
        parent = chunks[cid]
        if parent.kind == "class":
            p_score = score_by_id[cid]
            p_concepts = len(hit_meta.get(cid, {}).get("matched_terms", ()))
            best_child_pos: int | None = None
            best_child_key: tuple[int, float] = (-1, -1.0)
            for j in range(pos + 1, min(len(order), pos + 16)):
                child_id = order[j]
                if child_id in moved:
                    continue
                child = chunks[child_id]
                if child.path != parent.path or child.kind != "method":
                    continue
                # Method must start inside or overlap substantially with the class slice.
                overlap_start = max(parent.start_line, child.start_line)
                overlap_end = min(parent.end_line, child.end_line)
                if overlap_end < overlap_start:
                    continue
                c_score = score_by_id[child_id]
                c_concepts = len(hit_meta.get(child_id, {}).get("matched_terms", ()))
                if c_score >= p_score * 0.70 and c_concepts >= max(1, p_concepts - 1):
                    key = (c_concepts, c_score)
                    if key > best_child_key:
                        best_child_key = key
                        best_child_pos = j
            if best_child_pos is not None:
                child_id = order.pop(best_child_pos)
                order.insert(pos, child_id)
                moved.add(child_id)
                pos += 1
        pos += 1
    return [(cid, score_by_id[cid]) for cid in order]


def retrieve(index: SQLiteIndex, query: str, *, mode: RetrievalMode = "hybrid",
             provider: EmbeddingProvider | None = None, limit: int = 10,
             rrf_k: int = 60, filter_stop_words: bool = False,
             require_coverage: bool = False, ignore_filler: bool = True) -> RetrievalReport:
    """Search stored chunks; never re-index or embed repository source.

    Semantic modes encode only the query with the explicitly supplied provider.
    Stale or missing source files are excluded from results and reported.
    """
    if not query.strip() or len(query) > 4096:
        raise ValueError("Query must be nonempty and at most 4096 characters")
    if mode not in ("lexical", "semantic", "hybrid"):
        raise ValueError("Unsupported retrieval mode")
    if limit < 1 or rrf_k < 1:
        raise ValueError("Result limit and RRF constant must be positive")
    if mode != "lexical" and provider is None:
        raise ValueError("Semantic retrieval requires an embedding provider")
    if provider is not None and (provider.identity.model, provider.identity.revision) != (
            index.metadata.embedding_model, index.metadata.embedding_revision):
        raise ValueError("Provider identity does not match the index")

    hit_meta: dict[str, dict[str, Any]] = {}
    concept_groups: list[frozenset[str]] = []
    with index.snapshot():
        if index.needs_rebuild:
            return RetrievalReport(query, mode, (), (), True, 0)
        root = Path(index.metadata.repository_root)
        files = index.list_files()
        valid_paths, stale = _fresh_paths(root, files)
        chunks = {chunk.id: chunk for chunk in index.list_chunks() if chunk.path in valid_paths}
        lexical: list[tuple[str, float]] = []
        if mode in ("lexical", "hybrid"):
            terms = extract_query_terms(query) if (filter_stop_words or mode == "lexical") else None
            match = _fts_query(query, terms=terms)
            fts_scores: dict[str, float] = {}
            fts_recall_scores: dict[str, float] = {}
            if match:
                if mode == "lexical" and filter_stop_words and hasattr(index, "lexical_matches_with_body_scores"):
                    for chunk_id, body_score, recall_score in index.lexical_matches_with_body_scores(match):
                        if chunk_id in chunks:
                            fts_scores[chunk_id] = body_score
                            fts_recall_scores[chunk_id] = recall_score
                else:
                    fts_scores = {
                        chunk_id: score for chunk_id, score in index.lexical_matches(match)
                        if chunk_id in chunks
                    }
                    fts_recall_scores = fts_scores
            if mode == "lexical" and filter_stop_words:
                concept_groups, concept_labels = _concept_groups(query)
                if ignore_filler:
                    concept_groups, concept_labels = _without_filler(concept_groups, concept_labels)
                if concept_groups:
                    query_words = {tok.lower() for tok in _QUERY_TERMS.findall(query)}
                    # Candidate selection: top weighted FTS5 recall matches plus path/symbol matches.
                    # Scoring uses body-only BM25 (fts_scores) so path/symbol bonuses are never double-counted.
                    concept_union = set().union(*concept_groups)
                    cand_cap = min(400, max(180, len(chunks) // 10)) if _ENABLE_DW72_MONOREPO else 180
                    candidate_ids: set[str] = {
                        cid for cid, _ in sorted(fts_recall_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:cand_cap]
                    }
                    # Cheap lowercase substring pre-filter avoids tokenizing thousands of unrelated chunks.
                    for cid, chunk in chunks.items():
                        if cid in candidate_ids:
                            continue
                        hay = f"{chunk.path} {chunk.name or ''}".lower()
                        if any(tok in hay for tok in concept_union):
                            path_tokens = _text_token_set(chunk.path)
                            name_tokens = _text_token_set(chunk.name) if chunk.name else set()
                            if (path_tokens | name_tokens) & concept_union:
                                candidate_ids.add(cid)

                    # Compute lightweight IDF over candidate documents (fast & accurate for natural queries).
                    doc_freq: Counter[int] = Counter()
                    cand_body_toks: dict[str, set[str]] = {}
                    cand_name_toks: dict[str, set[str]] = {}
                    cand_path_toks: dict[str, set[str]] = {}
                    cand_text_toks: dict[str, set[str]] = {}
                    for cid in candidate_ids:
                        chunk = chunks[cid]
                        n_toks = _text_token_set(chunk.name) if chunk.name else set()
                        p_toks = _text_token_set(chunk.path)
                        b_toks = _text_token_set(chunk.text[:4500])
                        all_toks = n_toks | p_toks | b_toks
                        cand_name_toks[cid] = n_toks
                        cand_path_toks[cid] = p_toks
                        cand_text_toks[cid] = b_toks
                        cand_body_toks[cid] = all_toks
                        for idx, group in enumerate(concept_groups):
                            if group & all_toks:
                                doc_freq[idx] += 1
                    total_docs = max(len(chunks), len(candidate_ids), 1)
                    # Unseen terms get high IDF so unrelated concepts (e.g. "ffmpeg", "graphql")
                    # prevent weak partial matches from looking strong!
                    concept_idf = [
                        log((1.0 + total_docs) / (1.0 + doc_freq[idx])) + 1.0
                        for idx in range(len(concept_groups))
                    ]
                    if ignore_filler and any(doc_freq.values()):
                        concept_idf = [0.0 if not doc_freq[idx] and concept_labels[idx] in _KEEPING_VERBS else value
                                       for idx, value in enumerate(concept_idf)]
                    total_idf = sum(concept_idf) or 1.0
                    # A term found in most chunks (syntax such as "export", or the project's own
                    # name) cannot show that the repository covers the question.
                    informative = {idx for idx in range(len(concept_groups))
                                   if 2 * doc_freq[idx] < total_docs}

                    # Exact compound identifiers in query (camelCase/snake_case).
                    exact_idents = [
                        tok.lower() for tok in _QUERY_TERMS.findall(query)
                        if ("_" in tok or any(ch.isupper() for ch in tok[1:])) and len(tok) >= 4
                    ]
                    stripped_query = query.strip()
                    raw_single_ident = (
                        stripped_query.lower()
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stripped_query)
                        else None
                    )
                    # Track which files have substantial declarations so standalone/CLI module chunks
                    # are not penalized as redundant whole-file wrappers.
                    decl_lines_by_path: dict[str, set[int]] = {}
                    for chunk in chunks.values():
                        if chunk.kind != "module":
                            decl_lines_by_path.setdefault(chunk.path, set()).update(
                                range(chunk.start_line, chunk.end_line + 1)
                            )
                    ranked: list[tuple[str, float]] = []
                    coverage_by_id: dict[str, tuple[int, float, float]] = {}
                    has_exact_name = False
                    most_matched = 0
                    for cid in candidate_ids:
                        chunk = chunks[cid]
                        all_toks = cand_body_toks[cid]
                        n_toks = cand_name_toks[cid]
                        p_toks = cand_path_toks[cid]
                        matched_idxs = [idx for idx, g in enumerate(concept_groups) if g & all_toks]
                        matched_concepts = len(matched_idxs)
                        # Never discard a chunk whose exact AST symbol name was explicitly named
                        # in the query (e.g. "What breaks if computeSalesTax changes its signature?").
                        exact_name_hit = any(
                            chunk.name is not None and chunk.name.lower() == ident
                            for ident in exact_idents
                        )
                        if not matched_concepts and not exact_name_hit:
                            continue
                        # Living in a file whose path matches says nothing about a declaration
                        # that itself shares no concept with the question.
                        if (require_coverage and chunk.kind != "module" and not exact_name_hit
                                and not any(concept_groups[idx] & (n_toks | cand_text_toks[cid])
                                            for idx in matched_idxs)):
                            continue
                        has_exact_name = has_exact_name or exact_name_hit
                        most_matched = max(most_matched, matched_concepts)
                        name_hits = sum(1 for idx in matched_idxs if concept_groups[idx] & n_toks)
                        path_hits = sum(1 for idx in matched_idxs if concept_groups[idx] & p_toks)
                        # Bonus when the file's basename itself matches a query concept (e.g. layout.ts, wishlist.ts).
                        stem_toks = _text_token_set(chunk.path.rsplit("/", 1)[-1].rsplit(".", 1)[0])
                        stem_hits = sum(1 for idx in matched_idxs if concept_groups[idx] & stem_toks)
                        text_lower = chunk.text[:4500].lower()
                        exact_hits = sum(
                            1 for ident in exact_idents
                            if ident in (chunk.name or "").lower() or ident in text_lower
                        )
                        exact_symbol_def = (
                            raw_single_ident is not None
                            and chunk.name is not None
                            and chunk.name.lower() == raw_single_ident
                        )
                        exact_decl_line = (
                            _exact_exported_declaration_line(chunk, raw_single_ident)
                            if (raw_single_ident is not None and not exact_symbol_def)
                            else None
                        )
                        exact_export_decl = exact_decl_line is not None
                        is_exact_def = exact_symbol_def or exact_export_decl
                        matched_idf = sum(concept_idf[idx] for idx in matched_idxs)
                        idf_coverage = matched_idf / total_idf
                        coverage = matched_concepts / len(concept_groups)
                        bm25_val = min(12.0, max(0.0, fts_scores.get(cid, 0.0)))
                        kind_mult = _KIND_BONUS.get(chunk.kind, 1.0)
                        if chunk.kind == "module":
                            covered_lines = decl_lines_by_path.get(chunk.path)
                            total_span = max(1, chunk.end_line - chunk.start_line + 1)
                            decl_ratio = (len(covered_lines) / total_span) if covered_lines else 0.0
                            if exact_export_decl:
                                kind_mult = 1.24
                            elif not covered_lines or decl_ratio < 0.45:
                                # Primary module / CLI entrypoint: keep competitive with functions.
                                kind_mult = 1.15
                            elif len(chunk.text) > 1500:
                                kind_mult *= 0.72
                        elif chunk.kind == "class" and len(chunk.text) > 1500:
                            kind_mult *= 0.86
                        elif len(chunk.text) > 4800:
                            kind_mult *= 0.85
                        wants_test = _has_test_intent(query, query_words)
                        role_mult = _file_role_multiplier(chunk.path, query_words, wants_test=wants_test)
                        # Strongly prefer production definitions over test-file shadows
                        # unless the user explicitly asked for tests.
                        if is_exact_def and _is_test_path(chunk.path) and not wants_test:
                            role_mult = min(role_mult, 0.25)
                        # Prefer canonical TS implementation over duplicate JS shim when names match,
                        # without boosting declaration/type-only files.
                        ext_mult = (
                            1.05
                            if chunk.path.endswith((".ts", ".tsx")) and not _is_type_only_path(chunk.path)
                            else 1.0
                        )
                        # Scale name/path bonuses by coverage so matching 1 generic concept in a
                        # filename cannot overwhelm multi-concept matches in the implementation body.
                        boost_scale = 0.35 + 0.65 * coverage
                        def_bonus = 9.0 if exact_symbol_def else (8.5 if exact_export_decl else 0.0)
                        # Tiny tie-breaker when the chunk's symbol name literally matches a raw
                        # query word (including stop words like "code" in "_Renderer.code()"),
                        # without affecting concept coverage or confidence thresholds.
                        raw_name_tiebreak = 0.15 if (
                            chunk.name and chunk.name.lower() in query_words and len(chunk.name) >= 3
                        ) else 0.0
                        combined = (
                            (
                                0.45 * bm25_val
                                + 5.5 * idf_coverage
                                + 3.4 * coverage
                                + (2.4 * name_hits + 1.5 * path_hits + 1.5 * stem_hits) * boost_scale
                                + 2.4 * exact_hits
                                + def_bonus
                                + 0.55 * matched_concepts
                                + raw_name_tiebreak
                            )
                            * kind_mult
                            * role_mult
                            * ext_mult
                        )
                        if combined <= 0:
                            continue
                        matched_terms = tuple(concept_labels[idx] for idx in matched_idxs)
                        matched_symbols = (
                            (chunk.name,) if (chunk.name and (name_hits > 0 or exact_symbol_def))
                            else ((stripped_query,) if exact_export_decl else ())
                        )
                        reasons: list[str] = []
                        if is_exact_def:
                            reasons.append("Exact symbol definition")
                        elif exact_hits > 0:
                            reasons.append("Exact identifier match")
                        if matched_symbols:
                            reasons.append(f"Symbol match: {matched_symbols[0]}")
                        if path_hits > 0:
                            reasons.append(f"Path matches query terms ({chunk.path})")
                        if matched_terms:
                            reasons.append(
                                f"Covers {matched_concepts}/{len(concept_groups)} query concepts"
                            )
                        confidence = "strong" if is_exact_def else _classify_confidence(
                            coverage, matched_concepts, len(concept_groups),
                            name_hits, path_hits, exact_hits, idf_coverage,
                        )
                        hit_meta[cid] = {
                            "confidence": confidence,
                            "matched_terms": matched_terms,
                            "matched_symbols": matched_symbols,
                            "match_reasons": tuple(reasons),
                            "decl_line": exact_decl_line,
                        }
                        ranked.append((cid, combined))
                        named_idf = sum(concept_idf[idx] for idx in matched_idxs
                                        if concept_groups[idx] & (n_toks | stem_toks))
                        coverage_by_id[cid] = (
                            len(informative.intersection(matched_idxs)), idf_coverage, named_idf / total_idf)
                    ranked.sort(key=lambda item: (-item[1], item[0]))
                    # Check missing corpus-wide occurrences using whole-token matching
                    # (never raw substring containment!) for proper-noun / specificity guard
                    # and contextual multilingual/discourse filtering (never drops real identifiers!).
                    corpus_doc_freq: Counter[int] = Counter(doc_freq)
                    if require_coverage and (
                        _ENABLE_SUFFICIENCY_GUARD or _ENABLE_DW75_MULTILINGUAL or _ENABLE_DW75_DISCOURSE
                    ):
                        missing_idxs = [idx for idx in range(len(concept_groups)) if corpus_doc_freq[idx] == 0]
                        if missing_idxs:
                            for cid, ch in chunks.items():
                                if cid in candidate_ids:
                                    continue
                                hay_toks = _text_token_set(f"{ch.path} {ch.name or ''} {ch.text[:2500]}")
                                for idx in list(missing_idxs):
                                    if concept_groups[idx] & hay_toks:
                                        corpus_doc_freq[idx] += 1
                                        missing_idxs.remove(idx)
                                if not missing_idxs:
                                    break
                    # For mid-sentence capitalized proper nouns / technology names, verify
                    # unstemmed whole-token presence (preserving camelCase, snake_case, dotted
                    # identifiers, and hyphenated package names) so e.g. "Redis"->"redi" never
                    # falsely matches "redirect" or "renderedEditor".
                    exact_proper_present: set[str] | None = None
                    if require_coverage and ranked and _ENABLE_SUFFICIENCY_GUARD:
                        proper_lbls, _ = _extract_proper_labels(query, root, concept_labels, corpus_doc_freq)
                        if proper_lbls:
                            remaining_proper = set(proper_lbls)
                            found_proper: set[str] = set()
                            for ch in chunks.values():
                                raw_toks = _unstemmed_text_tokens(f"{ch.path} {ch.name or ''} {ch.text[:2500]}")
                                hit = remaining_proper & raw_toks
                                if hit:
                                    found_proper |= hit
                                    remaining_proper -= hit
                                    if not remaining_proper:
                                        break
                            exact_proper_present = found_proper
                    # Never let a valid symbol name bypass absent proper-noun / technology
                    # checks (e.g. "How does addCartItem publish Kafka events to Stripe?").
                    if (require_coverage and ranked
                            and _insufficient_specificity(
                                query, root, concept_groups, concept_labels, corpus_doc_freq,
                                has_exact_name=has_exact_name,
                                exact_proper_present=exact_proper_present,
                            )):
                        ranked = []
                    # Contextual denominator adjustment: drop Romanized Hinglish grammar words
                    # and discourse framing words ONLY when they have zero corpus occurrences and
                    # were not explicitly quoted or written as compound identifiers.
                    quoted_lows = {
                        tok.lower()
                        for m in _QUOTED_TERM_RE.findall(query)
                        for tok in _QUERY_TERMS.findall(m)
                    }
                    active_idxs: set[int] = set(range(len(concept_groups)))
                    if require_coverage and (_ENABLE_DW75_MULTILINGUAL or _ENABLE_DW75_DISCOURSE or _ENABLE_DW751_NL_FRAMING):
                        for idx, lbl in enumerate(concept_labels):
                            if corpus_doc_freq[idx] > 0 or lbl in quoted_lows:
                                continue
                            if _ENABLE_DW75_MULTILINGUAL and lbl in _MULTILINGUAL_FILLER:
                                active_idxs.discard(idx)
                            elif _ENABLE_DW75_DISCOURSE and lbl in _DISCOURSE_WORDS:
                                active_idxs.discard(idx)
                            elif _ENABLE_DW751_NL_FRAMING and lbl in _NL_FRAMING_WORDS:
                                active_idxs.discard(idx)
                        if not active_idxs:
                            active_idxs = set(range(len(concept_groups)))
                    active_total_idf = sum(concept_idf[idx] for idx in active_idxs) or total_idf
                    if require_coverage and ranked and _ENABLE_DW751_NL_FRAMING:
                        # Never silently drop an explicitly quoted absent term/symbol.
                        if any(corpus_doc_freq[idx] == 0 and concept_labels[idx] in quoted_lows for idx in active_idxs):
                            ranked = []
                    effective_most = (
                        max(
                            (
                                sum(1 for idx in active_idxs if concept_groups[idx] & cand_body_toks[cid])
                                for cid, _ in ranked
                            ),
                            default=most_matched,
                        )
                        if len(active_idxs) < len(concept_groups)
                        else most_matched
                    )
                    has_majority = has_exact_name or effective_most >= _min_lexical_matches(len(active_idxs))
                    if require_coverage and ranked and not has_majority:
                        leading = [cid for cid, _ in ranked[:_ANSWERABLE_TOP_HITS]]
                        if len(active_idxs) < len(concept_groups):
                            file_concepts: dict[str, set[int]] = {chunks[cid].path: set() for cid in leading}
                            for cid in candidate_ids:
                                covered = file_concepts.get(chunks[cid].path)
                                if covered is not None:
                                    covered.update(idx for idx in active_idxs
                                                   if concept_groups[idx] & cand_body_toks[cid])
                            best_file = max(sum(concept_idf[idx] for idx in covered) / active_total_idf
                                            for covered in file_concepts.values())
                            active_cov = [
                                (
                                    len((informative & active_idxs).intersection(
                                        idx for idx in active_idxs if concept_groups[idx] & cand_body_toks[cid]
                                    )),
                                    (sum(concept_idf[idx] for idx in active_idxs if concept_groups[idx] & cand_body_toks[cid]) / active_total_idf),
                                    (sum(concept_idf[idx] for idx in active_idxs if concept_groups[idx] & (cand_name_toks[cid] | _text_token_set(chunks[cid].path.rsplit("/", 1)[-1].rsplit(".", 1)[0]))) / active_total_idf),
                                )
                                for cid in leading
                            ]
                            if not _is_answerable(active_cov, best_file):
                                ranked = []
                        else:
                            file_concepts = {chunks[cid].path: set() for cid in leading}
                            for cid in candidate_ids:
                                covered = file_concepts.get(chunks[cid].path)
                                if covered is not None:
                                    covered.update(idx for idx, group in enumerate(concept_groups)
                                                   if group & cand_body_toks[cid])
                            best_file = max(sum(concept_idf[idx] for idx in covered) / total_idf
                                            for covered in file_concepts.values())
                            if not _is_answerable([coverage_by_id[cid] for cid in leading], best_file):
                                ranked = []
                    # DW-7.5.1 bounded pre-coverage 1-hop graph fallback (experimental, default OFF):
                    # When initial lexical coverage rejects ONLY because concepts are split across a
                    # verified caller/callee pair (e.g. a 6-line route delegating to a service), check
                    # combined 1-hop file coverage through the EXACT SAME sufficiency gate.
                    # Never runs if _insufficient_specificity() rejected absent technologies/proper nouns.
                    if (
                        _ENABLE_DW751_PRE_COV_GRAPH
                        and require_coverage
                        and not ranked
                        and candidate_ids
                        and not (
                            not has_exact_name
                            and _insufficient_specificity(query, root, concept_groups, concept_labels, corpus_doc_freq)
                        )
                    ):
                        # Require at least 2 distinct active concepts matched in the repo overall.
                        matched_corpus = sum(1 for idx in active_idxs if corpus_doc_freq[idx] > 0)
                        if matched_corpus >= 2 and hasattr(index, "list_all_imports"):
                            pre_ranked = sorted(
                                (
                                    (
                                        cid,
                                        sum(1 for idx in active_idxs if concept_groups[idx] & cand_body_toks[cid]),
                                        fts_scores.get(cid, 0.0),
                                    )
                                    for cid in candidate_ids
                                    if any(concept_groups[idx] & cand_body_toks[cid] for idx in active_idxs)
                                ),
                                key=lambda x: (-x[1], -x[2], x[0]),
                            )
                            if pre_ranked:
                                seed_files = list(dict.fromkeys(chunks[cid].path for cid, _m, _s in pre_ranked[:6]))[:3]
                                imp_adj: dict[str, set[str]] = {}
                                for src, recs in index.list_all_imports().items():
                                    for rec in recs:
                                        tgt = getattr(rec, "target", None)
                                        if src and tgt and src in valid_paths and tgt in valid_paths and src != tgt:
                                            imp_adj.setdefault(src, set()).add(tgt)
                                            imp_adj.setdefault(tgt, set()).add(src)
                                file_active_hits: dict[str, set[int]] = {}
                                for cid in candidate_ids:
                                    fp = chunks[cid].path
                                    file_active_hits.setdefault(fp, set()).update(
                                        idx for idx in active_idxs if concept_groups[idx] & cand_body_toks[cid]
                                    )
                                best_pair_idf = 0.0
                                best_pair_files: set[str] = set()
                                for sf in seed_files:
                                    s_hits = file_active_hits.get(sf, set())
                                    if not s_hits:
                                        continue
                                    for nbr in sorted(imp_adj.get(sf, ()))[:8]:
                                        # Skip high-degree hub files to prevent noise.
                                        if len(imp_adj.get(nbr, ())) > 12:
                                            continue
                                        union_hits = s_hits | file_active_hits.get(nbr, set())
                                        pair_idf = sum(concept_idf[idx] for idx in union_hits) / active_total_idf
                                        if len(union_hits) >= _min_lexical_matches(len(active_idxs)) and pair_idf >= 0.72 and pair_idf > best_pair_idf:
                                            best_pair_idf = pair_idf
                                            best_pair_files = {sf, nbr}
                                if best_pair_files:
                                    ranked = [
                                        (cid, 1.0 + m + 0.1 * max(0.0, s))
                                        for cid, m, s in pre_ranked
                                        if chunks[cid].path in best_pair_files and m > 0
                                    ][:limit]
                    ranked = _prefer_methods_over_parent_classes(ranked, chunks, hit_meta, query_words)
                    lexical = ranked
            elif fts_scores:
                lexical = sorted(fts_scores.items(), key=lambda item: (-item[1], item[0]))
        semantic: list[tuple[str, float]] = []
        missing = 0
        vectors: dict[str, tuple[float, ...]] = {}
        if mode in ("semantic", "hybrid") and chunks:
            loaded = index.get_embeddings_map(
                index.metadata.embedding_model,
                index.metadata.embedding_revision,
            )
            for chunk_id in chunks:
                vector = loaded.get(chunk_id)
                if vector is None:
                    missing += 1
                    continue
                vectors[chunk_id] = vector

    if mode in ("semantic", "hybrid") and chunks:
        if require_coverage and _ENABLE_SUFFICIENCY_GUARD:
            sem_groups, sem_labels = _concept_groups(query)
            if ignore_filler:
                sem_groups, sem_labels = _without_filler(sem_groups, sem_labels)
            if sem_groups:
                sem_df: Counter[int] = Counter()
                need = list(range(len(sem_groups)))
                for ch in chunks.values():
                    hay = f"{ch.path} {ch.name or ''} {ch.text[:2500]}".lower()
                    for idx in list(need):
                        if any(tok in hay for tok in sem_groups[idx]):
                            sem_df[idx] += 1
                            need.remove(idx)
                    if not need:
                        break
                if (not any(sem_df.values())) or _insufficient_specificity(query, root, sem_groups, sem_labels, sem_df):
                    return RetrievalReport(
                        query=query, mode=mode, hits=(), stale_files=tuple(sorted(stale)),
                        configuration_stale=False, missing_embeddings=missing,
                    )
        assert provider is not None
        query_vector = encode_vectors(provider, [query])[0]
        semantic = [(chunk_id, _cosine(query_vector, vector))
                    for chunk_id, vector in vectors.items()]
        semantic.sort(key=lambda item: (-item[1], item[0]))
        fresh_after_inference, newly_stale = _fresh_paths(root, files)
        stale.update(newly_stale)
        valid_paths.intersection_update(fresh_after_inference)
        lexical = [(chunk_id, score) for chunk_id, score in lexical
                   if chunks[chunk_id].path in valid_paths]
        semantic = [(chunk_id, score) for chunk_id, score in semantic
                    if chunks[chunk_id].path in valid_paths]

    lexical_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(lexical, 1)}
    semantic_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(semantic, 1)}
    lexical_scores = dict(lexical)
    semantic_scores = dict(semantic)
    candidates = lexical_ranks.keys() | semantic_ranks.keys()
    fused = sorted(candidates, key=lambda chunk_id: (
        -(sum(1 / (rrf_k + rank) for rank in
               (lexical_ranks.get(chunk_id), semantic_ranks.get(chunk_id)) if rank is not None)),
        chunk_id))
    # Deduplicate overlapping window slices of the same symbol so one huge function
    # cannot flood all top results (keep the highest-ranked slice per symbol).
    if mode == "lexical" and filter_stop_words:
        deduped: list[str] = []
        seen_symbols: set[tuple[str, str | None, str]] = set()
        for chunk_id in fused:
            chunk = chunks[chunk_id]
            key = (chunk.path, chunk.name, chunk.kind)
            if key in seen_symbols:
                continue
            seen_symbols.add(key)
            deduped.append(chunk_id)
            if len(deduped) >= limit:
                break
        selected_ids = deduped
    else:
        selected_ids = fused[:limit]
    hits: list[RetrievalHit] = []
    for rank, chunk_id in enumerate(selected_ids, 1):
        meta = hit_meta.get(chunk_id)
        lines: list[int] = []
        if meta:
            lines = _matching_lines(chunks[chunk_id], concept_groups)
            if meta["decl_line"] is not None:
                lines = [meta["decl_line"], *(ln for ln in lines if ln != meta["decl_line"])][:8]
        reported_lex_rank = rank if (mode == "lexical" and filter_stop_words) else lexical_ranks.get(chunk_id)
        rrf_score = sum(1 / (rrf_k + component_rank) for component_rank in
                        (lexical_ranks.get(chunk_id), semantic_ranks.get(chunk_id))
                        if component_rank is not None)
        hits.append(RetrievalHit(
            chunks[chunk_id], rank, rrf_score,
            reported_lex_rank, lexical_scores.get(chunk_id),
            semantic_ranks.get(chunk_id), semantic_scores.get(chunk_id),
            confidence=meta["confidence"] if meta else None,
            matched_terms=meta["matched_terms"] if meta else (),
            matched_symbols=meta["matched_symbols"] if meta else (),
            matched_lines=tuple(lines),
            match_reasons=meta["match_reasons"] if meta else (),
        ))
    return RetrievalReport(query, mode, tuple(hits), tuple(sorted(stale)), False, missing)
