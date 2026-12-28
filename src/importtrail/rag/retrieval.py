"""Local lexical, semantic, and reciprocal-rank-fused code retrieval."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, log, sqrt
from pathlib import Path
import re
from typing import Any, Literal

from importtrail.ml.embeddings import EmbeddingProvider, encode_vectors
from importtrail.ml.models import Chunk
from importtrail.rag.models import FileMetadata
from importtrail.rag.storage import SQLiteIndex

RetrievalMode = Literal["lexical", "semantic", "hybrid"]
MatchConfidence = Literal["strong", "moderate", "weak"]
_QUERY_TERMS = re.compile(r"\w+", re.UNICODE)
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_STOP_WORDS = frozenset({
    "a", "about", "across", "an", "and", "app", "application", "are", "as", "at",
    "be", "been", "being", "by", "can", "code", "codebase", "could", "did", "do",
    "does", "done", "during", "execute", "executed", "executes", "execution",
    "file", "files", "find", "for", "from", "get", "got", "had", "has", "have",
    "how", "if", "implemented", "in", "into", "is", "it", "its", "make", "makes",
    "me", "mechanism", "module", "modules", "not", "of", "on", "or", "our",
    "overview", "perform", "performed", "performs", "repo", "repository", "should",
    "show", "so", "tell", "that", "the", "these", "this", "those", "to", "up",
    "us", "used", "using", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "work", "works", "would", "you", "your",
})
# Strictly domain-general software-engineering derivational & abbreviation equivalents.
# Expanded inside a single concept group so coverage requirements are never relaxed.
_CONCEPT_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "authentication": ("auth", "authenticate", "authenticated"),
    "authenticate": ("auth", "authentication", "authenticated"),
    "authenticated": ("auth", "authentication", "authenticate"),
    "auth": ("authentication", "authenticate", "authenticated"),
    "authorization": ("auth", "authorize", "authorized", "authz"),
    "authorize": ("authorization", "authorized", "authz"),
    "authz": ("authorization", "authorize"),
    "initialization": ("init", "initialize", "initialized"),
    "initialize": ("init", "initialization", "initialized"),
    "init": ("initialize", "initialization"),
    "configuration": ("config", "configure", "configured"),
    "configure": ("config", "configuration", "configured"),
    "config": ("configuration", "configure"),
    "validation": ("valid", "validate", "validated", "validator"),
    "validate": ("validation", "validated", "validator"),
    "validator": ("validate", "validation"),
    "normalization": ("normalize", "normalized", "normalizer"),
    "normalize": ("normalization", "normalized", "normalizer"),
    "optimization": ("optimize", "optimized", "optimizer"),
    "optimize": ("optimization", "optimized"),
    "serialization": ("serialize", "serialized", "serializer"),
    "serialize": ("serialization", "serialized", "serializer"),
    "deserialization": ("deserialize", "deserialized", "deserializer"),
    "deserialize": ("deserialization", "deserialized", "deserializer"),
    "tokenization": ("tokenize", "tokenized", "tokenizer"),
    "tokenize": ("tokenization", "tokenized", "tokenizer"),
    "routing": ("route", "router", "routes"),
    "router": ("route", "routes", "routing"),
    "route": ("router", "routes", "routing"),
    "caching": ("cache", "cached"),
    "cache": ("caching", "cached"),
    "handling": ("handle", "handler", "handlers"),
    "handler": ("handle", "handling", "handlers"),
    "handle": ("handler", "handling"),
    "parsing": ("parse", "parser", "parsed"),
    "parser": ("parse", "parsing"),
    "parse": ("parser", "parsing"),
    "management": ("manage", "managed", "manager"),
    "managed": ("manage", "management", "manager"),
    "manager": ("manage", "managed", "management"),
    "manage": ("managed", "management", "manager"),
}
_TEST_INTENT_WORDS = frozenset({"tests", "testing", "spec", "specs", "mock", "mocks", "fixture", "fixtures", "assert", "vitest", "pytest", "jest"})
_TEST_VERB_RE = re.compile(r"\b(?:function|method|helper|matcher|to|can|will|should|would|does|did|do)\s+test\b|\btest\s+(?:whether|if|that|against)\b", re.IGNORECASE)
_SCRIPT_INTENT_WORDS = frozenset({
    "script", "scripts", "seed", "seeding", "migration", "migrate",
    "cli", "command", "commands", "argv", "args", "argument", "arguments",
    "flag", "flags", "entrypoint",
})
_CLASS_INTENT_WORDS = frozenset({
    "class", "classes", "constructor", "hierarchy", "extends",
    "implements", "inheritance", "properties", "fields", "overview",
})
_TYPE_INTENT_WORDS = frozenset({
    "type", "types", "typing", "typings", "declaration", "declarations",
    "dts", "interface", "interfaces", "signature", "signatures", "overload",
})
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


def _text_token_set(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in _QUERY_TERMS.findall(text):
        low = raw.lower()
        if low not in tokens:
            tokens.add(low)
            tokens.add(_stem_token(low))
        if not raw.islower() or "_" in raw:
            for part in _split_identifier(raw):
                if part not in tokens:
                    tokens.add(part)
                    tokens.add(_stem_token(part))
    return tokens


def _min_lexical_matches(raw_term_count: int) -> int:
    """Require strict-majority concept coverage (>50%) for grounded lexical QA."""
    if raw_term_count <= 1:
        return 1
    if raw_term_count <= 3:
        return min(2, raw_term_count)
    return max(3, (raw_term_count + 2) // 2)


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
    valid: set[str] = set()
    stale: set[str] = set()
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return valid, {file.path for file in files}
    for file in files:
        path = resolved_root / file.path
        try:
            if path.resolve(strict=True).relative_to(resolved_root) != Path(file.path):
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
    low = path.lower()
    return (
        ".test." in low or ".spec." in low or ".test-d." in low
        or low.startswith(("test/", "tests/", "__tests__/", "test-d/"))
        or "/test/" in low or "/tests/" in low
        or "/__tests__/" in low or "/test-d/" in low
    )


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
    low = path.lower()
    base = low.rsplit("/", 1)[-1]
    return low.endswith((".d.ts", ".d.mts", ".d.cts")) or base in ("types.ts", "types.tsx", "interfaces.ts")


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
    low = path.lower()
    base = low.rsplit("/", 1)[-1]
    if wants_test is None:
        wants_test = bool(query_words & _TEST_INTENT_WORDS)
    wants_script = bool(query_words & _SCRIPT_INTENT_WORDS)
    wants_ui = bool(query_words & {"page", "modal", "button", "dialog", "banner", "header", "footer", "drawer", "panel", "card", "component"})
    wants_route = bool(query_words & {"route", "routes", "endpoint", "endpoints", "controller", "controllers", "middleware", "api", "http", "request", "requests", "response", "webhook"})
    if _is_test_path(path) and not wants_test:
        return 0.60
    if _is_type_only_path(path) and not (query_words & _TYPE_INTENT_WORDS):
        return 0.55
    is_cli = low.startswith("bin/") or "/bin/" in low
    is_script = is_cli or low.startswith("scripts/") or "/seed-" in low or low.startswith("seed-")
    if is_script:
        if wants_script:
            return 1.12 if is_cli else 1.0
        return 0.66
    # Separate HTTP route/endpoint wrappers from core shared library modules unless route intent is explicit.
    is_http_route = (
        base in ("route.ts", "route.tsx", "route.js", "route.jsx", "route.mjs")
        or "/app/api/" in low or low.startswith("app/api/")
        or "/pages/api/" in low or low.startswith("pages/api/")
        or "/controllers/" in low or low.startswith("controllers/")
    )
    if is_http_route:
        return 1.08 if wants_route else 0.80
    # Prefer core logic modules over UI wrapper components unless the query asks for UI.
    if not wants_ui and (
        "/lib/" in low or low.startswith("lib/")
        or "/core/" in low or low.startswith("core/")
        or "/utils/" in low or low.startswith("utils/")
        or "/graph/" in low or "/ml/" in low or "/rag/" in low
    ):
        return 1.16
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
             require_coverage: bool = False) -> RetrievalReport:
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
                if concept_groups:
                    query_words = {tok.lower() for tok in _QUERY_TERMS.findall(query)}
                    min_needed = _min_lexical_matches(len(concept_groups)) if require_coverage else 1

                    # Candidate selection: top weighted FTS5 recall matches plus path/symbol matches.
                    # Scoring uses body-only BM25 (fts_scores) so path/symbol bonuses are never double-counted.
                    concept_union = set().union(*concept_groups)
                    candidate_ids: set[str] = {
                        cid for cid, _ in sorted(fts_recall_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:180]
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
                    for cid in candidate_ids:
                        chunk = chunks[cid]
                        n_toks = _text_token_set(chunk.name) if chunk.name else set()
                        p_toks = _text_token_set(chunk.path)
                        b_toks = _text_token_set(chunk.text[:4500])
                        all_toks = n_toks | p_toks | b_toks
                        cand_name_toks[cid] = n_toks
                        cand_path_toks[cid] = p_toks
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
                    total_idf = sum(concept_idf) or 1.0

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
                        if matched_concepts < min_needed and not exact_name_hit:
                            continue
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
                        lines = _matching_lines(chunk, concept_groups)
                        if exact_decl_line is not None and exact_decl_line not in lines:
                            lines = [exact_decl_line, *lines][:8]
                        elif exact_decl_line is not None and lines and lines[0] != exact_decl_line:
                            lines = [exact_decl_line, *[ln for ln in lines if ln != exact_decl_line]][:8]
                        hit_meta[cid] = {
                            "confidence": confidence,
                            "matched_terms": matched_terms,
                            "matched_symbols": matched_symbols,
                            "match_reasons": tuple(reasons),
                            "lines": tuple(lines),
                        }
                        ranked.append((cid, combined))
                    ranked.sort(key=lambda item: (-item[1], item[0]))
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
            matched_lines=meta["lines"] if meta else (),
            match_reasons=meta["match_reasons"] if meta else (),
        ))
    return RetrievalReport(query, mode, tuple(hits), tuple(sorted(stale)), False, missing)
