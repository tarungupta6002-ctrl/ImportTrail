"""Check each sentence of a generated wiki page against the excerpts it cites.

These are deterministic lexical checks, not proof of meaning. They remove the errors that can be
seen in text: a sentence with no citation, a name or address the cited code never mentions, a
claimed behaviour or guarantee with no trace in that code, a "never" or "no" that the code does not
itself say, a request method the address does not have, a statement the cited text denies, and a
feature page defining the whole project. A claim that something covers every request is kept but
marked when the cited code does not show it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import re
from typing import Any

from importtrail.rag.retrieval import _STOP_WORDS, _text_token_set, _token_forms

CITATION = re.compile(r"\[(E[1-9][0-9]*)\]")
_GROUP = re.compile(r"\[(E[1-9][0-9]*(?:\s*[,;]\s*E[1-9][0-9]*)+)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"'(\d])|(?<=\])\s+(?=[A-Z])")
# Only a definition or an all-or-nothing statement about the project needs the whole project as proof.
_PROJECT_SCOPE = re.compile(
    r"^\W*(?:this|the|our)\s+(?:entire\s+|whole\s+)?(?:repository|project|codebase)\s+(?:\w+ly\s+)?"
    r"(?:is|are|manages|handles|provides|offers|allows|consists|focuses|serves)\b"
    r"|^\W*(?:this|the|our)\s+(?:repository|project|codebase)\s+(?:only|solely|exclusively)\b"
    r"|\b(?:entire|whole)\s+(?:repository|project|codebase)\b", re.I)
# Language and platform names look like identifiers but are ordinary words.
_COMMON_NAMES = frozenset("javascript typescript ecmascript".split())
_NAMED = re.compile(
    r"`([^`]+)`|(?<![\w/])(/[\w:\-.]+(?:/[\w:\-.]+)*)|\b([a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*|\w+_\w+)\b")
# A claim using one of these words needs matching code in what it cites.
_CHECKS = r"valid|verify|check|assert|schema|pipe|guard|throw|unique|isnotempty|isemail|sanitiz|format"
_BEHAVIOURS: tuple[tuple[str, str], ...] = (
    (r"validat|verif|sanitiz|\brules?\b", _CHECKS + r"|hasownproperty|instanceof"),
    (r"\bensur\w*", _CHECKS + r"|\bif\s*\(|\bonce\b|![a-z_(]"),
    (r"authenticat|authoriz|\bsecur|\bprotect|permission|log(?:s|ged|ging)? ?in\b",
     r"auth|token|jwt|guard|login|password|session|passport|secur|permission|signedurl|presign|https"),
    (r"encrypt|hash", r"encrypt|hash|argon|bcrypt|crypto|cipher"),
    (r"\bcach", r"cache|memo|redis"),
    (r"\blogs\b(?! in\b)|\blogging\b(?! in\b)|\blogged\b(?! in\b)", r"console\.|logger|logging|\blog\("),
    (r"paginat", r"limit|offset|skip|page|cursor"),
    (r"rate.?limit|throttl", r"throttl|rate.?limit"),
    (r"handles? errors?|error handling", r"catch|throw|error|exception"),
    (r"\be-?mails? (?:is |are )?sen[dt]|sends? (?:an? )?e-?mail", r"mail|smtp"),
    (r"\btest(?:s|ed)\b", r"\btest|expect|assert|describe\("),
)
# Strong guarantees. Code that does not name the mechanism does not show the guarantee.
_GUARANTEES: tuple[tuple[str, str], ...] = (
    (r"\batomic(?:ity|ally)?\b|\btransaction(?:al|s)?\b", r"atomic|transaction|\block\b|mutex|rollback|commit"),
    (r"thread.?safe", r"thread.?safe|mutex|\block\b|atomics\."),
    (r"\bidempoten", r"idempoten"),
    (r"\bretr(?:y|ies|ied)\b", r"retry|retries|attempt|backoff"),
)
_NEGATION = re.compile(r"\b(?:not(?! only\b)|never|without|cannot|no(?= \w))\b|n't\b", re.I)
# A condition ("if the key is not set") or a remark about the excerpts is not a claim of absence.
_CONDITIONAL = re.compile(r"\b(?:if|when|whenever|once|unless|whether|until|otherwise|else)\b"
                          r"|\b(?:excerpts?|evidence|provided|retrieved|shown|snippets?)\b", re.I)
# "Checks that the name is not taken" describes a check, which a condition in the code does show.
_CHECKED = re.compile(r"\b(?:ensur|check|verif|confirm|prevent|avoid|make sure|makes sure)\w*", re.I)
_CODE_CONDITION = re.compile(r"\bif\s*\(|\bunless\b|\s\?\s|\bthrow\b|&&|\|\|", re.I)
_CODE_NEGATION = re.compile(r"\b(?:not|never|no|zero|without|cannot|false|none|skip\w*|disabl\w*|exclud\w*|omit\w*)\b"
                            r"|n't\b|!=|!(?=[a-z_($])", re.I)
# Opposites that prose states outright: a claim, and the words that deny it.
_OPPOSITES: tuple[tuple[str, str], ...] = (
    (r"\b(?:stop(?:s|ped)?|halt(?:s|ed)?|kill(?:s|ed)?|terminat(?:es?|ed))\b",
     r"\b(?:keeps?|continues?|still) (?:to )?run(?:ning|s)?\b|\b(?:not|never|n't) (?:be )?(?:stop|halt|kill|terminat)"),
    (r"\bby default\b.*\b(?:enabled|on)\b|\b(?:enabled|on) by default\b", r"\b(?:disabled|off) by default\b"),
    (r"\b(?:disabled|off) by default\b", r"\b(?:enabled|on) by default\b"),
)
_METHOD_PATH = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\b[\s`*:]*(/[\w/:\[\]{}.$*-]*)")
_EVERYWHERE = re.compile(
    r"\b(?:every|all|any)\s+(?:single\s+|other\s+|incoming\s+|later\s+|subsequent\s+|http\s+|api\s+)*(?:requests?|routes?|endpoints?)\b"
    r"|\bglobal(?:ly)?\b(?=.*\b(?:hook|middleware|guard|filter|interceptor|handler|limit\w*)\b)", re.I)
_SHOWN_EVERYWHERE = re.compile(r"\b(?:every|all|each|any)\s+(?:\w+\s+)?(?:requests?|routes?|endpoints?|pages?|paths?)\b"
                               r"|\bglobal(?:ly)?\b|\bmatcher\b|\b(?:app|server)\.use\s*\(\s*[^'\"`/\s]"
                               r"|useGlobal|setGlobal", re.I)
EVERYWHERE_NOTE = "(The cited code does not show that this covers every request.)"
_BROAD_DOCUMENT = re.compile(r"(^|/)(readme[^/]*|package\.json)$", re.I)
_SUBJECT = re.compile(r"^(\W*)(?:this|the)\s+(?:repository|project|codebase)\s+"
                      r"(?=(?:\w+ly\s+)?(?:manages|handles|provides|offers|allows|focuses|serves)\b)", re.I)
_BARE_PRONOUN = re.compile(r"^(\W*)(?:it|they|this|these|those)\s+(?=(?:also\s+)?(?:\w+s|are|were|have|can|will|then)\b)", re.I)
_POINTS_BACK = re.compile(r"^\W*(?:they|its|their)\b", re.I)
_FALLBACK_OVERRIDE_CLAIM = re.compile(
    r"\b(?:regardless\s+of|always\s+overrid\w*|unconditionally\s+(?:overrid\w*|enforc\w*|replac\w*)|"
    r"ignores?\s+(?:any\s+|the\s+)?(?:config(?:uration)?|existing|provided|file)\s+values?)\b",
    re.I,
)
_FALLBACK_ASSIGN_LINE = re.compile(
    r"(?:\|\||\?\?|\bor\b)\s*[A-Za-z_$][\w$.]*|if\s*\(\s*!?\s*[A-Za-z_$][\w$.]*\s*\)",
)
_PROTECTED_SPAN_RE = re.compile(
    r"`[^`\n]*`|\"(?:\\.|[^\"\\\n])*\"|(?<![A-Za-z0-9_])'(?:\\.|[^'\\\n]){1,160}'(?![A-Za-z0-9_])"
)
_ELLIPSIS_RUN_RE = re.compile(r"\.{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:])")


def clean_punctuation(text: str) -> str:
    """Remove dangling commas/spaces from clause pruning while preserving prose commas, ellipses, quotes, and code literals."""
    saved: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f"\x00SPAN{idx}\x00"

    cleaned = _PROTECTED_SPAN_RE.sub(_mask, text)
    # Remove only genuinely dangling commas left by clause removal / citation stripping.
    cleaned = re.sub(r",\s*([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])\s*,\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"(?:^|\s),\s*(?=\[E[0-9]+\])", " ", cleaned)
    cleaned = re.sub(r"(\[E[0-9]+\])\s*,\s*(?=[.!?]|$)", r"\1", cleaned)
    cleaned = re.sub(r",\s*$", "", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    # Preserve valid ellipses (...) and collapse accidental .. -> . or ....+ -> ...
    cleaned = _ELLIPSIS_RUN_RE.sub(lambda m: "..." if len(m.group(0)) >= 3 else ".", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned.startswith("..."):
        cleaned = cleaned.lstrip(",;:. ")
    for idx, original in enumerate(saved):
        cleaned = cleaned.replace(f"\x00SPAN{idx}\x00", original)
    return cleaned


def split_groups(text: str) -> str:
    """Models often write [E1, E2]; keep one marker per excerpt."""
    return _GROUP.sub(lambda m: "".join(f"[{i}]" for i in re.findall(r"E[0-9]+", m[1])), text)


def sentences(paragraph: str) -> list[str]:
    parts: list[str] = []
    for part in _SENTENCE_END.split(paragraph.strip()):
        lead = re.match(r"(?:\s*\[E[0-9]+\])+[.,]?\s*", part)
        if lead and parts:  # markers written after the full stop belong to the sentence before
            parts[-1] += " " + lead.group().strip()
            part = part[lead.end():]
        if part.strip():
            parts.append(part.strip())
    return parts


_FILLER = frozenset("part parts code thing things system way ways use used uses using allow allows "
                    "help helps also called like such specific various".split())


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[A-Za-z_]\w{2,}", text)
            if word.lower() not in _STOP_WORDS and word.lower() not in _FILLER}


def _denied(sentence: str, code: str) -> bool:
    """Whether a sentence of the cited text about the same thing says the opposite."""
    for claim, opposite in _OPPOSITES:
        if not re.search(claim, sentence, re.I) or re.search(opposite, sentence, re.I):
            continue
        about = [_token_forms(word) for word in _words(CITATION.sub(" ", sentence))
                 if not re.fullmatch(r"(?:stop|halt|kill|terminat|default|enabl|disabl)\w*", word, re.I)]
        for text in re.split(r"(?<=[.!?])\s|\n\s*\n", code):
            if re.search(opposite, text, re.I) and any(forms & _text_token_set(text) for forms in about):
                return True
    return False


def _shape(address: str) -> tuple[str, ...]:
    """An address with every parameter alike, so ``/:id`` and ``/{id}`` compare equal."""
    return tuple("*" if part[0] in ":[{$*" else part.lower() for part in address.rstrip(".,").split("/") if part)


def wrong_method(sentence: str, routes: Iterable[str]) -> str | None:
    """A request method given for an address that the code serves only with other methods.

    ``routes`` are ``METHOD /address`` labels. An address no route ends with is left to other checks.
    """
    known = [(label.split()[0].upper(), _shape(label.split()[1])) for label in routes if len(label.split()) > 1]
    for method, address in _METHOD_PATH.findall(sentence):
        shape = _shape(address)
        methods = {m for m, full in known if (full[-len(shape):] == shape if shape else not full)}
        if methods and not methods & {method, "ANY", "ALL"}:
            return f"gives {method} for an address the code serves with {', '.join(sorted(methods))}"
    return None


def covers_everything(sentence: str, code: str) -> bool:
    """A claim about every request or route that the cited code does not itself show."""
    return bool(_EVERYWHERE.search(sentence)) and not _NEGATION.search(sentence) and not _SHOWN_EVERYWHERE.search(code)


def overreach(sentence: str, code: str) -> str | None:
    """A guarantee or a claim of absence that the cited text does not itself state."""
    for claim, proof in _GUARANTEES:
        if re.search(claim, sentence, re.I) and not re.search(proof, code, re.I):
            return "promises a guarantee the cited code does not show"
    denied = _denied(sentence, code)
    if denied:
        return "says the opposite of the cited text"
    if _NEGATION.search(sentence) and not _CONDITIONAL.search(sentence):
        said = [_token_forms(word) for word in _words(CITATION.sub(" ", sentence))]
        checks = _CHECKED.search(sentence) and not re.search(r"\bnever\b", sentence, re.I)
        lines = [line for line in code.splitlines()
                 if _CODE_NEGATION.search(line) or checks and _CODE_CONDITION.search(line)]
        if not any(forms & _text_token_set(line) for line in lines for forms in said):
            return "says something is absent, which the cited code does not state"
    if _FALLBACK_OVERRIDE_CLAIM.search(sentence):
        # Catch absolute override claims ("regardless of config values") when cited code
        # uses a conditional fallback (e.g., `x = flag || config.x` or `x ?? config.x`).
        mentioned = {
            m.strip("`").lower()
            for m in re.findall(r"`([A-Za-z_][\w$.]*)`", CITATION.sub(" ", sentence))
        }
        for line in code.splitlines():
            if not _FALLBACK_ASSIGN_LINE.search(line):
                continue
            low = line.lower()
            if not mentioned or any(ident.split(".")[-1] in low for ident in mentioned):
                if re.search(r"(?:\|\||\?\?|\bor\b)", line):
                    return "claims an unconditional override, but the cited code uses a conditional fallback"
    return None


def problem(sentence: str, evidence: Mapping[str, Mapping[str, Any]], *, facts: Iterable[str] = (),
            whole_project: bool = False, routes: Iterable[str] | None = None) -> str | None:
    """Why a sentence is not supported by what it cites, or ``None``.

    ``facts`` may be named without being in the cited code. ``routes`` are all known routes, needed
    to judge a request method; without them ``facts`` must be complete.
    """
    cited = CITATION.findall(sentence)
    if not cited or not set(cited) <= set(evidence):
        return "no valid citation"
    text = CITATION.sub(" ", sentence)
    documented = any(_BROAD_DOCUMENT.search(str(evidence[i].get("path", ""))) for i in cited)
    if not whole_project and not documented and _PROJECT_SCOPE.search(text):
        return "speaks for the whole project"
    written = "\n".join(f"{evidence[i].get('path', '')}\n{evidence[i].get('symbol_name') or ''}\n"
                        f"{evidence[i].get('code', '')}" for i in cited)
    code = written.lower()
    known = code + "\n" + "\n".join(facts).lower()
    for groups in _NAMED.findall(text):
        name = next(filter(None, groups)).strip().rstrip(".,()").lower()
        pieces = [p for p in re.split(r"[/.]", name) if p and p[0] not in ":{["]
        if name not in _COMMON_NAMES and name not in known and not all(piece in known for piece in pieces):
            return f"names {name!r}, which the cited code does not contain"
    for claim, proof in _BEHAVIOURS:
        if re.search(claim, text, re.I) and not re.search(proof, code):
            return "claims a behaviour the cited code does not show"
    if reason := wrong_method(text, facts if routes is None else routes) or overreach(text, code):
        return reason
    said = _words(text)
    present = _text_token_set(written)  # in its own case, so camelCase names split
    if said and not any(_token_forms(word) & present for word in said):
        return "shares no term with the cited code"
    return None


def reconnect(sentence: str, subject: str) -> str | None:
    """A sentence whose neighbour was removed: "It ..." gets a subject; one that only makes sense
    after the removed sentence ("They ...", "This ensures ...") is ``None``."""
    bare = _BARE_PRONOUN.match(sentence)
    if bare and re.match(r"\W*it\b", sentence, re.I):
        return f"{bare[1]}{subject} {sentence[bare.end():]}"
    return None if bare or _POINTS_BACK.match(sentence) else sentence


def prune(text: str, evidence: Mapping[str, Mapping[str, Any]], removed: list[dict[str, str]],
          **context: Any) -> str:
    """Keep the supported sentences of a text, recording why others were dropped.

    A sentence is not lost for its opening words: on a feature page "This repository provides" is
    narrowed to "This part provides", and "It" after a dropped sentence gets its subject back.
    """
    context["facts"] = tuple(context.get("facts", ()))
    subject = "The project" if context.get("whole_project") else "This part"
    paragraphs = []
    noted = False
    for paragraph in re.split(r"\n\s*\n", split_groups(text).strip()):
        kept, gap = [], False
        for sentence in sentences(paragraph):
            reason = problem(sentence, evidence, **context)
            if reason == "speaks for the whole project" and _SUBJECT.search(sentence):
                narrowed = _SUBJECT.sub(lambda m: f"{m[1]}{subject} ", sentence)
                if problem(narrowed, evidence, **context) is None:
                    sentence, reason = narrowed, None
            if reason is None and gap:
                whole = reconnect(sentence, subject)
                sentence, reason = (whole, None) if whole else (sentence, "refers to a sentence that was removed")
            if reason:
                removed.append({"sentence": sentence, "reason": reason})
                gap = True
                continue
            gap = False
            code = "\n".join(str(evidence[i].get("code", "")) for i in CITATION.findall(sentence))
            if not noted and covers_everything(sentence, code):
                sentence, noted = f"{sentence} {EVERYWHERE_NOTE}", True
            kept.append(clean_punctuation(sentence))
        if kept:
            paragraphs.append(clean_punctuation(" ".join(kept)))
    return "\n\n".join(paragraphs)
