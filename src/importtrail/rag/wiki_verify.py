"""Check each sentence of a generated wiki page against the excerpts it cites.

These are deterministic lexical checks, not proof of meaning. They remove the errors that can be
seen in text: a sentence with no citation, a name or address the cited code never mentions, a
claimed behaviour or guarantee with no trace in that code, a "never" or "no" that the code does not
itself say, and a feature page defining the whole project.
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
    (r"\blogs\b|\blogging\b(?! in\b)|\blogged\b(?! in\b)", r"console\.|logger|logging|\blog\("),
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
_CONDITIONAL = re.compile(r"\b(?:if|when|unless|whether|until|otherwise|else)\b"
                          r"|\b(?:excerpts?|evidence|provided|retrieved|shown|snippets?)\b", re.I)
_CODE_NEGATION = re.compile(r"\b(?:not|never|no|without|cannot|false|none|skip\w*|disabl\w*|exclud\w*|omit\w*)\b"
                            r"|n't\b|!=|!(?=[a-z_($])", re.I)
_FILLER = frozenset("part parts code thing things system way ways use used uses using allow allows "
                    "help helps also called like such specific various".split())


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


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[A-Za-z_]\w{2,}", text)
            if word.lower() not in _STOP_WORDS and word.lower() not in _FILLER}


def overreach(sentence: str, code: str) -> str | None:
    """A guarantee or a claim of absence that the cited text does not itself state."""
    for claim, proof in _GUARANTEES:
        if re.search(claim, sentence, re.I) and not re.search(proof, code, re.I):
            return "promises a guarantee the cited code does not show"
    if _NEGATION.search(sentence) and not _CONDITIONAL.search(sentence):
        said = [_token_forms(word) for word in _words(CITATION.sub(" ", sentence))]
        lines = [line for line in code.splitlines() if _CODE_NEGATION.search(line)]
        if not any(forms & _text_token_set(line) for line in lines for forms in said):
            return "says something is absent, which the cited code does not state"
    return None


def problem(sentence: str, evidence: Mapping[str, Mapping[str, Any]], *, facts: Iterable[str] = (),
            whole_project: bool = False) -> str | None:
    """Why a sentence is not supported by what it cites, or ``None``."""
    cited = CITATION.findall(sentence)
    if not cited or not set(cited) <= set(evidence):
        return "no valid citation"
    text = CITATION.sub(" ", sentence)
    if not whole_project and _PROJECT_SCOPE.search(text):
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
    if reason := overreach(text, code):
        return reason
    said = _words(text)
    present = _text_token_set(written)  # in its own case, so camelCase names split
    if said and not any(_token_forms(word) & present for word in said):
        return "shares no term with the cited code"
    return None


def prune(text: str, evidence: Mapping[str, Mapping[str, Any]], removed: list[dict[str, str]],
          **context: Any) -> str:
    """Keep the supported sentences of a text, recording why others were dropped."""
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", split_groups(text).strip()):
        kept = []
        for sentence in sentences(paragraph):
            reason = problem(sentence, evidence, **context)
            if reason:
                removed.append({"sentence": sentence, "reason": reason})
            else:
                kept.append(sentence)
        if kept:
            paragraphs.append(" ".join(kept))
    return "\n\n".join(paragraphs)
