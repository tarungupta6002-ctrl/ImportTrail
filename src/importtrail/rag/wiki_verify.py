"""Check each sentence of a generated wiki page against the excerpts it cites.

These are deterministic lexical checks, not proof of meaning. They remove the errors that can be
seen in text: a sentence with no citation, a name or address the cited code never mentions, a
claimed behaviour with no trace in that code, and a feature page speaking for the whole project.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import re
from typing import Any

from importtrail.rag.retrieval import _STOP_WORDS, _text_token_set, _token_forms

CITATION = re.compile(r"\[(E[1-9][0-9]*)\]")
_GROUP = re.compile(r"\[(E[1-9][0-9]*(?:\s*[,;]\s*E[1-9][0-9]*)+)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"'(\d])|(?<=\])\s+(?=[A-Z])")
_WHOLE_PROJECT = re.compile(r"^\W*(?:this|the|our)\s+(?:entire\s+|whole\s+)?(?:repository|project|codebase)\b", re.I)
_NAMED = re.compile(
    r"`([^`]+)`|(?<![\w/])(/[\w:\-.]+(?:/[\w:\-.]+)*)|\b([a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*|\w+_\w+)\b")
# A claim using one of these words needs matching code in what it cites.
_BEHAVIOURS: tuple[tuple[str, str], ...] = (
    (r"validat|ensur\w*|verif|sanitiz|\brules?\b",
     r"valid|verify|check|assert|schema|pipe|guard|throw|unique|isnotempty|isemail|sanitiz|format"),
    (r"authenticat|authoriz|\bsecur|\bprotect|permission|log(?:s|ged|ging)? ?in\b",
     r"auth|token|jwt|guard|login|password|session|passport|secur|permission"),
    (r"encrypt|hash", r"encrypt|hash|argon|bcrypt|crypto|cipher"),
    (r"\bcach", r"cache|memo|redis"),
    (r"\blogs\b|\blogging\b(?! in\b)|\blogged\b(?! in\b)", r"console\.|logger|logging|\blog\("),
    (r"paginat", r"limit|offset|skip|page|cursor"),
    (r"rate.?limit|throttl", r"throttl|rate.?limit"),
    (r"handles? errors?|error handling", r"catch|throw|error|exception"),
    (r"\be-?mails? (?:is |are )?sen[dt]|sends? (?:an? )?e-?mail", r"mail|smtp"),
    (r"\btest(?:s|ed)\b", r"\btest|expect|assert|describe\("),
)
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


def problem(sentence: str, evidence: Mapping[str, Mapping[str, Any]], *, facts: Iterable[str] = (),
            whole_project: bool = False) -> str | None:
    """Why a sentence is not supported by what it cites, or ``None``."""
    cited = CITATION.findall(sentence)
    if not cited or not set(cited) <= set(evidence):
        return "no valid citation"
    text = CITATION.sub(" ", sentence)
    if not whole_project and _WHOLE_PROJECT.search(text):
        return "speaks for the whole project"
    code = "\n".join(f"{evidence[i].get('path', '')}\n{evidence[i].get('symbol_name') or ''}\n"
                     f"{evidence[i].get('code', '')}" for i in cited).lower()
    known = code + "\n" + "\n".join(facts).lower()
    for groups in _NAMED.findall(text):
        name = next(filter(None, groups)).strip().rstrip(".,()").lower()
        pieces = [p for p in re.split(r"[/.]", name) if p and p[0] not in ":{["]
        if name not in known and not all(piece in known for piece in pieces):
            return f"names {name!r}, which the cited code does not contain"
    for claim, proof in _BEHAVIOURS:
        if re.search(claim, text, re.I) and not re.search(proof, code):
            return "claims a behaviour the cited code does not show"
    said = {word for word in re.findall(r"[A-Za-z_]\w{2,}", text)
            if word.lower() not in _STOP_WORDS and word.lower() not in _FILLER}
    present = _text_token_set(code)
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
