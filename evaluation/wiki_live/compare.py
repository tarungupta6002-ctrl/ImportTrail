"""Prepare a with/without wiki summary comparison. Offline: this script never sends anything.

python evaluation/wiki_live/compare.py pages REPO_DIR OUT_DIR              # freeze the page requests
python evaluation/wiki_live/compare.py questions REPO_DIR OUT_DIR [--mock]  # freeze the question pairs

Send a frozen folder, after approval, with ``preflight.py run OUT_DIR/pages --approve DIGEST``.
``questions`` needs the page results (or ``--mock`` to check the payload shape without them). Each
pair differs only in the wiki summaries: same question, same source excerpts, same model. The
product would also add up to four cited excerpts for matching wiki pages; that is switched off here
so the evidence stays identical.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preflight  # noqa: E402

PAGE_TITLES = ("Article", "User", "Profile")
QUESTIONS = (*preflight.QUESTIONS, "How does the app know which user sent a request?")


def _environment(out: Path, wiki_on: bool) -> None:
    cache = str((out / "cache").resolve())
    os.environ.update(LOCALAPPDATA=cache, XDG_CACHE_HOME=cache, IMPORTTRAIL_WIKI_DIR=cache,
                      IMPORTTRAIL_WIKI="1" if wiki_on else "0", IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL="1")
    os.environ.pop("IMPORTTRAIL_WIKI_GUIDANCE", None)


def _request(identifier: str, label: str, messages, max_output: int) -> dict:
    from importtrail.rag import wiki

    return {"id": identifier, "label": label, "max_output_tokens": max_output,
            "input_tokens_estimate": wiki._tokens(tuple(messages)),
            "messages": [{"role": m.role, "content": m.content} for m in messages]}


def _freeze(out: Path, repo: Path, requests: list[dict]) -> str:
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"model": preflight.MODEL, "repository": repo.name, "requests": requests},
                      indent=1, sort_keys=True)
    (out / "payload.json").write_text(body, encoding="utf-8", newline="\n")
    digest = sha256(body.encode()).hexdigest()[:32]
    tokens_in = sum(r["input_tokens_estimate"] for r in requests)
    tokens_out = sum(r["max_output_tokens"] for r in requests)
    for r in requests:
        print(f"{r['id']:14} ~{r['input_tokens_estimate']} in, <= {r['max_output_tokens']} out")
    print(f"requests {len(requests)} | input ~{tokens_in} | output <= {tokens_out} | worst case "
          f"${preflight._cost(tokens_in, tokens_out):.4f} | digest {digest}")
    return digest


def _plan(repo: Path):
    from importtrail.rag import wiki
    from importtrail.rag.service import index_codebase_lexical, open_lexical_index

    index_codebase_lexical(repo)
    with open_lexical_index(repo) as index:
        return wiki.build_plan(index)


def pages(repo: Path, out: Path) -> None:
    _environment(out, True)
    from importtrail.rag import wiki

    plan = _plan(repo)
    requests = []
    for title in PAGE_TITLES:
        page = next(p for p in plan.pages if p.title == title and p.section == "Features")
        requests.append(_request(f"page-{title.lower()}", f"Wiki page: {title}",
                                 wiki.page_payload(plan, page).messages, wiki.MAX_OUTPUT_TOKENS))
    _freeze(out / "pages", repo, requests)


def _mock_reply(payload) -> str:
    item = payload.evidence[0]
    line = f"Mock summary for a payload check: see {item['path']} [{item['id']}]."
    return json.dumps({"summary": line, "sections": [{"heading": "h", "body": line}]})


def questions(repo: Path, out: Path, mock: bool) -> None:
    _environment(out, True)
    from importtrail.rag import wiki
    from importtrail.rag.hosted_chat import chat_limits
    from importtrail.rag.qa import ask_codebase, preview_codebase_evidence
    from importtrail.rag.service import open_lexical_index

    plan = _plan(repo)
    replies = {} if mock else {row["id"]: row.get("answer") for row in json.loads(
        (out / "pages" / "results.json").read_text(encoding="utf-8"))}
    for title in PAGE_TITLES:
        page = next(p for p in plan.pages if p.title == title and p.section == "Features")
        payload = wiki.page_payload(plan, page)
        raw = _mock_reply(payload) if mock else replies.get(f"page-{title.lower()}")
        try:
            body = wiki.validate_page(raw or "", payload.evidence, facts=page.routes)
        except ValueError as error:
            print(f"page {title}: rejected, so it adds no context ({error})")
            continue
        used = set(wiki._CITATION.findall(json.dumps(body)))
        wiki._store(plan.key, page.id, payload.digest, preflight.MODEL, {
            **body, "citations": [e for e in payload.evidence if e["id"] in used], "files": payload.files})

    related = wiki.related
    wiki.related = lambda *args: [{**page, "citations": []} for page in related(*args)]  # identical evidence
    limits = chat_limits(hosted=True)
    options = dict(retrieval="lexical_graph", max_context_chars=limits.max_context_chars)
    requests = []
    with open_lexical_index(repo) as index:
        for number, question in enumerate(QUESTIONS, 1):
            pair = {}
            for variant, flag in (("without", "0"), ("with", "1")):
                os.environ["IMPORTTRAIL_WIKI"] = flag
                shown = preview_codebase_evidence(index, question, None, provider="gemini",
                                                  model=preflight.MODEL, **options)
                if shown.status != "ready":
                    break
                capture = preflight._Capture()
                ask_codebase(index, question, None, capture, consent_remote_source=True, **options)
                pair[variant] = capture.messages
            if len(pair) != 2:
                print(f"q{number}: refused by the evidence gate (counts as a failure): {question}")
                continue
            base, extra = (json.loads(pair[v][-1].content) for v in ("without", "with"))
            summaries = extra.pop("wiki_summaries", [])
            same = base == extra and pair["with"][0].content.startswith(pair["without"][0].content)
            print(f"q{number}: identical question and evidence: {same}; wiki summaries in payload: {len(summaries)}")
            if not same:
                raise SystemExit("The pair differs in more than the wiki context. Nothing was frozen.")
            requests.append(_request(f"q{number}-without", question, pair["without"], preflight.ANSWER_TOKENS))
            if summaries:
                requests.append(_request(f"q{number}-with", question, pair["with"], preflight.ANSWER_TOKENS))
    _freeze(out / ("questions-mock" if mock else "questions"), repo, requests)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pages", "questions"))
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if args.stage == "pages":
        pages(args.repo.resolve(), args.out)
    else:
        questions(args.repo.resolve(), args.out, args.mock)


if __name__ == "__main__":
    main()
