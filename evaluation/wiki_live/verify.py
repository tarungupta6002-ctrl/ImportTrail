"""Live verification on three public repositories: freeze, review, then send only after approval.

python evaluation/wiki_live/verify.py pages REPOS_DIR OUT                  # offline, stage 1
python evaluation/wiki_live/verify.py questions REPOS_DIR OUT [--mock]     # offline, stage 2
python evaluation/wiki_live/verify.py run REPOS_DIR OUT/STAGE --approve DIGEST

``--questions FILE`` (before the command) freezes another set of repositories and questions.

The questions and pages are fixed before retrieval runs: a question the evidence gate refuses is
recorded and costs no request; it is never replaced. ``run`` sends each frozen request once, with
zero retries, at most 10 a minute, stopping at the first error (`--resume` sends only what has no result yet) (a follow-up is rebuilt with the real earlier answer and sent only
if it holds no repository text outside its preview), and then applies the product's own answer checks to the reply
without another call. ``--mock`` stands in made-up page summaries, to show before stage 1 that wiki
context reaches the model. Downloaded repositories are only read.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from preflight import INPUT_USD_PER_1M, MODEL, OUTPUT_USD_PER_1M, SPACING_SECONDS, _Capture, _cost

CAPS = {"stage1-pages": 0.06, "stage2-questions": 0.05}
FEATURE_PAGES = 2
PLACEHOLDER = "(the model's earlier answer goes here)"
QUESTIONS = json.loads((Path(__file__).with_name("verify_questions.json")).read_text(encoding="utf-8"))
_SECRET = re.compile(r"AIza[0-9A-Za-z_-]{30}|sk_(?:live|test)_[0-9A-Za-z]{16}|whsec_[0-9A-Za-z]{16}"
                     r"|gh[pousr]_[0-9A-Za-z]{30}|-----BEGIN [A-Z ]*PRIVATE KEY|eyJ[A-Za-z0-9_-]{20,}\.eyJ")


def _environment(out: Path) -> None:
    """The production-intended flags, with every cache inside the output folder."""
    cache = str((out / "cache").resolve())
    os.environ.update(LOCALAPPDATA=cache, XDG_CACHE_HOME=cache, IMPORTTRAIL_WIKI="1",
                      IMPORTTRAIL_WIKI_DIR=cache, IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL="1")
    os.environ.pop("IMPORTTRAIL_WIKI_GUIDANCE", None)


def _stored(messages) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


def _request(identifier: str, label: str, messages, max_output: int, **extra) -> dict:
    from importtrail.rag import wiki

    return {"id": identifier, "label": label, "max_output_tokens": max_output,
            "input_tokens_estimate": wiki._tokens(tuple(messages)), "messages": _stored(messages), **extra}


def _pages_of(plan, name: str) -> list:
    """Overview, then the set's named pages, else the first feature pages in plan order."""
    overview, *rest = plan.pages
    if named := QUESTIONS[name].get("pages"):
        by_title = {page.title: page for page in rest}
        return [overview, *(by_title[title] for title in named)]
    rest.sort(key=lambda page: page.section != "Features")  # stable: plan order inside each group
    return [overview, *rest[:FEATURE_PAGES]]


def _plan(repo: Path):
    from importtrail.rag import wiki
    from importtrail.rag.service import index_codebase_lexical, open_lexical_index

    index_codebase_lexical(repo)
    with open_lexical_index(repo) as index:
        return wiki.build_plan(index)


def _freeze(folder: Path, requests: list[dict], notes: dict) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "results.json").exists():
        raise SystemExit(f"{folder} was already run. Nothing was changed.")
    body = json.dumps({"model": MODEL, "requests": requests, "notes": notes}, indent=1, sort_keys=True)
    (folder / "payload.json").write_text(body, encoding="utf-8", newline="\n")
    digest = sha256(body.encode()).hexdigest()[:32]
    review = [f"# {folder.name}: consent preview, digest {digest}", "",
              f"Model {MODEL}. Each block below is the exact text that would be sent.", ""]
    for item in requests:
        review += [f"## {item['id']}: {item['label']}",
                   f"~{item['input_tokens_estimate']} input tokens, at most {item['max_output_tokens']} output", ""]
        for message in item["messages"]:
            content = message["content"]
            if content.startswith("{"):
                content = json.dumps(json.loads(content), indent=1, ensure_ascii=False).replace("\\n", "\n")
            review += [f"### {message['role']}", "````", content, "````", ""]
        if any(item.get("also_possible", {}).values()):
            more = json.dumps(item["also_possible"], indent=1, ensure_ascii=False).replace("\\n", "\n")
            review += ["### may be sent instead of some of the above (longer earlier answer)", "````", more, "````", ""]
    (folder / "review.md").write_text("\n".join(review), encoding="utf-8")
    total_in = sum(item["input_tokens_estimate"] for item in requests)
    total_out = sum(item["max_output_tokens"] for item in requests)
    hits = sum(bool(_SECRET.search(message["content"])) for item in requests for message in item["messages"])
    hits += sum(bool(_SECRET.search(json.dumps(item.get("also_possible", {})))) for item in requests)
    print(f"\n{folder.name}: {len(requests)} requests | input ~{total_in} | output <= {total_out} | "
          f"worst case ${_cost(total_in, total_out):.4f} (cap ${CAPS[folder.name.removesuffix('-mock')]}) | "
          f"secret-pattern hits {hits} | digest {digest}")
    return digest


def pages(repos: Path, out: Path) -> None:
    _environment(out)
    from importtrail.rag import wiki

    requests, notes = [], {}
    for name in QUESTIONS:
        plan = _plan(repos / name)
        messages, _digest = wiki._outline_payload(plan)
        requests.append(_request(f"{name}:outline", "page titles", messages, wiki.MAX_OUTPUT_TOKENS))
        for page in _pages_of(plan, name):
            payload = wiki.page_payload(plan, page)
            requests.append(_request(f"{name}:page:{page.id}", f"{page.section}: {page.title}",
                                     payload.messages, wiki.MAX_OUTPUT_TOKENS, wiki_digest=payload.digest))
        notes[name] = [f"{page.section}: {page.title}" for page in plan.pages]
        print(f"{name}: {len(plan.pages)} planned pages; verifying {[p.title for p in _pages_of(plan, name)]}")
    for item in requests:
        print(f"  {item['id']}: ~{item['input_tokens_estimate']} in")
    _freeze(out / "stage1-pages", requests, notes)


def _store_summaries(repos: Path, out: Path, mock: bool) -> None:
    """Put stage 1 pages (or stand-ins) into the wiki cache, where chat looks for them."""
    from importtrail.rag import wiki

    replies = {}
    if not mock:
        folder = out / "stage1-pages"
        replies = {row["id"]: row for row in json.loads((folder / "results.json").read_text(encoding="utf-8"))}
    for name in QUESTIONS:
        plan = _plan(repos / name)
        for page in _pages_of(plan, name):
            payload = wiki.page_payload(plan, page)
            if mock:
                body = {"summary": f"STAND-IN SUMMARY of {page.title}: {', '.join(page.files[:4])}.",
                        "sections": [{"heading": "Stand-in", "body": "Not a model reply."}]}
            else:
                row = replies.get(f"{name}:page:{page.id}", {})
                if not row.get("accepted"):
                    continue  # the product would not have cached it either
                body = wiki.validate_page(row["answer"], payload.evidence, facts=page.routes,
                                          whole_project=page.id == "overview")
            used = set(wiki._CITATION.findall(json.dumps(body)))
            wiki._store(plan.key, page.id, payload.digest, MODEL, {
                **body, "citations": [e for e in payload.evidence if e["id"] in used], "files": payload.files})


def _chat(root: Path, question: str, history: tuple, llm):
    """The hosted chat path: preview, consent digests, then the answer."""
    from importtrail.rag.hosted_chat import chat_limits
    from importtrail.rag.service import answer_codebase_lexical, preview_codebase_lexical

    limits = chat_limits(hosted=True)
    options = dict(retrieval="lexical_graph", history=history, limit=6,
                   max_context_chars=limits.max_context_chars, repo_scope=str(root))
    shown = preview_codebase_lexical(root, question, provider="gemini", model=MODEL, **options)
    if shown.status != "ready":
        return shown, None
    return shown, answer_codebase_lexical(
        root, question, llm, consent_remote_source=True, max_output_chars=limits.max_output_chars,
        expected_snapshot_id=shown.snapshot_id, expected_evidence_digest=shown.evidence_digest,
        expected_consent_digest=shown.consent_digest, require_preview_consent=True, **options)


def _history(question: str, answer: str) -> tuple:
    from importtrail.rag.qa import ConversationTurn

    return (ConversationTurn("user", question), ConversationTurn("assistant", answer))


def questions(repos: Path, out: Path, mock: bool) -> None:
    out = out.resolve()
    folder = out / ("stage2-questions-mock" if mock else "stage2-questions")
    _environment(folder if mock else out)  # stand-ins never share a cache with real pages
    from importtrail.rag.hosted_chat import chat_limits

    _store_summaries(repos, out, mock)
    max_output = chat_limits(hosted=True).max_output_tokens
    requests, notes = [], {}
    for name, repo in QUESTIONS.items():
        root = (repos / name).resolve()
        asked = {item["id"]: item["question"] for item in repo["questions"]}
        for item in repo["questions"]:
            identifier, history = f"{name}:{item['id']}", ()
            if item.get("follows"):
                history = _history(asked[item["follows"]], PLACEHOLDER)
            capture = _Capture()
            shown, _report = _chat(root, item["question"], history, capture)
            if shown.status != "ready":
                notes[identifier] = f"refused by the evidence gate: {shown.abstention_reason or shown.message}"
                print(f"{identifier}: {notes[identifier]}")
                continue
            sent = json.loads(capture.messages[-1].content)
            os.environ["IMPORTTRAIL_WIKI"] = "0"
            without = _Capture()
            _chat(root, item["question"], history, without)
            os.environ["IMPORTTRAIL_WIKI"] = "1"
            base = json.loads(without.messages[-1].content)
            summaries = sent.get("wiki_summaries", [])
            unchanged = {k: v for k, v in sent.items() if k != "wiki_summaries"} == base
            notes[identifier] = (f"{len(sent['evidence'])} excerpts, {len(summaries)} wiki summaries, "
                                 f"same evidence without wiki: {unchanged}")
            print(f"{identifier}: {notes[identifier]}")
            extra = {}
            if history:
                also = _also_possible(root, asked[item["follows"]], item["question"], sent)
                extra["also_possible"] = also
                print(f"{identifier}: up to {len(also['evidence'])} other excerpts if the earlier answer is long")
            requests.append(_request(identifier, item["question"], capture.messages, max_output,
                                     question=item["question"], follows=item.get("follows"), **extra))
    _freeze(folder, requests, notes)


def _also_possible(root: Path, asked: str, question: str, first: dict) -> dict:
    """What a follow-up may carry instead, when the real earlier answer is longer than the placeholder."""
    known = {"evidence": list(first["evidence"]), "routes": list(first.get("routes", ())),
             "wiki_summaries": list(first.get("wiki_summaries", ()))}
    extra: dict[str, list] = {key: [] for key in known}
    for length in range(250, 4001, 250):  # the longest answer the interface sends back is 4000
        capture = _Capture()
        _chat(root, question, _history(asked, ("The code does this [E1]. " * 200)[:length].strip()), capture)
        if not capture.messages:
            continue
        sent = json.loads(capture.messages[-1].content)
        for excerpt in sent["evidence"]:
            if not _lines({"evidence": [excerpt]}) <= _lines(known):
                known["evidence"].append(excerpt)
                extra["evidence"].append(excerpt)
        for key in ("routes", "wiki_summaries"):
            for value in sent.get(key, ()):
                if value not in known[key]:
                    known[key].append(value)
                    extra[key].append(value)
    return extra


def _lines(sent: dict) -> set[tuple[str, int]]:
    """Every repository line a chat request carries."""
    return {(e["path"], line) for e in sent["evidence"] for start, end in e["excerpt_ranges"]
            for line in range(start, end + 1)}


def _within(messages, item: dict) -> bool:
    """True when a rebuilt request holds no repository line, route or summary that was not previewed."""
    new, old = json.loads(messages[-1].content), json.loads(item["messages"][-1]["content"])
    for key, more in item.get("also_possible", {}).items():
        old[key] = [*old.get(key, ()), *more]
    return (new["question"] == old["question"] and _lines(new) <= _lines(old)
            and set(new.get("routes", ())) <= set(old.get("routes", ()))
            and set(new.get("wiki_summaries", ())) <= set(old.get("wiki_summaries", ())))


def run(repos: Path, folder: Path, approve: str, transport=None, sleep=time.sleep, resume: bool = False) -> list[dict]:
    folder = folder.resolve()
    body = (folder / "payload.json").read_text(encoding="utf-8")
    if sha256(body.encode()).hexdigest()[:32] != approve:
        raise SystemExit("The payload does not match the approved digest. Nothing was sent.")
    results_path = folder / "results.json"
    if results_path.exists() and not resume:
        raise SystemExit("This payload was already run. Nothing was sent.")
    if folder.name not in CAPS:
        raise SystemExit("Only a real stage folder can be run. Nothing was sent.")
    _environment(folder.parent)
    from importtrail.rag.config import load_local_env
    from importtrail.rag.llm import GeminiProvider, LLMMessage, UrllibTransport
    from importtrail.rag import wiki
    from importtrail.rag.wiki import validate_outline, validate_page

    data = json.loads(body)
    load_local_env()
    inner, usage = transport or UrllibTransport(max_retries=0), {}

    class Metered:
        def post_json(self, *args):
            result = inner.post_json(*args)
            usage.update(result.get("usageMetadata") or {})
            return result

    # Resuming after a stop sends only requests with no row yet: a failed one is never sent again.
    results = json.loads(results_path.read_text(encoding="utf-8")) if resume and results_path.exists() else []
    done = {row["id"] for row in results}
    spent, sent_count = sum(row.get("usd", 0) for row in results), sum("sent" in row for row in results)
    answers = {row["id"]: (row["label"], row["shown"]) for row in results if row.get("status") == "answered"}
    for item in data["requests"]:
        if item["id"] in done:
            continue
        messages = tuple(LLMMessage(m["role"], m["content"]) for m in item["messages"])
        history = ()
        if item.get("follows"):
            earlier = answers.get(f"{item['id'].split(':')[0]}:{item['follows']}")
            if not earlier or len(earlier[1]) > 4096:
                # Without that turn the product would search differently, so the approved text no longer applies.
                results.append({"id": item["id"], "label": item["label"], "not_sent": "no earlier answer"})
                results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
                continue
            # The product trims excerpts and summaries to fit the earlier answer, so its request is
            # rebuilt here and sent only if it stays inside what was previewed.
            history = _history(*earlier)
            rebuilt = _Capture()
            _chat((repos / item["id"].split(":")[0]).resolve(), item["question"], history, rebuilt)
            if not rebuilt.messages or not _within(rebuilt.messages, item):
                results.append({"id": item["id"], "label": item["label"],
                                "not_sent": "the follow-up would carry text outside the preview"})
                results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
                continue
            messages = tuple(rebuilt.messages)
        estimate = wiki._tokens(messages)
        if spent + _cost(estimate, item["max_output_tokens"]) > CAPS[folder.name]:
            print("Stopped at the spending cap.")
            break
        if sent_count:
            sleep(SPACING_SECONDS)
        sent_count += 1
        provider = GeminiProvider(data["model"], max_output_tokens=item["max_output_tokens"],
                                  timeout=45, transport=Metered())
        usage.clear()
        row = {"id": item["id"], "label": item["label"], "sent": _stored(messages)}
        try:
            row["answer"] = provider.generate(messages)
        except Exception as error:  # record and stop: no retries
            row["error"] = type(error).__name__ + ": " + str(error)[:200]
        row["usage"] = dict(usage)
        used_in = usage.get("promptTokenCount", estimate)
        used_out = (usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
                    if usage else item["max_output_tokens"])
        row["usd"] = round(_cost(used_in, used_out), 6)
        spent += row["usd"]
        results.append(row)
        if "answer" in row:
            name, kind, *rest = item["id"].split(":")
            if kind in ("outline", "page"):
                sent = json.loads(messages[-1].content)
                try:
                    if kind == "outline":
                        validate_outline(row["answer"], {page["id"] for page in sent["pages"]})
                    else:
                        checked = validate_page(row["answer"], sent["evidence"],
                                                facts=sent["page"].get("routes", ()),
                                                whole_project=rest[0] == "overview")
                        row["removed_claims"] = checked["removed"]
                    row["accepted"] = True
                except ValueError as error:
                    row.update(accepted=False, why=str(error))
            else:  # the product's own checks, replayed on this reply; nothing more is sent
                replay = _Capture(row["answer"])
                _shown, report = _chat((repos / name).resolve(), item["question"], history, replay)
                row["replay_matches_sent"] = _stored(replay.messages) == row["sent"]
                if report:
                    row.update(status=report.status, shown=report.answer, message=report.message,
                               citations=[f"{c.path}:{c.start_line}-{c.end_line}" for c in report.citations])
                    if report.status == "answered":
                        answers[item["id"]] = (item["question"], report.answer)
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
        if "error" in row:
            break
    print(f"sent {sent_count} of {len(data['requests'])} requests, ${spent:.5f}; see {results_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, help="another frozen question set")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("pages", "questions", "run"):
        make = sub.add_parser(command)
        make.add_argument("repos", type=Path)
        make.add_argument("out", type=Path)
        if command == "questions":
            make.add_argument("--mock", action="store_true")
        if command == "run":
            make.add_argument("--approve", required=True)
            make.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.questions:
        QUESTIONS.clear()
        QUESTIONS.update(json.loads(args.questions.read_text(encoding="utf-8")))
    print(f"prices per 1M tokens: ${INPUT_USD_PER_1M} in, ${OUTPUT_USD_PER_1M} out")
    if args.command == "pages":
        pages(args.repos.resolve(), args.out)
    elif args.command == "questions":
        questions(args.repos.resolve(), args.out, args.mock)
    else:
        run(args.repos.resolve(), args.out, args.approve, resume=args.resume)


if __name__ == "__main__":
    main()
