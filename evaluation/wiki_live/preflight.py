"""Freeze, review and (only after approval) send one wiki page and three beginner questions.

python evaluation/wiki_live/preflight.py build REPO_DIR OUT_DIR      # offline, sends nothing
python evaluation/wiki_live/preflight.py run OUT_DIR --approve DIGEST

``build`` captures the exact messages the product would send. ``run`` sends only those stored
messages, once each, and refuses when the file no longer matches the approved digest.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

MODEL = "gemini-3.1-flash-lite"
INPUT_USD_PER_1M, OUTPUT_USD_PER_1M = 0.25, 1.50  # paid tier; the free tier charges nothing
SPACING_SECONDS = 6.0  # at most 10 requests a minute, under the 12 RPM limit
MAX_USD = 0.05
PAGE_TITLE = "Article"
ANSWER_TOKENS = 1024  # the hosted chat default
QUESTIONS = ("How does a user log in and get a token?",
             "What happens when someone creates a new article?",
             "How can a user follow another user?")


def _cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * INPUT_USD_PER_1M + output_tokens * OUTPUT_USD_PER_1M) / 1_000_000


class _Capture:
    """Stands where the model would be and keeps the messages instead of sending them."""

    name, model, is_remote = "gemini", MODEL, True

    def __init__(self, reply: str = "Not sent.") -> None:
        self.messages: list = []
        self.reply = reply

    def generate(self, messages) -> str:
        self.messages = list(messages)
        return self.reply


def build(repo: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cache = str((out / "cache").resolve())
    os.environ.update(LOCALAPPDATA=cache, XDG_CACHE_HOME=cache, IMPORTTRAIL_WIKI="1",
                      IMPORTTRAIL_WIKI_DIR=cache, IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL="1")
    from importtrail.rag import wiki
    from importtrail.rag.hosted_chat import chat_limits
    from importtrail.rag.qa import ask_codebase, preview_codebase_evidence
    from importtrail.rag.service import index_codebase_lexical, open_lexical_index

    index_codebase_lexical(repo)
    requests = []

    def keep(identifier: str, label: str, messages, max_output: int) -> None:
        stored = [{"role": m.role, "content": m.content} for m in messages]
        requests.append({"id": identifier, "label": label, "max_output_tokens": max_output,
                         "input_tokens_estimate": wiki._tokens(tuple(messages)), "messages": stored})

    with open_lexical_index(repo) as index:
        plan = wiki.build_plan(index)
        page = next(p for p in plan.pages if p.title == PAGE_TITLE and p.section == "Features")
        payload = wiki.page_payload(plan, page)
        keep("page", f"Wiki page: {page.title}", payload.messages, wiki.MAX_OUTPUT_TOKENS)
        evidence = {"page": list(payload.evidence)}
        limits = chat_limits(hosted=True)
        for number, question in enumerate(QUESTIONS, 1):
            options = dict(retrieval="lexical_graph", max_context_chars=limits.max_context_chars)
            shown = preview_codebase_evidence(index, question, None, provider="gemini", model=MODEL, **options)
            if shown.status != "ready":
                print(f"q{number} refused by the evidence gate, nothing to send: {question}")
                continue
            capture = _Capture()
            ask_codebase(index, question, None, capture, consent_remote_source=True, **options)
            keep(f"q{number}", question, capture.messages, ANSWER_TOKENS)
            evidence[f"q{number}"] = json.loads(capture.messages[-1].content)["evidence"]
    body = json.dumps({"model": MODEL, "repository": repo.name, "requests": requests}, indent=1, sort_keys=True)
    (out / "payload.json").write_text(body, encoding="utf-8", newline="\n")
    digest = sha256(body.encode()).hexdigest()[:32]

    review = [f"# Live preflight payload, digest {digest}", ""]
    total_in = total_out = 0
    for item in requests:
        total_in += item["input_tokens_estimate"]
        total_out += item["max_output_tokens"]
        review += [f"## {item['id']}: {item['label']}",
                   f"~{item['input_tokens_estimate']} input tokens (safety margin included), "
                   f"at most {item['max_output_tokens']} output tokens", ""]
        review += [f"### {e['id']} {e['path']} L{e['start_line']}-{e['end_line']}\n```\n{e['code']}\n```"
                   for e in evidence[item["id"]]]
        review.append("")
    (out / "review.md").write_text("\n".join(review), encoding="utf-8")
    for item in requests:
        print(f"{item['id']}: {len(evidence[item['id']])} excerpts, ~{item['input_tokens_estimate']} in, "
              f"<= {item['max_output_tokens']} out, ${_cost(item['input_tokens_estimate'], item['max_output_tokens']):.5f}")
        print("    files:", sorted({e["path"] for e in evidence[item["id"]]}))
    print(f"requests {len(requests)} | input ~{total_in} | output <= {total_out} | "
          f"worst case ${_cost(total_in, total_out):.4f} (cap ${MAX_USD}) | digest {digest}")


def run(out: Path, approve: str, transport=None, sleep=time.sleep, max_usd: float = MAX_USD) -> list[dict]:
    body = (out / "payload.json").read_text(encoding="utf-8")
    if sha256(body.encode()).hexdigest()[:32] != approve:
        raise SystemExit("The payload does not match the approved digest. Nothing was sent.")
    results_path = out / "results.json"
    if results_path.exists():
        raise SystemExit("This payload was already run. Nothing was sent.")
    from importtrail.rag.config import load_local_env
    from importtrail.rag.llm import GeminiProvider, LLMMessage, UrllibTransport
    from importtrail.rag.wiki import validate_page

    data = json.loads(body)
    load_local_env()
    inner, usage = transport or UrllibTransport(max_retries=0), {}

    class Metered:
        def post_json(self, *args):
            result = inner.post_json(*args)
            usage.update(result.get("usageMetadata") or {})
            return result

    results, spent = [], 0.0
    for position, item in enumerate(data["requests"]):
        if spent + _cost(item["input_tokens_estimate"], item["max_output_tokens"]) > max_usd:
            break
        if position:
            sleep(SPACING_SECONDS)
        provider = GeminiProvider(data["model"], max_output_tokens=item["max_output_tokens"],
                                  timeout=45, transport=Metered())
        usage.clear()
        row = {"id": item["id"], "label": item["label"]}
        try:
            row["answer"] = provider.generate(tuple(LLMMessage(m["role"], m["content"]) for m in item["messages"]))
        except Exception as error:  # record and stop: no retries
            row["error"] = type(error).__name__ + ": " + str(error)[:200]
        row["usage"] = dict(usage)
        used_in = usage.get("promptTokenCount", item["input_tokens_estimate"])
        used_out = (usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
                    if usage else item["max_output_tokens"])
        row["usd"] = round(_cost(used_in, used_out), 6)
        spent += row["usd"]
        if item["id"].startswith("page") and "answer" in row:
            sent = json.loads(item["messages"][-1]["content"])
            try:
                validate_page(row["answer"], sent["evidence"], facts=sent["page"].get("routes", ()))
                row["citations_valid"] = True
            except ValueError as error:
                row["citations_valid"] = False
                row["why"] = str(error)
        results.append(row)
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
        if "error" in row:
            break
    print(f"sent {len(results)} requests, ${spent:.5f}; see {results_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("repo", type=Path)
    make.add_argument("out", type=Path)
    send = sub.add_parser("run")
    send.add_argument("out", type=Path)
    send.add_argument("--approve", required=True)
    send.add_argument("--max-usd", type=float, default=MAX_USD)
    args = parser.parse_args()
    if args.command == "build":
        build(args.repo.resolve(), args.out)
    else:
        run(args.out, args.approve, max_usd=args.max_usd)


if __name__ == "__main__":
    sys.exit(main())
