"""Serve the API with the wiki on and a mocked model, for browser checks. No external calls.

python evaluation/wiki_ui/serve_mock.py CACHE_DIR [SAVED_DIR]

With SAVED_DIR (payload.json and results.json of an earlier approved run) a chat question that was
sent then is answered with the saved reply, so the UI can be checked without a new call. Feature
pages saved by the sibling ``pages`` run are replayed the same way.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys


def saved_answers(folder: str) -> dict:
    """question -> (reply, evidence it was written from), for the replies without wiki summaries."""
    read = lambda name: json.loads((Path(folder) / name).read_text(encoding="utf-8"))
    results = {row["id"]: row for row in read("results.json")}
    found = {}
    for item in read("payload.json")["requests"]:
        if item["id"].endswith("-without") and "answer" in results.get(item["id"], {}):
            sent = json.loads(item["messages"][-1]["content"])
            found[sent["question"]] = (results[item["id"]]["answer"], sent["evidence"])
    return found


def relabel(reply: str, then: list, now: list) -> str:
    """Point the saved citation ids at the same lines in today's evidence."""
    here = {(e["path"], e["start_line"], e["end_line"]): e["id"] for e in now}
    ids = {e["id"]: here.get((e["path"], e["start_line"], e["end_line"]), "E999") for e in then}
    return re.sub(r"E\d+", lambda m: ids.get(m.group(), m.group()), reply)


def saved_pages(folder: str) -> dict:
    """page title -> (reply, evidence it was written from), from the earlier approved page run."""
    pages = Path(folder).parent / "pages"
    if not (pages / "results.json").is_file():
        return {}
    results = {row["id"]: row for row in json.loads((pages / "results.json").read_text(encoding="utf-8"))}
    found = {}
    for item in json.loads((pages / "payload.json").read_text(encoding="utf-8"))["requests"]:
        sent = json.loads(item["messages"][-1]["content"])
        if "answer" in results.get(item["id"], {}):
            found[sent["page"]["title"]] = (results[item["id"]]["answer"], sent["evidence"])
    return found


class MockModel:
    name, model, is_remote = "gemini", "mock-model", True
    saved: dict = {}
    pages: dict = {}

    def generate(self, messages) -> str:
        data = json.loads(messages[-1].content)
        if "question" in data:
            if data["question"] not in self.saved:
                return json.dumps({"answer": "No saved reply for this question.", "citations": []})
            reply, then = self.saved[data["question"]]
            return relabel(reply, then, data["evidence"])
        if "pages" in data:
            return json.dumps({"pages": [{"id": p["id"], "title": p["current_title"],
                                          "summary": "Mocked summary used to check the layout."}
                                         for p in data["pages"]]})
        cites = data["evidence"]
        saved = self.pages.get(data.get("page", {}).get("title"))
        if saved:
            return relabel(saved[0], saved[1], cites)
        line = lambda n: f"Mocked text for layout checking: see {cites[n % len(cites)]['path']} [{cites[n % len(cites)]['id']}]."
        return json.dumps({"summary": line(0), "sections": [
            {"heading": "What this part does", "body": line(1) + "\n\n" + line(2)},
            {"heading": "Where to read next", "body": line(3)}]})


def main() -> None:
    os.environ.update(LOCALAPPDATA=sys.argv[1], XDG_CACHE_HOME=sys.argv[1], IMPORTTRAIL_WIKI="1",
                      IMPORTTRAIL_WIKI_MODEL="mock-model", GEMINI_API_KEY="not-a-real-key",
                      IMPORTTRAIL_WIKI_RPM="100000", IMPORTTRAIL_WIKI_MAX_RPM="100000",
                      IMPORTTRAIL_WIKI_DIR=os.path.join(sys.argv[1], "wiki"),
                      IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL="1")
    import uvicorn

    from importtrail.api import app as app_api
    from importtrail.api import wiki as wiki_api

    if len(sys.argv) > 2:
        MockModel.saved = saved_answers(sys.argv[2])
        MockModel.pages = saved_pages(sys.argv[2])
    wiki_api.make_provider = lambda _model: MockModel()
    app_api.chat_provider = lambda *_args, **_kwargs: MockModel()
    app = app_api.app
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
