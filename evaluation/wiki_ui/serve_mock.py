"""Serve the API with the wiki on and a mocked model, for browser checks. No external calls.

python evaluation/wiki_ui/serve_mock.py CACHE_DIR
"""

from __future__ import annotations

import json
import os
import sys


class MockModel:
    name, model, is_remote = "gemini", "mock-model", True

    def generate(self, messages) -> str:
        data = json.loads(messages[-1].content)
        if "pages" in data:
            return json.dumps({"pages": [{"id": p["id"], "title": p["current_title"],
                                          "summary": "Mocked summary used to check the layout."}
                                         for p in data["pages"]]})
        cites = [item["id"] for item in data["evidence"]]
        body = lambda n: (f"Mocked explanation for layout checking. This paragraph stands where a beginner "
                          f"friendly description of the code would be, with a citation [{cites[n % len(cites)]}].")
        return json.dumps({"summary": body(0), "sections": [
            {"heading": "What this part does", "body": body(1) + "\n\n" + body(2)},
            {"heading": "How a request moves through it", "body": body(3)}]})


def main() -> None:
    os.environ.update(LOCALAPPDATA=sys.argv[1], XDG_CACHE_HOME=sys.argv[1], IMPORTTRAIL_WIKI="1",
                      IMPORTTRAIL_WIKI_MODEL="mock-model", GEMINI_API_KEY="not-a-real-key",
                      IMPORTTRAIL_WIKI_RPM="100000", IMPORTTRAIL_WIKI_MAX_RPM="100000",
                      IMPORTTRAIL_WIKI_DIR=os.path.join(sys.argv[1], "wiki"))
    import uvicorn

    from importtrail.api import wiki as wiki_api
    from importtrail.api.app import app

    wiki_api.make_provider = lambda _model: MockModel()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
