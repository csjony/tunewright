"""Builds the demo page from this run's reports and real answers from the serving API.

Usage: python demo/build.py <api-url> <api-key> <out-dir>
"""

import html
import json
import sys
import urllib.request
from pathlib import Path

import markdown

HERE = Path(__file__).parent


def classify(api: str, key: str, tickets: list[dict]) -> list[dict]:
    req = urllib.request.Request(
        f"{api}/v1/classify",
        data=json.dumps({"tickets": tickets}).encode(),
        headers={"content-type": "application/json", "x-api-key": key},
    )
    # The local API the workflow started.
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["results"]


def main() -> None:
    api, key, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    tickets = json.loads((HERE / "tickets.json").read_text())
    results = classify(api, key, tickets)
    rows = "".join(
        f"<tr><td><b>{html.escape(t['subject'])}</b><br><span class='muted'>{html.escape(t['body'])}</span></td>"
        f"<td>{html.escape(r['category'].replace('_', ' '))}</td><td class='conf'>{r['confidence']:.0%}</td>"
        f"<td>{'<span class=flag>Needs a person</span>' if r['needs_review'] else 'Routed'}</td></tr>"
        for t, r in zip(tickets, results, strict=True)
    )
    reports = "".join(
        markdown.markdown(Path(f"reports/{name}.md").read_text(), extensions=["tables"]) for name in ("eval", "profile")
    )
    page = (HERE / "index.html").read_text().replace("{{ROWS}}", rows).replace("{{REPORTS}}", reports)
    (out / "index.html").write_text(page)
    (out / "demo.css").write_text((HERE / "demo.css").read_text())


if __name__ == "__main__":
    main()
