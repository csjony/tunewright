"""The demo page cleans text in JavaScript before its model reads it; it has to come out the same."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_etl import TRICKY

from tunewright.text import ticket_text

APP = Path(__file__).resolve().parents[1] / "demo" / "app.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_page_cleans_text_like_the_api() -> None:
    source = APP.read_text(encoding="utf-8")
    start = source.index("const CLEAN_RULES")
    code = source[start : source.index("\n}\n", source.index("function ticketText")) + 3]
    code += f"console.log(JSON.stringify({json.dumps(TRICKY)}.map(([s, b]) => ticketText(s, b))));"
    got = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout
    assert json.loads(got) == [ticket_text(s, b) for s, b in TRICKY]
