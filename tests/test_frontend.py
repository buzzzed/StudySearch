"""Static checks on the shipped pages: scripts must parse (a quote typo once blanked the share page), no CDN dependencies."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parents[1] / "studysearch" / "web"
PAGES = ["index.html", "shared.html", "landing.html"]


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
@pytest.mark.parametrize("page", PAGES)
def test_inline_scripts_parse(page, tmp_path):
    html = (WEB / page).read_text()
    for i, body in enumerate(re.findall(r"<script>([\s\S]*?)</script>", html)):
        f = tmp_path / f"s{i}.js"
        f.write_text(f"new Function({__import__('json').dumps(body)});")
        r = subprocess.run(["node", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{page} script {i}: {r.stderr[:300]}"


@pytest.mark.parametrize("page", ["index.html", "shared.html"])
def test_no_unused_third_party_scripts(page):
    assert not re.search(r"<script[^>]+src=", (WEB / page).read_text())


def test_reset_flow_never_displays_a_token():
    html = (WEB / "index.html").read_text()
    assert "d.token" not in html.split("async function requestReset")[1].split("async function doReset")[0]
    assert "#reset=" in html and "history.replaceState" in html
