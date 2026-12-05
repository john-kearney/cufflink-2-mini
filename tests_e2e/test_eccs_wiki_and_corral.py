"""End-to-end verification tests for ECCS Wiki 5-page home, project inventory, and Corral frontier harness."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_eccs_wiki_bundle_and_five_page_home() -> None:
    from eccs_wiki.build_wiki_data import build_atlas_bundle

    bundle = build_atlas_bundle()
    assert bundle["version"] == "1.6.0"
    assert len(bundle["models_20"]) >= 20
    assert len(bundle["eigen_axes_12"]) == 12
    assert len(bundle["rosetta_battery_40"]) == 40

    findings = bundle["subsequent_findings_10"]
    assert len(findings) == 10
    for f in findings:
        assert f["id"]
        assert f["title"]
        assert f["headline_metric"]
        assert f["prior_bottleneck"]
        assert f["eccs_unlock"]
        assert len(f["empirical_highlights"]) >= 2
        assert len(f["applications_built"]) >= 1
        assert "\u2014" not in json.dumps(f)

    inv = bundle["project_inventory"]
    assert len(inv["cli_tools"]) == 3
    assert len(inv["sdk_modules"]) >= 9
    assert len(inv["cartridges"]) == 6
    assert len(inv["figures"]) >= 18
    assert len(inv["datasets"]) >= 37

    index_html = (ROOT / "eccs_wiki" / "static" / "index.html").read_text(encoding="utf-8")
    for view_id in ("view-atlas", "view-axes", "view-rosetta", "view-findings", "view-workbench"):
        assert f'id="{view_id}"' in index_html
    assert "\u2014" not in index_html


def test_corral_experiment31_dry_audit() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "31_corral_frontier_blackbox_atlas.py"), "--dry-run-audit"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY_AUDIT_OK_CORRAL31" in proc.stdout


def test_eccs_wiki_http_handler_routes() -> None:
    from functools import partial
    from http.server import ThreadingHTTPServer
    import threading
    import urllib.request
    from eccs_wiki.server import ECCSWikiHandler, STATIC_DIR

    handler = partial(ECCSWikiHandler, directory=str(STATIC_DIR))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r1:
            assert r1.status == 200
            body = r1.read().decode("utf-8")
            assert "Subsequent Findings" in body
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/visuals/fig0_cufflink_architecture_overview.png", timeout=5.0) as r2:
            assert r2.status == 200
            assert len(r2.read()) > 1000
    finally:
        srv.shutdown()
        srv.server_close()
