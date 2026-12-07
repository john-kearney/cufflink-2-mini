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
    assert bundle["version"] in ("1.7.0", "1.8.0", "1.9.0", "2.0.0", "3.0.0", "4.0.0", "5.0.0", "6.0.0")
    assert len(bundle["models_20"]) >= 45
    assert len(bundle["eigen_axes_12"]) == 12
    assert len(bundle["rosetta_battery_40"]) == 40
    assert bundle.get("razor_exp44") is not None
    assert bundle.get("mythbuster_exp45") is not None

    findings = bundle["subsequent_findings_10"]
    assert len(findings) >= 18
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
    assert len(inv["cli_tools"]) >= 6
    assert len(inv["sdk_modules"]) >= 11
    assert len(inv["cartridges"]) >= 6
    assert len(inv["figures"]) >= 18
    assert len(inv["datasets"]) >= 41

    index_html = (ROOT / "eccs_wiki" / "static" / "index.html").read_text(encoding="utf-8")
    for view_id in ("view-atlas", "view-pocket", "view-weightgit", "view-axes", "view-rosetta", "view-findings", "view-workbench"):
        assert f'id="{view_id}"' in index_html
    assert 'id="eccs-kinetic-video"' in index_html
    assert (ROOT / "eccs_wiki" / "static" / "brand" / "eccs_manifold_unbending.mp4").exists()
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


def test_weightgit_and_clubhouse_http_api() -> None:
    from functools import partial
    from http.server import ThreadingHTTPServer
    import threading
    import urllib.request
    from eccs_wiki.server import ECCSWikiHandler, STATIC_DIR

    def _post_json(url: str, payload: dict) -> dict:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    handler = partial(ECCSWikiHandler, directory=str(STATIC_DIR))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        st0 = _post_json(f"{base_url}/api/wgit/reset", {})
        assert len(st0["lab_audit"]["ci_reports"]) >= 5
        assert "pr_105_helpful_chat_polish" in st0["lab_audit"]["quarantined_pr_ids"]

        st_merge = _post_json(
            f"{base_url}/api/wgit/merge",
            {"strategy": "lowdin", "enforce_ci_gate": True},
        )
        mr = st_merge["merge_result"]
        assert "pr_105_helpful_chat_polish" in mr["quarantined_pr_ids"]
        assert float(mr["max_off_diag_write_cos_after"]) < 1e-3

        st_rev = _post_json(
            f"{base_url}/api/wgit/revert",
            {"pr_id": "pr_103_python_invariants"},
        )
        assert "reverted:pr_103_python_invariants" in st_rev["revert_result"]["merged_pr_ids"]

        st_reb = _post_json(
            f"{base_url}/api/wgit/rebase",
            {"target_base_model_id": "meta-llama/Llama-3.1-8B-Instruct"},
        )
        assert st_reb["clubhouse"]["active_base_model"] == "meta-llama/Llama-3.1-8B-Instruct"
        assert st_reb["clubhouse"]["last_rebase"]["raw_safetensors_check"]["compatible"] is False

        st_diff = _post_json(
            f"{base_url}/api/wgit/learn_from_diffs",
            {"preset": "staff_rust_minimalist", "target_architecture": "Mistral-7B-Instruct-v0.3"},
        )
        assert st_diff["num_diff_pairs"] >= 3
        assert len(st_diff["export_bundle"]["zip_base64"]) > 500

        st_dec = _post_json(
            f"{base_url}/api/wgit/decompile_demo",
            {"preset": "rlvr_abliterated_24l", "unbake_axes": ["Y_verbose"]},
        )
        assert st_dec["before_after_telemetry"]["after"]["reasoning_bloat_ratio"] < st_dec["before_after_telemetry"]["before"]["reasoning_bloat_ratio"]

        st_lease = _post_json(
            f"{base_url}/api/wgit/lease_demo",
            {"rank_r": 4, "arm_tripwire": True},
        )
        assert st_lease["stages"]["3_signed_key_unlock"]["restored_w_down_cosine"] > 0.99999

        _post_json(f"{base_url}/api/wgit/reset", {})
    finally:
        srv.shutdown()
        srv.server_close()
