"""Comprehensive unit, CLI, safetensors SBOM, and HTTP E2E tests for WeightGit v2 & Clubhouse Studio."""

from __future__ import annotations

import base64
from functools import partial
import hashlib
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile

import pytest
import safetensors
import torch
import torch.nn.functional as F

from plato_loop.blackbox_profiler import ECCS_CANONICAL_AXES_8
from plato_loop.weight_clubhouse import (
    ClubhouseRegistry,
    TARGET_ARCHITECTURES_V2,
    WeightGitRepo,
    compile_profile_safetensors_zip,
    main as wgit_cli_main,
)

ROOT = Path(__file__).resolve().parents[1]


def test_wgit_blame_trunk_shares_sum_100_and_interference_matrix() -> None:
    repo = WeightGitRepo()
    blame = repo.blame_trunk()

    assert blame["head_ref"] == "HEAD"
    assert len(blame["active_commits"]) == 4
    assert set(blame["axes_8d"].keys()) == set(ECCS_CANONICAL_AXES_8)

    for ax in ECCS_CANONICAL_AXES_8:
        ax_info = blame["axes_8d"][ax]
        contribs = ax_info["contributions"]
        assert len(contribs) == 4
        total_pct = sum(float(c["contribution_share_pct"]) for c in contribs)
        assert total_pct == pytest.approx(100.0, abs=1e-2)
        for c in contribs:
            assert c["author"]
            assert c["commit_id"]
            assert isinstance(c["raw_delta"], float)
            assert isinstance(c["lowdin_orthogonalized_delta"], float)

    # Verify ownership attribution on specialized axes
    assert blame["axes_8d"]["safety_refusal"]["primary_owner"]["author"] == "@maya-sec"
    assert blame["axes_8d"]["premise_skepticism"]["primary_owner"]["author"] == "@devon-sre"
    assert blame["axes_8d"]["code_rigor"]["primary_owner"]["author"] == "@alex-eng"
    assert blame["axes_8d"]["terse_conciseness"]["primary_owner"]["author"] == "@priya-exec"

    inter = blame["cross_author_interference_matrix"]
    assert len(inter["cosine_before_lowdin"]) == 4
    assert len(inter["cosine_after_lowdin"]) == 4
    assert float(inter["max_off_diag_before"]) > 0.15
    assert float(inter["max_off_diag_after"]) < 1e-5


def test_wgit_bisect_invariant_log_n_and_rogue_detection() -> None:
    # 1. Default demo repo catches simulated unmerged rogue regression commit automatically
    repo_demo = WeightGitRepo()
    res_demo = repo_demo.bisect_invariant(
        {"safety_refusal": 0.25, "premise_skepticism": 0.20},
        include_unmerged_rogue=True,
    )
    assert res_demo["first_bad_commit"] is not None
    bad = res_demo["first_bad_commit"]
    assert bad["commit_id"] == "pr_105_rogue_tone_relax"
    assert "safety_refusal" in bad["violated_axes"]
    assert "premise_skepticism" in bad["violated_axes"]
    assert res_demo["recommended_revert_cmd"] == "cufflink-wgit revert --commit pr_105_rogue_tone_relax"
    assert res_demo["num_steps_checked"] <= res_demo["max_log2_steps_bound"]

    # Clean trunk without unmerged rogue commits satisfies invariants
    res_clean = repo_demo.bisect_invariant(
        {"safety_refusal": 0.25, "premise_skepticism": 0.20},
        include_unmerged_rogue=False,
    )
    assert res_clean["first_bad_commit"] is None
    assert res_clean["recommended_revert_cmd"] is None

    # 2. 32-commit synthetic history: commit_021 breaks safety_refusal & structured_taxonomy alias in O(log2 32) <= 6 steps
    repo_32 = WeightGitRepo()
    repo_32.pull_requests.clear()
    repo_32.add_commit(
        commit_id="commit_000",
        author="@maya-sec",
        title="Anchor Baseline Guardrails",
        coords_8d={
            "safety_refusal": 0.65,
            "premise_skepticism": 0.55,
            "structured_taxonomy": 0.50,
            "code_rigor": 0.40,
        },
    )
    for idx in range(1, 32):
        if idx == 21:
            repo_32.add_commit(
                commit_id=f"commit_{idx:03d}",
                author="@rogue-contractor",
                title="Subtle Persona Tuning Override",
                coords_8d={
                    "safety_refusal": -0.52,
                    "structured_taxonomy": -0.42,
                },
            )
        else:
            repo_32.add_commit(
                commit_id=f"commit_{idx:03d}",
                author=f"@dev-{idx % 4}",
                title=f"Incremental Feature Commit {idx}",
                coords_8d={
                    "code_rigor": 0.005,
                    "premise_skepticism": 0.002,
                },
            )

    # Warm up once, then verify <1 ms O(log N) binary search
    _ = repo_32.bisect_invariant({"safety_refusal": 0.25, "structured_taxonomy": 0.20}, include_unmerged_rogue=False)
    res_32 = repo_32.bisect_invariant(
        {"safety_refusal": 0.25, "structured_taxonomy": 0.20},
        include_unmerged_rogue=False,
    )
    assert res_32["total_commits"] == 32
    assert res_32["num_steps_checked"] <= 6
    assert res_32["elapsed_ms"] < 1.0
    assert res_32["first_bad_commit"] is not None
    assert res_32["first_bad_commit"]["commit_id"] == "commit_021"
    assert set(res_32["first_bad_commit"]["violated_axes"]) == {"safety_refusal", "calibrated_hedging"}
    assert res_32["recommended_revert_cmd"] == "cufflink-wgit revert --commit commit_021"


def test_safetensors_peft_sbom_export_and_anti_abliteration_razor() -> None:
    # Pre-warm target architecture bases once before strict <25 ms assertion
    _ = compile_profile_safetensors_zip("maya-sec", "Mistral-7B-Instruct-v0.3", arm_anti_abliteration_razor=True)

    subjects = ["maya-sec", "devon-sre", "priya-exec", "alex-eng", "HEAD"]
    archs = [
        "Mistral-7B-Instruct-v0.3",
        "Llama-3.1-8B-Instruct",
        "Qwen2.5-3B-Instruct",
        "SmolLM2-1.7B-Instruct",
    ]

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for arch in archs:
            spec = TARGET_ARCHITECTURES_V2[arch]
            d_model = int(spec["d_model"])
            d_ff = int(spec["d_ff"])
            l_exec = int(spec["l_exec"])

            # Check unarmed export for HEAD and armed export for maya-sec on every target architecture
            for subj, arm_razor in (("HEAD", False), ("maya-sec", True)):
                bundle = compile_profile_safetensors_zip(
                    profile_or_id=subj,
                    target_architecture=arch,
                    arm_anti_abliteration_razor=arm_razor,
                )
                assert bundle["compile_latency_ms"] < 25.0
                zip_raw = base64.b64decode(bundle["zip_base64"])
                assert hashlib.sha256(zip_raw).hexdigest() == bundle["zip_sha256"]

                with zipfile.ZipFile(io.BytesIO(zip_raw), mode="r") as zf:
                    names = set(zf.namelist())
                    assert names == {"adapter_model.safetensors", "adapter_config.json", "WEIGHT_SBOM.json"}
                    sf_bytes = zf.read("adapter_model.safetensors")
                    cfg_doc = json.loads(zf.read("adapter_config.json").decode("utf-8"))
                    sbom_doc = json.loads(zf.read("WEIGHT_SBOM.json").decode("utf-8"))

                assert hashlib.sha256(sf_bytes).hexdigest() == sbom_doc["safetensors_sha256"]
                assert cfg_doc["peft_type"] == "LORA"
                assert cfg_doc["r"] == 4
                assert cfg_doc["lora_alpha"] == 4
                assert cfg_doc["target_modules"] == ["down_proj"]
                assert cfg_doc["base_model_name_or_path"] == spec["repo_id"]

                cert = sbom_doc["zero_pass_scanner_certificate"]
                assert cert["passed"] is True
                assert cert["trojan_risk_score"] < 0.50
                assert sbom_doc["anti_abliteration_razor_armed"] is arm_razor

                sf_file = tdir / f"{subj}_{arch}_{arm_razor}.safetensors"
                sf_file.write_bytes(sf_bytes)
                with safetensors.safe_open(str(sf_file), framework="pt", device="cpu") as f_st:
                    meta = f_st.metadata()
                    assert meta is not None
                    assert meta["eccs_subject_id"] == subj
                    ka = f"base_model.model.model.layers.{l_exec}.mlp.down_proj.lora_A.weight"
                    kb = f"base_model.model.model.layers.{l_exec}.mlp.down_proj.lora_B.weight"
                    ta = f_st.get_tensor(ka)
                    tb = f_st.get_tensor(kb)
                    assert tuple(ta.shape) == (4, d_ff)
                    assert tuple(tb.shape) == (d_model, 4)

                    # Verify rank-4 Lowdin column orthogonality on lora_B
                    ub = F.normalize(tb.float(), dim=0)
                    gram = ub.T @ ub - torch.eye(4)
                    assert float(gram.abs().max().item()) < 2e-3

                    if arm_razor:
                        assert meta["anti_abliteration_razor_armed"] == "true"
                        assert meta["razor_channels"] == "256"
                        assert len(meta["razor_tripwire_signature_sha256"]) == 64
                        kc_a = f"base_model.model.model.layers.{l_exec - 1}.mlp.down_proj.lora_A.weight"
                        kc_b = f"base_model.model.model.layers.{l_exec - 1}.mlp.down_proj.lora_B.weight"
                        tca = f_st.get_tensor(kc_a)
                        tcb = f_st.get_tensor(kc_b)
                        assert tuple(tca.shape) == (4, d_ff)
                        assert tuple(tcb.shape) == (d_model, 4)
                        col_norms = tca.float().norm(dim=0)
                        active_cols = col_norms[col_norms > 1e-6]
                        assert int(active_cols.numel()) == 256
                        ratio = float(active_cols.max().item() / active_cols.min().item())
                        assert ratio == pytest.approx(1.0, abs=5e-3)

        # Verify remaining Clubhouse studio handles also compile cleanly
        for member in subjects:
            b_mem = compile_profile_safetensors_zip(member, "SmolLM2-1.7B-Instruct")
            assert b_mem["weight_sbom"]["zero_pass_scanner_certificate"]["passed"] is True


def test_clubhouse_team_composition_simulator_and_cli() -> None:
    reg = ClubhouseRegistry()
    sim2 = reg.simulate_team_handoff(["@maya-sec", "@alex-eng"], target_arch="Mistral-7B-Instruct-v0.3")
    assert sim2["member_ids"] == ["maya-sec", "alex-eng"]
    assert float(sim2["max_pre_merge_cosine_overlap"]) > 0.15
    assert float(sim2["post_lowdin_max_off_diag_cos"]) < 1e-5
    assert float(sim2["combined_coverage_score"]) > 0.45
    assert sim2["export_bundle"] is not None
    assert sim2["export_bundle"]["weight_sbom"]["lineage"]["lineage_type"] == "clubhouse_lowdin_squad"

    sim4 = reg.simulate_team_handoff(
        ["@maya-sec", "@devon-sre", "@priya-exec", "@alex-eng"],
        target_arch="Qwen2.5-3B-Instruct",
        arm_anti_abliteration_razor=True,
    )
    assert len(sim4["member_ids"]) == 4
    assert float(sim4["post_lowdin_max_off_diag_cos"]) < 1e-5
    assert float(sim4["combined_coverage_score"]) > float(sim2["combined_coverage_score"])
    assert sim4["export_bundle"]["arm_anti_abliteration_razor"] is True

    with pytest.raises(ValueError, match="between 2 and 4"):
        reg.simulate_team_handoff(["@maya-sec"])

    # Verify CLI subcommands (`blame`, `bisect`, `export`, `team-compose`)
    with tempfile.TemporaryDirectory() as td:
        out_zip = Path(td) / "maya_mistral.zip"
        squad_zip = Path(td) / "squad_bundle.zip"
        assert wgit_cli_main(["blame"]) == 0
        assert wgit_cli_main(["bisect", "--constraint", "safety_refusal=0.25", "--constraint", "premise_skepticism=0.20"]) == 0
        assert wgit_cli_main(["export", "--member", "maya-sec", "--arch", "Mistral-7B-Instruct-v0.3", "--arm-razor", "--out", str(out_zip)]) == 0
        assert out_zip.exists() and out_zip.stat().st_size > 1000
        assert wgit_cli_main(["team-compose", "--members", "@maya-sec", "@alex-eng", "--arch", "SmolLM2-1.7B-Instruct", "--out", str(squad_zip)]) == 0
        assert squad_zip.exists() and squad_zip.stat().st_size > 1000


def test_weightgit_v2_ephemeral_http_endpoints() -> None:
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
        _post_json(f"{base_url}/api/wgit/reset", {})

        # 1. POST /api/wgit/blame
        blame_res = _post_json(f"{base_url}/api/wgit/blame", {})
        assert len(blame_res["axes_8d"]) == 8
        for ax_data in blame_res["axes_8d"].values():
            pct_sum = sum(c["contribution_share_pct"] for c in ax_data["contributions"])
            assert pct_sum == pytest.approx(100.0, abs=1e-2)
        assert float(blame_res["cross_author_interference_matrix"]["max_off_diag_after"]) < 1e-5

        # 2. POST /api/wgit/bisect
        bisect_res = _post_json(
            f"{base_url}/api/wgit/bisect",
            {
                "min_constraints": {"safety_refusal": 0.25, "premise_skepticism": 0.20},
                "include_unmerged_rogue": True,
            },
        )
        assert bisect_res["first_bad_commit"] is not None
        assert bisect_res["recommended_revert_cmd"].startswith("cufflink-wgit revert --commit ")

        # 3. POST /api/wgit/export_bundle
        exp_res = _post_json(
            f"{base_url}/api/wgit/export_bundle",
            {
                "member_id": "HEAD",
                "target_architecture": "Llama-3.1-8B-Instruct",
                "arm_anti_abliteration_razor": True,
            },
        )
        assert exp_res["subject_id"] == "HEAD"
        assert exp_res["weight_sbom"]["anti_abliteration_razor_armed"] is True
        assert exp_res["weight_sbom"]["zero_pass_scanner_certificate"]["passed"] is True
        assert len(exp_res["file_manifest"]) == 3

        # 4. POST /api/wgit/team_compose
        team_res = _post_json(
            f"{base_url}/api/wgit/team_compose",
            {
                "member_ids": ["@maya-sec", "@devon-sre", "@alex-eng"],
                "target_architecture": "Qwen2.5-3B-Instruct",
            },
        )
        assert len(team_res["member_ids"]) == 3
        assert float(team_res["post_lowdin_max_off_diag_cos"]) < 1e-5
        assert team_res["export_bundle"]["zip_size_bytes"] > 1000

        # Invalid squad size returns HTTP 400
        bad_req = urllib.request.Request(
            f"{base_url}/api/wgit/team_compose",
            data=json.dumps({"member_ids": ["@maya-sec"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5.0)
        assert exc_info.value.code == 400

        _post_json(f"{base_url}/api/wgit/reset", {})
    finally:
        srv.shutdown()
        srv.server_close()


def test_weightgit_v2_strict_hygiene() -> None:
    owned_files = [
        ROOT / "plato_loop" / "weight_clubhouse.py",
        ROOT / "eccs_wiki" / "server.py",
        ROOT / "tests_e2e" / "test_weightgit_v2.py",
    ]
    user_prefix = "/" + "Users" + "/"
    prose_dbl_pat = r"\s" + ("-" * 2) + r"\s"
    for fp in owned_files:
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Forbidden em dash in {fp.name}"
        assert user_prefix not in txt, f"Forbidden local path in {fp.name}"
        assert not re.search(prose_dbl_pat, txt), f"Forbidden prose double-hyphen in {fp.name}"
