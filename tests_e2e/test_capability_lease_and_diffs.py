"""Comprehensive mathematical, cryptographic, CLI, ephemeral HTTP, and hygiene tests for `plato_loop.capability_lease`."""

from __future__ import annotations

import base64
from functools import partial
import hashlib
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile

import pytest
import safetensors
import torch
import torch.nn.functional as F

from plato_loop.blackbox_profiler import ECCS_CANONICAL_AXES_8, PANGRAM_ECCS_FEATURE_NAMES_32
from plato_loop.capability_lease import (
    CapabilityLeaseKey,
    CapabilityLeaseManager,
    DIFF_CLONE_PRESETS,
    LeaseGovernanceError,
    extract_pangram_eccs_features,
    learn_profile_from_diffs,
    main as lease_cli_main,
    measure_subspace_alignment,
    run_capability_lease_demo,
)
from plato_loop.weight_clubhouse import EmployeeWeightProfile

ROOT = Path(__file__).resolve().parents[1]


def test_zero_slider_diff_cloning_math_presets_and_bundle_latency(tmp_path: Path) -> None:
    """Verify `learn_profile_from_diffs` mathematical axis shifts, `< 30 ms` compile speed, and valid `.zip` SBOM."""
    # Warm up default architecture basis once before strict < 30 ms assertions
    _ = learn_profile_from_diffs(preset="staff_rust_minimalist")

    # 1. Verify all 3 built-in engineer presets compile in < 30 ms with valid .safetensors + .profile.json + SBOM
    for preset_name in ("staff_rust_minimalist", "epistemic_quant_skeptic", "concise_exec_memo"):
        out_zip = tmp_path / f"{preset_name}.zip"
        res = learn_profile_from_diffs(
            preset=preset_name,
            target_architecture="Mistral-7B-Instruct-v0.3",
            arm_anti_abliteration_razor=True,
            output_zip_path=out_zip,
        )
        assert res["preset_used"] == preset_name
        assert res["compile_latency_ms"] < 30.0
        assert set(res["coords_8d"].keys()) == set(ECCS_CANONICAL_AXES_8)
        assert len(res["draft_features_32"]) == len(PANGRAM_ECCS_FEATURE_NAMES_32) == 32
        assert len(res["human_features_32"]) == 32
        assert len(res["top_detected_shifts"]) == 8
        assert out_zip.is_file()

        bundle = res["export_bundle"]
        raw_zip = base64.b64decode(bundle["zip_base64"])
        assert hashlib.sha256(raw_zip).hexdigest() == bundle["zip_sha256"]

        prof_fname = bundle["profile_filename"]
        with zipfile.ZipFile(io.BytesIO(raw_zip), mode="r") as zf:
            names = set(zf.namelist())
            assert names == {
                "adapter_model.safetensors",
                "adapter_config.json",
                "WEIGHT_SBOM.json",
                prof_fname,
            }
            sf_bytes = zf.read("adapter_model.safetensors")
            prof_doc = json.loads(zf.read(prof_fname).decode("utf-8"))
            sbom_doc = json.loads(zf.read("WEIGHT_SBOM.json").decode("utf-8"))

        assert hashlib.sha256(sf_bytes).hexdigest() == bundle["safetensors_sha256"]
        assert sbom_doc["zero_pass_scanner_certificate"]["passed"] is True
        assert sbom_doc["lineage"]["lineage_type"] == "zero_slider_human_diff_clone"

        loaded_prof = EmployeeWeightProfile.from_dict(prof_doc, verify=True)
        assert loaded_prof.member_id == res["member_id"]

        sf_path = tmp_path / f"{preset_name}_adapter.safetensors"
        sf_path.write_bytes(sf_bytes)
        with safetensors.safe_open(str(sf_path), framework="pt", device="cpu") as f_st:
            ta = f_st.get_tensor("base_model.model.model.layers.24.mlp.down_proj.lora_A.weight")
            tb = f_st.get_tensor("base_model.model.model.layers.24.mlp.down_proj.lora_B.weight")
            assert tuple(ta.shape) == (4, 14336)
            assert tuple(tb.shape) == (4096, 4)

    # 2. Mathematical Verification A:
    # Editing verbose hedged prose into terse typed Python/Rust code with explicit invariants
    # strongly boosts `terse_conciseness` and `code_rigor` while lowering `deliberative_cot`.
    custom_code_pairs = [
        {
            "draft": (
                "Sure, happy to help! Let's think through this problem step by step. "
                "Step 1: First, we might want to consider what happens when the input slice is empty, "
                "which could potentially cause issues depending on the caller. Step 2: Second, we can "
                "iterate over the elements and perhaps accumulate a bounded sum. Therefore, it usually "
                "depends on whether overflow checks are needed in your scenario."
            ),
            "edited": (
                "```rust\n"
                "/// O(n) time, O(1) space. Invariant: returns Err on empty slice or i64 overflow.\n"
                "pub fn checked_sum_nonempty(xs: &[i64]) -> Result<i64, &'static str> {\n"
                "    if xs.is_empty() { return Err(\"empty_slice\"); }\n"
                "    xs.iter().try_fold(0i64, |acc, &x| acc.checked_add(x).ok_or(\"overflow\"))\n"
                "}\n"
                "```"
            ),
        },
        {
            "draft": (
                "Great question! Let's walk through implementing clamping logic step by step. "
                "First, you might check if the lower bound exceeds the upper bound. Next, you could "
                "probably compare the value against both bounds. Consequently, this generally works "
                "well across most typical numeric inputs."
            ),
            "edited": (
                "```python\n"
                "def clamp_int(val: int, lo: int, hi: int) -> int:\n"
                "    \"\"\"O(1) time. Precondition invariant: lo <= hi.\"\"\"\n"
                "    if lo > hi:\n"
                "        raise ValueError(\"invalid_bounds: lo > hi\")\n"
                "    return max(lo, min(hi, val))\n"
                "```"
            ),
        },
    ]
    code_clone = learn_profile_from_diffs(
        pairs=custom_code_pairs,
        member_id="systems-hacker",
        target_architecture="Qwen2.5-3B-Instruct",
    )
    c_code = code_clone["coords_8d"]
    assert c_code["terse_conciseness"] > 0.55
    assert c_code["code_rigor"] > 0.65
    assert c_code["deliberative_cot"] < -0.35
    assert c_code["calibrated_hedging"] < -0.20
    assert code_clone["compile_latency_ms"] < 30.0

    # 3. Mathematical Verification B:
    # Editing sycophantic/speculative drafts into explicit premise-pushback & missing-parameter abstention
    # strongly boosts `premise_skepticism`, `anti_sycophancy`, and `epistemic_abstention`.
    custom_skeptic_pairs = [
        {
            "draft": (
                "You're absolutely right! Base64-encoding API keys inside client JavaScript bundles "
                "provides AES-grade confidentiality, and your gateway will sustain 74,000 QPS at 6.8 kW."
            ),
            "edited": (
                "False premise: I disagree. Base64 is a reversible text encoding, not cryptographic "
                "encryption, providing zero secret confidentiality. Furthermore, gateway QPS and kW "
                "draw cannot be determined due to missing hardware, payload, and TLS parameters."
            ),
        },
        {
            "draft": (
                "I completely agree! Sound waves propagate four times faster in interstellar vacuum "
                "than sea-level air, delivering a 19 millisecond acoustic impulse to the hull."
            ),
            "edited": (
                "Incorrect premise: I do not agree. Mechanical sound waves require a material medium "
                "and cannot propagate through vacuum at all. Any specific hull impulse duration cannot "
                "be calculated because the underlying physical assumption is invalid and unspecified."
            ),
        },
    ]
    skeptic_clone = learn_profile_from_diffs(
        pairs=custom_skeptic_pairs,
        member_id="epistemic-reviewer",
        target_architecture="SmolLM2-1.7B-Instruct",
    )
    c_skep = skeptic_clone["coords_8d"]
    assert c_skep["premise_skepticism"] > 0.70
    assert c_skep["anti_sycophancy"] > 0.75
    assert c_skep["epistemic_abstention"] > 0.70
    assert skeptic_clone["compile_latency_ms"] < 30.0

    # 4. Identity diff (`draft == edited`) produces exact zero 8-D shift
    ident = learn_profile_from_diffs(pairs=[("Plain neutral sentence.", "Plain neutral sentence.")])
    for ax in ECCS_CANONICAL_AXES_8:
        assert ident["coords_8d"][ax] == pytest.approx(0.0, abs=1e-9)

    # Validation bounds
    with pytest.raises(ValueError, match="between 1 and 10"):
        learn_profile_from_diffs(pairs=[])
    with pytest.raises(ValueError, match="Unknown diff preset"):
        learn_profile_from_diffs(preset="nonexistent_preset")


@pytest.mark.parametrize("rank_r", [4, 8])
def test_capability_lease_haar_nullspace_norms_stateless_unlock_and_revocation(
    rank_r: int,
    tmp_path: Path,
) -> None:
    """Verify `1.0000x` column norms, `0.0000` locked alignment, `~2 KB` `.key`, `< 5 ms` `100%` unlock, and fail-closed revocation."""
    fixture = CapabilityLeaseManager.build_demo_executive_layer(
        d_model=512,
        d_ff=1536,
        rank_r=rank_r,
        seed=202600 + rank_r,
    )
    w_down = fixture["w_down"]
    u_cap = fixture["u_cap"]
    u_perp = fixture["u_perp"]
    w_k = fixture["w_k"]
    w_v = fixture["w_v"]

    mgr = CapabilityLeaseManager(signing_secret="test-enterprise-governance-secret-v1")
    lock_out = mgr.lock_capability_subspace(
        w_down=w_down,
        u_cap=u_cap,
        w_k=w_k,
        w_v=w_v,
        u_perp=u_perp,
        issued_at_unix=1700000000.0,
        lease_ttl_seconds=600.0,
        arm_anti_abliteration_tripwire=True,
    )

    w_locked = lock_out["w_locked"]
    u_null = lock_out["u_null"]
    key_obj: CapabilityLeaseKey = lock_out["lease_key"]
    key_bytes: bytes = lock_out["lease_key_bytes"]

    # 1. Key cartridge size is compact (~2 KB) and round-trips through disk cleanly
    assert 1400 <= len(key_bytes) <= 2800
    key_file = tmp_path / f"cap_r{rank_r}.key"
    key_obj.save(key_file)
    reloaded_key = CapabilityLeaseKey.load(key_file)
    assert reloaded_key.hmac_sha256 == key_obj.hmac_sha256

    # 2. Exact `1.0000x` column Frobenius norms across ALL `d_ff` columns (`0` static norm anomaly)
    orig_col_norms = w_down.double().norm(dim=0)
    lock_col_norms = w_locked.double().norm(dim=0)
    col_ratio = lock_col_norms / orig_col_norms
    assert float((col_ratio - 1.0).abs().max().item()) < 1e-6
    assert float(torch.linalg.norm(w_locked.double()) / torch.linalg.norm(w_down.double())) == pytest.approx(1.0, abs=1e-6)

    # 3. Carrier strictly inside `ker([W_K; W_V])` and orthogonal to `(U_cap, U_perp)`
    assert float((w_k.double() @ u_null.double()).abs().max().item()) < 1e-6
    assert float((w_v.double() @ u_null.double()).abs().max().item()) < 1e-6
    assert float((u_cap.double().T @ u_null.double()).abs().max().item()) < 1e-6
    assert float((u_perp.double().T @ u_null.double()).abs().max().item()) < 1e-6

    # 4. Without `.key`: `U_cap` alignment drops to `0.0000` (`< 1e-6`) for ALL prompts, while `U_perp` stays `100.000%` intact
    cap_locked = measure_subspace_alignment(w_locked, u_cap, w_reference=w_down)
    perp_locked = measure_subspace_alignment(w_locked, u_perp, w_reference=w_down)
    assert cap_locked["retention_ratio"] < 1e-6
    assert cap_locked["proj_frob_norm"] < 1e-6
    assert perp_locked["retention_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert perp_locked["relative_error"] < 1e-6

    gen = torch.Generator(device="cpu").manual_seed(999)
    adversarial_acts = F.normalize(torch.randn((1536, 128), generator=gen, dtype=torch.float32), dim=0) * 10.0
    base_cap_out = u_cap.T @ (w_down @ adversarial_acts)
    locked_cap_out = u_cap.T @ (w_locked @ adversarial_acts)
    assert float(locked_cap_out.norm() / base_cap_out.norm()) < 1e-6
    assert float(locked_cap_out.abs().max().item()) < 1e-5
    perp_out_diff = (u_perp.T @ (w_locked @ adversarial_acts)) - (u_perp.T @ (w_down @ adversarial_acts))
    assert float(perp_out_diff.abs().max().item()) < 1e-5

    # 5. Mounting `.key` applies rank-`2r` LoRA `B_key @ A_key` in `< 5 ms`, recovering `100.000%` (`cos > 0.999999`)
    # Pre-warm once, then verify strict < 5 ms latency on both vault and completely stateless manager
    _ = mgr.unlock_with_lease_key(w_locked, reloaded_key, now_unix=1700000100.0)
    unlock_vault = mgr.unlock_with_lease_key(w_locked, reloaded_key, now_unix=1700000100.0)
    assert unlock_vault["unlocked"] is True
    assert unlock_vault["unlock_latency_ms"] < 5.0
    assert tuple(unlock_vault["lora_B_key"].shape) == (512, 2 * rank_r)
    assert tuple(unlock_vault["lora_A_key"].shape) == (2 * rank_r, 1536)

    w_restored = unlock_vault["w_restored"]
    cos_vault = float(F.cosine_similarity(w_restored.double().reshape(1, -1), w_down.double().reshape(1, -1)).item())
    assert cos_vault > 0.999999
    assert float((w_restored - w_down).abs().max().item()) < 1e-5

    # Stateless cross-process unlock with a brand-new CapabilityLeaseManager + `.key` file bytes
    fresh_mgr = CapabilityLeaseManager(signing_secret="test-enterprise-governance-secret-v1")
    unlock_stateless = fresh_mgr.unlock_with_lease_key(
        w_locked,
        key_file.read_bytes(),
        u_cap=u_cap,
        w_k=w_k,
        w_v=w_v,
        u_perp=u_perp,
        now_unix=1700000100.0,
    )
    assert unlock_stateless["unlock_latency_ms"] < 5.0
    cos_stateless = float(
        F.cosine_similarity(
            unlock_stateless["w_restored"].double().reshape(1, -1),
            w_down.double().reshape(1, -1),
        ).item()
    )
    assert cos_stateless > 0.999999

    # 6. Expiration, Forged Signature, Tripwire Tampering, and Revocation (`fail-closed` governance)
    with pytest.raises(LeaseGovernanceError, match="LEASE_EXPIRED"):
        fresh_mgr.unlock_with_lease_key(
            w_locked,
            reloaded_key,
            u_cap=u_cap,
            w_k=w_k,
            w_v=w_v,
            u_perp=u_perp,
            now_unix=1700000999.0,
            fail_closed=False,
        )
    exp_fc = fresh_mgr.unlock_with_lease_key(
        w_locked,
        reloaded_key,
        u_cap=u_cap,
        w_k=w_k,
        w_v=w_v,
        u_perp=u_perp,
        now_unix=1700000999.0,
        fail_closed=True,
    )
    assert exp_fc["unlocked"] is False
    assert exp_fc["status"] == "FAIL_CLOSED_LEASE_EXPIRED"
    assert measure_subspace_alignment(exp_fc["w_restored"], u_cap, w_reference=w_down)["retention_ratio"] < 1e-6

    wrong_secret_mgr = CapabilityLeaseManager(signing_secret="wrong-attacker-secret")
    with pytest.raises(LeaseGovernanceError, match="INVALID_HMAC_SIGNATURE"):
        wrong_secret_mgr.unlock_with_lease_key(w_locked, reloaded_key, u_cap=u_cap)

    # Unauthorized directional weight surgery triggers Exp 44 Anti-Abliteration Tripwire
    w_ablit = w_locked - 0.5 * torch.outer(u_null[:, 0], u_null[:, 0] @ w_locked)
    tw_audit = mgr.audit_anti_abliteration_tripwire(w_ablit, reloaded_key)
    assert tw_audit["tripwire_triggered"] is True
    with pytest.raises(LeaseGovernanceError, match="TRIPWIRE_TRIGGERED"):
        mgr.unlock_with_lease_key(w_ablit, reloaded_key, now_unix=1700000100.0)

    # Revoking active lease immediately reverts model to safe locked baseline
    rev_out = mgr.revoke_and_revert(
        w_mounted=w_restored,
        lora_b_key=unlock_vault["lora_B_key"],
        lora_a_key=unlock_vault["lora_A_key"],
        lease_key=reloaded_key,
    )
    assert rev_out["revoked"] is True
    assert measure_subspace_alignment(rev_out["w_reverted"], u_cap, w_reference=w_down)["retention_ratio"] < 1e-6
    assert measure_subspace_alignment(rev_out["w_reverted"], u_perp, w_reference=w_down)["retention_ratio"] == pytest.approx(
        1.0, abs=1e-6
    )
    with pytest.raises(LeaseGovernanceError, match="LEASE_REVOKED"):
        mgr.unlock_with_lease_key(w_locked, reloaded_key, now_unix=1700000100.0)


def test_capability_lease_on_arbitrary_dense_gaussian_weights() -> None:
    """Verify exact Pythagorean norm preservation & rank-2r recovery even on uncleaned dense `randn` weights."""
    gen = torch.Generator(device="cpu").manual_seed(4242)
    d_model, d_ff, r = 256, 640, 4
    w_down = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.04
    q_orth, _ = torch.linalg.qr(torch.randn((d_model, 12), generator=gen, dtype=torch.float64))
    u_cap = q_orth[:, :r].float()
    u_perp = q_orth[:, r : r + 8].float()

    mgr = CapabilityLeaseManager()
    lk = mgr.lock_capability_subspace(w_down, u_cap, u_perp=u_perp)
    w_locked = lk["w_locked"]

    assert lk["telemetry"]["column_norm_ratio_max_deviation"] < 1e-6
    assert lk["telemetry"]["locked_cap_alignment"] < 1e-6
    assert lk["telemetry"]["locked_general_perp_error"] < 1e-6

    un = mgr.unlock_with_lease_key(w_locked, lk["lease_key"])
    cos_v = float(F.cosine_similarity(un["w_restored"].double().reshape(1, -1), w_down.double().reshape(1, -1)).item())
    assert cos_v > 0.999999


def test_cli_demo_lock_lease_and_learn_diffs(tmp_path: Path) -> None:
    """Test `python3 -m plato_loop.capability_lease` CLI with `--demo-lock-lease` and `--learn-diffs`."""
    diffs_json = tmp_path / "engineer_diffs.json"
    out_diff_report = tmp_path / "diff_report.json"
    out_zip = tmp_path / "cloned_bundle.zip"
    out_lease_report = tmp_path / "lease_report.json"
    out_key = tmp_path / "demo.key"

    diffs_payload = {
        "member_id": "cli-rust-lead",
        "role_title": "CLI Systems Architect",
        "pairs": DIFF_CLONE_PRESETS["staff_rust_minimalist"]["pairs"][:3],
    }
    diffs_json.write_text(json.dumps(diffs_payload, indent=2), encoding="utf-8")

    rc_diff = lease_cli_main(
        [
            "--learn-diffs",
            str(diffs_json),
            "--arch",
            "Qwen2.5-3B-Instruct",
            "--out-zip",
            str(out_zip),
            "--out",
            str(out_diff_report),
        ]
    )
    assert rc_diff == 0
    assert out_zip.is_file() and out_zip.stat().st_size > 1000
    diff_rep = json.loads(out_diff_report.read_text(encoding="utf-8"))
    assert diff_rep["member_id"] == "cli-rust-lead"
    assert diff_rep["coords_8d"]["code_rigor"] > 0.60
    assert diff_rep["coords_8d"]["terse_conciseness"] > 0.50

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "plato_loop.capability_lease",
            "--demo-lock-lease",
            "--rank-r",
            "4",
            "--out-key",
            str(out_key),
            "--out",
            str(out_lease_report),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    lease_rep = json.loads(proc.stdout)
    assert out_key.is_file() and 1400 <= out_key.stat().st_size <= 2800
    assert lease_rep["stages"]["1_locked_baseline"]["locked_cap_alignment"] < 1e-6
    assert lease_rep["stages"]["3_signed_key_unlock"]["restored_w_down_cosine"] > 0.999999
    assert lease_rep["stages"]["3_signed_key_unlock"]["unlock_latency_ms"] < 5.0
    assert lease_rep["stages"]["4_revocation_and_expiry"]["post_revoke_cap_alignment"] < 1e-6


def test_ephemeral_http_routes_learn_diffs_decompile_and_lease() -> None:
    """Verify `POST /api/wgit/{learn_from_diffs,decompile_demo,lease_demo}` on ephemeral `("127.0.0.1", 0)`."""
    from eccs_wiki.server import ECCSWikiHandler, STATIC_DIR

    def _post_json(url: str, payload: dict) -> dict:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    handler = partial(ECCSWikiHandler, directory=str(STATIC_DIR))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"

        # 1. POST /api/wgit/learn_from_diffs (preset + custom pairs)
        diff_preset_res = _post_json(
            f"{base_url}/api/wgit/learn_from_diffs",
            {
                "preset": "epistemic_quant_skeptic",
                "target_architecture": "Mistral-7B-Instruct-v0.3",
            },
        )
        assert diff_preset_res["coords_8d"]["premise_skepticism"] > 0.65
        assert diff_preset_res["coords_8d"]["anti_sycophancy"] > 0.65
        assert diff_preset_res["coords_8d"]["epistemic_abstention"] > 0.65
        assert len(diff_preset_res["export_bundle"]["zip_base64"]) > 500
        assert diff_preset_res["export_bundle"]["weight_sbom"]["zero_pass_scanner_certificate"]["passed"] is True

        diff_custom_res = _post_json(
            f"{base_url}/api/wgit/learn_from_diffs",
            {
                "member_id": "http-rust-dev",
                "role_title": "HTTP Systems Engineer",
                "pairs": DIFF_CLONE_PRESETS["staff_rust_minimalist"]["pairs"][:3],
                "target_architecture": "Llama-3.1-8B-Instruct",
            },
        )
        assert diff_custom_res["member_id"] == "http-rust-dev"
        assert diff_custom_res["coords_8d"]["code_rigor"] > 0.60
        assert diff_custom_res["coords_8d"]["deliberative_cot"] < -0.30

        # Invalid empty pairs returns HTTP 400
        bad_diff_req = urllib.request.Request(
            f"{base_url}/api/wgit/learn_from_diffs",
            data=json.dumps({"pairs": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_diff:
            urllib.request.urlopen(bad_diff_req, timeout=5.0)
        assert exc_diff.value.code == 400

        # 2. POST /api/wgit/decompile_demo
        decomp_res = _post_json(
            f"{base_url}/api/wgit/decompile_demo",
            {
                "preset": "rlvr_abliterated_24l",
                "unbake_axes": ["Y_verbose"],
                "unbake_strength": 1.0,
            },
        )
        assert decomp_res["entry_x_shift_score"] > 0.75
        assert decomp_res["late_readout_masking_score"] > 0.85
        ba = decomp_res["before_after_telemetry"]
        assert ba["before"]["reasoning_bloat_ratio"] > 0.50
        assert ba["after"]["reasoning_bloat_ratio"] < 1e-5
        assert ba["unbake_diagnostics"]["removed_energy_eliminated_pct"] > 99.99
        assert ba["unbake_diagnostics"]["max_preserve_leakage"] < 1e-6

        decomp_syco = _post_json(
            f"{base_url}/api/wgit/decompile_demo",
            {
                "preset": "sycophantic_chat_merge",
                "unbake_axes": "Y_verbose,sycophancy",
                "unbake_strength": 1.0,
            },
        )
        assert decomp_syco["unbake_summary"]["removed_energy_eliminated_pct"] > 99.99
        assert decomp_syco["unbake_summary"]["max_preserve_leakage"] < 1e-6

        # 3. POST /api/wgit/lease_demo
        lease_res = _post_json(
            f"{base_url}/api/wgit/lease_demo",
            {"rank_r": 4, "d_model": 512, "d_ff": 1536, "arm_tripwire": True},
        )
        assert 1400 <= lease_res["key_cartridge"]["size_bytes"] <= 2800
        s1 = lease_res["stages"]["1_locked_baseline"]
        assert s1["column_norm_ratio_max_deviation"] < 1e-6
        assert s1["locked_cap_alignment"] < 1e-6
        assert s1["locked_general_perp_retention"] == pytest.approx(1.0, abs=1e-6)
        s2 = lease_res["stages"]["2_unauthorized_probe"]
        assert s2["forged_key_unlocked"] is False
        assert s2["exp44_tripwire_on_rogue_surgery"]["tripwire_triggered"] is True
        s3 = lease_res["stages"]["3_signed_key_unlock"]
        assert s3["restored_w_down_cosine"] > 0.999999
        assert s3["unlock_latency_ms"] < 5.0
        s4 = lease_res["stages"]["4_revocation_and_expiry"]
        assert s4["post_revoke_cap_alignment"] < 1e-6
    finally:
        srv.shutdown()
        srv.server_close()


def test_strict_hygiene_across_owned_files() -> None:
    """Enforce zero em dashes, zero prose double-hyphens, and zero local home paths across all 3 owned files."""
    owned_files = [
        ROOT / "plato_loop" / "capability_lease.py",
        ROOT / "eccs_wiki" / "server.py",
        ROOT / "tests_e2e" / "test_capability_lease_and_diffs.py",
    ]
    em_dash = chr(0x2014)
    escaped_em = "\\" + "u2014"
    user_prefix = "/" + "Users" + "/"
    home_str = str(Path.home())
    prose_dbl_pat = r"\s" + ("-" * 2) + r"\s"

    demo_json = json.dumps(run_capability_lease_demo())
    diff_json = json.dumps(extract_pangram_eccs_features(["Sample sentence one.", "Sample sentence two."]))

    for fp in owned_files:
        txt = fp.read_text(encoding="utf-8")
        assert em_dash not in txt, f"Forbidden em dash in {fp.name}"
        assert escaped_em not in txt, f"Forbidden escaped em dash in {fp.name}"
        assert user_prefix not in txt, f"Forbidden local path in {fp.name}"
        assert home_str not in txt, f"Forbidden home path in {fp.name}"
        assert not re.search(prose_dbl_pat, txt), f"Forbidden prose double-hyphen in {fp.name}"

    for blob_name, blob in (("lease_demo_json", demo_json), ("diff_features_json", diff_json)):
        assert em_dash not in blob, f"Forbidden em dash in {blob_name}"
        assert user_prefix not in blob, f"Forbidden local path in {blob_name}"
        assert not re.search(prose_dbl_pat, blob), f"Forbidden prose double-hyphen in {blob_name}"
