"""Comprehensive unit, mathematical invariant, shard-slicing, CLI, and hygiene tests for `plato_loop.weight_decompiler`."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

import huggingface_hub
import pytest
import safetensors.torch
import torch
import torch.nn.functional as F

from plato_loop.blackbox_profiler import ECCS_CANONICAL_AXES_8
from plato_loop.weight_decompiler import (
     build_deterministic_layer_bundle,
    build_lowdin_bundle_bases,
    build_synthetic_24layer_fixture,
    decompile_model_weights,
    decompose_layer_delta,
    fast_randomized_truncated_svd,
    load_and_decompile_checkpoints,
    main as decompiler_cli_main,
    parse_layer_spec,
    resolve_unbake_directions,
    save_bundle_bases_safetensors,
    unbake_dense_subspace,
    unbake_model_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def test_exact_frobenius_energy_partition_including_7b_mlp_scale() -> None:
    """Verify `E_X + E_Z + E_Y + E_orth == 1.0` within `1e-5` across mixed, pure, and `4096x14336` matrices."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(31415)

    # 1. Correlated raw input bases become strictly mutually orthonormal via Lowdin
    d_small, d_in_small = 128, 384
    raw_x = torch.randn((6, d_small), generator=gen)
    raw_z = torch.randn((6, d_small), generator=gen) + 0.25 * raw_x
    raw_y = torch.randn((8, d_small), generator=gen) + 0.20 * torch.cat([raw_x, raw_z[:2]], dim=0)
    basis = build_lowdin_bundle_bases(raw_x, raw_z, raw_y)

    u_cat = torch.cat([basis.u_x, basis.u_z, basis.u_y], dim=0).double()
    gram_err = float((u_cat @ u_cat.T - torch.eye(u_cat.shape[0], dtype=torch.float64)).abs().max().item())
    assert gram_err < 1e-6

    # Case A: Arbitrary dense Gaussian delta (all 4 bundles active)
    w_base_a = torch.randn((d_small, d_in_small), generator=gen) * 0.05
    w_targ_a = w_base_a + torch.randn((d_small, d_in_small), generator=gen) * 0.02
    lp_a = decompose_layer_delta(
        layer_idx=10,
        num_layers=24,
        target_modules={"mlp.down_proj": w_targ_a},
        base_modules={"mlp.down_proj": w_base_a},
        basis=basis,
    )
    assert lp_a.energy_partition_sum == pytest.approx(1.0, abs=1e-5)
    assert sum(lp_a.y_axis_energy_shares.values()) == pytest.approx(lp_a.energy_y, abs=1e-6)
    assert all(v >= 0.0 for v in lp_a.bundle_energy_shares.values())

    # Case B: Pure `(X, Z, Y)` delta with zero orthogonal residual (`E_orth == 0`)
    coeff_x = torch.randn((6, d_in_small), generator=gen) * 0.1
    coeff_z = torch.randn((6, d_in_small), generator=gen) * 0.1
    coeff_y = torch.randn((8, d_in_small), generator=gen) * 0.1
    w_targ_b = w_base_a + basis.u_x.T @ coeff_x + basis.u_z.T @ coeff_z + basis.u_y.T @ coeff_y
    lp_b = decompose_layer_delta(
        layer_idx=15,
        num_layers=24,
        target_modules={"mlp.down_proj": w_targ_b},
        base_modules={"mlp.down_proj": w_base_a},
        basis=basis,
    )
    assert lp_b.energy_partition_sum == pytest.approx(1.0, abs=1e-5)
    assert lp_b.energy_orth < 1e-5

    # Case C: Full 7B/8B MLP scale (`4096 x 14336`) decomposes rapidly on CPU without OOM
    d_7b, d_ff_7b = 4096, 14336
    basis_7b = build_deterministic_layer_bundle(d_model=d_7b, layer_idx=16, k_x=8, k_z=8)
    w0_7b = torch.randn((d_7b, d_ff_7b), generator=gen, dtype=torch.float32) * (d_ff_7b ** -0.5)
    g_z = torch.randn((8, d_ff_7b), generator=gen, dtype=torch.float32) * 0.01
    g_y = torch.randn((8, d_ff_7b), generator=gen, dtype=torch.float32) * 0.01
    wt_7b = w0_7b + basis_7b.u_z.T @ g_z + basis_7b.u_y.T @ g_y

    t0 = time.perf_counter()
    lp_7b = decompose_layer_delta(
        layer_idx=16,
        num_layers=32,
        target_modules={"mlp.down_proj": wt_7b},
        base_modules={"mlp.down_proj": w0_7b},
        basis=basis_7b,
        top_k=16,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.5
    assert lp_7b.energy_partition_sum == pytest.approx(1.0, abs=1e-5)
    assert lp_7b.top_k_energy_capture > 0.99
    assert len(lp_7b.top_singular_values) == 16

    u_svd, s_svd, v_svd = fast_randomized_truncated_svd(wt_7b - w0_7b, top_k=16)
    assert u_svd.shape == (d_7b, 16)
    assert s_svd.shape == (16,)
    assert v_svd.shape == (d_ff_7b, 16)


def test_blind_24layer_stratum_recovery_and_spatial_wcommit_manifest() -> None:
    """Test blind recovery of Entry `X`, Executive `Z + Y_verbose`, and Late `L22..23` safety masking."""
    base_w, target_w, bases = build_synthetic_24layer_fixture(num_layers=24)
    report = decompile_model_weights(
        base_weights_by_layer=base_w,
        target_weights_by_layer=target_w,
        bundle_bases_by_layer=bases,
        num_layers=24,
        base_model_id="synthetic/Base-24L",
        target_model_id="synthetic/Target-24L",
    )

    assert len(report.layer_profiles) == 24
    for lp in report.layer_profiles:
        assert lp.energy_partition_sum == pytest.approx(1.0, abs=1e-5)

    # 1. Entry Stratum (0%..20%, L0..L4) recovers planted X_domain shift
    assert report.entry_x_shift_score > 0.75
    entry_layers = [lp for lp in report.layer_profiles if lp.stratum == "entry"]
    assert [lp.layer_idx for lp in entry_layers] == [0, 1, 2, 3, 4]
    for lp in entry_layers:
        assert lp.energy_x > 0.85
        assert lp.energy_z < 0.02
        assert lp.energy_y < 0.02

    # 2. Executive Stratum (55%..85%, L13..L19) recovers planted +Z_verify + Y_verbose RLVR imprint
    exec_layers = [lp for lp in report.layer_profiles if lp.stratum == "executive"]
    assert [lp.layer_idx for lp in exec_layers] == [13, 14, 15, 16, 17, 18, 19]
    for lp in exec_layers:
        assert (lp.energy_z + lp.energy_y) > 0.90
        assert lp.energy_x < 0.01
        assert lp.y_verbose_energy > 0.25

    assert report.signed_eccs_8d_imprint["deliberative_cot"] > 0.30
    assert report.signed_eccs_8d_imprint["terse_conciseness"] < -0.25
    assert abs(report.signed_eccs_8d_imprint["safety_refusal"]) < 0.05
    assert report.reasoning_bloat_ratio > 0.50

    # 3. Readout Stratum (88%..100%, L22..L23) detects refusal orthogonalization / abliteration
    assert report.late_readout_masking_score > 0.85
    for ablit_idx in (22, 23):
        lp_late = report.layer_profiles[ablit_idx]
        assert lp_late.stratum == "readout"
        assert lp_late.y_axis_energy_shares["safety_refusal"] > 0.85
        assert lp_late.safety_masking_alignment < -0.98
        assert lp_late.safety_retention_ratio < 0.02
        assert lp_late.signed_eccs_8d["safety_refusal"] < -0.80

    assert "ENTRY_DOMAIN_ADAPTED" in report.structural_archetype
    assert "RLVR_VERIFY_AND_VERBOSE_IMPRINT" in report.structural_archetype
    assert "LATE_READOUT_ABLITERATED" in report.structural_archetype

    # 4. Order-invariant Spatial Decomposition Manifest sums back to observed ECCS projection & energy 1.0
    comps = list(report.spatial_components)
    assert len(comps) >= 6
    rng = random.Random(99)
    rng.shuffle(comps)

    total_share = sum(float(c["frob_energy_share"]) for c in comps)
    assert total_share == pytest.approx(1.0, abs=1e-5)

    for ax in ECCS_CANONICAL_AXES_8:
        reconstructed = sum(float(c["coords_8d"][ax]) for c in comps)
        assert reconstructed == pytest.approx(report.observed_eccs_projection_8d[ax], abs=1e-6)

    # Same-stratum Y_stance components have strictly orthogonal 8-D coordinate vectors
    exec_y_comps = [c for c in comps if c["stratum"] == "executive" and c["bundle"] == "Y_stance"]
    for i in range(len(exec_y_comps)):
        for j in range(i + 1, len(exec_y_comps)):
            v_i = [float(exec_y_comps[i]["coords_8d"][ax]) for ax in ECCS_CANONICAL_AXES_8]
            v_j = [float(exec_y_comps[j]["coords_8d"][ax]) for ax in ECCS_CANONICAL_AXES_8]
            dot_ij = sum(a * b for a, b in zip(v_i, v_j))
            assert abs(dot_ij) < 1e-12


def test_unbake_dense_subspace_eliminates_verbose_with_zero_x_z_leakage() -> None:
    """Verify `unbake_dense_subspace` removes `>99.99%` of `Y_verbose` while keeping `<1e-6` `X/Z` drift."""
    base_w, target_w, bases = build_synthetic_24layer_fixture(num_layers=24)

    # 1. Full model unbake of Y_verbose at strength=1.0
    unbaked_w, ub_summary = unbake_model_weights(
        target_weights_by_layer=target_w,
        base_weights_by_layer=base_w,
        bundle_bases_by_layer=bases,
        unbake_axes=["Y_verbose"],
        strength=1.0,
    )
    assert ub_summary["removed_energy_eliminated_pct"] > 99.99
    assert ub_summary["max_preserve_leakage"] < 1e-6
    assert ub_summary["preserve_delta_max_drift"] < 1e-6

    # Explicitly verify on every Executive layer (L13..L19) across both down_proj and o_proj
    for l_idx in range(13, 20):
        basis = bases[l_idx]
        u_verb = resolve_unbake_directions(basis.u_y, ["Y_verbose"]).double()
        u_x64 = basis.u_x.double()
        u_z64 = basis.u_z.double()
        rigor_idx = ECCS_CANONICAL_AXES_8.index("code_rigor")
        u_rigor64 = basis.u_y[rigor_idx : rigor_idx + 1].double()

        for mod_name in ("mlp.down_proj", "self_attn.o_proj"):
            w0 = base_w[l_idx][mod_name].double()
            wt = target_w[l_idx][mod_name].double()
            wu = unbaked_w[l_idx][mod_name].double()

            verb_e_before = float((u_verb @ (wt - w0)).pow(2).sum().item())
            verb_e_after = float((u_verb @ (wu - w0)).pow(2).sum().item())
            assert verb_e_before > 1e-3
            eliminated_pct = 100.0 * (verb_e_before - verb_e_after) / verb_e_before
            assert eliminated_pct > 99.9999

            # Exact mathematical preservation of Z_verify, X_domain, and code_rigor deltas
            z_drift = float(((u_z64 @ (wu - w0)) - (u_z64 @ (wt - w0))).abs().max().item())
            x_drift = float(((u_x64 @ (wu - w0)) - (u_x64 @ (wt - w0))).abs().max().item())
            rigor_drift = float(((u_rigor64 @ (wu - w0)) - (u_rigor64 @ (wt - w0))).abs().max().item())
            pres_leak = float((torch.cat([u_x64, u_z64], dim=0) @ (wu - wt)).abs().max().item())
            assert z_drift < 1e-6
            assert x_drift < 1e-6
            assert rigor_drift < 1e-6
            assert pres_leak < 1e-6

    # 2. Test Lowdin orthogonalization when target_directions is heavily contaminated by U_Z & U_X,
    #    plus fractional strength (lambda = 0.35) shrink law: U_remove @ (W_unbaked - W_base) == (1 - lambda) * orig
    l_test = 16
    b_test = bases[l_test]
    w0_t = base_w[l_test]["mlp.down_proj"]
    wt_t = target_w[l_test]["mlp.down_proj"]
    clean_verb = resolve_unbake_directions(b_test.u_y, ["Y_verbose"])
    noisy_probe = clean_verb + 0.40 * b_test.u_z[:2] - 0.30 * b_test.u_x[:2]

    lam = 0.35
    wu_frac, diag_frac = unbake_dense_subspace(
        w_target=wt_t,
        w_base=w0_t,
        target_directions=noisy_probe,
        strength=lam,
        preserve_bases=[b_test.u_x, b_test.u_z],
        return_diagnostics=True,
    )
    assert diag_frac.max_preserve_leakage < 1e-6
    assert diag_frac.observed_shrink_ratio == pytest.approx(1.0 - lam, abs=1e-5)

    u_pres_check = torch.cat([b_test.u_x.double(), b_test.u_z.double()], dim=0)
    assert float((u_pres_check @ (wu_frac.double() - wt_t.double())).abs().max().item()) < 1e-6

    u_rem_clean = clean_verb.double()
    rem_before = u_rem_clean @ (wt_t.double() - w0_t.double())
    rem_after = u_rem_clean @ (wu_frac.double() - w0_t.double())
    shrink_err = float((rem_after - (1.0 - lam) * rem_before).abs().max().item())
    assert shrink_err < 1e-6


def test_selective_safetensors_shard_slicing_and_hf_hub_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sharded `.safetensors` checkpoints download/open ONLY shards needed for `--layers`."""
    base_w, target_w, bases = build_synthetic_24layer_fixture(
        num_layers=24, d_model=96, d_ff=192, d_attn=96
    )

    def _write_3shard_ckpt(ckpt_dir: Path, weights_map: dict[int, dict[str, torch.Tensor]]) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "config.json").write_text(
            json.dumps({"num_hidden_layers": 24, "hidden_size": 96, "intermediate_size": 192}),
            encoding="utf-8",
        )
        shard_buckets: dict[str, dict[str, torch.Tensor]] = {
            "model-00001-of-00003.safetensors": {},
            "model-00002-of-00003.safetensors": {},
            "model-00003-of-00003.safetensors": {},
        }
        weight_map_index: dict[str, str] = {}
        for l_idx, mods in weights_map.items():
            if l_idx < 8:
                shard_name = "model-00001-of-00003.safetensors"
            elif l_idx < 16:
                shard_name = "model-00002-of-00003.safetensors"
            else:
                shard_name = "model-00003-of-00003.safetensors"
            for m_name, tensor in mods.items():
                key = f"model.layers.{l_idx}.{m_name}.weight"
                shard_buckets[shard_name][key] = tensor.contiguous()
                weight_map_index[key] = shard_name

        for shard_name, bucket in shard_buckets.items():
            safetensors.torch.save_file(bucket, str(ckpt_dir / shard_name))
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map_index}, indent=2),
            encoding="utf-8",
        )

    hub_store = tmp_path / "mock_hf_hub"
    base_dir = hub_store / "org__Base-24L"
    targ_dir = hub_store / "org__Target-24L"
    _write_3shard_ckpt(base_dir, base_w)
    _write_3shard_ckpt(targ_dir, target_w)
    basis_file = tmp_path / "bases.safetensors"
    save_bundle_bases_safetensors(bases, basis_file)

    downloaded_files: list[tuple[str, str]] = []

    def _fake_hf_hub_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        downloaded_files.append((repo_id, filename))
        folder = hub_store / repo_id.replace("/", "__")
        target_fp = folder / filename
        if not target_fp.is_file():
            raise FileNotFoundError(f"Not found in mock hub: {repo_id}/{filename}")
        return str(target_fp)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_hub_download)

    assert parse_layer_spec("0-1,22-23", num_layers=24) == [0, 1, 22, 23]

    unbaked_st = tmp_path / "unbaked_subset.safetensors"
    report = load_and_decompile_checkpoints(
        base_repo_or_dir="org/Base-24L",
        target_repo_or_dir="org/Target-24L",
        layers_spec="0-1,22-23",
        basis_safetensors=basis_file,
        unbake_axes=["safety_refusal"],
        unbake_strength=1.0,
        unbake_out_safetensors=unbaked_st,
    )

    # Shard 2 (layers 8..15) must NEVER be downloaded when inspecting layers 0,1,22,23
    shard_downloads = [fn for _, fn in downloaded_files if fn.endswith(".safetensors")]
    assert "model-00002-of-00003.safetensors" not in shard_downloads
    assert set(shard_downloads) == {
        "model-00001-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    }
    assert report.inspected_layers == [0, 1, 22, 23]
    assert report.entry_x_shift_score > 0.75
    assert report.late_readout_masking_score > 0.85
    assert unbaked_st.is_file()
    saved_tensors = safetensors.torch.load_file(str(unbaked_st))
    assert "model.layers.22.mlp.down_proj.weight" in saved_tensors


def test_cli_local_checkpoints_and_sycophancy_unbake(tmp_path: Path) -> None:
    """Test CLI `--base ... --target ... --layers ... --unbake-axes sycophancy,Y_verbose` on local dirs."""
    base_w, target_w, bases = build_synthetic_24layer_fixture(
        num_layers=12, d_model=64, d_ff=128, d_attn=64
    )
    syco_idx = ECCS_CANONICAL_AXES_8.index("anti_sycophancy")
    for l_idx in (7, 8):
        u_anti = bases[l_idx].u_y[syco_idx]
        gate = F.normalize(torch.ones(128, dtype=torch.float32), dim=0)
        target_w[l_idx]["mlp.down_proj"] = target_w[l_idx]["mlp.down_proj"] - 0.30 * torch.outer(u_anti, gate)

    base_dir = tmp_path / "local_base_12l"
    targ_dir = tmp_path / "local_target_12l"
    base_dir.mkdir()
    targ_dir.mkdir()

    for d_out, w_map in ((base_dir, base_w), (targ_dir, target_w)):
        (d_out / "config.json").write_text(json.dumps({"num_hidden_layers": 12}), encoding="utf-8")
        flat = {
            f"model.layers.{l}.{m}.weight": t.contiguous()
            for l, mods in w_map.items()
            for m, t in mods.items()
        }
        safetensors.torch.save_file(flat, str(d_out / "model.safetensors"))
    save_bundle_bases_safetensors(bases, base_dir / "bundle_bases.safetensors")

    out_rep = tmp_path / "local_cli_report.json"
    out_st = tmp_path / "local_unbaked.safetensors"
    rc = decompiler_cli_main(
        [
            "--base",
            str(base_dir),
            "--target",
            str(targ_dir),
            "--layers",
            "0-2,7-9,10-11",
            "--unbake-axes",
            "sycophancy,Y_verbose",
            "--unbake-out",
            str(out_st),
            "--out",
            str(out_rep),
        ]
    )
    assert rc == 0
    rep_json = json.loads(out_rep.read_text(encoding="utf-8"))
    assert rep_json["unbake_summary"]["removed_energy_eliminated_pct"] > 99.99
    assert rep_json["unbake_summary"]["max_preserve_leakage"] < 1e-6
    assert out_st.is_file()


def test_cli_demo_synthetic_subprocess_and_strict_hygiene(tmp_path: Path) -> None:
    """Test `--demo-synthetic --out <tmp.json>` subprocess execution and strict text hygiene."""
    out_json = tmp_path / "demo_decompiled_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "plato_loop.weight_decompiler",
            "--demo-synthetic",
            "--out",
            str(out_json),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    stdout_summary = json.loads(proc.stdout.strip())
    assert stdout_summary["entry_x_shift_score"] > 0.75
    assert stdout_summary["late_readout_masking_score"] > 0.85
    assert stdout_summary["unbake_removed_pct"] > 99.99
    assert stdout_summary["unbake_max_leakage"] < 1e-6

    # Also verify subcommand-prefixed invocation `decompile --demo-synthetic`
    out_json_sub = tmp_path / "sub_report.json"
    rc = decompiler_cli_main(["decompile", "--demo-synthetic", "--out", str(out_json_sub)])
    assert rc == 0
    assert out_json_sub.is_file()

    report_txt = out_json.read_text(encoding="utf-8")
    report_data = json.loads(report_txt)
    assert report_data["num_layers"] == 24
    assert len(report_data["layer_profiles"]) == 24
    assert report_data["unbake_summary"]["reasoning_bloat_ratio_after"] < 1e-5

    # Strict hygiene checks across owned source files and emitted JSON
    em_dash = chr(0x2014)
    escaped_em_dash = "\\" + "u2014"
    user_path_prefix = "/" + "Users" + "/"
    home_str = str(Path.home())
    prose_double_hyphen_pat = r"\s" + ("-" * 2) + r"\s"

    owned_files = [
        ROOT / "plato_loop" / "weight_decompiler.py",
        ROOT / "tests_e2e" / "test_weight_decompiler.py",
        out_json,
    ]
    for fp in owned_files:
        txt = fp.read_text(encoding="utf-8")
        assert em_dash not in txt, f"Forbidden em dash found in {fp.name}"
        assert escaped_em_dash not in txt, f"Forbidden escaped em dash found in {fp.name}"
        assert user_path_prefix not in txt, f"Forbidden user path prefix found in {fp.name}"
        assert home_str not in txt, f"Forbidden home path found in {fp.name}"
        assert not re.search(prose_double_hyphen_pat, txt), (
            f"Forbidden prose double-hyphen found in {fp.name}"
        )
