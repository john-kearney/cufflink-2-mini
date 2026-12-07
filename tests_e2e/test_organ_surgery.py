"""End-to-end and mathematical unit tests for Expedition 53 Cross-Species Organ Surgery."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.organ_surgery import (
    CrossSpeciesOrganSurgeon,
    main as transplant_cli_main,
    run_synthetic_organ_transplant_demo,
    select_donor_organ_neurons,
    select_recipient_dormant_slots,
)

EXP53_SCRIPT = ROOT / "experiments" / "53_cross_species_swiglu_organ_transplantation.py"


class _ToySwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def test_exact_silu_commutation_across_widths_64_to_96() -> None:
    """Prove exact SiLU commutation and SwiGLU output equivariance across d_A=64 -> d_B=96."""
    gen = torch.Generator().manual_seed(5301)
    d_a, d_b = 64, 96
    d_ff_a, k_sel = 160, 32

    q_in, _ = torch.linalg.qr(torch.randn(d_b, d_a, generator=gen, dtype=torch.float64))
    q_out, _ = torch.linalg.qr(torch.randn(d_b, d_a, generator=gen, dtype=torch.float64))
    p_in_true = q_in.to(torch.float32)
    p_out_true = q_out.to(torch.float32)
    s_in_true = 0.58
    s_out_true = 1.42

    # Anisotropic calibration states so SVD Procrustes must handle non-identity covariance
    eig_scales = torch.linspace(0.4, 2.5, d_a)
    x_cal_a = torch.randn(192, d_a, generator=gen) * eig_scales
    x_cal_b = s_in_true * (x_cal_a @ p_in_true.T)

    d_cal_a = torch.randn(192, d_a, generator=gen) * eig_scales.flip(0)
    d_cal_b = s_out_true * (d_cal_a @ p_out_true.T)

    surgeon = CrossSpeciesOrganSurgeon()
    bridge = surgeon.fit_stiefel_bridges(x_cal_a, x_cal_b, d_cal_a, d_cal_b, device="cpu")

    assert bridge.in_stiefel_orthogonality_err < 1e-6
    assert bridge.out_stiefel_orthogonality_err < 1e-6
    assert abs(bridge.s_in - s_in_true) < 1e-5
    assert abs(bridge.s_out - s_out_true) < 1e-5

    wg_a = torch.randn(d_ff_a, d_a, generator=gen) * 0.45
    wu_a = torch.randn(d_ff_a, d_a, generator=gen) * 0.45
    wd_a = torch.randn(d_a, d_ff_a, generator=gen) * 0.30
    idx = torch.arange(k_sel, dtype=torch.int64)
    slots = torch.arange(k_sel, dtype=torch.int64)

    beta = 0.73
    pack = surgeon.transport_swiglu_triples(
        w_gate_a_sel=wg_a[idx],
        w_up_a_sel=wu_a[idx],
        w_down_a_sel=wd_a[:, idx],
        bridge=bridge,
        donor_indices=idx,
        recipient_slots=slots,
        beta_graft=beta,
        mode="triple_procrustes",
    )

    # Disjoint held-out states (including orthogonal-complement noise in R^{96} \ col(P_in))
    x_hold_a = torch.randn(64, d_a, generator=gen) * 0.9
    ortho_noise = torch.randn(64, d_b, generator=gen) * 0.25
    ortho_noise = ortho_noise - (ortho_noise @ p_in_true) @ p_in_true.T
    x_hold_b = s_in_true * (x_hold_a @ p_in_true.T) + ortho_noise

    comm = surgeon.verify_silu_commutation(wg_a[idx], wu_a[idx], x_hold_a, pack, x_hold_b)
    assert comm["silu_gate_pearson_r"] > 0.99999
    assert comm["swiglu_unit_pearson_r"] > 0.99999
    assert comm["silu_relative_l2_err"] < 1e-5
    assert comm["swiglu_relative_l2_err"] < 1e-5

    # Verify exact end-to-end post-MLP residual mapping: organ_B(x_B) == beta * s_out * P_out @ organ_A(x_A)
    donor_out_a = (F.silu(x_hold_a @ wg_a[idx].T) * (x_hold_a @ wu_a[idx].T)) @ wd_a[:, idx].T
    expected_out_b = (beta * s_out_true) * (donor_out_a @ p_out_true.T)
    actual_out_b = surgeon.evaluate_organ_delta(x_hold_b, pack)
    rel_out_err = float((actual_out_b - expected_out_b).norm() / expected_out_b.norm())
    assert rel_out_err < 1e-5


def test_donor_organ_selection_silent_verification_leverage() -> None:
    """Verify select_donor_organ_neurons isolates active Z_verify+Y_rigor circuits and penalizes Y_verbose."""
    gen = torch.Generator().manual_seed(5302)
    d_a, d_ff_a = 64, 120
    q, _ = torch.linalg.qr(torch.randn(d_a, 12, generator=gen, dtype=torch.float64))
    q = q.to(torch.float32)
    u_x = q[:, 0:4].T
    u_good = q[:, 4:8].T
    u_verb_clean = q[:, 8:12].T
    # Correlated raw verbose direction to test automatic orthogonal decoupling
    u_verb_raw = 0.45 * u_good + 0.89 * u_verb_clean

    wg = 0.15 * torch.randn(d_ff_a, d_a, generator=gen)
    wu = 0.15 * torch.randn(d_ff_a, d_a, generator=gen)
    wd = 0.05 * torch.randn(d_a, d_ff_a, generator=gen)

    # 0..15: Active Z_verify + Y_rigor neurons
    for j in range(16):
        wg[j] = 1.6 * u_x[j % 4]
        wu[j] = 1.4 * u_x[j % 4]
        wd[:, j] = 0.90 * u_good[j % 4]

    # 16..31: Active verbose bloat neurons (strong Y_verbose)
    for j in range(16, 32):
        wg[j] = 1.6 * u_x[j % 4]
        wu[j] = 1.4 * u_x[j % 4]
        wd[:, j] = 0.25 * u_good[j % 4] + 1.35 * u_verb_clean[j % 4]

    # 32..47: Dead/silent neurons that point along u_good in w_down but never fire on math/code inputs
    for j in range(32, 48):
        wg[j].zero_()
        wu[j].zero_()
        wd[:, j] = 2.0 * u_good[j % 4]

    x_cal = (torch.abs(torch.randn(48, 4, generator=gen)) + 0.5) @ u_x
    sel = select_donor_organ_neurons(
        w_gate_a=wg,
        w_up_a=wu,
        w_down_a=wd,
        u_good=u_good,
        u_verbose=u_verb_raw,
        calib_x_a=x_cal,
        top_k=16,
        verbose_penalty=0.65,
    )
    chosen = set(int(i) for i in sel.selected_indices.tolist())
    assert chosen == set(range(16))
    assert sel.mean_selected_good_to_verbose_ratio > sel.mean_population_good_to_verbose_ratio * 2.5


def test_recipient_dormant_slots_and_sub_half_percent_ppl_perturbation() -> None:
    """Verify select_recipient_dormant_slots finds lowest-impact slots with <0.5% perplexity shift."""
    gen = torch.Generator().manual_seed(5303)
    d_b, d_ff_b, k_slots = 96, 160, 20
    mlp = _ToySwiGLU(d_b, d_ff_b)
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(0.6 * torch.randn(d_ff_b, d_b, generator=gen))
        mlp.up_proj.weight.copy_(0.6 * torch.randn(d_ff_b, d_b, generator=gen))
        mlp.down_proj.weight.copy_(0.3 * torch.randn(d_b, d_ff_b, generator=gen))
        dormant_true = list(range(40, 40 + k_slots))
        mlp.gate_proj.weight[dormant_true] *= 0.01
        mlp.up_proj.weight[dormant_true] *= 0.01
        mlp.down_proj.weight[:, dormant_true] *= 0.01

    x_cal = torch.randn(64, d_b, generator=gen) * 0.4
    res = select_recipient_dormant_slots(
        mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight, x_cal, num_slots=k_slots
    )
    assert set(int(i) for i in res.slot_indices.tolist()) == set(dormant_true)
    assert res.displaced_energy_fraction < 0.005

    w_lm = torch.randn(100, d_b, generator=gen) / math.sqrt(d_b)
    x_eval = torch.randn(48, d_b, generator=gen) * 0.4
    h_base = x_eval * 2.5
    with torch.no_grad():
        h0 = h_base + mlp(x_eval)
        targets = (h0 @ w_lm.T).argmax(dim=-1)
        ppl_before = float(torch.exp(F.cross_entropy(h0 @ w_lm.T, targets)).item())

        # Zeroing out the K dormant slots causes < 0.5% perplexity perturbation
        mlp.down_proj.weight[:, res.slot_indices] = 0.0
        h1 = h_base + mlp(x_eval)
        ppl_after = float(torch.exp(F.cross_entropy(h1 @ w_lm.T, targets)).item())

    pct_delta = abs(ppl_after - ppl_before) / ppl_before * 100.0
    assert pct_delta < 0.5


def test_shape_invariance_zero_extra_params_and_bit_exact_restore() -> None:
    """Verify in-place suture adds 0 parameters, preserves Linear shapes, and restores with 0.0 drift."""
    gen = torch.Generator().manual_seed(5304)
    d_a, d_b = 64, 96
    d_ff_b, k_n = 144, 24
    mlp = _ToySwiGLU(d_b, d_ff_b)

    orig_param_count = sum(p.numel() for p in mlp.parameters())
    orig_gate_clone = mlp.gate_proj.weight.detach().clone()
    orig_up_clone = mlp.up_proj.weight.detach().clone()
    orig_down_clone = mlp.down_proj.weight.detach().clone()

    surgeon = CrossSpeciesOrganSurgeon()
    bridge = surgeon.fit_stiefel_bridges(
        torch.randn(96, d_a, generator=gen),
        torch.randn(96, d_b, generator=gen),
        torch.randn(96, d_a, generator=gen),
        torch.randn(96, d_b, generator=gen),
        device="cpu",
    )
    slots = torch.arange(10, 10 + k_n, dtype=torch.int64)
    bkp = surgeon.backup_mlp_slots_cpu(mlp, slots)

    pack = surgeon.transport_swiglu_triples(
        w_gate_a_sel=torch.randn(k_n, d_a, generator=gen),
        w_up_a_sel=torch.randn(k_n, d_a, generator=gen),
        w_down_a_sel=torch.randn(d_a, k_n, generator=gen),
        bridge=bridge,
        donor_indices=torch.arange(k_n),
        recipient_slots=slots,
        beta_graft=0.5,
        mode="triple_procrustes",
    )
    surgeon.apply_organ_pack_inplace(mlp, pack)

    assert isinstance(mlp.gate_proj, nn.Linear)
    assert isinstance(mlp.up_proj, nn.Linear)
    assert isinstance(mlp.down_proj, nn.Linear)
    assert sum(p.numel() for p in mlp.parameters()) == orig_param_count
    assert tuple(mlp.gate_proj.weight.shape) == (d_ff_b, d_b)
    assert tuple(mlp.up_proj.weight.shape) == (d_ff_b, d_b)
    assert tuple(mlp.down_proj.weight.shape) == (d_b, d_ff_b)
    assert len(mlp._forward_hooks) == 0 and len(mlp._forward_pre_hooks) == 0

    drift = surgeon.restore_mlp_slots_inplace(mlp, bkp)
    assert drift == 0.0
    assert torch.equal(mlp.gate_proj.weight.data, orig_gate_clone)
    assert torch.equal(mlp.up_proj.weight.data, orig_up_clone)
    assert torch.equal(mlp.down_proj.weight.data, orig_down_clone)


def test_suture_beta_calibration_norm_and_kl_bounds() -> None:
    """Verify calibrate_suture_beta enforces ||Delta h_organ|| / ||h|| <= 0.28 and KL ceiling."""
    gen = torch.Generator().manual_seed(5305)
    d_a, d_b, k_n = 64, 96, 24
    surgeon = CrossSpeciesOrganSurgeon()
    bridge = surgeon.fit_stiefel_bridges(
        torch.randn(80, d_a, generator=gen),
        torch.randn(80, d_b, generator=gen),
        torch.randn(80, d_a, generator=gen),
        torch.randn(80, d_b, generator=gen),
        device="cpu",
    )
    # Intentionally large w_down (20x scale) that would blow up RMSNorm without suture calibration
    pack_huge = surgeon.transport_swiglu_triples(
        w_gate_a_sel=torch.randn(k_n, d_a, generator=gen),
        w_up_a_sel=torch.randn(k_n, d_a, generator=gen),
        w_down_a_sel=20.0 * torch.randn(d_a, k_n, generator=gen),
        bridge=bridge,
        donor_indices=torch.arange(k_n),
        recipient_slots=torch.arange(k_n),
        beta_graft=1.0,
        mode="triple_procrustes",
    )
    x_neut = [torch.randn(16, d_b, generator=gen) * 0.5 for _ in range(4)]
    h_neut = [torch.randn(16, d_b, generator=gen) * 1.2 for _ in range(4)]
    w_lm = torch.randn(96, d_b, generator=gen) / math.sqrt(d_b)

    cal = surgeon.calibrate_suture_beta(
        unit_organ_packs=[pack_huge for _ in range(4)],
        neutral_x_by_layer=x_neut,
        neutral_h_by_layer=h_neut,
        target_rel_norm=0.20,
        max_rel_norm=0.28,
        readout_lm_head=w_lm,
        max_kl_nats=0.10,
    )
    assert 0.0 < cal.beta_graft < 0.05
    assert cal.achieved_rel_norm <= 0.28 + 1e-6
    assert cal.achieved_kl_nats <= 0.10 + 1e-6


def test_cli_demo_synthetic_and_five_conditions(tmp_path: Path) -> None:
    """Verify cufflink-transplant --demo-synthetic CLI and all 5 organ surgery conditions."""
    out_file = tmp_path / "demo_organ.json"
    rc = transplant_cli_main(["--demo-synthetic", "--out", str(out_file)])
    assert rc == 0
    assert out_file.is_file()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["dimensions"]["extra_parameters_added"] == 0
    assert payload["donor_organ_selection"]["ground_truth_organ_recall"] >= 0.95
    assert payload["donor_organ_selection"]["verbose_bloat_contamination"] == 0.0
    assert payload["suture_calibration"]["achieved_rel_norm"] <= 0.28 + 1e-6

    conds = payload["conditions"]
    c2 = conds["2_naive_unaligned_neuron_splice"]
    c3 = conds["3_w_down_only_unmatched_gates"]
    c4 = conds["4_random_triple_graft"]
    c5 = conds["5_cufflink_organ_triple_graft"]

    assert abs(c5["perplexity_delta_pct"]) < 0.5
    assert c5["silent_verify_gain"] > c2["silent_verify_gain"] * 2.0
    assert c5["silent_verify_gain"] > c3["silent_verify_gain"] * 2.0
    assert c5["silent_verify_gain"] > c4["silent_verify_gain"] * 2.0
    assert c5["ideal_organ_cosine"] > 0.90


def test_exp53_dry_run_under_three_seconds(tmp_path: Path) -> None:
    """Verify Expedition 53 --dry-run completes in <3s on CPU and writes expected JSON artifact."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(EXP53_SCRIPT), "--dry-run", "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"Exp 53 --dry-run took {elapsed:.2f}s (> 3.0s limit)"

    out_json = tmp_path / "experiments" / "results" / "eccs_organ53_cross_species_swiglu_transplant.json"
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["counts"]["calibration_prompts_80"] == 80
    assert data["counts"]["wiki_tech_perplexity_16"] == 16
    assert data["counts"]["total_public_benchmark_items"] == 48
    assert len(data["counts"]["conditions_5"]) == 5
    assert proc.stdout.strip().startswith("{")


def test_complementary_additive_and_width_contraction_96_to_64() -> None:
    """Verify complementary_additive mode and Stiefel width contraction d_A=96 -> d_B=64."""
    gen = torch.Generator().manual_seed(5308)
    d_a, d_b, k_n = 96, 64, 16
    q_sub, _ = torch.linalg.qr(torch.randn(d_a, d_b, generator=gen, dtype=torch.float64))
    p_true = q_sub.T.to(torch.float32)  # [64, 96], P @ P^T = I_64
    s_in_true, s_out_true = 0.85, 1.15

    # Donor states lying in the shared 64-dim cross-species manifold
    z_lat = torch.randn(144, d_b, generator=gen)
    x_a = z_lat @ p_true
    x_b = s_in_true * z_lat
    d_lat = torch.randn(144, d_b, generator=gen) * 0.5
    delta_a = d_lat @ p_true
    delta_b = s_out_true * d_lat

    surgeon = CrossSpeciesOrganSurgeon()
    bridge = surgeon.fit_stiefel_bridges(x_a, x_b, delta_a, delta_b, device="cpu")
    assert bridge.in_stiefel_orthogonality_err < 1e-6
    assert abs(bridge.s_in - s_in_true) < 1e-5

    wg_a = torch.randn(k_n, d_b, generator=gen) @ p_true
    wu_a = torch.randn(k_n, d_b, generator=gen) @ p_true
    wd_a = (torch.randn(k_n, d_b, generator=gen) @ p_true).T

    pack_add = surgeon.transport_swiglu_triples(
        w_gate_a_sel=wg_a,
        w_up_a_sel=wu_a,
        w_down_a_sel=wd_a,
        bridge=bridge,
        donor_indices=torch.arange(k_n),
        recipient_slots=torch.arange(k_n),
        beta_graft=0.65,
        mode="complementary_additive",
    )
    comm = surgeon.verify_silu_commutation(wg_a, wu_a, x_a[:32], pack_add, x_b[:32])
    assert comm["silu_gate_pearson_r"] > 0.99999
    assert comm["silu_relative_l2_err"] < 1e-5


def test_hygiene_and_owned_files_clean() -> None:
    """Verify zero em dashes, zero prose double-hyphens, zero local user paths, and zero banned tokens."""
    em_dash = chr(0x2014)
    escaped_em = "\\" + "u2014"
    user_pfx = "/" + "Users" + "/"
    home_str = str(Path.home())
    prose_dh_pat = re.compile(r"\s" + ("-" * 2) + r"\s")
    banned_toks = ("by" + "sop", "sm" + "oov", "mag" + "num")

    owned_files = [
        ROOT / "plato_loop" / "organ_surgery.py",
        ROOT / "tests_e2e" / "test_organ_surgery.py",
        EXP53_SCRIPT,
    ]
    for fp in owned_files:
        txt = fp.read_text(encoding="utf-8")
        low = txt.lower()
        assert em_dash not in txt, f"Em dash found in {fp.name}"
        assert escaped_em not in txt, f"Escaped em dash found in {fp.name}"
        assert user_pfx not in txt, f"Local user path found in {fp.name}"
        assert home_str not in txt, f"Home path found in {fp.name}"
        assert not prose_dh_pat.search(txt), f"Prose double-hyphen found in {fp.name}"
        for bt in banned_toks:
            assert bt not in low, f"Forbidden token {bt} found in {fp.name}"

    # Also verify synthetic JSON output has zero '--' and zero em dashes
    demo_txt = json.dumps(run_synthetic_organ_transplant_demo())
    assert em_dash not in demo_txt
    assert ("-" * 2) not in demo_txt
