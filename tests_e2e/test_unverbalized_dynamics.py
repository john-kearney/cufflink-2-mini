"""End-to-end verification tests for `plato_loop.unverbalized_dynamics` (Phase 1)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from plato_loop.unverbalized_dynamics import (
    analyze_unverbalized_multispecies_holonomy,
    build_matched_norm_target_transport_charts,
    clopper_pearson_ci,
    compile_cross_species_swiglu_transition_organ,
    decompose_rlvr_weight_delta_subspaces,
    delong_auroc_ci,
    evaluate_heldout_loop_holonomy_and_transport,
    exact_mcnemar_test,
    extract_verbalization_jacobian_basis,
    holm_bonferroni_adjust,
    measure_preverbal_lead_time_on_rollouts,
    paired_delong_auroc_comparison,
    project_into_unverbalized_complement,
    rotate_species_dark_charts,
    run_synthetic_unverbalized_dynamics_demo,
    score_conditional_swiglu_transition_triples,
)


def test_verbalization_jacobian_and_human_joint_nulling() -> None:
    gen = torch.Generator().manual_seed(6101)
    d_model = 128
    vocab = 512
    w_unembed = torch.randn((vocab, d_model), dtype=torch.float64, generator=gen)
    u_verb = extract_verbalization_jacobian_basis(w_unembed, rank_j=32)
    assert u_verb.shape == (d_model, 32)
    orth_err = float(torch.linalg.norm(u_verb.T @ u_verb - torch.eye(32, dtype=torch.float64)).item())
    assert orth_err < 1e-12

    u_hum, _ = torch.linalg.qr(torch.randn((d_model, 18), dtype=torch.float64, generator=gen))
    states = torch.randn((200, d_model), dtype=torch.float64, generator=gen)
    res = project_into_unverbalized_complement(states, u_hum, u_verb)
    assert res["max_human_leak"] < 1e-12
    assert res["max_verbal_leak"] < 1e-12
    assert 18 <= res["null_rank"] <= 50

    # Rank-deficient Layer-0 embedding stress test (`rank = 12 << max_pca_modes = 48`)
    low_rank_sp = {}
    hum_map = {}
    vrb_map = {}
    for sp_i in range(3):
        lat = torch.randn((256, 12), dtype=torch.float64, generator=gen)
        emb = torch.randn((12, d_model), dtype=torch.float64, generator=gen)
        low_rank_sp[f"sp_{sp_i}"] = lat @ emb
        hum_map[f"sp_{sp_i}"], _ = torch.linalg.qr(torch.randn((d_model, 18), dtype=torch.float64, generator=gen))
        vrb_map[f"sp_{sp_i}"], _ = torch.linalg.qr(torch.randn((d_model, 32), dtype=torch.float64, generator=gen))
    hol_lr = analyze_unverbalized_multispecies_holonomy(
        low_rank_sp, hum_map, vrb_map, max_pca_modes=48, gpa_rank=32, n_permutations=80, block_size=16
    )
    assert hol_lr["max_human_leak"] < 1e-11
    assert hol_lr["max_verbal_leak"] < 1e-11
    assert hol_lr["n_significant"] == 0


def test_joint_trajectory_ica_unmixes_scrambled_registers() -> None:
    demo = run_synthetic_unverbalized_dynamics_demo(seed=61)
    assert demo["n_significant_unverbalized_modes"] == 3
    assert demo["holonomy_3cycle"] > 0.985
    sep = demo["separation_summary"]
    assert sep["orthogonality_error"] < 1e-12
    # Separated registers must achieve higher functional selectivity than scrambled PCA modes
    assert sep["mean_separated_selectivity_ratio"] > sep["mean_pca_selectivity_ratio"] * 1.4
    assert sep["separated_kurtosis_mean"] > sep["pca_kurtosis_mean"]

    # Verify rotated species dark charts preserve exact Stiefel orthonormality
    gen = torch.Generator().manual_seed(6102)
    q1, _ = torch.linalg.qr(torch.randn((64, 3), dtype=torch.float64, generator=gen))
    r_id = torch.eye(3, dtype=torch.float64)
    rot = rotate_species_dark_charts({"sp1": q1}, r_id)
    err = float(torch.linalg.norm(rot["sp1"].T @ rot["sp1"] - torch.eye(3, dtype=torch.float64)).item())
    assert err < 1e-12


def test_rlvr_weight_diff_and_conditional_swiglu_scoring() -> None:
    gen = torch.Generator().manual_seed(6103)
    d_model, d_ff = 96, 192
    q_all, _ = torch.linalg.qr(torch.randn((d_model, 24), dtype=torch.float64, generator=gen))
    u_xv = q_all[:, :10]
    u_zy = q_all[:, 10:16]
    u_om = q_all[:, 16:22]

    w_pre = torch.randn((d_model, d_ff), dtype=torch.float64, generator=gen) * 0.05
    # Inject structured RLVR delta concentrated inside `u_om`
    om_signal = u_om @ torch.randn((6, d_ff), dtype=torch.float64, generator=gen) * 0.25
    w_post = w_pre + om_signal + torch.randn((d_model, d_ff), dtype=torch.float64, generator=gen) * 0.01

    diff = decompose_rlvr_weight_delta_subspaces(w_pre, w_post, u_xv, u_zy, u_om)
    total_frac = (
        diff["frac_lexical_and_verbal_shortcut"]
        + diff["frac_verbalizable_zy_stance"]
        + diff["frac_unverbalized_omega_registers"]
        + diff["frac_idiosyncratic_residual"]
    )
    assert abs(total_frac - 1.0) < 1e-4
    assert diff["frac_unverbalized_omega_registers"] > 0.85
    assert diff["enrichment_omega_over_haar"] > 10.0

    # Conditional SwiGLU scoring & pre-verbal lead-time tracking
    wg = torch.randn((d_ff, d_model), dtype=torch.float32, generator=gen) * 0.2
    wu = torch.randn((d_ff, d_model), dtype=torch.float32, generator=gen) * 0.2
    wd = torch.randn((d_model, d_ff), dtype=torch.float32, generator=gen) * 0.2
    c_trigger = F.normalize(torch.randn((d_model,), dtype=torch.float32, generator=gen), dim=0) if False else (
        torch.randn((d_model,), dtype=torch.float32, generator=gen)
    )
    c_trigger = c_trigger / c_trigger.norm()
    t_write = u_om[:, 0].to(torch.float32)

    # Plant 4 strongly conflict-selective SwiGLU triples
    for idx in range(4):
        wg[idx] = c_trigger * 3.0
        wu[idx] = c_trigger * 3.0
        wd[:, idx] = t_write * 2.5

    h_conf = c_trigger.unsqueeze(0).repeat(24, 1) + 0.05 * torch.randn((24, d_model), generator=gen)
    h_clean = -c_trigger.unsqueeze(0).repeat(24, 1) + 0.05 * torch.randn((24, d_model), generator=gen)
    ranked = score_conditional_swiglu_transition_triples(
        wg, wu, wd, h_conf, h_clean, t_write, u_x_null=u_xv.to(torch.float32), top_k=8
    )
    assert set(range(4)).issubset(set(ranked["top_neuron_indices"][:4]))
    assert ranked["conflict_vs_clean_firing_ratio_topk"] > 2.0

    rollouts = [
        {"conflict_z_trace": [0.1, 0.2, 2.3, 2.5, 1.9, 0.4, 0.1], "verbal_pivot_token_idx": 5, "solved_correctly": True},
        {"conflict_z_trace": [0.0, 0.3, 2.4, 2.1, 1.8, 1.5], "verbal_pivot_token_idx": None, "solved_correctly": False},
        {"conflict_z_trace": [0.1, 0.2, 0.3, 0.1, -0.2], "verbal_pivot_token_idx": None, "solved_correctly": True},
    ]
    lead = measure_preverbal_lead_time_on_rollouts(rollouts, z_threshold=1.75)
    assert lead["preverbal_detection_rate"] == 1.0
    assert lead["mean_lead_time_tokens"] == 3.0
    assert lead["silent_unverbalized_conflict_spike_rate"] == 1.0
    assert lead["clean_direct_false_alarm_rate"] == 0.0


def test_exact_stats_cis_mcnemar_and_delong() -> None:
    # Exact Clopper-Pearson binomial intervals (known textbook values for k=12, n=20 -> [0.360543, 0.808810])
    lo, hi = clopper_pearson_ci(12, 20, confidence=0.95)
    assert abs(lo - 0.360543) < 2e-5
    assert abs(hi - 0.808810) < 2e-5
    assert clopper_pearson_ci(0, 10)[0] == 0.0
    assert clopper_pearson_ci(10, 10)[1] == 1.0

    # Exact McNemar: 10 discordant wins vs 1 discordant loss -> 2 * (1 + 11) / 2^11 = 24 / 2048 = 0.01171875
    treat = [1] * 10 + [0] * 1 + [1] * 25 + [0] * 14
    ctrl = [0] * 10 + [1] * 1 + [1] * 25 + [0] * 14
    mc = exact_mcnemar_test(treat, ctrl, n_boot=500, seed=62)
    assert mc["discordant_treatment_wins"] == 10
    assert mc["discordant_control_wins"] == 1
    assert abs(mc["mcnemar_exact_p"] - 0.01171875) < 1e-6
    assert abs(mc["delta_acc"] - (9.0 / 50.0)) < 1e-6

    # Holm-Bonferroni step-down FWER adjustment
    adj = holm_bonferroni_adjust([0.04, 0.01, 0.20])
    assert adj == [0.08, 0.03, 0.2]

    # DeLong AUROC & paired DeLong comparison
    rng = np.random.default_rng(6201)
    y = np.array([1] * 40 + [0] * 40, dtype=np.int64)
    s_strong = y * 2.0 + rng.normal(0.0, 0.9, size=80)
    s_noise = rng.normal(0.0, 1.0, size=80)
    d_ci = delong_auroc_ci(y, s_strong)
    assert 0.80 < d_ci["auroc"] <= 1.0
    assert 0.0 <= d_ci["ci95"][0] < d_ci["auroc"] < d_ci["ci95"][1] <= 1.0

    cmp_res = paired_delong_auroc_comparison(y, s_strong, s_noise, n_boot=400, seed=62)
    assert cmp_res["delta_auroc"] > 0.25
    assert cmp_res["delong_p"] < 1e-3
    assert cmp_res["boot95"][0] > 0.05


def test_heldout_loop_holonomy_and_swiglu_transition_compiler() -> None:
    gen = torch.Generator().manual_seed(6202)
    rng = np.random.default_rng(6202)
    n_traces, n_steps = 32, 8
    n_rows = n_traces * n_steps
    train_idx = np.arange(0, 16 * n_steps)
    test_idx = np.arange(16 * n_steps, 32 * n_steps)

    # 1. Pure noise control: held-out loop closure must NOT spuriously beat block-permuted null!
    noise_sp = {}
    hum_sp = {}
    vrb_sp = {}
    for sp in ("SpA", "SpB", "SpC"):
        q, _ = torch.linalg.qr(torch.randn((80, 30), dtype=torch.float64, generator=gen))
        hum_sp[sp] = q[:, :18]
        vrb_sp[sp] = q[:, 18:26]
        noise_sp[sp] = torch.randn((n_rows, 80), dtype=torch.float64, generator=gen)
    null_eval = evaluate_heldout_loop_holonomy_and_transport(
        noise_sp, hum_sp, vrb_sp, train_idx, test_idx, k_eval=4, max_pca_modes=16, block_size=8, n_null_draws=60
    )
    assert abs(null_eval["heldout_3cycle_loop_cosine_obs"]) < 0.25
    assert abs(null_eval["heldout_transport_cosine_by_method"]["centered_fold_mean_baseline"]["mean"]) < 1e-3

    # 2. Shared 4-D unverbalized latent signal: held-out loop & atlas transport beat null and random frames!
    z_lat = torch.randn((n_rows, 4), dtype=torch.float64, generator=gen)
    sig_sp = {}
    for sp in ("SpA", "SpB", "SpC"):
        q, _ = torch.linalg.qr(torch.randn((80, 34), dtype=torch.float64, generator=gen))
        hum_sp[sp] = q[:, :18]
        vrb_sp[sp] = q[:, 18:26]
        u_om = q[:, 26:30]
        sig_sp[sp] = (
            1.5 * z_lat @ u_om.T
            + 1.2 * torch.randn((n_rows, 18), dtype=torch.float64, generator=gen) @ hum_sp[sp].T
            + 0.15 * torch.randn((n_rows, 80), dtype=torch.float64, generator=gen)
        )
    sig_eval = evaluate_heldout_loop_holonomy_and_transport(
        sig_sp, hum_sp, vrb_sp, train_idx, test_idx, k_eval=4, max_pca_modes=16, block_size=8, n_null_draws=80
    )
    assert sig_eval["heldout_3cycle_loop_cosine_obs"] > 0.85
    assert sig_eval["heldout_3cycle_loop_p_value"] < 0.05
    atlas_cos = sig_eval["heldout_transport_cosine_by_method"]["eccs_multispecies_atlas"]["mean"]
    haar_cos = sig_eval["heldout_transport_cosine_by_method"]["haar_random_frame_null"]["mean"]
    assert atlas_cos > 0.85
    assert atlas_cos > haar_cos + 0.50

    # 3. Compile SwiGLU Transition Organ + Matched-Norm Target Transport Charts
    tids = np.repeat(np.arange(n_traces), n_steps)
    sids = np.tile(np.arange(n_steps), n_traces)
    c_mask = (sids == 4) & ((tids % 2) == 0)
    p_mask = (sids == 5) & ((tids % 2) == 0)

    st_coords = rng.normal(0.0, 0.3, size=(n_rows, 5))
    tr_coords = rng.normal(0.0, 0.3, size=(n_rows, 6))
    st_coords[c_mask, 0] += 3.0
    tr_coords[c_mask, 1] += 3.2
    # Plant deterministic next-step corrective pivot impulse `[0, -2.0, +3.5, 0, 0, +1.5]`
    target_piv_vec = np.array([0.0, -2.0, 3.5, 0.0, 0.0, 1.5])
    tr_coords[p_mask] = target_piv_vec[None, :] + rng.normal(0.0, 0.08, size=(int(np.sum(p_mask)), 6))

    comp = compile_cross_species_swiglu_transition_organ(
        st_coords, tr_coords, tids, c_mask, p_mask, d_hidden=32, n_steps_opt=300, seed=62
    )
    diag = comp["diagnostics"]
    assert diag["synthetic_gate_auroc"] > 0.98
    assert diag["swiglu_pivot_direction_cosine"] > 0.92
    assert diag["swiglu_conflict_vs_clean_norm_ratio"] > 4.0

    # Verify exact norm equality (`< 1e-13`) and zero null-leak (`< 1e-12`) across all 3 target charts!
    q_tgt, _ = torch.linalg.qr(torch.randn((96, 36), dtype=torch.float64, generator=gen))
    q_null_tgt = q_tgt[:, :30]
    v_trans_tgt = q_tgt[:, 30:36]
    charts = build_matched_norm_target_transport_charts(v_trans_tgt, q_null_tgt, comp["derangement_perm"], seed=62)

    test_impulse = torch.randn((6,), dtype=torch.float64, generator=gen)
    norms = []
    for cname, v_mat in charts.items():
        leak = float((q_null_tgt.T @ v_mat).abs().max().item())
        assert leak < 1e-12, f"{cname} leaked into nullspace: {leak}"
        orth = float((v_mat.T @ v_mat - torch.eye(6, dtype=torch.float64)).abs().max().item())
        assert orth < 1e-12, f"{cname} not Stiefel orthonormal: {orth}"
        norms.append(float((v_mat @ test_impulse).norm().item()))
    assert max(norms) - min(norms) < 1e-13
