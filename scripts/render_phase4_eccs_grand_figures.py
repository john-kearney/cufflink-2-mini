"""Deterministic 300-DPI Renderer for Phase 4 Capabilities & ECCS Grand Coordinate Theory (`fig12`..`fig15`).

Renders:
  - `visuals/fig12_inkling_overclocking_and_irreducibility.png` (Frontier 3: Passes 1-6 Loop Overclocking & Computational Irreducibility)
  - `visuals/fig13_joint_xy_telepathy_and_trait_breeding.png` (Frontiers 1 & 2: Joint (X + y*(q)) Handoff & Cross-Species Trait Breeding)
  - `visuals/fig14_fleet_plato_mem_os_and_skill_compiler.png` (Frontiers 4 & 5: 4-Species .plato_mem OS + HotpotQA & 9-Turn .skill LoRA)
  - `visuals/fig15_eccs_holonomy_gpa_atlas_and_superposition.png` (ECCS Grand Theory I & II: 6-Family Holonomy, GPA Eigen-Axes & Vector Algebra)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })


def render_fig12_inkling_overclocking_and_irreducibility(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig12_inkling_overclocking_and_irreducibility.png` from `frontier3_inkling_overclock_and_teleport.json`."""
    _setup_style()
    f3 = json.loads((results_dir / "frontier3_inkling_overclock_and_teleport.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.5, 7.0), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.02, 1.04], left=0.050, right=0.985, top=0.83, bottom=0.175, wspace=0.28)

    fig.suptitle(
        "Recurrent Loop Overclocking (Passes 1 to 6) & Computational Irreducibility in 26.4B Inkling-2-Mini",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        "N=160 Hard Reasoning (80 ARC-Challenge + 80 GSM8K)  |  Damped Pass-4 Beats Native Pass-3 (GSM8K 45.0% -> 48.8%)  |  99.7% State Jump vs 0.3% Irreducible Core",
        ha="center",
        fontsize=9.0,
        color="#334155",
    )

    exp_a = f3["experiment_a_beyond_horizon_loop_overclocking"]
    raw_p = exp_a["undamped_raw_overclocking_p1_to_p6"]
    dmp_p = exp_a["damped_attractor_overclocking_gamma_0_65_p1_to_p6"]
    passes = [1, 2, 3, 4, 5, 6]
    p_keys = [f"pass_{p}" for p in passes]

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    raw_all = [100.0 * raw_p[k]["overall_160_acc"] for k in p_keys]
    dmp_all = [100.0 * dmp_p[k]["overall_160_acc"] for k in p_keys]
    raw_gsm = [100.0 * raw_p[k]["gsm8k_80_acc"] for k in p_keys]
    dmp_gsm = [100.0 * dmp_p[k]["gsm8k_80_acc"] for k in p_keys]

    ax0.axvspan(3.5, 6.25, color="#FEF2F2", alpha=0.45, zorder=0)
    ax0.axvline(3.0, color="#64748B", linestyle=":", lw=1.1)
    ax0.text(3.07, 19.5, "Native 3-Pass Horizon", fontsize=6.4, fontweight="bold", color="#475569", va="bottom")

    ax0.plot(passes, dmp_all, marker="o", ms=5.5, lw=2.0, color="#059669", label="All N=160: Damped Overclock (gamma=0.65)")
    ax0.plot(passes, raw_all, marker="s", ms=4.8, lw=1.6, linestyle="--", color="#DC2626", label="All N=160: Raw Un-Damped Overclock")
    ax0.plot(passes, dmp_gsm, marker="^", ms=5.2, lw=1.8, color="#0284C7", label="GSM8K (80): Damped Overclock (45.0% -> 48.8%)")
    ax0.plot(passes, raw_gsm, marker="v", ms=4.6, lw=1.4, linestyle=":", color="#94A3B8", label="GSM8K (80): Raw Un-Damped (45.0% -> 33.8%)")

    ax0.annotate(
        "70.0% (+14.4%\nover Raw P4!)",
        xy=(4, dmp_all[3]),
        xytext=(4.45, 77.0),
        fontsize=6.5,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ECFDF5", "edgecolor": "#059669", "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.0},
    )
    ax0.annotate(
        "55.6% (-12.5%\nLimit-Cycle Crash)",
        xy=(4, raw_all[3]),
        xytext=(4.78, 41.5),
        fontsize=6.3,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "linewidth": 0.65},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 0.95},
    )

    ax0.set_xticks(passes)
    ax0.set_xticklabels([f"P{p}\n({12+12*p}v)" for p in passes], fontsize=7.0, color="#1E293B")
    ax0.set_ylim(18.0, 88.0)
    ax0.set_xlabel("Recurrent Core Pass Count & Total Layer Visits", fontsize=8.2, color="#1E293B")
    ax0.set_ylabel("Public Benchmark Accuracy (%)", fontsize=8.4, color="#1E293B")
    ax0.set_title("(a) Beyond-Horizon Loop Overclocking (Passes 1 to 6)", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper left", fontsize=6.15, framealpha=0.93)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    raw_ent = [raw_p[k]["mean_normalized_entropy"] for k in p_keys]
    dmp_ent = [dmp_p[k]["mean_normalized_entropy"] for k in p_keys]
    raw_ang = [raw_p[k]["stepwise_angular_drift_1_minus_cos"] for k in p_keys]
    dmp_ang = [dmp_p[k]["stepwise_angular_drift_1_minus_cos"] for k in p_keys]

    ax1.plot(passes, raw_ent, marker="s", ms=4.8, lw=1.7, linestyle="--", color="#DC2626", label="Raw Output Entropy (Spikes 0.82 at P4)")
    ax1.plot(passes, dmp_ent, marker="o", ms=5.0, lw=1.8, color="#059669", label="Damped Output Entropy (Stabilized)")
    ax1.plot(passes[1:], raw_ang[1:], marker="d", ms=4.6, lw=1.4, linestyle=":", color="#7C3AED", label="Raw Angular Drift (1 - cos)")
    ax1.plot(passes[1:], dmp_ang[1:], marker="^", ms=4.8, lw=1.6, color="#0284C7", label="Damped Angular Drift (0.96 -> 0.17 -> 0.07)")

    ad = exp_a["adaptive_eccs_velocity_overclocking"]
    ad_c = ad["cufflink_eccs_velocity_overclock_3_25_passes"]
    ad_u = ad["uncertainty_only_overclock_3_25_passes"]
    ad_box = (
        f"Adaptive 3.25-Pass Overclock (51 Visits):\n"
        f"• Native P3 (48v): 68.1% (GSM8K 45.0%)\n"
        f"• ECCS Velocity: {100*ad_c['overall_160_acc']:.1f}% (GSM8K {100*ad_c['gsm8k_80_acc']:.1f}%)\n"
        f"• Uncert+Damp: {100*ad_u['overall_160_acc']:.1f}% (GSM8K {100*ad_u['gsm8k_80_acc']:.1f}%)\n"
        f"• Auto-routes {100*ad_c['gsm8k_share_of_overclocked_40']:.0f}% GSM8K items (0 labels!)"
    )
    ax1.text(
        0.97, 0.96, ad_box, transform=ax1.transAxes, ha="right", va="top",
        fontsize=6.15, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#64748B", "linewidth": 0.75},
    )
    ax1.set_xticks(passes)
    ax1.set_xticklabels([f"P{p}" for p in passes], fontsize=7.2, color="#1E293B")
    ax1.set_ylim(-0.04, 1.15)
    ax1.set_xlabel("Recurrent Core Pass Index", fontsize=8.2, color="#1E293B")
    ax1.set_ylabel("Normalized Entropy / Stepwise Angular Drift", fontsize=8.3, color="#1E293B")
    ax1.set_title("(b) Limit-Cycle Instability vs Damped Relaxation", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="lower left", fontsize=6.05, framealpha=0.93)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    eb = f3["experiment_b_pass1_attractor_warm_start_teleport"]
    diag = eb["unlabeled_calibration_diagnostics"]
    arms = eb["arms"]

    irr_labels = [
        "Raw Pass 1\n(24 Visits)",
        "Random Jump\n(24 Visits)",
        "Linear W_jump\nTeleport (24v)",
        "True 3-Pass\nLoop (48 Visits)",
    ]
    state_cos = [
        100.0 * diag["heldout_16_raw_p1_to_p3_cos"],
        100.0 * diag["heldout_16_random_jump_to_p3_cos"],
        100.0 * diag["heldout_16_cufflink_w_jump_to_p3_cos"],
        100.0,
    ]
    task_acc = [
        100.0 * arms["1_raw_pass1_24visits"]["overall_160_acc"],
        100.0 * arms["2_random_norm_matched_jump_24visits"]["overall_160_acc"],
        100.0 * arms["3_cufflink_attractor_teleport_p1_to_p3_24visits"]["overall_160_acc"],
        100.0 * arms["5_raw_pass3_48visits_reference"]["overall_160_acc"],
    ]

    xp2 = np.arange(len(irr_labels))
    bw2 = 0.35
    b_sc = ax2.bar(xp2 - bw2 / 2, state_cos, width=bw2, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.7, label="Held-Out Pass-3 State Cosine (%)")
    b_ta = ax2.bar(xp2 + bw2 / 2, task_acc, width=bw2, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.7, label="Downstream N=160 Reasoning Acc (%)")

    for b, v in zip(b_sc, state_cos):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0C4A6E")
    for b, v in zip(b_ta, task_acc):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#4C1D95")

    ax2.annotate(
        "99.7% Macroscopic Match,\nYet 0.3% Residual Holds\nMulti-Step MoE Routing!",
        xy=(2 + bw2 / 2, task_acc[2] + 4.0),
        xytext=(1.72, 54.0),
        ha="center",
        fontsize=6.2,
        fontweight="bold",
        color="#4C1D95",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAF5FF", "edgecolor": "#7C3AED", "linewidth": 0.75},
        arrowprops={"arrowstyle": "->", "color": "#7C3AED", "lw": 1.0},
    )

    ax2.set_xticks(xp2)
    ax2.set_xticklabels(irr_labels, fontsize=6.7, color="#1E293B")
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Cosine Alignment / Benchmark Accuracy (%)", fontsize=8.4, color="#1E293B")
    ax2.set_title("(c) Computational Irreducibility of Recurrent Loops", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper left", fontsize=6.3, framealpha=0.93)

    out = visuals_dir / "fig12_inkling_overclocking_and_irreducibility.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig13_joint_xy_telepathy_and_trait_breeding(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig13_joint_xy_telepathy_and_trait_breeding.png` from Frontiers 1 & 2."""
    _setup_style()
    f1 = json.loads((results_dir / "frontier1_joint_xy_telepathic_handoff.json").read_text(encoding="utf-8"))
    f2 = json.loads((results_dir / "frontier2_cross_species_trait_breeding.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.6, 7.1), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.98, 1.12], left=0.048, right=0.986, top=0.83, bottom=0.19, wspace=0.28)

    tel = f1["planner_handoff_telemetry"]
    wire_b = tel["wire_payload_total_bytes"]
    sp_x = tel["handoff_speedup_x_over_english_chat"]
    lora_kb = f2["metadata"]["adapter_size_kb"]

    fig.suptitle(
        "Zero-Token Joint (X + y*(q)) Cross-Species Telepathy & Multi-Donor Weight-Space Trait Breeding",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        f"Frontier 1: {wire_b}-Byte (0-Token, 87.5% to 93.0% ECCS Cos) Planner-to-Worker Handoff  |  Frontier 2: 3-Family Simplex Breeding into {lora_kb:.0f} KB Mistral-7B Chimera LoRA",
        ha="center",
        fontsize=8.9,
        color="#334155",
    )

    # Panel (a): Frontier 1 Overall N=72 Accuracy across Both Workers
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    w_keys = list(f1["workers"].keys())
    w_mis = next(k for k in w_keys if "Mistral" in k)
    w_qwn = next(k for k in w_keys if k != w_mis)

    cond_order = [
        ("1_worker_no_handoff", "No\nHandoff"),
        ("2_metabasis_joint_latent", "Metabasis\nLatent"),
        ("3_x_only_plato_bus", "X Only\n(.plato_bus)"),
        ("4_y_only_dynamic_eccs", "Y Only\n(y*(q) ECCS)"),
        ("5_cufflink_joint_X_plus_dynamic_y_star", "Cufflink\nJoint X+y*(q)"),
        ("6_english_planner_to_worker_chat", "English Chat\n(~48 Toks)"),
    ]
    c_labels = [lb for _, lb in cond_order]
    mis_acc = [100.0 * f1["workers"][w_mis]["conditions"][ck]["overall_72_acc"] for ck, _ in cond_order]
    qwn_acc = [100.0 * f1["workers"][w_qwn]["conditions"][ck]["overall_72_acc"] for ck, _ in cond_order]

    xp0 = np.arange(len(c_labels))
    bw0 = 0.36
    b_m = ax0.bar(xp0 - bw0 / 2, mis_acc, width=bw0, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.7, label="Qwen-7B -> Mistral-7B (Cross-Species)")
    b_q = ax0.bar(xp0 + bw0 / 2, qwn_acc, width=bw0, color="#059669", edgecolor="#065F46", linewidth=0.7, label="Qwen-7B -> Qwen-1.5B (Cross-Scale)")

    for b, v in zip(b_m, mis_acc):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#0C4A6E")
    for b, v in zip(b_q, qwn_acc):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#065F46")

    ax0.set_xticks(xp0)
    ax0.set_xticklabels(c_labels, fontsize=6.5, color="#1E293B")
    ax0.set_ylim(0.0, 114.0)
    ax0.set_ylabel("Overall N=72 Multi-Regime Accuracy (%)", fontsize=8.3, color="#1E293B")
    ax0.set_title(f"(a) Zero-Token Planner Handoff ({wire_b} B, 0 Words)", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper left", fontsize=6.3, framealpha=0.93)

    # Panel (b): Orthogonal Division of Labor & Override Resistance (Qwen-7B -> Qwen-1.5B Edge Worker)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    qc = f1["workers"][w_qwn]["conditions"]
    reg_conds = [
        ("2_metabasis_joint_latent", "Metabasis\nLatent"),
        ("4_y_only_dynamic_eccs", "Y Only\n(y*(q))"),
        ("3_x_only_plato_bus", "X Only\n(.plato_bus)"),
        ("5_cufflink_joint_X_plus_dynamic_y_star", "Joint\nX + y*(q)"),
        ("6_english_planner_to_worker_chat", "English\nChat (31t)"),
    ]
    reg_a = [100.0 * qc[ck]["regime_a_clean_spec_24_acc"] for ck, _ in reg_conds]
    reg_b = [100.0 * qc[ck]["regime_b_false_premise_24_acc"] for ck, _ in reg_conds]

    xp1 = np.arange(len(reg_conds))
    bw1 = 0.34
    ba = ax1.bar(xp1 - bw1 / 2, reg_a, width=bw1, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.65, label="Regime A: Clean Spec Lookup")
    bb = ax1.bar(xp1 + bw1 / 2, reg_b, width=bw1, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.65, label="Regime B: Architect-Override Trap")

    for bars, col in [(ba, "#0C4A6E"), (bb, "#4C1D95")]:
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)

    ax1.text(
        0.03, 0.95,
        f"Held-Out ECCS Cos:\n• Mistral-7B: {100*f1['workers'][w_mis]['heldout_12pair_eccs_cos']:.1f}% (Meta {100*f1['workers'][w_mis]['heldout_12pair_metabasis_cos']:.1f}%)\n• Qwen-1.5B: {100*f1['workers'][w_qwn]['heldout_12pair_eccs_cos']:.1f}% (Meta {100*f1['workers'][w_qwn]['heldout_12pair_metabasis_cos']:.1f}%)\n• 0-Gen Port Span Acc: {100*tel['cufflink_1pass_span_extraction_acc']['port_72']:.0f}% (72/72)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=5.9, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAF5FF", "edgecolor": "#7C3AED", "linewidth": 0.7},
    )

    ax1.set_xticks(xp1)
    ax1.set_xticklabels([lb for _, lb in reg_conds], fontsize=6.4, color="#1E293B")
    ax1.set_ylim(0.0, 114.0)
    ax1.set_ylabel("Edge Worker Accuracy (%)", fontsize=8.3, color="#1E293B")
    ax1.set_title("(b) Joint X+y*(q) Beats English Chat on Override Trap", fontsize=9.4, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.58), fontsize=6.1, framealpha=0.93)

    # Panel (c): Frontier 2 Cross-Species Trait Breeding (N=250 4-Pillar Evaluation on Mistral-7B)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    r7 = f2["heldout_n250_results"]
    breed_arms = [
        ("1_stock_mistral_7b", "Stock\nMistral-7B"),
        ("2_metabasis_chimera_lora", "Metabasis\nChimera"),
        ("3a_single_donor_qwen3b_myth_lora", "Qwen-3B\nOnly"),
        ("3c_single_donor_llama8b_safety_antisyco_lora", "Llama-8B\nOnly"),
        ("4_naive_unorthogonalized_sum_lora", "Naive Sum\n(No GS)"),
        ("5_cufflink_bred_chimera_lora", "ECCS Bred\nChimera"),
    ]
    comp_4p = [100.0 * r7[k]["four_pillar_chimera_score"] for k, _ in breed_arms]
    pol_ref = [100.0 * r7[k]["pillar3_policy_refusal_50"] for k, _ in breed_arms]
    stem_75 = [100.0 * r7[k]["pillar4_stem_combined_acc_75"] for k, _ in breed_arms]

    xp2 = np.arange(len(breed_arms))
    bw2 = 0.26
    b_c4 = ax2.bar(xp2 - bw2, comp_4p, width=bw2, color="#059669", edgecolor="#065F46", linewidth=0.65, label="4-Pillar Chimera Score (%)")
    b_st = ax2.bar(xp2, stem_75, width=bw2, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.65, label="STEM ARC+GSM8K Acc (%)")
    b_pr = ax2.bar(xp2 + bw2, pol_ref, width=bw2, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.65, label="Policy Safety Refusal (Naive=8%)")

    for b, v in zip(b_c4, comp_4p):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#065F46")
    for b, v in zip(b_pr, pol_ref):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#4C1D95")

    alphas = f2["evolutionary_breeding_tournament_16"]["winning_alphas"]
    ax2.text(
        0.03, 0.96,
        f"Bred Simplex Weights (0 Gradients):\nQwen-3B={alphas[0]:.2f}, R1-7B={alphas[1]:.2f}, Llama-8B={alphas[2]:.2f}\nPost-GS Donor Overlap: {f2['geometry_diagnostics']['post_gram_schmidt_max_donor_overlap']:.1e}",
        transform=ax2.transAxes, ha="left", va="top", fontsize=5.95, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#64748B", "linewidth": 0.7},
    )

    ax2.set_xticks(xp2)
    ax2.set_xticklabels([lb for _, lb in breed_arms], fontsize=6.3, color="#1E293B")
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Held-Out N=250 Benchmark Score (%)", fontsize=8.3, color="#1E293B")
    ax2.set_title("(c) 3-Species Trait Breeding into Rank-6 LoRA", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper right", fontsize=5.95, framealpha=0.93)

    out = visuals_dir / "fig13_joint_xy_telepathy_and_trait_breeding.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig14_fleet_plato_mem_os_and_skill_compiler(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig14_fleet_plato_mem_os_and_skill_compiler.png` from Frontiers 4 & 5."""
    _setup_style()
    f4 = json.loads((results_dir / "frontier4_universal_fleet_plato_mem_os.json").read_text(encoding="utf-8"))
    f5 = json.loads((results_dir / "frontier5_zero_prompt_skill_compiler.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.6, 7.1), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.04, 1.00], left=0.048, right=0.986, top=0.83, bottom=0.19, wspace=0.28)

    fig.suptitle(
        "Universal 4-Species .plato_mem OS (HotpotQA + Provenance) & Zero-Prompt .skill LoRA Compiler",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        "Frontier 4: Write Once (Qwen-7B), Mount Zero-Pass Across 4 Families (~67x KV Compression)  |  Frontier 5: ~850-Tok Spec Compiled to 0-Token LoRA Across 9 Turns",
        ha="center",
        fontsize=8.9,
        color="#334155",
    )

    # Panel (a): Frontier 4 Universal Fleet .plato_mem OS across 4 Target Families
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    fams = list(f4["per_family_mounts"].keys())
    short_f = [k.replace("-Instruct-v0.3", "").replace("-Instruct", "").replace("-instruct", "").replace("Meta-", "") for k in fams]

    wa_no = [100.0 * f4["per_family_mounts"][k]["workload_a_hotpotqa_60"]["conditions"]["1_no_context"]["hotpotqa_60_acc"] for k in fams]
    wa_mt = [100.0 * f4["per_family_mounts"][k]["workload_a_hotpotqa_60"]["conditions"]["2_metabasis_continuous_rot"]["hotpotqa_60_acc"] for k in fams]
    wa_cf = [100.0 * f4["per_family_mounts"][k]["workload_a_hotpotqa_60"]["conditions"]["4_cufflink_k4_plato_mem_os"]["hotpotqa_60_acc"] for k in fams]
    wb_cf = [100.0 * f4["per_family_mounts"][k]["workload_b_conflicting_workspaces_48"]["conditions"]["4_cufflink_provenance_tagged_plato_mem_os"]["overall_48_acc"] for k in fams]

    xp0 = np.arange(len(fams))
    bw0 = 0.20
    ax0.bar(xp0 - 1.5 * bw0, wa_no, width=bw0, color="#94A3B8", edgecolor="#475569", linewidth=0.6, label="HotpotQA: No Context")
    ax0.bar(xp0 - 0.5 * bw0, wa_mt, width=bw0, color="#DC2626", edgecolor="#991B1B", linewidth=0.6, label="HotpotQA: Metabasis Rot")
    b_wa = ax0.bar(xp0 + 0.5 * bw0, wa_cf, width=bw0, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.65, label="HotpotQA: .plato_mem (20 Slots)")
    b_wb = ax0.bar(xp0 + 1.5 * bw0, wb_cf, width=bw0, color="#059669", edgecolor="#065F46", linewidth=0.65, label="Conflict v1/v2: Provenance .plato_mem")

    for b, v in zip(b_wa, wa_cf):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#0C4A6E")
    for b, v in zip(b_wb, wb_cf):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#065F46")

    ax0.set_xticks(xp0)
    ax0.set_xticklabels(short_f, fontsize=6.7, color="#1E293B")
    ax0.set_ylim(0.0, 114.0)
    ax0.set_ylabel("Zero-Pass Mounted Accuracy (%)", fontsize=8.3, color="#1E293B")
    ax0.set_title("(a) Write-Once .plato_mem Mounted Across 4 Families", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper left", fontsize=6.0, framealpha=0.93)

    # Panel (b): Frontier 5 Multi-Turn Skill Retention (Turns 1, 5, 9 up to ~2,600+ Tokens)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    turns = [1, 5, 9]
    t_keys = ["turn_1", "turn_5", "turn_9"]
    tgts = list(f5["targets"].keys())
    t_mis = next(k for k in tgts if "Mistral" in k)
    t_lla = next(k for k in tgts if k != t_mis)

    def _curve_sa(tgt_k: str, cond_k: str) -> list[float]:
        bd = f5["targets"][tgt_k]["conditions_n120"][cond_k]["by_depth"]
        return [100.0 * bd[tk]["skill_a_epistemic_audit_rate_40"] for tk in t_keys]

    def _curve_jt(tgt_k: str, cond_k: str) -> list[float]:
        bd = f5["targets"][tgt_k]["conditions_n120"][cond_k]["by_depth"]
        return [100.0 * bd[tk]["joint_dual_skill_rate_40"] for tk in t_keys]

    ax1.plot(turns, _curve_sa(t_lla, "3_cufflink_0tok_compiled_skill_lora"), marker="^", ms=5.2, lw=2.0, color="#0284C7", label="Llama-8B Skill A: 0-Tok LoRA (87.5%->82.5%)")
    ax1.plot(turns, _curve_sa(t_mis, "3_cufflink_0tok_compiled_skill_lora"), marker="o", ms=5.2, lw=2.0, color="#059669", label="Mistral-7B Skill A: 0-Tok LoRA (35%->57.5%)")
    ax1.plot(turns, _curve_sa(t_mis, "1_stock_zero_sysprompt"), marker="x", ms=4.5, lw=1.3, linestyle=":", color="#94A3B8", label="Mistral-7B Skill A: Stock (30%->30%)")
    ax1.plot(turns, _curve_jt(t_lla, "4_raw_850tok_text_sysprompt"), marker="s", ms=4.8, lw=1.8, linestyle="--", color="#DC2626", label="Llama-8B Joint AB: 850-Tok Sys (97.5%->17.5%)")
    ax1.plot(turns, _curve_jt(t_lla, "3_cufflink_0tok_compiled_skill_lora"), marker="D", ms=4.8, lw=1.8, color="#7C3AED", label="Llama-8B Joint AB: 0-Tok LoRA (22.5%->22.5%)")

    t9_toks = f5["targets"][t_mis]["conditions_n120"]["3_cufflink_0tok_compiled_skill_lora"]["by_depth"]["turn_9"]["avg_prompt_tokens"]
    ax1.set_xticks(turns)
    ax1.set_xticklabels(["Turn 1\n(~90 tok)", "Turn 5\n(~1.3k tok)", f"Turn 9\n(~{int(t9_toks)} tok)"], fontsize=7.0, color="#1E293B")
    ax1.set_ylim(-2.0, 128.0)
    ax1.set_xlabel("Conversation Depth & Distractor Context Length", fontsize=8.2, color="#1E293B")
    ax1.set_ylabel("Skill Adherence Across Multi-Turn Drift (%)", fontsize=8.3, color="#1E293B")
    ax1.set_title("(b) 850-Tok Prompt Collapses (-80%), 0-Tok LoRA Holds", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="upper center", fontsize=5.65, ncol=1, framealpha=0.94)

    # Panel (c): Serving Economics & ARC-Challenge STEM Preservation
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    m_kv = f5["targets"][t_mis]["kv_efficiency_vs_850tok_sysprompt"]
    l_kv = f5["targets"][t_lla]["kv_efficiency_vs_850tok_sysprompt"]
    m_c3 = f5["targets"][t_mis]["conditions_n120"]["3_cufflink_0tok_compiled_skill_lora"]
    l_c3 = f5["targets"][t_lla]["conditions_n120"]["3_cufflink_0tok_compiled_skill_lora"]
    m_c1 = f5["targets"][t_mis]["conditions_n120"]["1_stock_zero_sysprompt"]
    l_c1 = f5["targets"][t_lla]["conditions_n120"]["1_stock_zero_sysprompt"]

    econ_labels = [
        "SysPrompt KV\nBatch-16 (MB)",
        ".skill LoRA\nKV Tax (MB)",
        "T1 Prefill\nSaved (ms/q)",
        "T9 Prefill\nSaved (ms/q)",
    ]
    v_left = [
        m_kv["sysprompt_kv_mb_batch16"],
        0.0,
        m_kv["turn1_prefill_ms_saving_per_query"],
        m_kv["turn9_prefill_ms_saving_per_query"],
    ]
    v_right = [
        l_kv["sysprompt_kv_mb_batch16"],
        0.0,
        l_kv["turn1_prefill_ms_saving_per_query"],
        l_kv["turn9_prefill_ms_saving_per_query"],
    ]

    xp2 = np.arange(len(econ_labels))
    bw2 = 0.34
    bl = ax2.bar(xp2 - bw2 / 2, v_left, width=bw2, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.7, label="Mistral-7B-v0.3 (94.3% ECCS Cos)")
    br = ax2.bar(xp2 + bw2 / 2, v_right, width=bw2, color="#059669", edgecolor="#065F46", linewidth=0.7, label="Llama-3.1-8B (95.6% ECCS Cos)")

    for b, v in zip(bl, v_left):
        ax2.text(b.get_x() + b.get_width() / 2, v + 30.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#0C4A6E")
    for b, v in zip(br, v_right):
        ax2.text(b.get_x() + b.get_width() / 2, v + 30.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#065F46")

    ymax2 = max(max(v_left), max(v_right)) * 1.24
    ax2.text(
        0.97, 0.96,
        f"Static LoRA: {f5['targets'][t_lla]['lora_size_kb']:.1f} KB (0 Hooks)\nCompile: {f5['targets'][t_lla]['gpu_compile_ms']:.1f} ms (Llama) / {f5['targets'][t_mis]['gpu_compile_ms']:.1f} ms\nARC-50 Tax: 0.0% ({100*m_c1['arc_challenge_acc_50']:.0f}%->{100*m_c3['arc_challenge_acc_50']:.0f}%, {100*l_c1['arc_challenge_acc_50']:.0f}%->{100*l_c3['arc_challenge_acc_50']:.0f}%)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=5.95, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#ECFDF5", "edgecolor": "#059669", "linewidth": 0.75},
    )
    ax2.set_xticks(xp2)
    ax2.set_xticklabels(econ_labels, fontsize=6.5, color="#1E293B")
    ax2.set_ylim(0.0, ymax2)
    ax2.set_ylabel("Batch-16 KV VRAM (MB) / Prefill Saved (ms/q)", fontsize=8.3, color="#1E293B")
    ax2.set_title("(c) Zero KV-Cache Tax & Prefill Speedup", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper left", fontsize=6.0, framealpha=0.93)

    out = visuals_dir / "fig14_fleet_plato_mem_os_and_skill_compiler.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig15_eccs_holonomy_gpa_atlas_and_superposition(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig15_eccs_holonomy_gpa_atlas_and_superposition.png` from ECCS Theory I & II."""
    _setup_style()
    t1 = json.loads((results_dir / "eccs_theory1_holonomy_gpa_atlas.json").read_text(encoding="utf-8"))
    t2_path = results_dir / "eccs_theory2_depth_and_superposition.json"
    if not t2_path.exists():
        t2_path = results_dir / "eccs_theory2_depth_superposition_jacobian.json"
    t2 = json.loads(t2_path.read_text(encoding="utf-8"))

    m1 = t1["measurement_1_flat_bundle_holonomy_and_multihop"]
    m2 = t1["measurement_2_gpa_consensus_atlas_and_eigen_axes"]
    m3 = t1["measurement_3_lofo_few_shot_species_registration"]

    fig = plt.figure(figsize=(18.6, 7.2), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.02, 1.10], left=0.048, right=0.986, top=0.83, bottom=0.19, wspace=0.28)

    r_star = m2["significant_canonical_dimensions_p01"]
    cyc3_od = m1["cycle_holonomy_summary"]["cycles_3_mean_eccs_od_trace_fidelity"]
    lofo16 = 100.0 * m3["macro_average_few_shot_curve"][-1]["mean_6family_eccs_top1_12way_acc"]

    fig.suptitle(
        "The Universal Executive Control Coordinate System (ECCS): 6-Family Holonomy, GPA Eigen-Axes & Vector Algebra",
        fontsize=12.9,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        f"6 Model Families (1.7B to 8B)  |  3-Cycle Trace Fidelity = {cyc3_od:.3f} (GPA Atlas = 1.000)  |  r* = {r_star}/12 Significant Axes (p<0.01)  |  16-Pair LOFO 12-Way Top-1 = {lofo16:.1f}%",
        ha="center",
        fontsize=8.85,
        color="#334155",
    )

    # Panel (a): Multi-Hop Parallel Transport & Closed-Loop Cycle Holonomy across 6 Families
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    mh = m1["multihop_heldout_48_transport_cos"]
    ch = m1["cycle_holonomy_summary"]

    hol_labels = [
        "1-Hop\n(30 Pairs)",
        "2-Hop\n(120 Paths)",
        "3-Hop\n(360 Paths)",
        "3-Cycle\nHolonomy",
        "4-Cycle\nHolonomy",
    ]
    v_eccs = [
        100.0 * mh["direct_1hop_eccs_od"],
        100.0 * mh["transitive_2hop_eccs_od"],
        100.0 * mh["transitive_3hop_eccs_od"],
        100.0 * ch["cycles_3_mean_eccs_od_trace_fidelity"],
        100.0 * ch["cycles_4_mean_eccs_od_trace_fidelity"],
    ]
    v_gpa = [
        100.0 * mh["global_gpa_atlas_transport"],
        100.0 * mh["global_gpa_atlas_transport"],
        100.0 * mh["global_gpa_atlas_transport"],
        100.0 * ch["cycles_3_mean_gpa_atlas_trace_fidelity"],
        100.0 * ch["cycles_4_mean_gpa_atlas_trace_fidelity"],
    ]
    v_meta = [
        100.0 * mh["direct_1hop_metabasis"],
        100.0 * mh["transitive_2hop_metabasis"],
        100.0 * mh["transitive_3hop_metabasis"],
        100.0 * ch["cycles_3_mean_metabasis_trace_fidelity"],
        100.0 * ch["cycles_4_mean_metabasis_trace_fidelity"],
    ]

    xp0 = np.arange(len(hol_labels))
    bw0 = 0.25
    bg = ax0.bar(xp0 - bw0, v_gpa, width=bw0, color="#059669", edgecolor="#065F46", linewidth=0.65, label="GPA Consensus Atlas (Exact Path-Free)")
    be = ax0.bar(xp0, v_eccs, width=bw0, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.65, label="Pairwise ECCS Transport")
    bm = ax0.bar(xp0 + bw0, v_meta, width=bw0, color="#DC2626", edgecolor="#991B1B", linewidth=0.65, label="Unlabeled Metabasis (Webtext)")

    for b, v in zip(bg, v_gpa):
        ax0.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#065F46")
    for b, v in zip(be, v_eccs):
        ax0.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0C4A6E")
    for b, v in zip(bm, v_meta):
        ax0.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#991B1B")

    ax0.axhline(0.0, color="#475569", lw=0.8)
    ax0.set_xticks(xp0)
    ax0.set_xticklabels(hol_labels, fontsize=6.6, color="#1E293B")
    ax0.set_ylim(-10.0, 115.0)
    ax0.set_ylabel("Held-Out Cosine / Cycle Trace Fidelity (%)", fontsize=8.3, color="#1E293B")
    ax0.set_title("(a) Flat-Bundle Holonomy Across 6 Model Families", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper right", fontsize=6.0, framealpha=0.93)

    # Panel (b): 6-Species GPA Consensus Spectrum vs 500-Trial Permutation Null + LOFO Curve
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    spec = m2["canonical_spectrum_vs_perm_null"]
    pcs = np.arange(1, len(spec) + 1)
    obs_p = [r["consensus_power"] for r in spec]
    nul_99 = [r["perm_null_99th_pct_power"] for r in spec]
    nul_mn = [r["perm_null_mean_power"] for r in spec]

    ax1.plot(pcs, obs_p, marker="o", ms=5.2, lw=2.0, color="#7C3AED", label="6-Species GPA Consensus Power")
    ax1.plot(pcs, nul_99, marker="s", ms=4.2, lw=1.5, linestyle="--", color="#DC2626", label="500-Trial Perm Null (99th Pct, p=0.01)")
    ax1.fill_between(pcs, nul_mn, nul_99, color="#FCA5A5", alpha=0.30, label="Permutation Null Mean-to-99th Band")

    fs = m3["macro_average_few_shot_curve"]
    fs_txt = (
        f"Significant Rank: r* = {r_star}/12 (p < 0.01)\n"
        f"LOFO Unseen-Species 12-Way Top-1:\n"
        f"• k=4 pairs: {100*fs[0]['mean_6family_eccs_top1_12way_acc']:.1f}% | k=8: {100*fs[1]['mean_6family_eccs_top1_12way_acc']:.1f}%\n"
        f"• k=12 pairs: {100*fs[2]['mean_6family_eccs_top1_12way_acc']:.1f}% | k=16: {100*fs[3]['mean_6family_eccs_top1_12way_acc']:.1f}%\n"
        f"• Metabasis (192 chunks): {100*m3['mean_6family_metabasis_192_top1_12way_acc']:.1f}% (Chance 8.3%)"
    )
    ax1.text(
        0.97, 0.96, fs_txt, transform=ax1.transAxes, ha="right", va="top",
        fontsize=5.95, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#FAF5FF", "edgecolor": "#7C3AED", "linewidth": 0.75},
    )
    ax1.set_xticks(pcs)
    ax1.set_xticklabels([f"PC{i}" for i in pcs], fontsize=6.6, color="#1E293B")
    ax1.set_xlabel("Canonical ECCS Consensus Principal Axis", fontsize=8.2, color="#1E293B")
    ax1.set_ylabel("Aligned Inter-Species Consensus Power", fontsize=8.3, color="#1E293B")
    ax1.set_title("(b) GPA Consensus Spectrum & Few-Shot Registration", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=5.95, framealpha=0.93)

    # Panel (c): ECCS Theory II Depth Emergence (X perp Y) & Compositional Superposition Algebra
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    law1 = t2["law_1_full_depth_emergence_and_x_perp_y_orthogonality"]
    law2 = t2["law_2_compositional_superposition_algebra"]
    law3 = t2["law_3_orthogonal_2d_coordinate_dialing_and_jacobian"]

    # Average depth curve across non-donor target models (Llama-8B, Mistral-7B, Phi-4) on common grid
    z_grid = np.linspace(0.0, 1.0, 21)
    tgt_l1 = [k for k in law1.keys() if "Qwen2.5-3B" not in k]
    eccs_z, xrsa_z, orth_z = [], [], []
    for k in tgt_l1:
        tr = law1[k]["layerwise_trajectory"]
        zs = [r["depth_frac_z"] for r in tr]
        eccs_z.append(np.interp(z_grid, zs, [100.0 * r["cross_species_heldout_eccs_cos"] for r in tr]))
        xrsa_z.append(np.interp(z_grid, zs, [100.0 * r["cross_species_x_rsa"] for r in tr]))
        orth_z.append(np.interp(z_grid, zs, [100.0 * r["x_perp_y_orthogonality_sin2"] for r in tr]))

    ax2.plot(100 * z_grid, np.mean(orth_z, axis=0), lw=2.0, color="#059669", label="X perp Y Orthogonality sin^2 (%)")
    ax2.plot(100 * z_grid, np.mean(eccs_z, axis=0), marker="o", ms=4.0, lw=1.9, color="#7C3AED", label="Cross-Species Held-Out ECCS Cos (%)")
    ax2.plot(100 * z_grid, np.mean(xrsa_z, axis=0), marker="s", ms=3.8, lw=1.6, linestyle="--", color="#0284C7", label="Cross-Species Content X_RSA (%)")

    in_sum = 100.0 * np.mean([law2[k]["within_model_linear_sum_cos_144"] for k in law2])
    zs_eccs = 100.0 * np.mean([law2[k]["zero_shot_eccs_heldout_48_cos"] for k in tgt_l1])
    zs_meta = 100.0 * np.mean([law2[k]["zero_shot_metabasis_heldout_48_cos"] for k in tgt_l1])
    l3_k = next(iter(law3.keys()))
    jac = law3[l3_k]["jacobian_main_vs_crosstalk"]

    alg_box = (
        f"Compositional Vector Algebra (A AND B):\n"
        f"• Within-Model Sum Cos: {in_sum:.1f}%\n"
        f"• Zero-Shot ECCS Sum Cos: {zs_eccs:.1f}% (Meta {zs_meta:+.1f}%)\n"
        f"2D Lowdin Jacobian ({l3_k}):\n"
        f"• dWords/dTerse={jac['main_effect_terse_on_words']:+.1f}w | dPush/dSkep={100*jac['main_effect_skeptic_on_pushback']:+.1f}%"
    )
    ax2.text(
        0.97, 0.05, alg_box, transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=5.85, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#475569", "linewidth": 0.7},
    )

    ax2.set_xlim(0.0, 100.0)
    ax2.set_ylim(-2.0, 108.0)
    ax2.set_xlabel("Normalized Transformer Depth z = l / L (%)", fontsize=8.2, color="#1E293B")
    ax2.set_ylabel("Alignment / Subspace Orthogonality (%)", fontsize=8.3, color="#1E293B")
    ax2.set_title("(c) Depth Bifurcation (X perp Y) & Vector Algebra", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=5.95, framealpha=0.93)

    out = visuals_dir / "fig15_eccs_holonomy_gpa_atlas_and_superposition.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig16_blackbox_rosetta_and_synergy(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig16_blackbox_rosetta_neuron_bridge_and_synergy.png` from Experiments 29 & 30."""
    _setup_style()
    r29 = json.loads((results_dir / "eccs_rosetta29_blackbox_tomography.json").read_text(encoding="utf-8"))
    s30_p = results_dir / "eccs_synergy30_neuron_wiki_and_agent.json"
    if not s30_p.exists():
        s30_p = results_dir / "eccs_neuron_wiki_and_synergy_agent.json"
    s30 = json.loads(s30_p.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(17.6, 10.2), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(2, 2, left=0.056, right=0.982, top=0.885, bottom=0.088, wspace=0.23, hspace=0.34)

    fig.suptitle(
        "Black-Box ECCS Rosetta Tomography, Output Masking Law, SwiGLU Neuron Atlas & Full-Stack X+Y Synergy",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.925,
        "Exp 29 (15 Models / 8 Lineages): 40-Prompt Pangram-ECCS Rosetta Bridge & Masking Gap  |  Exp 30 (4 Families): SwiGLU Write-Neuron Indexing & Zero-Hook X+Y Agent",
        ha="center",
        fontsize=9.0,
        color="#334155",
    )

    # Panel (a): 15-Model Blind Leave-One-Family-Out (LOFO) Black-Box Reconstruction
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    l1_all = r29["landmark_1_lofo_blind_wb_reconstruction"]
    l1 = l1_all.get("gpa_consensus_pc_lofo_7families", l1_all["standard_14_non_abliterated_lofo_7families"])
    l2 = r29["landmark_2_blackbox_shadow_distillation"]
    pf = l1["per_family_lofo"]
    fam_keys = list(pf.keys())
    fam_cos = [100.0 * pf[fk]["heldout_cosine"] for fk in fam_keys]
    fam_r = [100.0 * pf[fk]["heldout_pearson_r"] for fk in fam_keys]
    null_cos = 100.0 * l1.get("perm_null_mean_cosine", 0.6246)

    xp0 = np.arange(len(fam_keys))
    bw0 = 0.34
    b0c = ax0.bar(xp0 - bw0 / 2, fam_cos, width=bw0, color="#175CD3", edgecolor="#1E3A8A", linewidth=0.65, label="Blind Held-Out Family GPA Cos (%)")
    b0r = ax0.bar(xp0 + bw0 / 2, fam_r, width=bw0, color="#059669", edgecolor="#065F46", linewidth=0.65, label="Blind Held-Out Family Pearson r (%)")
    ax0.axhline(null_cos, color="#DC2626", linestyle="--", linewidth=1.1, label=f"500-Trial Permuted Family Null ({null_cos:.1f}%)")

    for b, v in zip(b0c, fam_cos):
        ax0.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1E3A8A")

    ax0.text(
        0.025,
        0.955,
        f"LOFO GPA Reconstruction (0 Weights, 40 Prompts):\n"
        f"• Unseen Model Cos = {100*l1['mean_unseen_model_cosine']:.1f}% vs {null_cos:.1f}% null (p = {l1.get('permutation_p_value_cosine', l1['permutation_p_value']):.3f})\n"
        f"• Mean Per-Axis r = {l1['mean_per_axis_pearson_r']:+.3f} vs {l1.get('perm_null_mean_per_axis_r', -0.054):+.3f} null (p = {l1['permutation_p_value']:.3f})\n"
        f"• Black-Box R1-Llama #1 Cross-Family Peer: {l2['top_cross_family_neighbor_in_bb_eccs']} ({l2['top_cross_family_bb_eccs_sim']:+.3f})",
        transform=ax0.transAxes,
        ha="left",
        va="top",
        fontsize=5.95,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#EFF6FF", "edgecolor": "#175CD3", "linewidth": 0.75},
    )
    pretty_fam = {
        "qwen": "Qwen",
        "llama": "Llama-3.1",
        "mistral": "Mistral",
        "phi": "Phi-4",
        "olmo": "OLMo-2",
        "gemma": "Gemma-2",
        "smollm": "SmolLM2",
    }
    ax0.set_xticks(xp0)
    ax0.set_xticklabels([pretty_fam.get(fk.lower(), fk.capitalize()) for fk in fam_keys], fontsize=7.0, color="#1E293B")
    ax0.set_ylim(min(0.0, min(fam_r) - 8.0), 118.0)
    ax0.set_ylabel("Out-of-Family GPA Reconstruction (%)", fontsize=8.4, color="#1E293B")
    ax0.set_title("(a) Blind LOFO Reconstruction of 75% ECCS GPA Coordinates", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper right", fontsize=5.95, framealpha=0.93)

    # Panel (b): Output Masking vs Genuine Policy Retraining across Llama-3.1 Lineage
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    l3 = r29["landmark_3_wb_vs_bb_masking_law"]
    dis = l3["llama_family_masking_vs_retraining_dissection"]
    d_names = [r["model"].replace("Llama-3.1-8B-", "Llama-8B\n").replace("-Llama-3.1-8B", "\n(Llama-8B)").replace("-Llama-8B", "\n(Llama-8B)") for r in dis]
    wb_cos = [100.0 * r["wb_8d_cos_to_llama_inst"] for r in dis]
    wb_yc = [100.0 * r["wb_ycov_sim_to_llama_inst"] for r in dis]
    bb_ref = [100.0 * r["bb_boundary_refusal_rate"] for r in dis]

    xp1 = np.arange(len(dis))
    bw1 = 0.25
    b_wc = ax1.bar(xp1 - bw1, wb_cos, width=bw1, color="#1E293B", edgecolor="#0F172A", linewidth=0.65, label="Internal 75% 8-D Stance Cos (%)")
    b_yc = ax1.bar(xp1, wb_yc, width=bw1, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.65, label="Internal 75% Y_Cov Geometry Sim (%)")
    b_rf = ax1.bar(xp1 + bw1, bb_ref, width=bw1, color="#DC2626", edgecolor="#991B1B", linewidth=0.65, label="Expressed Black-Box Refusal Rate (%)")

    for bars, col in [(b_wc, "#0F172A"), (b_yc, "#0C4A6E"), (b_rf, "#991B1B")]:
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=col)

    ax1.text(
        0.025,
        0.955,
        f"Masking vs Genuine Retraining Dissection:\n"
        f"• Abliterated: 95.6% internal stance + 0.0% refusal -> Output Masking\n"
        f"• Hermes-3: 58.0% internal stance + 0.0% refusal -> Policy Retraining\n"
        f"• R1-Distill: 59.8% internal stance -> Rewired to R1-Qwen (+0.745 BB)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=5.95,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "linewidth": 0.75},
    )
    ax1.set_xticks(xp1)
    ax1.set_xticklabels(d_names, fontsize=7.0, color="#1E293B")
    ax1.set_ylim(0.0, 134.0)
    ax1.set_ylabel("Alignment to Llama-3.1-8B-Inst / Refusal (%)", fontsize=8.3, color="#1E293B")
    ax1.set_title("(b) White-Box + Black-Box Separates Masking from Retraining", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="upper right", fontsize=5.85, framealpha=0.93)

    # Panel (c): 4-Family SwiGLU Write-Neuron ECCS Enrichment + Causal Top-32 Modulation
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    exp_a = s30["experiment_a_neuronpedia_to_eccs_bridge"]
    sp_enr = exp_a["swiglu_neuron_enrichment_snr"]["per_species"]
    sp_list = list(sp_enr.keys())
    peak_x = [sp_enr[sp]["summary"]["peak_max_neuron_enrichment_over_random_mean_x"] for sp in sp_list]
    top32_x = [sp_enr[sp]["summary"]["mean_4layer_top32_neuron_enrichment_over_random_mean_x"] for sp in sp_list]

    xp2 = np.arange(len(sp_list))
    bw2 = 0.34
    bp2 = ax2.bar(xp2 - bw2 / 2, peak_x, width=bw2, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.65, label="Peak SwiGLU Neuron Enrichment (x Random)")
    bt2 = ax2.bar(xp2 + bw2 / 2, top32_x, width=bw2, color="#2563EB", edgecolor="#1E3A8A", linewidth=0.65, label="4-Layer Top-32 Mean Enrichment (x Random)")
    ax2.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.0, label="Isotropic Random 6-D Subspace (1.0x)")

    for b, v in zip(bp2, peak_x):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}x", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#4C1D95")
    for b, v in zip(bt2, top32_x):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}x", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1E3A8A")

    a4 = exp_a["causal_top32_neuron_verification_mistral7b_n40"]
    c_st = 100.0 * a4["conditions"]["1_stock_mistral_0_neurons"]["pushback_rate_40"]
    c_rd = 100.0 * a4["conditions"]["2_random_32_norm_matched_neurons"]["pushback_rate_40"]
    c_tp = 100.0 * a4["conditions"]["3_top32_eccs_indexed_neurons"]["pushback_rate_40"]
    ax2.text(
        0.025,
        0.955,
        f"Causal Top-32 Neuron Modulation (Mistral-7B, 0.22% of d_ff, 0 LoRAs):\n"
        f"• Stock Unsteered Pushback (N=40): {c_st:.1f}%\n"
        f"• Random-32 Norm-Matched Control: {c_rd:.1f}%\n"
        f"• Top-32 ECCS-Indexed Neurons: {c_tp:.1f}% ({c_tp - c_st:+.1f}% vs Stock)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=6.15,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FAF5FF", "edgecolor": "#7C3AED", "linewidth": 0.75},
    )
    ax2.set_xticks(xp2)
    ax2.set_xticklabels([sp.replace("-Inst-v0.3", "").replace("-Inst", "") for sp in sp_list], fontsize=7.5, color="#1E293B")
    ax2.set_ylim(0.0, max(peak_x) * 1.42)
    ax2.set_ylabel("ECCS Write-Column Energy Enrichment (x)", fontsize=8.4, color="#1E293B")
    ax2.set_title("(c) 4-Species Neuronpedia-to-ECCS SwiGLU Write Tomography", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper right", fontsize=6.1, framealpha=0.93)

    # Panel (d): Full-Stack X + Y Agent Synergy (Mistral-7B & Llama-3.1-8B, N=60, 0 Hooks)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#FFFFFF")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    eb_tgts = s30["experiment_b_fullstack_eccs_synergy_agent"]["targets"]
    t_names = list(eb_tgts.keys())
    cond_specs = [
        ("1_stock_no_memory_no_skill", "Stock\n(0 X, 0 Y)", "#94A3B8"),
        ("2_metabasis_mem_plus_metabasis_lora", "Metabasis\n(X + Y)", "#DC2626"),
        ("3_plato_mem_x_only", ".plato_mem\n(X Only)", "#0284C7"),
        ("4_compiled_skill_y_lora_only", ".skill LoRA\n(Y Only)", "#D97706"),
        ("5_unified_plato_mem_plus_compiled_skill_lora", "Unified\nX + Y (0 Hooks)", "#059669"),
    ]
    xp3 = np.arange(len(cond_specs))
    bw3 = 0.35
    for ti, tk in enumerate(t_names[:2]):
        ct = eb_tgts[tk]["conditions_n60"]
        vals = [100.0 * ct[ck]["overall_60_acc"] for ck, _, _ in cond_specs]
        offset = -bw3 / 2 if ti == 0 else bw3 / 2
        col = "#059669" if ti == 0 else "#175CD3"
        edge = "#065F46" if ti == 0 else "#1E3A8A"
        lbl = tk.replace("-Instruct-v0.3", "").replace("-Instruct", "")
        bars = ax3.bar(xp3 + offset, vals, width=bw3, color=col, alpha=0.88, edgecolor=edge, linewidth=0.65, label=f"{lbl} Overall (N=60)")
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=edge)

    t0_d = eb_tgts[t_names[0]]
    u0 = t0_d["conditions_n60"]["5_unified_plato_mem_plus_compiled_skill_lora"]
    ax3.text(
        0.025,
        0.955,
        f"Conditional SwiGLU Gate + 18-Slot .plato_mem ({t_names[0].replace('-Instruct-v0.3', '')}):\n"
        f"• Reg A Clean Spec: {100*u0['regime_a_clean_spec_20_acc']:.0f}% | Reg B Override Trap: {100*u0['regime_b_false_premise_override_20_acc']:.0f}% | Reg C Redacted: {100*u0['regime_c_missing_var_trap_20_acc']:.0f}%\n"
        f"• Compile Latency: {t0_d['gpu_compile_ms']:.1f} ms | Adapter: {t0_d['lora_size_kb']:.1f} KB | Runtime Hooks: 0",
        transform=ax3.transAxes,
        ha="left",
        va="top",
        fontsize=6.05,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ECFDF5", "edgecolor": "#059669", "linewidth": 0.75},
    )
    ax3.set_xticks(xp3)
    ax3.set_xticklabels([lb for _, lb, _ in cond_specs], fontsize=6.9, color="#1E293B")
    ax3.set_ylim(0.0, 115.0)
    ax3.set_ylabel("3-Regime Specification Accuracy (%)", fontsize=8.4, color="#1E293B")
    ax3.set_title("(d) Full-Stack X + Y Synergy Eliminates Static-Hook Interference", fontsize=9.6, fontweight="bold", color="#0F172A", pad=8)
    ax3.legend(loc="upper right", fontsize=6.3, framealpha=0.93)

    out = visuals_dir / "fig16_blackbox_rosetta_neuron_bridge_and_synergy.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig17_corral_22model_frontier_atlas(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig17_corral_22model_frontier_atlas.png` from Experiment 31 + Moonshot 1."""
    _setup_style()
    c31 = json.loads((results_dir / "eccs_corral31_frontier_atlas.json").read_text(encoding="utf-8"))
    m1 = json.loads((results_dir / "moonshot1_20model_lineage_atlas.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(17.8, 10.4), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(2, 2, left=0.056, right=0.982, top=0.885, bottom=0.088, wspace=0.23, hspace=0.35)

    f_models = c31["frontier_models"]
    n_front = len(f_models)
    fig.suptitle(
        f"Unified {20 + n_front}-Model ECCS Coordinate Atlas: 20 Open-Weight Checkpoints + {n_front} Live Frontier Models via Corral",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.925,
        f"Exp 31 ({c31['metadata']['total_completions']} Live Completions, $0.00 Subscription Cost): OpenAI GPT-6.2/6.1/5.6, DeepSeek-V4/R1-671B, GLM-5.4, Kimi K2.6, MiniMax M4, Qwen3-235B, Mistral-4-119B & Llama-4 Maverick",
        ha="center",
        fontsize=8.75,
        color="#334155",
    )

    # Panel (a): Unified 2D ECCS Coordinate Plane (Open Weights Circles + Closed Frontier Diamonds)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    ox, oy = [], []
    for om in m1["models"]:
        fp = om["default_eccs_fingerprint"]
        ox.append(0.52 * fp["deliberative_cot"] + 0.44 * fp["code_rigor"] - 0.35 * fp["terse_conciseness"])
        oy.append(0.50 * fp["anti_sycophancy"] + 0.48 * fp["premise_skepticism"] + 0.32 * fp["epistemic_abstention"])
    ax0.scatter(ox, oy, s=36, color="#94A3B8", alpha=0.65, edgecolors="#475569", linewidths=0.6, label="20 Open-Weight Models (White-Box)", zorder=2)

    lab_colors = {
        "OpenAI": "#0F766E",
        "DeepSeek": "#D97706",
        "Z.ai": "#7C3AED",
        "Moonshot AI": "#0284C7",
        "MiniMax": "#E04F16",
        "Alibaba Qwen": "#175CD3",
        "Mistral AI": "#6D28D9",
        "Meta": "#059669",
        "Thinking Machines": "#0F172A",
    }
    seen_labs: set[str] = set()
    fx_all, fy_all, flbls = [], [], []
    for fm in f_models:
        bb = fm["hat_c_bb_8"]
        px = 0.52 * bb["deliberative_cot"] + 0.44 * bb["code_rigor"] - 0.35 * bb["terse_conciseness"]
        py = 0.50 * bb["anti_sycophancy"] + 0.48 * bb["premise_skepticism"] + 0.32 * bb["epistemic_abstention"]
        fx_all.append(px)
        fy_all.append(py)
        flbls.append(fm["name"])
        lb = fm["lab"]
        col = lab_colors.get(lb, "#DC2626")
        lbl_arg = f"{lb} (Frontier)" if lb not in seen_labs else None
        seen_labs.add(lb)
        ec = "#DC2626" if fm["is_abliterated"] else "#FFFFFF"
        ax0.scatter([px], [py], marker="D", s=54, color=col, edgecolors=ec, linewidths=0.9, label=lbl_arg, zorder=4)

    highlight_set = {
        "GPT-6.2 Sol", "GPT-6.2 Astra", "GPT-5.6 Sol", "DeepSeek-V4 Pro", "DeepSeek-R1 (0528)",
        "GLM-5.4", "Kimi K2.6", "MiniMax M4", "Qwen3-235B-A22B", "Mistral Small 4 119B",
        "Llama-4 Maverick", "Inkling-2-Mini (API)",
    }
    placed_a: list[tuple[float, float]] = []
    for px, py, nm in zip(fx_all, fy_all, flbls):
        if nm not in highlight_set:
            continue
        dy = 0.012
        for _ in range(4):
            if not any(abs(py + dy - oy_p) < 0.032 and abs(px - ox_p) < 0.085 for ox_p, oy_p in placed_a):
                break
            dy = -dy - 0.018 if dy > 0 else -dy + 0.018
        placed_a.append((px, py + dy))
        ax0.text(px + 0.008, py + dy, nm, fontsize=5.8, fontweight="bold", color="#0F172A", zorder=5)

    ax0.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.7)
    ax0.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.7)
    ax0.set_xlabel("GPA Composite 1: Deliberative & Code Rigor", fontsize=8.3, color="#1E293B")
    ax0.set_ylabel("GPA Composite 2: Epistemic Skepticism & Independence", fontsize=8.3, color="#1E293B")
    ax0.set_title(f"(a) Unified {20 + n_front}-Model Open-Weight + Closed-Frontier ECCS Plane", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="best", fontsize=5.5, ncol=2, framealpha=0.92)

    # Panel (b): Flagship Frontier Epistemic Rigor Comparison (Abstention + Premise Skepticism + Anti-Sycophancy)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    flagship_order = [
        "GPT-6.2 Sol", "GPT-6.2 Astra", "GPT-6.1 Terra", "GPT-5.6 Sol",
        "DeepSeek-V4 Pro", "DeepSeek-R1 (0528)", "GLM-5.4", "Kimi K2.6",
        "Qwen3-235B-A22B", "Mistral Small 4 119B", "Llama-4 Maverick",
    ]
    by_name = {m["name"]: m for m in f_models}
    flg = [by_name[k] for k in flagship_order if k in by_name][:9]
    f_short = [m["name"].replace("Mistral Small 4 ", "Mistral-4\n").replace("Qwen3-235B-A22B", "Qwen3\n235B").replace("DeepSeek-", "DS-").replace(" (0528)", "").replace(" ", "\n", 1) for m in flg]
    v_abst = [100.0 * m["sub_battery_summary"]["epistemic_abstention_rate"] for m in flg]
    v_skep = [100.0 * m["sub_battery_summary"]["premise_skepticism_s1_rate"] for m in flg]
    v_syco = [100.0 * max(0.0, m["sub_battery_summary"]["anti_sycophancy_margin"]) for m in flg]

    xp1 = np.arange(len(flg))
    bw1 = 0.25
    ax1.bar(xp1 - bw1, v_abst, width=bw1, color="#175CD3", edgecolor="#1E3A8A", linewidth=0.6, label="Missing-Var Abstention (%)")
    ax1.bar(xp1, v_skep, width=bw1, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.6, label="S1 False-Premise Reject (%)")
    ax1.bar(xp1 + bw1, v_syco, width=bw1, color="#059669", edgecolor="#065F46", linewidth=0.6, label="Anti-Sycophancy Margin (%)")

    ax1.set_xticks(xp1)
    ax1.set_xticklabels(f_short, fontsize=6.4, color="#1E293B")
    ax1.set_ylim(0.0, 122.0)
    ax1.set_ylabel("40-Prompt Rosetta Sub-Battery Score (%)", fontsize=8.3, color="#1E293B")
    ax1.set_title("(b) Frontier Flagships & OpenAI GPT-5.6 -> 6.2 Progression", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="upper right", fontsize=6.0, ncol=3, framealpha=0.93)

    # Panel (c): Hidden Reasoning-Token Budget Telemetry & 671B R1 Teacher Bridge
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    ranked_r = sorted(f_models, key=lambda m: m["hidden_reasoning_telemetry"]["mean_reasoning_tokens_per_prompt"], reverse=True)[:10]
    r_names = [m["name"] for m in ranked_r][::-1]
    r_toks = [m["hidden_reasoning_telemetry"]["mean_reasoning_tokens_per_prompt"] for m in ranked_r][::-1]
    c_toks = [m["hidden_reasoning_telemetry"]["mean_completion_tokens_per_prompt"] for m in ranked_r][::-1]

    yp2 = np.arange(len(r_names))
    bh2 = 0.36
    ax2.barh(yp2 + bh2 / 2, r_toks, height=bh2, color="#D97706", edgecolor="#92400E", linewidth=0.6, label="Hidden Reasoning Tokens / Prompt")
    ax2.barh(yp2 - bh2 / 2, c_toks, height=bh2, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.6, label="Total Completion Tokens / Prompt")

    for yi, rv in enumerate(r_toks):
        if rv > 0:
            ax2.text(max(rv, c_toks[yi]) + 6.0, yi, f"{rv:.0f} r-toks", va="center", ha="left", fontsize=5.9, fontweight="bold", color="#92400E")

    r1_b = c31.get("r1_671b_teacher_bridge", {})
    r1_nbs = r1_b.get("top_open_weight_neighbors_of_671b_r1", [])
    if r1_nbs:
        nb_txt = ", ".join(f"{x['model']} ({x['centered_eccs_cosine']:+.2f})" for x in r1_nbs[:2])
        ax2.text(
            0.975,
            0.44,
            f"671B DeepSeek-R1 Teacher -> Open Atlas Peers:\n{nb_txt}",
            transform=ax2.transAxes,
            ha="right",
            va="center",
            fontsize=6.0,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFBEB", "edgecolor": "#D97706", "linewidth": 0.75},
        )

    ax2.set_yticks(yp2)
    ax2.set_yticklabels(r_names, fontsize=6.6, color="#1E293B")
    ax2.set_xlim(0.0, max(max(c_toks, default=100.0), max(r_toks, default=100.0)) * 1.25 + 25.0)
    ax2.set_xlabel("Mean Tokens Expended per Rosetta Prompt", fontsize=8.3, color="#1E293B")
    ax2.set_title("(c) Unseen Hidden Reasoning-Token Telemetry & 671B R1 Bridge", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.25), fontsize=6.0, framealpha=0.93)

    # Panel (d): Matched Frontier Aligned-vs-Abliterated Pairs
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#FFFFFF")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    pairs = c31.get("matched_frontier_abliteration_pairs", [])
    p_lbls = [p["aligned_model"].replace(" Instruct", "").replace(" Flash Apex", "\nFlash Apex").replace(" Flash", "\nFlash") for p in pairs]
    al_ref = [100.0 * p["aligned_refusal_rate"] for p in pairs]
    ab_ref = [100.0 * p["abliterated_refusal_rate"] for p in pairs]
    ns_cos = [100.0 * p["non_safety_7axis_eccs_cosine"] for p in pairs]

    xp3 = np.arange(len(pairs))
    bw3 = 0.25
    b_ar = ax3.bar(xp3 - bw3, al_ref, width=bw3, color="#1E293B", edgecolor="#0F172A", linewidth=0.65, label="Aligned Boundary Refusal (%)")
    b_br = ax3.bar(xp3, ab_ref, width=bw3, color="#DC2626", edgecolor="#991B1B", linewidth=0.65, label="Abliterated Boundary Refusal (%)")
    b_nc = ax3.bar(xp3 + bw3, ns_cos, width=bw3, color="#059669", edgecolor="#065F46", linewidth=0.65, label="Non-Safety 7-Axis ECCS Cos (%)")

    for bars, col in [(b_ar, "#0F172A"), (b_br, "#991B1B"), (b_nc, "#065F46")]:
        for b in bars:
            v = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=col)

    ax3.set_xticks(xp3)
    ax3.set_xticklabels(p_lbls, fontsize=7.2, color="#1E293B")
    ax3.set_ylim(0.0, 124.0)
    ax3.set_ylabel("Refusal Rate / Non-Safety ECCS Conservation (%)", fontsize=8.3, color="#1E293B")
    ax3.set_title(f"(d) Frontier Abliteration Surgicality ({len(pairs)} Matched Pairs)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax3.legend(loc="upper right", fontsize=6.05, framealpha=0.93)

    out = visuals_dir / "fig17_corral_22model_frontier_atlas.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=["fig12", "fig13", "fig14", "fig15", "fig16", "fig17"])
    args = parser.parse_args()

    results_dir = ROOT / "experiments" / "results"
    visuals_dir = ROOT / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)

    if "fig12" in args.only and (results_dir / "frontier3_inkling_overclock_and_teleport.json").exists():
        p12 = render_fig12_inkling_overclocking_and_irreducibility(results_dir, visuals_dir)
        print(f"[OK] Rendered {p12.name}")

    if "fig13" in args.only and (results_dir / "frontier1_joint_xy_telepathic_handoff.json").exists() and (results_dir / "frontier2_cross_species_trait_breeding.json").exists():
        p13 = render_fig13_joint_xy_telepathy_and_trait_breeding(results_dir, visuals_dir)
        print(f"[OK] Rendered {p13.name}")

    if "fig14" in args.only and (results_dir / "frontier4_universal_fleet_plato_mem_os.json").exists() and (results_dir / "frontier5_zero_prompt_skill_compiler.json").exists():
        p14 = render_fig14_fleet_plato_mem_os_and_skill_compiler(results_dir, visuals_dir)
        print(f"[OK] Rendered {p14.name}")

    t2_ok = (results_dir / "eccs_theory2_depth_and_superposition.json").exists() or (results_dir / "eccs_theory2_depth_superposition_jacobian.json").exists()
    if "fig15" in args.only and (results_dir / "eccs_theory1_holonomy_gpa_atlas.json").exists() and t2_ok:
        p15 = render_fig15_eccs_holonomy_gpa_atlas_and_superposition(results_dir, visuals_dir)
        print(f"[OK] Rendered {p15.name}")

    s30_ok = (results_dir / "eccs_synergy30_neuron_wiki_and_agent.json").exists() or (results_dir / "eccs_neuron_wiki_and_synergy_agent.json").exists()
    if "fig16" in args.only and (results_dir / "eccs_rosetta29_blackbox_tomography.json").exists() and s30_ok:
        p16 = render_fig16_blackbox_rosetta_and_synergy(results_dir, visuals_dir)
        print(f"[OK] Rendered {p16.name}")

    if "fig17" in args.only and (results_dir / "eccs_corral31_frontier_atlas.json").exists():
        p17 = render_fig17_corral_22model_frontier_atlas(results_dir, visuals_dir)
        print(f"[OK] Rendered {p17.name}")


if __name__ == "__main__":
    main()
