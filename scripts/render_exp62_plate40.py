#!/usr/bin/env python3
"""Render 300-DPI Publication Plate 40 for Experiment 62:
Swarm-Proof Native-BF16 Held-Out 2-Hop Closure, <think> 33-D Step-Transition Debt, and N=800 Negative Activation-Compiler Gate.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
VISUALS_DIR = ROOT / "visuals"


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
        }
    )


def render_plate_40() -> Path:
    _apply_pub_style()
    l62 = json.loads((RESULTS_DIR / "eccs_unverb62_bf16_transition_gate_and_swiglu_compiler.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(17.2, 10.8), dpi=300)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.40,
        wspace=0.24,
        left=0.065,
        right=0.975,
        top=0.892,
        bottom=0.085,
    )

    fig.suptitle(
        "Plate 40 · Held-Out 7-Species 2-Hop Closure, <think> 33-D Transition Debt & N=800 Negative Steering Gate (Exp 62)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.924,
        "Native BF16 (0 Quantization) | 7 Architectures Incl. LiquidAI LFM2.5 | Disjoint Notations | 4,400 MATH-500 + GSM8K Rollouts with Exact DeLong & McNemar CIs",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )

    # Panel A: Held-Out Split-A -> Split-B 2-Hop Triangle Closure & Unseen-Regime Transport
    ax_a = fig.add_subplot(gs[0, 0])
    s1 = l62["stage1_heldout_geometry_and_transport_baselines"]
    st_b = s1["cross_notation_state_17d_stratified_splitB"]
    tr_b = s1["cross_notation_transition_33d_stratified_splitB"]
    ur_b = s1["cross_notation_transition_33d_unseen_regimes_4to6"]

    labels_a = [
        "17-D State\n(Unseen Instances)",
        "33-D Transition\n(Unseen Instances)",
        "33-D Transition\n(Unseen Algorithms)",
        "Unseen-Algo 1-Hop:\nECCS vs Rank-33 Proc",
    ]
    obs_vals = [
        st_b["heldout_3cycle_loop_cosine_obs"],
        tr_b["heldout_3cycle_loop_cosine_obs"],
        ur_b["heldout_3cycle_loop_cosine_obs"],
        ur_b["heldout_transport_cosine_by_method"]["eccs_multispecies_atlas"]["mean"],
    ]
    base_vals = [
        st_b["heldout_3cycle_loop_null_q99"],
        tr_b["heldout_3cycle_loop_null_q99"],
        ur_b["heldout_3cycle_loop_null_q99"],
        ur_b["heldout_transport_cosine_by_method"]["pairwise_procrustes_rank_k"]["mean"],
    ]
    xa = np.arange(len(labels_a))
    w = 0.34
    b1 = ax_a.bar(xa - w / 2, obs_vals, width=w, color="#059669", edgecolor="#0F172A", lw=0.6, label="ECCS Held-Out Split B (p = 0.0025)")
    b2 = ax_a.bar(xa + w / 2, base_vals, width=w, color="#94A3B8", edgecolor="#0F172A", lw=0.6, label="Block-Perm Null q99 / Rank-33 Procrustes")
    for bars, col in ((b1, "#065F46"), (b2, "#334155")):
        for bar in bars:
            v = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels_a, fontsize=8.0, fontweight="bold")
    ax_a.set_ylim(0, 1.02)
    ax_a.set_ylabel("Held-Out Cosine Similarity", fontsize=9.0)
    ax_a.legend(loc="upper right", fontsize=7.6, framealpha=0.94)
    ax_a.set_title("A. Strictly Held-Out Split-A -> Split-B 2-Hop Closure (Disjoint Notations)", fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)

    # Panel B: <think> Scratchpads (Qwen3-8B & DeepSeek-R1-Distill-7B) vs Surface & White-Box Logits
    ax_b = fig.add_subplot(gs[0, 1])
    s2 = l62["stage2_gate_part_a_transition_monitors_vs_baselines"]
    methods_b = [
        ("phase1_naive_token_max_static_state", "Phase-1\nStatic Max", "#CBD5E1"),
        ("cv5_whitebox_logit_entropy_and_margin", "CV5 White-Box\nLogit Ent+Margin", "#64748B"),
        ("cv5_surface_length_and_steps", "CV5 Surface\nLength+Steps", "#F59E0B"),
        ("cv5_surface_plus_whitebox_logits", "CV5 Surface\n+ Logits", "#3B82F6"),
        ("cv5_unverbalized_transition_33d_plus_state_17d", "CV5 ECCS 33-D\nTransition+17-D", "#059669"),
    ]
    xb = np.arange(len(methods_b))
    wb = 0.34
    for offset, sp_key, sp_lbl, col_override in (
        (-wb / 2, "Qwen3-8B", "Qwen3-8B (<think>, 1132 tok)", "#047857"),
        (wb / 2, "DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-7B (<think>, 1029 tok)", "#1D4ED8"),
    ):
        a2 = s2[sp_key]["task_a2_trajectory_failure_detection_aurocs"]
        vals = [a2[m_k]["auroc"] for m_k, _, _ in methods_b]
        lows = [vals[i] - a2[methods_b[i][0]]["ci95"][0] for i in range(len(methods_b))]
        highs = [a2[methods_b[i][0]]["ci95"][1] - vals[i] for i in range(len(methods_b))]
        bars_b = ax_b.bar(xb + offset, vals, width=wb, color=col_override, alpha=0.88, edgecolor="#0F172A", lw=0.6, label=sp_lbl)
        ax_b.errorbar(xb + offset, vals, yerr=[lows, highs], fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.5)
        for bar, v in zip(bars_b, vals):
            ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.038, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
    ax_b.axhline(0.5, color="#94A3B8", linestyle=":", lw=1.1)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _ in methods_b], fontsize=7.8, fontweight="bold")
    ax_b.set_ylim(0.40, 1.02)
    ax_b.set_ylabel("Failure Detection AUROC (DeLong 95% CI)", fontsize=9.0)
    ax_b.legend(loc="lower right", fontsize=7.6, framealpha=0.94)
    ax_b.set_title("B. <think> Reasoning Failure Detection: 33-D Transition Beats White-Box Logits", fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)

    # Panel C: Regime Split Across All 6 Rollout Models (Incremental Delta Over Surface + Logits & vs Logits Alone)
    ax_c = fig.add_subplot(gs[1, 0])
    sp_order = [
        ("Qwen3-8B", "Qwen3-8B\n(<think>)"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill-7B\n(<think>)"),
        ("Liquid-LFM2.5-1.2B", "Liquid-1.2B\n(Short-Conv)"),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B\n(Instruct)"),
        ("OLMo-2-1124-7B-Instruct", "OLMo-2-7B\n(Instruct)"),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-8B\n(Instruct)"),
    ]
    xc = np.arange(len(sp_order))
    wc = 0.34
    d_vs_logits = [s2[k]["task_a2_paired_delong_comparisons"]["cv5_omega_vs_cv5_whitebox_logits"]["delta_auroc"] for k, _ in sp_order]
    d_inc_all = [s2[k]["task_a2_paired_delong_comparisons"]["cv5_incremental_omega_over_surface_plus_logits"]["delta_auroc"] for k, _ in sp_order]
    p_inc_all = [s2[k]["task_a2_paired_delong_comparisons"]["cv5_incremental_omega_over_surface_plus_logits"]["delong_p"] for k, _ in sp_order]

    bc1 = ax_c.bar(xc - wc / 2, d_vs_logits, width=wc, color="#0EA5E9", edgecolor="#0F172A", lw=0.6, label="Delta AUROC: 33-D Omega vs White-Box Logits")
    bc2 = ax_c.bar(
        xc + wc / 2,
        d_inc_all,
        width=wc,
        color=["#059669" if v > 0 else "#E11D48" for v in d_inc_all],
        edgecolor="#0F172A",
        lw=0.6,
        label="Incremental Delta Over (Surface Length + Logits)",
    )
    ax_c.axhline(0.0, color="#0F172A", lw=1.0)
    for bar, v in zip(bc1, d_vs_logits):
        yp = v + 0.008 if v >= 0 else v - 0.022
        ax_c.text(bar.get_x() + bar.get_width() / 2, yp, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0369A1")
    for bar, v, pv in zip(bc2, d_inc_all, p_inc_all):
        star = "*" if pv < 0.01 else ""
        yp = v + 0.008 if v >= 0 else v - 0.022
        ax_c.text(bar.get_x() + bar.get_width() / 2, yp, f"{v:+.2f}{star}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46" if v > 0 else "#9F1239")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in sp_order], fontsize=7.8, fontweight="bold")
    ax_c.set_ylim(-0.14, 0.25)
    ax_c.set_ylabel("Paired DeLong Delta AUROC", fontsize=9.0)
    ax_c.legend(loc="upper right", fontsize=7.5, framealpha=0.94)
    ax_c.set_title("C. Honest Regime Split: <think> Scratchpads Win; Non-<think> Length+Logits Suffice", fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)

    # Panel D: Honest Negative Gate (Pooled N = 800, 4 Targets x 5 Arms = 4,000 Rollouts)
    ax_d = fig.add_subplot(gs[1, 1])
    s3 = l62["stage3_gate_part_b_event_gated_swiglu_compiler"]
    per_t = {c["target_tag"]: c["arms"] for c in s3["per_target_5arm_benchmarks"]}
    t_order = [
        ("Liquid-LFM2.5-1.2B", "Liquid-1.2B"),
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B"),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
        ("OLMo-2-1124-7B-Instruct", "OLMo-2-7B"),
    ]
    arm_specs = [
        ("stock_bf16", "Stock BF16", "#64748B"),
        ("gated_cross_species_swiglu", "Gated SwiGLU (p=0.375)", "#059669"),
        ("gated_shuffled_chart_matched_norm", "Shuffled Norm Ctrl (p=1.00)", "#F59E0B"),
        ("gated_random_stiefel_matched_norm", "Haar Stiefel Ctrl (p=0.688)", "#94A3B8"),
        ("unconditional_all_token_steering", "Unconditional All-Token", "#E11D48"),
    ]
    xd = np.arange(len(t_order) + 1)
    wd = 0.16
    for idx_arm, (a_key, a_lbl, a_col) in enumerate(arm_specs):
        accs = [per_t[tk][a_key]["accuracy"] * 100.0 for tk, _ in t_order]
        pooled_acc = float(np.mean(accs))
        accs.append(pooled_acc)
        pos = xd + (idx_arm - 2.0) * wd
        bars_d = ax_d.bar(pos, accs, width=wd, color=a_col, edgecolor="#0F172A", lw=0.5, label=a_lbl)
        if idx_arm in (0, 1, 2):
            ax_d.text(bars_d[-1].get_x() + wd / 2, accs[-1] + 1.0, f"{accs[-1]:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0F172A", rotation=90)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in t_order] + ["Pooled\n(N=800/arm)"], fontsize=8.0, fontweight="bold")
    ax_d.set_ylim(20, 84)
    ax_d.set_ylabel("MATH-500 + GSM8K Solve Accuracy (%)", fontsize=9.0)
    ax_d.legend(loc="upper right", fontsize=7.1, ncol=2, framealpha=0.94)
    ax_d.set_title("D. Negative Steering Gate (4,000 Rollouts): ker(J_128) Zero-Shot Pulses Are Null", fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)

    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VISUALS_DIR / "fig40_bf16_heldout_transition_gate_and_swiglu_compiler.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Rendered {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    render_plate_40()
