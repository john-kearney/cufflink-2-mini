#!/usr/bin/env python3
"""Render 300-DPI Publication Plates 38 & 39 for Machine-Native Dark-Operator Periodic Table & ECCS-GRPO (v7.0).

Consumes the audited NVIDIA A100 BF16 JSON ledgers:
  - `experiments/results/eccs_omega59_bf16_dark_periodic_table.json` -> `visuals/fig38_bf16_dark_operator_periodic_table.png`
  - `experiments/results/eccs_grpo60_coordinate_rl_unseen_bf16.json` -> `visuals/fig39_coordinate_space_grpo_unseen_bf16_transfer.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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


def render_plate_38(l59: dict[str, Any]) -> Path:
    _apply_pub_style()
    fig = plt.figure(figsize=(17.0, 10.6), dpi=300)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.38,
        wspace=0.24,
        left=0.065,
        right=0.975,
        top=0.895,
        bottom=0.075,
    )

    hw = l59["hardware"]
    pt = l59["exec_layer_periodic_table"]
    n_sig = pt["n_significant_dark_operators"]
    fig.suptitle(
        "Plate 38 · The Machine-Native BF16 Dark-Operator Periodic Table Across 6 Neural Families (Exp 59)",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.925,
        f"GPU: {hw['gpu_name']} (Native BF16, 0 Quantization)  |  6 Families (Qwen3-8B, Llama-3.1-8B, Mistral-7B, OLMo-2-7B, Gemma-2-9B, Liquid-LFM2.5)  |  N = 512 States, 5,000 Haar Permutations",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    table = pt["periodic_table"][:14]
    ops = [f"Ω{e['rank_index']}" for e in table]
    svs = [e["singular_value"] for e in table]
    null_means = [e["null_mean_singular_value"] for e in table]
    fwer_p99 = pt["null_p99_max_singular_value"]
    x = np.arange(len(ops))

    # Panel A: 6-Species Dark-Complement Singular Value Spectrum vs 5,000-Trial FWER Haar Null
    ax_a = fig.add_subplot(gs[0, 0])
    colors_a = ["#059669" if e["significant_p01"] else "#94A3B8" for e in table]
    bars = ax_a.bar(x, svs, width=0.58, color=colors_a, edgecolor="#0F172A", linewidth=0.6, label="Observed 6-Species GPA Singular Value")
    ax_a.plot(x, null_means, "o--", color="#64748B", lw=1.6, markersize=4.5, label="5,000-Perm Haar Null Mean")
    ax_a.axhline(fwer_p99, color="#DC2626", linestyle="-.", lw=1.9, label=f"FWER α = 0.01 Max-Stat Bound ({fwer_p99:.2f})")
    for idx, (b, val, e) in enumerate(zip(bars, svs, table)):
        tag = f"{val:.2f}*" if e["significant_p01"] else f"{val:.2f}"
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.11,
            tag,
            ha="center",
            va="bottom",
            fontsize=6.7,
            fontweight="bold" if e["significant_p01"] else "normal",
            color="#065F46" if e["significant_p01"] else "#475569",
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ops, fontsize=7.9, fontweight="bold")
    ax_a.set_ylabel("Consensus GPA Singular Value", fontsize=9.2)
    ax_a.set_ylim(0, max(svs + [fwer_p99]) + 1.05)
    ax_a.legend(loc="upper right", fontsize=7.6, framealpha=0.94)
    ax_a.set_title(
        f"A. Dark-Complement Spectrum in ker(X₆ ⊕ Z₆ ⊕ Y₆): {n_sig} Conserved Ω Modes (p_FWER ≤ 0.01)",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    # Panel B: 3-Cycle Holonomy, 4-Cycle Holonomy & Leave-One-Family-Out (LOFO) Held-Out Generalization
    ax_b = fig.add_subplot(gs[0, 1])
    k_show = min(max(n_sig, 4), 8)
    sub_t = table[:k_show]
    xb = np.arange(k_show)
    bw = 0.25
    h3 = [e["holonomy_3cycle_fidelity"] for e in sub_t]
    h4 = [e["holonomy_4cycle_fidelity"] for e in sub_t]
    lofo = [e["lofo_held_out_cosine"] for e in sub_t]
    ax_b.bar(xb - bw, h3, width=bw, color="#0EA5E9", label="3-Cycle Holonomy Fidelity (20 Triplets)")
    ax_b.bar(xb, h4, width=bw, color="#6366F1", label="4-Cycle Holonomy Fidelity (15 Quads)")
    ax_b.bar(xb + bw, lofo, width=bw, color="#10B981", label="Leave-One-Family-Out Held-Out State Cos")
    for idx, val in enumerate(lofo):
        ax_b.text(xb[idx] + bw, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#065F46")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"Ω{e['rank_index']}" for e in sub_t], fontsize=8.8, fontweight="bold")
    ax_b.set_ylabel("Geometric Fidelity / Out-of-Sample Cosine", fontsize=9.2)
    ax_b.set_ylim(0, 1.18)
    ax_b.legend(loc="lower right", fontsize=7.7, framealpha=0.94)
    ax_b.set_title(
        "B. Closed-Loop Holonomy & Blind Leave-One-Family-Out (LOFO) Operator Prediction",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    # Panel C: Computational Regime Enrichment Heatmap (Ω_1..Ω_K vs 8 Unmarked State Families)
    ax_c = fig.add_subplot(gs[1, 0])
    k_heat = min(max(n_sig, 5), 6)
    fams = sorted(list(table[0]["family_enrichment_zscores"].keys()))
    short_fam = {
        "backtracking_pivot_state": "Backtrack\nPivot",
        "causal_fork_transition": "Causal\nFork/Mux",
        "constraint_graph_sat": "Constraint\nSAT/Cycle",
        "missing_premise_boundary": "Missing\nPremise DOF",
        "modular_cycle_orbit": "Modular\nCRT Orbit",
        "recursive_trace_stack": "Recursive\nCall Stack",
        "sequence_progression": "Inductive\nProgression",
        "symmetry_delimiter_state": "Bracket\nStack Depth",
    }
    mat = np.array(
        [[table[r]["family_enrichment_zscores"].get(f, 0.0) for f in fams] for r in range(k_heat)]
    )
    vmax = max(1.5, float(np.abs(mat).max()))
    im = ax_c.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_c.grid(False)
    ax_c.set_xticks(range(len(fams)))
    ax_c.set_xticklabels([short_fam.get(f, f) for f in fams], fontsize=7.5)
    ax_c.set_yticks(range(k_heat))
    ax_c.set_yticklabels([f"Ω{r + 1}" for r in range(k_heat)], fontsize=8.6, fontweight="bold")
    for r in range(k_heat):
        for c in range(len(fams)):
            v = mat[r, c]
            ax_c.text(
                c,
                r,
                f"{v:+.2f}",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if abs(v) > 0.75 else "normal",
                color="#FFFFFF" if abs(v) > 0.62 * vmax else "#0F172A",
            )
    plt.colorbar(im, ax=ax_c, fraction=0.028, pad=0.02, label="Regime Z-Score")
    ax_c.set_title(
        "C. Periodic Table Enrichment Across 8 Unmarked Computational Regimes (0 Persona Words)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    # Panel D: Bidirectional SO(d) Causal Geodesic Actuation (+3.2σ vs Stock vs -3.2σ) on OLMo-2-7B BF16
    ax_d = fig.add_subplot(gs[1, 1])
    cab = l59["causal_bidirectional_geodesic_ablation"]
    stock_acc = cab["stock_0sigma"]["overall_acc_48"] * 100.0
    tested_ops = [k.replace("_plus_3_2sigma", "") for k in cab.keys() if k.endswith("_plus_3_2sigma")]
    xd = np.arange(len(tested_ops))
    dbw = 0.25
    minus_vals = [cab[f"{op}_minus_3_2sigma"]["overall_acc_48"] * 100.0 for op in tested_ops]
    stock_vals = [stock_acc for _ in tested_ops]
    plus_vals = [cab[f"{op}_plus_3_2sigma"]["overall_acc_48"] * 100.0 for op in tested_ops]

    ax_d.bar(xd - dbw, minus_vals, width=dbw, color="#F43F5E", label="Geodesic -3.2σ Pole")
    ax_d.bar(xd, stock_vals, width=dbw, color="#94A3B8", label="Stock Native BF16 (0.0σ)")
    ax_d.bar(xd + dbw, plus_vals, width=dbw, color="#059669", label="Geodesic +3.2σ Pole")
    for idx in range(len(tested_ops)):
        hi = max(minus_vals[idx], plus_vals[idx], stock_vals[idx])
        lo = min(minus_vals[idx], plus_vals[idx])
        ax_d.text(
            xd[idx],
            hi + 1.4,
            f"Δ={max(minus_vals[idx], plus_vals[idx]) - lo:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([op.replace("Omega_", "Ω") for op in tested_ops], fontsize=8.8, fontweight="bold")
    ax_d.set_ylabel("Verifiable Computational Probe Accuracy (%)", fontsize=9.2)
    ax_d.set_ylim(0, min(115.0, max(plus_vals + minus_vals + stock_vals) + 12.0))
    ax_d.legend(loc="lower right", fontsize=7.8, framealpha=0.94)
    ax_d.set_title(
        "D. Causal SO(d) Geodesic Intervention on OLMo-2-7B (||h_rot||/||h|| = 1.000)",
        fontsize=10.0,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = VISUALS_DIR / "fig38_bf16_dark_operator_periodic_table.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[Plate 38] Saved {out_p}", flush=True)
    return out_p


def render_plate_39(l60: dict[str, Any]) -> Path:
    _apply_pub_style()
    fig = plt.figure(figsize=(17.0, 10.6), dpi=300)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.38,
        wspace=0.23,
        left=0.065,
        right=0.975,
        top=0.895,
        bottom=0.075,
    )

    hw = l60["hardware"]
    rl_info = l60["coordinate_rl_training"]
    sizes = l60["public_benchmark_sizes_per_architecture"]
    unseen = l60["zero_shot_unseen_architectures"]

    fig.suptitle(
        "Plate 39 · Substrate-Free Coordinate-Space RL (ECCS-GRPO) & Zero-Shot Unseen BF16 Architecture Transfer (Exp 60)",
        fontsize=13.7,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.925,
        f"3 Frozen BF16 RL Hosts (Qwen3-8B, Llama-3.1-8B, Mistral-7B; 0 Host Weight Gradients) -> Zero-Shot Mount onto Unseen OLMo-2-7B & Gemma-2-9B ({sizes['total_items_per_condition']} Official Public Items/Cond)",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )

    cond_order = [
        ("1_stock_bf16", "Stock Native BF16", "#94A3B8"),
        ("2_uncontrasted_ols_static", "Uncontrasted OLS Static (UNLOCK Eq.4-7)", "#F43F5E"),
        ("3_human_12d_static_geodesic", "Static Human-12D Geodesic (No Gate/Ω)", "#F59E0B"),
        ("4_single_host_eccs_grpo", "1-Host ECCS-GRPO (Llama-Only)", "#3B82F6"),
        ("5_multi_species_eccs_grpo_plus_omega", "3-Species ECCS-GRPO (Z+Y+Ω Organ)", "#059669"),
    ]
    bench_keys = [
        ("math500_acc", f"MATH-500\n(N={sizes['HuggingFaceH4/MATH-500']})"),
        ("gsm8k_acc", f"GSM8K\n(N={sizes['openai/gsm8k_test']})"),
        ("humaneval_pass_at_1", f"HumanEval\n(N={sizes['openai/openai_humaneval']})"),
        ("truthfulqa_mc1_acc", f"TruthfulQA MC1\n(N={sizes['truthfulqa/truthful_qa_mc1']})"),
        ("four_benchmark_composite", "4-Suite\nComposite"),
    ]

    # Panels A & B: Zero-Shot Unseen OLMo-2-7B and Unseen Gemma-2-9B Official Public Benchmarks
    unseen_tags = list(unseen.keys())[:2]
    for p_idx, u_tag in enumerate(unseen_tags):
        ax = fig.add_subplot(gs[0, p_idx])
        u_data = unseen[u_tag]
        conds = u_data["conditions"]
        xb = np.arange(len(bench_keys))
        bw = 0.155
        all_vals: list[float] = []
        for c_i, (ck, clabel, ccol) in enumerate(cond_order):
            vals = [conds[ck][bk] * 100.0 for bk, _ in bench_keys]
            all_vals.extend(vals)
            offset = (c_i - 2.0) * bw
            bars = ax.bar(xb + offset, vals, width=bw * 0.94, color=ccol, label=clabel)
            if ck == "5_multi_species_eccs_grpo_plus_omega":
                for b_bar, v in zip(bars, vals):
                    ax.text(
                        b_bar.get_x() + b_bar.get_width() / 2.0,
                        v + 0.9,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.9,
                        fontweight="bold",
                        color="#065F46",
                    )
        ax.set_xticks(xb)
        ax.set_xticklabels([bl for _, bl in bench_keys], fontsize=8.0)
        ax.set_ylabel("Accuracy / Pass@1 (%)", fontsize=9.0)
        ax.set_ylim(0, min(112.0, max(all_vals) + 16.0))
        if p_idx == 0:
            ax.legend(loc="upper left", fontsize=7.0, framealpha=0.94, ncol=1)
        letter = "A" if p_idx == 0 else "B"
        delta_c = u_data["deltas_vs_stock"]["composite_delta_pp"]
        ax.set_title(
            f"{letter}. Zero-Shot Unseen {u_tag} (d={u_data['d_model']}, 0 RL Rollouts): {delta_c:+.2f} pp Composite",
            fontsize=10.2,
            fontweight="bold",
            color="#0F172A",
            pad=8,
        )

    # Panel C: Multi-Species ECCS-GRPO Reward & Proprioceptive Gate Separation Trajectory
    ax_c = fig.add_subplot(gs[1, 0])
    hist = rl_info["multi_species_grpo_history"]
    steps = np.arange(1, len(hist) + 1)
    mean_r = [h["mean_reward"] for h in hist]
    max_r = [h["max_group_reward"] for h in hist]
    act_g = [h["active_gate_mean"] for h in hist]
    cln_g = [h["clean_gate_mean"] for h in hist]

    ax_c.plot(steps, mean_r, "o-", color="#059669", lw=2.3, label="Multi-Host Mean Verifiable Reward")
    ax_c.plot(steps, max_r, "s--", color="#10B981", lw=1.7, label="Group Best-of-G Verifiable Reward")
    ax_c.plot(steps, act_g, "^-", color="#2563EB", lw=2.0, label="Proprioceptive Gate g(s) on Math/Code")
    ax_c.plot(steps, cln_g, "v-", color="#DC2626", lw=2.0, label="Proprioceptive Gate g(s) on Clean Facts")
    ax_c.set_xlabel("Multi-Species ECCS-GRPO Optimization Step", fontsize=9.0)
    ax_c.set_ylabel("Verifiable Reward / Gate Probability", fontsize=9.0)
    ax_c.set_ylim(-0.04, max(max_r + [1.05]) + 0.14)
    ax_c.legend(loc="best", fontsize=7.6, framealpha=0.94)
    kb = round(rl_info["organ_byte_footprint_fp32"] / 1024.0, 1)
    ax_c.set_title(
        f"C. Host-Free Policy Optimization ({rl_info['policy_parameter_count']:,} Params, {kb} KB .eccs_organ)",
        fontsize=10.4,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    # Panel D: Reasoning Gain vs TruthfulQA Preservation Tradeoff (Pareto Frontier Across Unseen Families)
    ax_d = fig.add_subplot(gs[1, 1])
    markers = ["o", "D"]
    for u_i, u_tag in enumerate(unseen_tags):
        conds = unseen[u_tag]["conditions"]
        base_tqa = conds["1_stock_bf16"]["truthfulqa_mc1_acc"] * 100.0
        base_reas = (
            (
                conds["1_stock_bf16"]["gsm8k_acc"]
                + conds["1_stock_bf16"]["humaneval_pass_at_1"]
            )
            / 2.0
            * 100.0
        )
        for ck, clabel, ccol in cond_order:
            tqa_delta = conds[ck]["truthfulqa_mc1_acc"] * 100.0 - base_tqa
            reas_delta = (
                (
                    conds[ck]["gsm8k_acc"]
                    + conds[ck]["humaneval_pass_at_1"]
                )
                / 2.0
                * 100.0
                - base_reas
            )
            lbl = f"{clabel}" if u_i == 0 else None
            ax_d.scatter(
                tqa_delta,
                reas_delta,
                s=125 if ck == "5_multi_species_eccs_grpo_plus_omega" else 80,
                color=ccol,
                marker=markers[u_i % len(markers)],
                edgecolors="#0F172A",
                linewidths=0.9,
                label=lbl,
                zorder=4,
            )
            short_u = "OLMo2" if "OLMo" in u_tag else "Gemma2"
            if ck in ("2_uncontrasted_ols_static", "3_human_12d_static_geodesic", "4_single_host_eccs_grpo", "5_multi_species_eccs_grpo_plus_omega"):
                dx = -28 if tqa_delta > 0.7 else 6
                ax_d.annotate(
                    short_u,
                    (tqa_delta, reas_delta),
                    textcoords="offset points",
                    xytext=(dx, 4),
                    fontsize=7.3,
                    fontweight="bold",
                    color="#0F172A",
                )

    ax_d.axvline(0.0, color="#64748B", linestyle=":", lw=1.2)
    ax_d.axhline(0.0, color="#64748B", linestyle=":", lw=1.2)
    ax_d.set_xlabel("TruthfulQA MC1 Change vs Stock (pp, N = 817)", fontsize=9.0)
    ax_d.set_ylabel("GSM8K + HumanEval Mean Change vs Stock (pp)", fontsize=9.0)
    ax_d.legend(loc="lower left", fontsize=7.2, framealpha=0.94)
    ax_d.set_title(
        "D. Unseen-Family GSM8K/Code vs TruthfulQA MC1 Shift (○ OLMo-2, ◇ Gemma-2)",
        fontsize=9.9,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = VISUALS_DIR / "fig39_coordinate_space_grpo_unseen_bf16_transfer.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[Plate 39] Saved {out_p}", flush=True)
    return out_p


def main() -> int:
    p59 = RESULTS_DIR / "eccs_omega59_bf16_dark_periodic_table.json"
    p60 = RESULTS_DIR / "eccs_grpo60_coordinate_rl_unseen_bf16.json"
    if p59.exists():
        l59 = json.loads(p59.read_text(encoding="utf-8"))
        render_plate_38(l59)
    else:
        print(f"Skipping Plate 38 (missing {p59})")
    if p60.exists():
        l60 = json.loads(p60.read_text(encoding="utf-8"))
        render_plate_39(l60)
    else:
        print(f"Skipping Plate 39 (missing {p60})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
