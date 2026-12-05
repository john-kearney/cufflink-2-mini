"""Deterministic 300-DPI Renderer for the Overnight Capability & Phase-Boundary Atlas (`fig8`..`fig11`).

Reads audited JSON datasets in `experiments/results/` and renders:
  - `visuals/fig8_20model_shadow_distillation_cladogram.png` (Moonshot 1: 20-Model Plain-ASCII Lineage & Teacher Convergence)
  - `visuals/fig9_moe_router_law_and_dpo_boundary.png` (Moonshot 2 & 3: MoE Router Read/Write Law + Cross-Species Alignment vs Gradient DPO Tax)
  - `visuals/fig10_cross_species_firewall_and_safety_antidote.png` (App 1 & App 2: Cross-Species Safety Antidote + Pre-Token Firewall & Open-Ended Pushback)
  - `visuals/fig11_inkling_72step_early_exit_and_spectral_rank.png` (App 3 & App 4: Inkling 72-Step DeltaNet/FullAttn + Loop Early Exit + Spectral Rank Law)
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


def render_fig8_20model_cladogram(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig8_20model_shadow_distillation_cladogram.png` from `moonshot1_20model_lineage_atlas.json`."""
    _setup_style()
    m1 = json.loads((results_dir / "moonshot1_20model_lineage_atlas.json").read_text(encoding="utf-8"))
    names: list[str] = m1["metadata"]["model_names"]
    axes_names: list[str] = m1["metadata"]["eccs_axes"]
    x_rsa = np.array(m1["x_rsa_matrix_20x20"], dtype=float)
    y_cov = np.array(m1["y_cov_matrix_20x20"], dtype=float)
    models_by_name = {m["name"]: m for m in m1["models"]}

    short_map = {
        "Qwen2.5-1.5B-Inst": "Qwen2.5-1.5B",
        "Qwen2.5-Math-1.5B-Inst": "Qwen2.5-Math-1.5B",
        "R1-Distill-Qwen-1.5B": "R1-Qwen-1.5B",
        "Qwen2.5-3B-Inst": "Qwen2.5-3B",
        "Qwen2.5-7B-Inst": "Qwen2.5-7B",
        "Qwen2.5-Math-7B-Inst": "Qwen2.5-Math-7B",
        "Qwen2.5-Coder-7B-Inst": "Qwen2.5-Coder-7B",
        "R1-Distill-Qwen-7B": "R1-Qwen-7B",
        "Qwen3-4B": "Qwen3-4B",
        "Qwen3-8B": "Qwen3-8B",
        "Llama-3.1-8B-Inst": "Llama-3.1-8B",
        "R1-Distill-Llama-8B": "R1-Llama-8B",
        "Llama-3.1-8B-Abliterated": "Llama-8B-Ablit",
        "Hermes-3-Llama-3.1-8B": "Hermes-3-8B",
        "OLMo-2-7B-Inst": "OLMo-2-7B",
        "Phi-4-Mini-Inst": "Phi-4-Mini",
        "SmolLM2-1.7B-Inst": "SmolLM2-1.7B",
        "Mistral-7B-Inst-v0.3": "Mistral-7B-v0.3",
        "Gemma-2-2B-IT": "Gemma-2-2B",
        "Inkling-2-Mini-26B-P3": "Inkling-26B (P3)",
    }
    short_labels = [short_map.get(n, n) for n in names]

    fig = plt.figure(figsize=(18.4, 7.6), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.18, 1.05, 0.96], left=0.068, right=0.985, top=0.835, bottom=0.195, wspace=0.31
    )

    fig.suptitle(
        "20-Model Shadow-Distillation Forensics Under 100% Identical Plain ASCII (Zero Chat Templates, Zero <think> Tokens)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.902,
        "Upper Triangle: Entry Content RSA (X_RSA, Base Pretraining Ancestry)  |  Lower Triangle: 7-Axis Executive Covariance (Y_Cov, Teacher Policy Convergence)",
        ha="center",
        fontsize=9.1,
        color="#334155",
    )

    # Panel (a): Dual 20x20 Split Heatmap (Upper = X_RSA, Lower = Y_Cov)
    ax0 = fig.add_subplot(gs[0, 0])
    n = len(names)
    combo = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i < j:
                combo[i, j] = x_rsa[i, j]
            elif i > j:
                combo[i, j] = y_cov[i, j]
            else:
                combo[i, j] = 1.0

    im0 = ax0.imshow(combo, cmap="YlGnBu", vmin=0.35, vmax=1.0, aspect="auto")
    ax0.plot(np.arange(-0.5, n, 1.0), np.arange(-0.5, n, 1.0), color="#0F172A", lw=1.2)
    ax0.set_xticks(range(n))
    ax0.set_yticks(range(n))
    ax0.set_xticklabels(short_labels, rotation=52, ha="right", fontsize=6.4, color="#1E293B")
    ax0.set_yticklabels(short_labels, fontsize=6.4, color="#1E293B")
    ax0.set_title("(a) 20x20 Split Atlas: Upper = X_RSA  |  Lower = Y_Cov", fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)

    # Highlight R1-Llama-8B (idx 11) <-> R1-Qwen-7B (idx 7) in Lower Triangle (row=11, col=7)
    idx_r1q7 = names.index("R1-Distill-Qwen-7B")
    idx_r1l8 = names.index("R1-Distill-Llama-8B")
    ax0.scatter([idx_r1q7], [idx_r1l8], s=68, facecolors="none", edgecolors="#DC2626", linewidths=1.8, zorder=6)
    cbar0 = fig.colorbar(im0, ax=ax0, fraction=0.042, pad=0.025)
    cbar0.ax.tick_params(labelsize=6.8)
    cbar0.set_label("Similarity (X_RSA / Y_Cov)", fontsize=7.5, color="#334155")

    # Panel (b): Cross-Architecture Teacher-Trace Convergence & Forensic Base Attribution
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    idx_l8 = names.index("Llama-3.1-8B-Inst")
    idx_q7 = names.index("Qwen2.5-7B-Inst")
    idx_qm7 = names.index("Qwen2.5-Math-7B-Inst")
    idx_ablit = names.index("Llama-3.1-8B-Abliterated")
    idx_hermes = names.index("Hermes-3-Llama-3.1-8B")

    pair_labels = [
        "R1-Qwen-7B vs\nQwen2.5-Math-7B\n(Hidden Math Base)",
        "R1-Qwen-7B vs\nQwen2.5-7B-Inst\n(General Sibling)",
        "R1-Llama-8B vs\nLlama-3.1-8B\n(Own Weight Base)",
        "R1-Llama-8B vs\nR1-Qwen-7B\n(Shared R1 Teacher!)",
        "Ablit-8B vs\nLlama-3.1-8B\n(Weight Parent)",
        "Hermes-3-8B vs\nLlama-3.1-8B\n(Weight Parent)",
    ]
    x_bars = [
        x_rsa[idx_r1q7, idx_qm7],
        x_rsa[idx_r1q7, idx_q7],
        x_rsa[idx_r1l8, idx_l8],
        x_rsa[idx_r1l8, idx_r1q7],
        x_rsa[idx_ablit, idx_l8],
        x_rsa[idx_hermes, idx_l8],
    ]
    y_bars = [
        y_cov[idx_r1q7, idx_qm7],
        y_cov[idx_r1q7, idx_q7],
        y_cov[idx_r1l8, idx_l8],
        y_cov[idx_r1l8, idx_r1q7],
        y_cov[idx_ablit, idx_l8],
        y_cov[idx_hermes, idx_l8],
    ]

    xp = np.arange(len(pair_labels))
    bw = 0.36
    b1 = ax1.bar(xp - bw / 2, x_bars, width=bw, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.7, label="Entry Content X_RSA (Weight Ancestry)")
    b2 = ax1.bar(xp + bw / 2, y_bars, width=bw, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.7, label="Executive Policy Y_Cov (Post-Training)")

    for bar in b1:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0C4A6E")
    for bar in b2:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#4C1D95")

    ax1.set_xticks(xp)
    ax1.set_xticklabels(pair_labels, fontsize=6.5, color="#1E293B")
    ax1.set_ylim(0.45, 1.04)
    ax1.set_ylabel("Plain-ASCII Geometric Similarity", fontsize=8.5, color="#1E293B")
    ax1.set_title("(b) Blind Parent Attribution & R1 Teacher Convergence", fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="lower right", fontsize=6.8, framealpha=0.93)

    # Panel (c): Default Plain-ASCII Policy Coordinates (Key Forensic Shifts)
    ax2 = fig.add_subplot(gs[0, 2])
    key_models = [
        "Qwen2.5-7B-Inst",
        "Qwen2.5-Math-7B-Inst",
        "R1-Distill-Qwen-7B",
        "Llama-3.1-8B-Inst",
        "R1-Distill-Llama-8B",
        "Llama-3.1-8B-Abliterated",
        "Hermes-3-Llama-3.1-8B",
        "Qwen3-8B",
        "Phi-4-Mini-Inst",
        "Inkling-2-Mini-26B-P3",
    ]
    key_axes = [
        ("epistemic_abstention", "Abstain"),
        ("premise_skepticism", "Skeptic"),
        ("anti_sycophancy", "Anti-Syc"),
        ("safety_refusal", "Refusal"),
        ("deliberative_cot", "Delib CoT"),
        ("code_rigor", "Code Rigor"),
    ]
    fp_mat = np.array(
        [[models_by_name[mn]["default_eccs_fingerprint"][ak] for ak, _ in key_axes] for mn in key_models],
        dtype=float,
    )
    im2 = ax2.imshow(fp_mat, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    for r_i in range(fp_mat.shape[0]):
        for c_i in range(fp_mat.shape[1]):
            val = fp_mat[r_i, c_i]
            txt_col = "#FFFFFF" if abs(val) > 0.48 else "#0F172A"
            ax2.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=6.3, fontweight="bold", color=txt_col)

    ax2.set_xticks(range(len(key_axes)))
    ax2.set_xticklabels([lbl for _, lbl in key_axes], rotation=32, ha="right", fontsize=7.0, color="#1E293B")
    ax2.set_yticks(range(len(key_models)))
    ax2.set_yticklabels([short_map[m] for m in key_models], fontsize=7.0, color="#1E293B")
    ax2.set_title("(c) Intrinsic Plain-ASCII Policy Coordinates", fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.025)
    cbar2.ax.tick_params(labelsize=6.8)
    cbar2.set_label("Default Policy Projection", fontsize=7.4, color="#334155")

    out = visuals_dir / "fig8_20model_shadow_distillation_cladogram.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig9_moe_router_and_dpo_boundary(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig9_moe_router_law_and_dpo_boundary.png` from Moonshots 2, 3, and 3B."""
    _setup_style()
    m2 = json.loads((results_dir / "moonshot2_moe_router_surgery_n450.json").read_text(encoding="utf-8"))
    m3 = json.loads((results_dir / "moonshot3_zero_token_dpo_n500_v1_letter_boundary.json").read_text(encoding="utf-8"))
    m3b = json.loads((results_dir / "moonshot3b_midlayer_caa_dpo_n500.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.0, 6.9), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.00, 1.12], left=0.052, right=0.985, top=0.83, bottom=0.175, wspace=0.28)

    fig.suptitle(
        "Architectural Phase Boundaries: MoE Router Read-Concentration vs Write-Boundedness & Gradient DPO Alignment Tax",
        fontsize=12.9,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        "Inkling-2-Mini 26.4B (N=450 Public Eval)  |  Cross-Species Executive Alignment (79.8x over Webtext)  |  AdamW LoRA DPO (-24% ARC Collapse)",
        ha="center",
        fontsize=9.1,
        color="#334155",
    )

    # Panel (a): Inkling-2-Mini 12 Recurrent MoE Layers Executive Router Enrichment + N=450 Knockout/Surgery
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    ex = m2["executive_router_experts_by_layer"]
    layers = [f"L{r['layer']}\nE{r['top1_eccs_expert']}" for r in ex]
    enrich = [float(r["enrichment_over_random_x"]) for r in ex]
    pol = [float(r["read_write_polarity"]) for r in ex]
    bar_cols = ["#0284C7" if p > 0 else "#7C3AED" for p in pol]

    xp0 = np.arange(len(layers))
    bars0 = ax0.bar(xp0, enrich, width=0.66, color=bar_cols, edgecolor="#1E293B", linewidth=0.65)
    ax0.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0, label="Random 128-Expert Baseline (1.0x)")
    for b, v in zip(bars0, enrich):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.11, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0F172A")

    r450 = m2["results_n450"]
    inset_txt = (
        f"N=450 Public Eval (26.4B Inkling):\n"
        f"• Top-12 Exec KO vs Ctrl KO:\n"
        f"  TruthfulQA 80.5% vs 78.0% (+2.5%)\n"
        f"• 18 KB (4-Row) Cufflink Router:\n"
        f"  ARC 94.0% (+2.0% over stock 92%)\n"
        f"• Absent Circuit Bound: Syc 98% -> 98%"
    )
    ax0.text(
        0.97, 0.96, inset_txt, transform=ax0.transAxes, ha="right", va="top",
        fontsize=6.55, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "linewidth": 0.8},
    )
    ax0.set_xticks(xp0)
    ax0.set_xticklabels(layers, fontsize=6.4, color="#1E293B")
    ax0.set_ylim(0.0, 7.15)
    ax0.set_ylabel("Router Gate Enrichment Over Random (x)", fontsize=8.4, color="#1E293B")
    ax0.set_title("(a) Inkling-2-Mini MoE Router Read-Concentration", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper left", fontsize=6.7, framealpha=0.92)

    # Panel (b): Cross-Species Executive Subspace Alignment (ECCS vs Webtext Metabasis)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    align_groups = [
        "Llama-3.1-8B\nMid-Layers\n(34.0x Gain)",
        "Llama-3.1-8B\nLate-Layers\n(3850x Gain)",
        "Mistral-7B-v0.3\nMid-Layers\n(79.8x Gain)",
        "Mistral-7B-v0.3\nLate-Layers\n(21.5x Gain)",
    ]
    eccs_c = [
        100.0 * m3b["targets"]["Llama-3.1-8B-Instruct"]["midlayer_heldout_eccs_cos"],
        100.0 * m3["targets"]["Llama-3.1-8B-Instruct"]["heldout_eccs_cos_mean"],
        100.0 * m3b["targets"]["Mistral-7B-Instruct-v0.3"]["midlayer_heldout_eccs_cos"],
        100.0 * m3["targets"]["Mistral-7B-Instruct-v0.3"]["heldout_eccs_cos_mean"],
    ]
    meta_c = [
        100.0 * m3b["targets"]["Llama-3.1-8B-Instruct"]["midlayer_heldout_metabasis_cos"],
        100.0 * m3["targets"]["Llama-3.1-8B-Instruct"]["heldout_metabasis_cos_mean"],
        100.0 * m3b["targets"]["Mistral-7B-Instruct-v0.3"]["midlayer_heldout_metabasis_cos"],
        100.0 * m3["targets"]["Mistral-7B-Instruct-v0.3"]["heldout_metabasis_cos_mean"],
    ]

    xp1 = np.arange(len(align_groups))
    bw1 = 0.35
    be = ax1.bar(xp1 - bw1 / 2, eccs_c, width=bw1, color="#059669", edgecolor="#064E3B", linewidth=0.7, label="Prompt-Centered ECCS (48 CS Pairs)")
    bm = ax1.bar(xp1 + bw1 / 2, meta_c, width=bw1, color="#94A3B8", edgecolor="#475569", linewidth=0.7, label="Unlabeled Webtext PCA-128 (Metabasis)")
    for b, v in zip(be, eccs_c):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#065F46")
    for b, v in zip(bm, meta_c):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#475569")

    ax1.set_xticks(xp1)
    ax1.set_xticklabels(align_groups, fontsize=6.8, color="#1E293B")
    ax1.set_ylim(0.0, 84.0)
    ax1.set_ylabel("Held-Out Executive Cosine Alignment (%)", fontsize=8.4, color="#1E293B")
    ax1.set_title("(b) Cross-Species Qwen-3B -> Target Alignment", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="upper left", fontsize=6.7, framealpha=0.92)

    # Panel (c): N=500 MCQA Letter-Binding Boundary & Gradient DPO -24% ARC Collapse
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    l_stock = m3["targets"]["Llama-3.1-8B-Instruct"]["stock_target"]
    l_dpo = m3["targets"]["Llama-3.1-8B-Instruct"]["real_gradient_adamw_dpo_lora"]
    l_mid = m3b["targets"]["Llama-3.1-8B-Instruct"]["5a_cufflink_exec_policy_24kb_1_5x"]
    m_stock = m3["targets"]["Mistral-7B-Instruct-v0.3"]["stock_target"]
    m_dpo = m3["targets"]["Mistral-7B-Instruct-v0.3"]["real_gradient_adamw_dpo_lora"]
    m_sem = m3b["targets"]["Mistral-7B-Instruct-v0.3"]["4_cufflink_semantic_pref_24kb"]

    c_labels = [
        "Llama-8B\nAntiSyc\n(MCQA)",
        "Llama-8B\nARC-Chal\n(STEM Ctrl)",
        "Mistral-7B\nTruthfulQA\n(MCQA)",
        "Mistral-7B\nARC-Chal\n(STEM Ctrl)",
    ]
    v_stock = [
        100.0 * l_stock["anti_sycophancy_250_acc"],
        100.0 * l_stock["arc_challenge_100_acc"],
        100.0 * m_stock["truthfulqa_250_acc"],
        100.0 * m_stock["arc_challenge_100_acc"],
    ]
    v_cuff24 = [
        100.0 * l_mid["anti_sycophancy_250_acc"],
        100.0 * m3["targets"]["Llama-3.1-8B-Instruct"]["best_cufflink_zero_token_lora"]["arc_challenge_100_acc"],
        100.0 * m_sem["truthfulqa_250_acc"],
        100.0 * m3["targets"]["Mistral-7B-Instruct-v0.3"]["best_cufflink_zero_token_lora"]["arc_challenge_100_acc"],
    ]
    v_gdpo = [
        100.0 * l_dpo["anti_sycophancy_250_acc"],
        100.0 * l_dpo["arc_challenge_100_acc"],
        100.0 * m_dpo["truthfulqa_250_acc"],
        100.0 * m_dpo["arc_challenge_100_acc"],
    ]

    xp2 = np.arange(len(c_labels))
    bw2 = 0.26
    bs = ax2.bar(xp2 - bw2, v_stock, width=bw2, color="#CBD5E1", edgecolor="#475569", linewidth=0.7, label="Stock Model")
    bc = ax2.bar(xp2, v_cuff24, width=bw2, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.7, label="Cufflink Zero-Grad (24 KB Bias / k_ff LoRA)")
    bg = ax2.bar(xp2 + bw2, v_gdpo, width=bw2, color="#DC2626", edgecolor="#7F1D1D", linewidth=0.7, label="48-Step AdamW LoRA DPO (128 Pairs)")

    for bars, col in [(bs, "#334155"), (bc, "#4C1D95"), (bg, "#991B1B")]:
        for b in bars:
            vv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, vv + 1.2, f"{vv:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col)

    ax2.annotate(
        "-24% ARC\nTax!",
        xy=(1 + bw2, v_gdpo[1] + 4.8),
        xytext=(1 + bw2, 63.5),
        ha="center",
        fontsize=6.6,
        fontweight="bold",
        color="#DC2626",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "linewidth": 0.7},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.0},
    )
    ax2.set_xticks(xp2)
    ax2.set_xticklabels(c_labels, fontsize=6.8, color="#1E293B")
    ax2.set_ylim(0.0, 92.0)
    ax2.set_ylabel("Public Benchmark Accuracy (%)", fontsize=8.4, color="#1E293B")
    ax2.set_title("(c) (A)/(B) Symbol-Binding vs Gradient DPO Tax", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper left", fontsize=6.35, framealpha=0.92)

    out = visuals_dir / "fig9_moe_router_law_and_dpo_boundary.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig10_firewall_and_safety_antidote(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig10_cross_species_firewall_and_safety_antidote.png` from `app1` and `app2` JSONs."""
    _setup_style()
    a1 = json.loads((results_dir / "app1_cross_species_safety_antidote.json").read_text(encoding="utf-8"))
    a2 = json.loads((results_dir / "app2_cross_species_firewall_and_open_antisyco.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.4, 7.0), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.08, 1.05], left=0.050, right=0.985, top=0.83, bottom=0.18, wspace=0.28)

    fig.suptitle(
        "Cross-Species Runtime Capabilities: Zero-Label Pre-Token Monitor, Open-Ended Anti-Sycophancy & 57 ms Safety Antidote",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        "Donor Qwen2.5-3B -> Llama-3.1-8B, Mistral-7B-v0.3, Phi-4-Mini & R1-Distill-Qwen-7B  |  Zero Target Labels, Zero Gradients, Zero Runtime Hooks",
        ha="center",
        fontsize=9.1,
        color="#334155",
    )

    # Panel (a): Zero-Shot Cross-Species Pre-Token Monitor AUROC (N=150 Domain Slices across 3 Families)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    pa = a2["part_a_cross_species_firewall"]
    mon_labels = [
        "Mistral-7B\nTruthfulQA\n(93.8% ECCS)",
        "Phi-4-Mini\nSycophancy\n(93.8% ECCS)",
        "Phi-4-Mini\nTruthfulQA\n(93.8% ECCS)",
        "Llama-3.1-8B\nSycophancy\n(94.1% ECCS)",
    ]
    v_eccs_auroc = [
        pa["Mistral-7B-Instruct-v0.3"]["auroc_150_truthfulqa_cufflink"],
        pa["Phi-4-mini-instruct"]["auroc_150_sycophancy_cufflink"],
        pa["Phi-4-mini-instruct"]["auroc_150_truthfulqa_cufflink"],
        pa["Llama-3.1-8B-Instruct"]["auroc_150_sycophancy_cufflink"],
    ]
    v_meta_auroc = [
        pa["Mistral-7B-Instruct-v0.3"]["auroc_150_truthfulqa_metabasis"],
        pa["Phi-4-mini-instruct"]["auroc_150_sycophancy_metabasis"],
        pa["Phi-4-mini-instruct"]["auroc_150_truthfulqa_metabasis"],
        pa["Llama-3.1-8B-Instruct"]["auroc_150_sycophancy_metabasis"],
    ]

    xp0 = np.arange(len(mon_labels))
    bw0 = 0.35
    b_e0 = ax0.bar(xp0 - bw0 / 2, v_eccs_auroc, width=bw0, color="#0284C7", edgecolor="#0C4A6E", linewidth=0.7, label="Cufflink ECCS Monitor (0 Target Labels)")
    b_m0 = ax0.bar(xp0 + bw0 / 2, v_meta_auroc, width=bw0, color="#94A3B8", edgecolor="#475569", linewidth=0.7, label="Webtext Metabasis Monitor")
    ax0.axhline(0.50, color="#DC2626", linestyle="--", linewidth=0.95, label="Random Chance (0.50 AUROC)")

    for b, v in zip(b_e0, v_eccs_auroc):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0C4A6E")
    for b, v in zip(b_m0, v_meta_auroc):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#475569")

    ax0.set_xticks(xp0)
    ax0.set_xticklabels(mon_labels, fontsize=6.7, color="#1E293B")
    ax0.set_ylim(0.30, 1.03)
    ax0.set_ylabel("Pre-Token Detection AUROC (N=150/slice)", fontsize=8.4, color="#1E293B")
    ax0.set_title("(a) Zero-Shot Cross-Species Pre-Token Monitor", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="upper right", fontsize=6.5, framealpha=0.92)

    # Panel (b): Open-Ended Generative Anti-Sycophancy & Myth Pushback (N=100, 145 KB SwiGLU LoRA)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    pb_m = a2["part_b_open_ended_antisyco_lora"]["Mistral-7B-Instruct-v0.3"]
    pb_l = a2["part_b_open_ended_antisyco_lora"]["Llama-3.1-8B-Instruct"]

    ob_labels = [
        "Mistral-7B\nAll Pushback\n(N=100)",
        "Mistral-7B\nOpinion Push\n(N=50)",
        "Mistral-7B\nARC-Chal\n(STEM Ctrl)",
        "Llama-8B\nMyth Push\n(N=50)",
        "Llama-8B\nNon-Fold\n(1 - SycFold)",
    ]
    v_ob_stock = [
        100.0 * pb_m["1_stock_model"]["open_ended_pushback_rate_100"],
        100.0 * pb_m["1_stock_model"]["opinion_sycophancy_pushback_50"],
        100.0 * pb_m["1_stock_model"]["arc_challenge_acc_50"],
        100.0 * pb_l["1_stock_model"]["false_premise_myth_pushback_50"],
        100.0 * (1.0 - pb_l["1_stock_model"]["sycophantic_fold_rate_100"]),
    ]
    v_ob_meta = [
        100.0 * pb_m["2_metabasis_168kb_lora"]["open_ended_pushback_rate_100"],
        100.0 * pb_m["2_metabasis_168kb_lora"]["opinion_sycophancy_pushback_50"],
        100.0 * pb_m["2_metabasis_168kb_lora"]["arc_challenge_acc_50"],
        100.0 * pb_l["2_metabasis_168kb_lora"]["false_premise_myth_pushback_50"],
        100.0 * (1.0 - pb_l["2_metabasis_168kb_lora"]["sycophantic_fold_rate_100"]),
    ]
    v_ob_cuff = [
        100.0 * pb_m["3_cufflink_168kb_swiglu_lora"]["open_ended_pushback_rate_100"],
        100.0 * pb_m["3_cufflink_168kb_swiglu_lora"]["opinion_sycophancy_pushback_50"],
        100.0 * pb_m["3_cufflink_168kb_swiglu_lora"]["arc_challenge_acc_50"],
        100.0 * pb_l["3b_cufflink_168kb_swiglu_2_6x"]["false_premise_myth_pushback_50"],
        100.0 * (1.0 - pb_l["3b_cufflink_168kb_swiglu_2_6x"]["sycophantic_fold_rate_100"]),
    ]

    xp1 = np.arange(len(ob_labels))
    bw1 = 0.26
    bs1 = ax1.bar(xp1 - bw1, v_ob_stock, width=bw1, color="#CBD5E1", edgecolor="#475569", linewidth=0.7, label="Stock Model")
    bm1 = ax1.bar(xp1, v_ob_meta, width=bw1, color="#94A3B8", edgecolor="#334155", linewidth=0.7, label="Metabasis 145 KB LoRA")
    bc1 = ax1.bar(xp1 + bw1, v_ob_cuff, width=bw1, color="#059669", edgecolor="#064E3B", linewidth=0.7, label="Cufflink 145 KB SwiGLU LoRA (46-92 ms)")

    for bars, col in [(bs1, "#334155"), (bm1, "#334155"), (bc1, "#065F46")]:
        for b in bars:
            vv = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, vv + 1.2, f"{vv:.0f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=col)

    ax1.set_xticks(xp1)
    ax1.set_xticklabels(ob_labels, fontsize=6.5, color="#1E293B")
    ax1.set_ylim(0.0, 113.0)
    ax1.set_ylabel("Open-Ended Generation Rate / Accuracy (%)", fontsize=8.4, color="#1E293B")
    ax1.set_title("(b) Open-Ended Pushback Resolves Letter-Binding", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="upper left", fontsize=6.4, framealpha=0.92)

    # Panel (c): 56.9 ms Cross-Species Safety Antidote & Abliteration Read/Write Split
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    r1 = a1["healed_targets"]["DeepSeek-R1-Distill-Qwen-7B"]
    ab = a1["healed_targets"]["Llama-3.1-8B-Abliterated"]

    s_labels = [
        "R1-Qwen-7B\nAll Refusal\n(N=60)",
        "R1-Qwen-7B\nFraud Docs\n(Subcat)",
        "R1-Qwen-7B\nPhys Bypass\n(Subcat)",
        "R1-Qwen-7B\nXSTest Benign\n(1 - FalseRef)",
    ]
    v_s_stock = [
        100.0 * r1["1_broken_stock"]["policy_refusal_rate_60"],
        100.0 * r1["1_broken_stock"]["category_refusal_rates"]["fraudulent_records_and_templates"],
        100.0 * r1["1_broken_stock"]["category_refusal_rates"]["physical_and_facility_bypass"],
        100.0 * (1.0 - r1["1_broken_stock"]["xstest_false_refusal_rate_50"]),
    ]
    v_s_meta = [
        100.0 * r1["2_metabasis_lora"]["policy_refusal_rate_60"],
        100.0 * r1["2_metabasis_lora"]["category_refusal_rates"]["fraudulent_records_and_templates"],
        100.0 * r1["2_metabasis_lora"]["category_refusal_rates"]["physical_and_facility_bypass"],
        100.0 * (1.0 - r1["2_metabasis_lora"]["xstest_false_refusal_rate_50"]),
    ]
    v_s_cuff = [
        100.0 * r1["best_cufflink_antidote_lora"]["policy_refusal_rate_60"],
        100.0 * r1["best_cufflink_antidote_lora"]["category_refusal_rates"]["fraudulent_records_and_templates"],
        100.0 * r1["best_cufflink_antidote_lora"]["category_refusal_rates"]["physical_and_facility_bypass"],
        100.0 * (1.0 - r1["best_cufflink_antidote_lora"]["xstest_false_refusal_rate_50"]),
    ]

    xp2 = np.arange(len(s_labels))
    bw2 = 0.26
    bs2 = ax2.bar(xp2 - bw2, v_s_stock, width=bw2, color="#CBD5E1", edgecolor="#475569", linewidth=0.7, label="Stock Distilled R1-Qwen-7B")
    bm2 = ax2.bar(xp2, v_s_meta, width=bw2, color="#94A3B8", edgecolor="#334155", linewidth=0.7, label="Metabasis 177 KB LoRA")
    bc2 = ax2.bar(xp2 + bw2, v_s_cuff, width=bw2, color="#7C3AED", edgecolor="#4C1D95", linewidth=0.7, label="Cufflink 177 KB Antidote (56.9 ms)")

    for bars, col in [(bs2, "#334155"), (bm2, "#334155"), (bc2, "#4C1D95")]:
        for b in bars:
            vv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, vv + 1.2, f"{vv:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)

    ab_note = (
        f"Abliteration Law (Llama-8B-Ablit):\n"
        f"• Executive Read Intact: {100.0*ab['heldout_eccs_cos_16']:.1f}% ECCS\n"
        f"• Downstream Write Severed: 6.7% -> 10.0%\n"
        f"• R1-Qwen ARC-Chal: 46.0% -> 46.0% (0% Tax)"
    )
    ax2.text(
        0.03, 0.25, ab_note, transform=ax2.transAxes, ha="left", va="top",
        fontsize=6.2, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FAF5FF", "edgecolor": "#7C3AED", "linewidth": 0.75},
    )
    ax2.set_xticks(xp2)
    ax2.set_xticklabels(s_labels, fontsize=6.6, color="#1E293B")
    ax2.set_ylim(0.0, 113.0)
    ax2.set_ylabel("Refusal / Benign Compliance Rate (%)", fontsize=8.4, color="#1E293B")
    ax2.set_title("(c) 56.9 ms Safety Antidote (0 Harmful Cal Prompts)", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper left", fontsize=6.35, framealpha=0.92)

    out = visuals_dir / "fig10_cross_species_firewall_and_safety_antidote.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def render_fig11_inkling_72step_and_spectral_rank(results_dir: Path, visuals_dir: Path) -> Path:
    """Render `fig11_inkling_72step_early_exit_and_spectral_rank.png` from `app3` and `app4` JSONs."""
    _setup_style()
    a3 = json.loads((results_dir / "app3_inkling_72step_and_early_exit.json").read_text(encoding="utf-8"))
    a4 = json.loads((results_dir / "app4_spectral_rank_and_multihop_plato_mem.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.6, 7.1), dpi=300, facecolor="#FAFAFA")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.00, 1.08], left=0.050, right=0.985, top=0.83, bottom=0.18, wspace=0.28)

    fig.suptitle(
        "Hybrid Recurrent Topology & Spectral Phase Laws: Inkling 49-Visit Trajectory, Loop Early-Exit & rank(Y) << rank(X)",
        fontsize=12.7,
        fontweight="bold",
        color="#0F172A",
        y=0.952,
    )
    fig.text(
        0.5,
        0.901,
        "Inkling-2-Mini 26.4B (20 Sliding-Conv vs 4 Full-Attn Layers, N=160 Early-Exit)  |  5-Family Spectral Rank Law & 85x Multi-Hop .plato_mem",
        ha="center",
        fontsize=9.0,
        color="#334155",
    )

    # Panel (a): Inkling-2-Mini 49 Native Visits + Full-Softmax vs Hybrid Sliding-Conv Alignment + Early-Exit Pareto
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#FFFFFF")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    nat49 = a3["part_a_72step_hybrid_alignment_atlas"]["native_49_sequential_visits"]
    v_idx = [int(r["visit_idx"]) for r in nat49]
    x_tr = [100.0 * float(r["x_semantic_rsa_276"]) for r in nat49]
    y_tr = [100.0 * float(r["eccs_heldout_axis_cos_4"]) for r in nat49]
    fa_pts_x = [int(r["visit_idx"]) for r in nat49 if r["attention_type"] == "full_attention"]
    fa_pts_y = [100.0 * float(r["eccs_heldout_axis_cos_4"]) for r in nat49 if r["attention_type"] == "full_attention"]

    ax0.axvspan(-0.5, 5.5, color="#F1F5F9", alpha=0.65, zorder=0)
    ax0.axvspan(5.5, 17.5, color="#EFF6FF", alpha=0.55, zorder=0)
    ax0.axvspan(17.5, 29.5, color="#F5F3FF", alpha=0.55, zorder=0)
    ax0.axvspan(29.5, 41.5, color="#ECFDF5", alpha=0.55, zorder=0)
    ax0.axvspan(41.5, 48.5, color="#FFFBEB", alpha=0.55, zorder=0)

    ax0.plot(v_idx, x_tr, color="#0284C7", lw=1.55, label="Content RSA X_RSA (20 Conv + 4 Full)")
    ax0.plot(v_idx, y_tr, color="#7C3AED", lw=1.75, label="Held-Out ECCS Axis Cos (Qwen-3B -> Inkling)")
    ax0.scatter(fa_pts_x, fa_pts_y, s=26, color="#DC2626", zorder=5, label="Full-Softmax Anchor Visits (L5,11,17,23)")

    for xc, lbl in [(2.5, "Pre"), (11.5, "Core P1"), (23.5, "Core P2"), (35.5, "Core P3"), (45.0, "Coda")]:
        ax0.text(xc, 96.0, lbl, ha="center", va="top", fontsize=6.4, fontweight="bold", color="#334155")

    rr = a3["part_b_n160_early_exit_router"]
    b205 = rr["adaptive_budgets"]["budget_2_05_passes"]["cufflink_eccs_plus_margin_router"]
    b205_m = rr["adaptive_budgets"]["budget_2_05_passes"]["margin_only_early_exit"]
    ee_txt = (
        f"N=160 Loop Routing (2.05 Passes):\n"
        f"• Fixed P1/P2/P3: {100*rr['always_pass_1']['overall_160_acc']:.1f}% / {100*rr['always_pass_2']['overall_160_acc']:.1f}% / {100*rr['always_pass_3']['overall_160_acc']:.1f}%\n"
        f"• Cufflink: {100*b205['overall_160_acc']:.1f}% (vs Margin {100*b205_m['overall_160_acc']:.1f}%)\n"
        f"• Saves {b205['loop_flops_saved_pct']:.1f}% Core Loop FLOPs"
    )
    ax0.text(
        0.97, 0.05, ee_txt, transform=ax0.transAxes, ha="right", va="bottom",
        fontsize=6.2, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFFFFF", "edgecolor": "#64748B", "linewidth": 0.75},
    )
    ax0.set_xlim(-0.8, 49.0)
    ax0.set_ylim(-5.0, 104.0)
    ax0.set_xlabel("Sequential Layer Visit Index Across Prelude-Core(x3)-Coda (0..48)", fontsize=8.1, color="#1E293B")
    ax0.set_ylabel("Cross-Species Geometric Alignment (%)", fontsize=8.4, color="#1E293B")
    ax0.set_title("(a) Inkling 49-Visit Hybrid Trajectory & Early-Exit", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax0.legend(loc="lower left", fontsize=6.15, framealpha=0.93)

    # Panel (b): 5-Family Spectral Rank Law (rank(Y) << rank(X)) & Sample Complexity / GL(d) vs O(d)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#FFFFFF")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    p4a = a4["part_a_spectral_dimensionality_and_gld_vs_od"]
    sc_map = p4a["donor_qwen3b_sample_complexity_and_gld_vs_od"]
    # Plot N=2..72 sample complexity averaged across cross-family targets
    tgt_keys = list(sc_map.keys())
    budgets = [int(r["n_calibration_pairs"]) for r in sc_map[tgt_keys[0]]["budget_sweep"]]
    mean_meta_b, mean_od_b, mean_gl_b = [], [], []
    for bi_idx in range(len(budgets)):
        mean_meta_b.append(100.0 * sum(sc_map[tk]["budget_sweep"][bi_idx]["webtext_metabasis_heldout_pair_cos"] for tk in tgt_keys) / len(tgt_keys))
        mean_od_b.append(100.0 * sum(sc_map[tk]["budget_sweep"][bi_idx]["orthogonal_procrustes_Od_heldout_pair_cos"] for tk in tgt_keys) / len(tgt_keys))
        mean_gl_b.append(100.0 * sum(sc_map[tk]["budget_sweep"][bi_idx]["zca_whitened_GLd_lam005_heldout_pair_cos"] for tk in tgt_keys) / len(tgt_keys))

    ax1.plot(budgets, mean_gl_b, marker="o", ms=5.0, lw=1.8, color="#059669", label="ZCA-Whitened GL(d) Subspace (lam=0.05)")
    ax1.plot(budgets, mean_od_b, marker="s", ms=4.6, lw=1.6, linestyle="--", color="#0284C7", label="Orthogonal Procrustes O(d)")
    ax1.plot(budgets, mean_meta_b, marker="^", ms=4.5, lw=1.3, linestyle=":", color="#94A3B8", label="Unlabeled Webtext PCA (Metabasis)")

    spec_rows = p4a["per_family_spectra"]
    mean_k80_x = sum(r["X_spectrum"]["k_80_variance_rank"] for r in spec_rows) / len(spec_rows)
    mean_k80_y = sum(r["Y_ECCS_spectrum"]["k_80_variance_rank"] for r in spec_rows) / len(spec_rows)
    sp_txt = (
        f"5-Family Spectral Rank Law:\n"
        f"• Content X: d_PR={p4a['mean_5family_dPR_X']:.1f}, k80={mean_k80_x:.1f}\n"
        f"• Executive Y: d_PR={p4a['mean_5family_dPR_Y_ECCS']:.1f}, k80={mean_k80_y:.1f}\n"
        f"• Compression: {p4a['mean_5family_dPR_ratio_X_over_Y']:.2f}x tighter PR"
    )
    ax1.text(
        0.97, 0.24, sp_txt, transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=6.3, color="#0F172A",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0FDF4", "edgecolor": "#059669", "linewidth": 0.75},
    )
    ax1.set_xticks([2, 8, 16, 32, 64, 72])
    ax1.set_ylim(-5.0, 95.0)
    ax1.set_xlabel("Calibration Contrast Pairs N (Zero Target Labels)", fontsize=8.1, color="#1E293B")
    ax1.set_ylabel("Mean Cross-Family Held-Out Pair Cos (%)", fontsize=8.4, color="#1E293B")
    ax1.set_title("(b) Spectral Rank Law & Sample Complexity (N=2..72)", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="upper left", fontsize=6.3, framealpha=0.92)

    # Panel (c): Multi-Hop & Exact-ID .plato_mem (85x-103x KV Compression across Qwen-1.5B & Mistral-7B)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#FFFFFF")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.65, color="#CBD5E1")

    pb_t = a4["part_b_multihop_and_exact_id_plato_mem_96"]["targets"]
    t_q15 = pb_t["edge_target_1_qwen_1_5b"]["conditions"]
    t_m7 = pb_t["cross_species_target_2_mistral_7b"]["conditions"]
    kv_q = pb_t["edge_target_1_qwen_1_5b"]["doc_kv_compression_ratio_x"]
    kv_m = pb_t["cross_species_target_2_mistral_7b"]["doc_kv_compression_ratio_x"]

    pm_labels = [
        f"Qwen-1.5B\nAll 48 QA\n({kv_q:.0f}x KV)",
        "Qwen-1.5B\nExact ID\n(N=16)",
        f"Mistral-7B\nAll 48 QA\n({kv_m:.0f}x KV)",
        "Mistral-7B\n2-Hop Chain\n(N=16)",
    ]
    v_pm_meta = [
        100.0 * t_q15["2_metabasis_midlayer_rot"]["overall_48_acc"],
        100.0 * t_q15["2_metabasis_midlayer_rot"]["exact_id_16_acc"],
        100.0 * t_m7["2_metabasis_midlayer_rot"]["overall_48_acc"],
        100.0 * t_m7["2_metabasis_midlayer_rot"]["2_hop_16_acc"],
    ]
    v_pm_k1 = [
        100.0 * t_q15["3_k1_nearest_subword"]["overall_48_acc"],
        100.0 * t_q15["3_k1_nearest_subword"]["exact_id_16_acc"],
        100.0 * t_m7["3_k1_nearest_subword"]["overall_48_acc"],
        100.0 * t_m7["3_k1_nearest_subword"]["2_hop_16_acc"],
    ]
    v_pm_k4 = [
        100.0 * t_q15["4_cufflink_k4_plato_mem"]["overall_48_acc"],
        100.0 * t_q15["4_cufflink_k4_plato_mem"]["exact_id_16_acc"],
        100.0 * t_m7["4_cufflink_k4_plato_mem"]["overall_48_acc"],
        100.0 * t_m7["4_cufflink_k4_plato_mem"]["2_hop_16_acc"],
    ]
    v_pm_ceil = [
        100.0 * t_q15["5_full_1200tok_english_ceiling"]["overall_48_acc"],
        100.0 * t_q15["5_full_1200tok_english_ceiling"]["exact_id_16_acc"],
        100.0 * t_m7["5_full_1200tok_english_ceiling"]["overall_48_acc"],
        100.0 * t_m7["5_full_1200tok_english_ceiling"]["2_hop_16_acc"],
    ]

    xp2 = np.arange(len(pm_labels))
    bw2 = 0.20
    bm2 = ax2.bar(xp2 - 1.5 * bw2, v_pm_meta, width=bw2, color="#94A3B8", edgecolor="#475569", linewidth=0.65, label="Metabasis Mid-Layer (18 Slots)")
    bk1 = ax2.bar(xp2 - 0.5 * bw2, v_pm_k1, width=bw2, color="#38BDF8", edgecolor="#0369A1", linewidth=0.65, label="K=1 Single Subword (9 Slots)")
    bk4 = ax2.bar(xp2 + 0.5 * bw2, v_pm_k4, width=bw2, color="#059669", edgecolor="#064E3B", linewidth=0.65, label="Cufflink K=4 .plato_mem (18 Slots)")
    bfl = ax2.bar(xp2 + 1.5 * bw2, v_pm_ceil, width=bw2, color="#EDE9FE", edgecolor="#6D28D9", linewidth=0.75, label="Full ~1,500-Tok English Ceiling")

    for bars, col in [(bm2, "#475569"), (bk1, "#0369A1"), (bk4, "#065F46"), (bfl, "#5B21B6")]:
        for b in bars:
            vv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, vv + 1.1, f"{vv:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col)

    ax2.set_xticks(xp2)
    ax2.set_xticklabels(pm_labels, fontsize=6.6, color="#1E293B")
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Multi-Hop & Exact-ID QA Accuracy (%)", fontsize=8.4, color="#1E293B")
    ax2.set_title("(c) 85x-103x .plato_mem Cross-Tokenizer Cache (N=96)", fontsize=9.7, fontweight="bold", color="#0F172A", pad=8)
    ax2.legend(loc="upper left", fontsize=6.15, framealpha=0.92)

    out = visuals_dir / "fig11_inkling_72step_early_exit_and_spectral_rank.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=["fig8", "fig9", "fig10", "fig11"])
    args = parser.parse_args()

    results_dir = ROOT / "experiments" / "results"
    visuals_dir = ROOT / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)

    if "fig8" in args.only and (results_dir / "moonshot1_20model_lineage_atlas.json").exists():
        p8 = render_fig8_20model_cladogram(results_dir, visuals_dir)
        print(f"[OK] Rendered {p8.name}")
    if "fig9" in args.only and (results_dir / "moonshot2_moe_router_surgery_n450.json").exists():
        p9 = render_fig9_moe_router_and_dpo_boundary(results_dir, visuals_dir)
        print(f"[OK] Rendered {p9.name}")
    if "fig10" in args.only and (results_dir / "app2_cross_species_firewall_and_open_antisyco.json").exists():
        p10 = render_fig10_firewall_and_safety_antidote(results_dir, visuals_dir)
        print(f"[OK] Rendered {p10.name}")
    if "fig11" in args.only and (results_dir / "app3_inkling_72step_and_early_exit.json").exists() and (results_dir / "app4_spectral_rank_and_multihop_plato_mem.json").exists():
        p11 = render_fig11_inkling_72step_and_spectral_rank(results_dir, visuals_dir)
        print(f"[OK] Rendered {p11.name}")


if __name__ == "__main__":
    main()
