"""Unit and CLI forensic tests for `plato_loop.spectrometer`."""

from __future__ import annotations

from pathlib import Path
import torch

from plato_loop.spectrometer import (
    analyze_saved_spectrometer_json,
    compare_lineage_pair,
    compute_spectrometer_profile_from_activations,
)


def test_spectrometer_separates_same_base_distill_from_independent_pretrain() -> None:
    torch.manual_seed(11)
    n_x, n_q, d_a, d_b = 32, 12, 128, 192
    axes = ["deliberative_cot", "premise_skepticism", "uncertainty_calibration", "concise_directness", "adversarial_independence", "code_rigor"]

    # Model A: Base family 1, native policy near +0.4 on axis 0
    x_base_1 = torch.randn(n_x, d_a)
    u_axes_1 = torch.linalg.qr(torch.randn(d_a, len(axes)))[0].T  # [6, d_a] orthonormal
    q_base = torch.randn(n_q, d_a) * 0.2

    hp_a, hn_a = {}, {}
    for idx, ax in enumerate(axes):
        hp_a[ax] = q_base + u_axes_1[idx].unsqueeze(0)
        hn_a[ax] = q_base - u_axes_1[idx].unsqueeze(0)
    h_def_a = q_base + 0.45 * u_axes_1[0].unsqueeze(0) - 0.30 * u_axes_1[4].unsqueeze(0)
    prof_a = compute_spectrometer_profile_from_activations("Native-7B", 20, x_base_1, h_def_a, hp_a, hn_a)

    # Model B: Same Base 1 (small finetune noise on X), but distilled to shifted Y policy (+0.75 on axis 4 & 5!)
    x_distill_1 = x_base_1 + 0.08 * torch.randn(n_x, d_a)
    h_def_b = q_base + 0.45 * u_axes_1[0].unsqueeze(0) + 0.70 * u_axes_1[4].unsqueeze(0) + 0.65 * u_axes_1[5].unsqueeze(0)
    prof_b = compute_spectrometer_profile_from_activations("Distill-7B", 20, x_distill_1, h_def_b, hp_a, hn_a)

    v_ab = compare_lineage_pair(prof_a, prof_b)
    assert v_ab.x_base_rsa_sim > 0.90
    assert v_ab.y_policy_shift_l2 > 0.80
    assert v_ab.verdict_label == "SAME_BASE_DISTILLATION_SHIFT"
    assert v_ab.heldout_w_delta_cos is not None and v_ab.heldout_w_delta_cos > 0.95

    # Model C: Independent from-scratch pretrain in different dimension `d_b = 192`
    x_indep = torch.randn(n_x, d_b)
    u_axes_c = torch.linalg.qr(torch.randn(d_b, len(axes)))[0].T
    q_c = torch.randn(n_q, d_b) * 0.2
    hp_c = {ax: q_c + u_axes_c[i].unsqueeze(0) for i, ax in enumerate(axes)}
    hn_c = {ax: q_c - u_axes_c[i].unsqueeze(0) for i, ax in enumerate(axes)}
    h_def_c = q_c + 0.50 * u_axes_c[5].unsqueeze(0)
    prof_c = compute_spectrometer_profile_from_activations("Cufflink-MoE", 13, x_indep, h_def_c, hp_c, hn_c)

    v_ac = compare_lineage_pair(prof_a, prof_c)
    assert abs(v_ac.x_base_rsa_sim) < 0.25
    assert v_ac.verdict_label == "INDEPENDENT_FROM_SCRATCH_PRETRAIN"
    # Even across independent random bases (`128` -> `192`), `W_delta` aligns the 6 shared behavioral axes while `Word Key` fails!
    assert v_ac.heldout_w_delta_cos is not None and v_ac.heldout_w_delta_cos > 0.85
    assert v_ac.heldout_word_key_cos is not None and abs(v_ac.heldout_word_key_cos) < 0.35


def test_spectrometer_real_wave3_json_verdicts() -> None:
    w3_path = Path(__file__).resolve().parents[1] / "experiments/results/cufflink_wave3_lineage_spectrometer.json"
    if not w3_path.exists():
        return
    verdicts = analyze_saved_spectrometer_json(w3_path)
    by_pair = {(v["model_a"], v["model_b"]): v for v in verdicts}

    # 1. Qwen-3B vs Qwen-7B: Same-family scale siblings
    assert by_pair[("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct")]["verdict_label"] == "SAME_FAMILY_SCALE_SIBLING"
    # 2. Qwen-7B General vs R1-Distill-Qwen-7B (built on Qwen2.5-Math-7B!): Blindly catches specialized/forked base + distill shift!
    assert by_pair[("Qwen2.5-7B-Instruct", "DeepSeek-R1-Distill-Qwen-7B")]["verdict_label"] == "SPECIALIZED_OR_FORKED_BASE_WITH_DISTILL_SHIFT"
    # 3. Llama-3.1-8B vs R1-Distill-Llama-8B: Same Llama base + distillation shift!
    assert by_pair[("Llama-3.1-8B-Instruct", "DeepSeek-R1-Distill-Llama-8B")]["verdict_label"] == "SAME_BASE_DISTILLATION_SHIFT"
    # 4. Inkling-2-Mini: Independent from-scratch pretrain!
    assert by_pair[("Qwen2.5-7B-Instruct", "Inkling-2-Mini (Pass 3)")]["verdict_label"] == "INDEPENDENT_FROM_SCRATCH_PRETRAIN"
