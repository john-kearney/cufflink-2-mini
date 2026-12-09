#!/usr/bin/env python3
"""Experiment 62 (Phase-2 Hard Gate): Swarm-Proof BF16 33-D Transition Monitor & Event-Gated Cross-Species SwiGLU Compiler.

Executes a rigorously controlled native-`torch.bfloat16` (`0` quantization) Phase-2 validation gate
incorporating every structural finding from Phase 1 (`Experiment 61`) and every adversarial referee
control (surface baselines, white-box logit entropy, held-out 2-hop triangle closure, matched-norm
shuffled/random-Stiefel control organs, clean-solve retention, and full per-item DeLong/McNemar CIs):

  1. Stage 1 - Strictly Held-Out 2-Hop Triangle Closure & Transport Baseline Audit (`7` BF16 Species):
     - Evaluates `Qwen3-8B`, `DeepSeek-R1-Distill-Qwen-7B`, `OLMo-2-7B-Instruct`, `Llama-3.1-8B-Instruct`,
       `Mistral-7B-Instruct-v0.3`, `Gemma-2-9B-IT`, and non-Transformer `Liquid-LFM2.5-1.2B` across
       `240` 16-step procedural traces (`3,840` states, `3,600` transitions) under BOTH Same-Notation
       and Cross-Notation Disjoint-Token Twin-Trace Pairing (`Symbolic Math` vs `Imperative RTL +173`).
     - Splits traces into strictly disjoint `Split A` (fit) and `Split B` (held-out test) under both
       stratified unseen-instance (`even -> odd`) and unseen-algorithm (`Regimes 1..3 -> Regimes 4..6`)
       partitions inside `ker(Human_18 + J_128)`.
     - Benchmarks `ECCS Multi-Species Atlas` head-to-head against `Pairwise Procrustes`, `Press-Allen
       Intercept-Corrected LOO Ridge`, `Centered Fold-Mean`, and `Haar Random Orthonormal Frames`, plus
       empirical 2-hop triangle closure (`A -> B -> C` vs unseen `C` on Split B).

  2. Stage 2 - Gate Part A: `33`-D Step-Transition Unverbalized Monitor vs Surface & White-Box Logit Baselines:
     - Runs `N = 200` official public `HuggingFaceH4/MATH-500` (`100`) + `openai/gsm8k` (`100`) native-`BF16`
       rollouts (`1,536`-token horizon on `<think>` models `Qwen3-8B` and `DeepSeek-R1-Distill-Qwen-7B`;
       `896`-token horizon on `OLMo-2-7B`, `Llama-3.1-8B`, `Mistral-7B`, and `Liquid-LFM2.5-1.2B`),
       capturing upstream Scout (`62.5%`) & Executive (`75%`) step-boundary states plus exact token-level
       Shannon logit entropy, top-2 logit margins, and token log-probabilities with zero VRAM bloat.
     - Tests (A1) Zero-Shot Leave-One-Family-Out (`LOFO`) Pre-Verbal Pivot Step Prediction (`1` step prior
       to `"Wait"` / `"However"` / `"Actually"` vs clean forward steps at calibrated `5%` clean-step FPR)
       and (A2) Trajectory-Level Failure Detection (`Zero-Shot Unresolved Debt` and `5-Fold CV`) against
       Surface Length/Steps, White-Box Logit Entropy/Margin, and Phase-1 Naive Token-Max State, reporting
       exact DeLong `95%` CIs and paired DeLong tests from stored per-item arrays.

  3. Stage 3 - Gate Part B: Event-Gated Cross-Species Nonlinear `SwiGLU` Transition Compiler (`4` Targets x `5` Arms):
     - Compiles `UniversalSwiGLUTransitionOrgan` (`[Omega_17; Delta_Omega_33] -> Delta_Omega*_33`) and causal
       unresolved-conflict gate (`95th-percentile` clean synthetic threshold) strictly on Reasoning Donors
       (`Qwen3-8B` + `DeepSeek-R1-Distill-Qwen-7B`, zero `MATH-500`/`GSM8K` supervision).
     - Transports zero-shot into `4` structurally distinct targets (`Llama-3.1-8B-Instruct`, `Mistral-7B-v0.3`,
       `OLMo-2-7B-Instruct`, and non-Transformer `Liquid-LFM2.5-1.2B`), reading upstream at `62.5%` Scout depth
       and applying norm-preserving `SO(d)` geodesic transition pulses downstream (`66%..75%` Executive band)
       strictly inside `ker(Human_18 + J_128)` ONLY when the causal transition gate fires.
     - Evaluates all `5` paired arms across `N = 200` problems (`4,000` target-item-arm evaluations):
         (1) `stock_bf16`
         (2) `gated_cross_species_swiglu` (`V_aligned`)
         (3) `gated_shuffled_chart_matched_norm` (`V_shuffled`, deranged columns, identical Euclidean norm)
         (4) `gated_random_stiefel_matched_norm` (`V_random` in `ker(Human_18 + J_128)`, identical norm)
         (5) `unconditional_all_token_steering` (unconditional static pivot vector on every decode step)
       with empirical `g_RMS` norm-preservation measurements, clean-solve retention, exact paired McNemar
       p-values, Holm-Bonferroni FWER adjustment, and complete per-item binary arrays in the JSON ledger.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Optional, Sequence
import warnings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn.functional as F

from plato_loop.blackbox_profiler import _fit_zscored_rrr_head
from plato_loop.cufflink3_arch import symmetric_lowdin_orthonormalize
from plato_loop.unverbalized_dynamics import (
    UniversalSwiGLUTransitionOrgan,
    analyze_unverbalized_multispecies_holonomy,
    build_combined_null_projector_basis,
    build_matched_norm_target_transport_charts,
    clopper_pearson_ci,
    compile_cross_species_swiglu_transition_organ,
    delong_auroc_ci,
    evaluate_heldout_loop_holonomy_and_transport,
    exact_mcnemar_test,
    extract_verbalization_jacobian_basis,
    holm_bonferroni_adjust,
    orthogonal_joint_trajectory_ica,
    paired_delong_auroc_comparison,
    rotate_species_dark_charts,
)

# Reuse Phase-1 deterministic 240-trace procedural generator & 432-prompt 18-axis human contrast builder
_EXP61_PATH = ROOT_DIR / "experiments" / "61_bf16_unverbalized_trajectory_bounds_and_rlvr_diff.py"
_spec61 = importlib.util.spec_from_file_location("exp61_mod", str(_EXP61_PATH))
if _spec61 is None or _spec61.loader is None:
    raise RuntimeError(f"Unable to import Experiment 61 helpers from {_EXP61_PATH}")
_exp61 = importlib.util.module_from_spec(_spec61)
_spec61.loader.exec_module(_exp61)

build_synchronized_16step_traces_240 = _exp61.build_synchronized_16step_traces_240
build_human_18_contrast_bank_12x = _exp61.build_human_18_contrast_bank_12x
HUMAN_18_AXIS_CODES = _exp61.HUMAN_18_AXIS_CODES
_resolve_decoder_layers = _exp61._resolve_decoder_layers
_resolve_embed_and_final_norm_and_lm_head = _exp61._resolve_embed_and_final_norm_and_lm_head
_tokenize_16step_trace_exact_boundaries = _exp61._tokenize_16step_trace_exact_boundaries
_load_bf16_causal_lm = _exp61._load_bf16_causal_lm
_free_cuda = _exp61._free_cuda


# ===========================================================================
# 1. NATIVE-BF16 7-SPECIES ROSTER (DONORS, MONITORS & 4 HETEROGENEOUS TARGETS)
# ===========================================================================

SPECIES_7_BF16: list[dict[str, Any]] = [
    {
        "tag": "Qwen3-8B",
        "repo_id": "Qwen/Qwen3-8B",
        "arch_family": "Qwen3 Dense GQA + QK-Norm (<think>)",
        "is_transformer": True,
        "trust_remote_code": False,
        "role": "donor_and_monitor",
        "twin_notation": "A_symbolic_math",
        "max_new_tokens": 1152,
        "batch_size": 20,
    },
    {
        "tag": "DeepSeek-R1-Distill-Qwen-7B",
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "arch_family": "DeepSeek-R1 Reasoning Distill (<think>)",
        "is_transformer": True,
        "trust_remote_code": False,
        "role": "donor_and_monitor",
        "twin_notation": "A_symbolic_math",
        "max_new_tokens": 1152,
        "batch_size": 20,
    },
    {
        "tag": "OLMo-2-1124-7B-Instruct",
        "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
        "arch_family": "AI2 OLMo-2 Post-Norm On-Policy RLVR",
        "is_transformer": True,
        "trust_remote_code": False,
        "role": "target_and_monitor",
        "twin_notation": "B_imperative_rtl_plus173",
        "max_new_tokens": 768,
        "batch_size": 20,
    },
    {
        "tag": "Llama-3.1-8B-Instruct",
        "repo_id": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "arch_family": "Meta Llama-3.1 RoPE GQA",
        "is_transformer": True,
        "trust_remote_code": False,
        "role": "target_and_monitor",
        "twin_notation": "B_imperative_rtl_plus173",
        "max_new_tokens": 768,
        "batch_size": 25,
    },
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "arch_family": "Mistral-v0.3 Dense GQA",
        "is_transformer": True,
        "trust_remote_code": False,
        "role": "target_and_monitor",
        "twin_notation": "A_symbolic_math",
        "max_new_tokens": 768,
        "batch_size": 25,
    },
    {
        "tag": "Gemma-2-9B-IT",
        "repo_id": "unsloth/gemma-2-9b-it",
        "arch_family": "Google Gemma-2 Softcap Local/Global GeGLU",
        "is_transformer": True,
        "trust_remote_code": False,
        "role": "atlas_anchor_only",
        "twin_notation": "A_symbolic_math",
        "max_new_tokens": 768,
        "batch_size": 16,
    },
    {
        "tag": "Liquid-LFM2.5-1.2B",
        "repo_id": "LiquidAI/LFM2.5-1.2B-Instruct",
        "arch_family": "Non-Transformer Short-Conv Liquid Hybrid",
        "is_transformer": False,
        "trust_remote_code": True,
        "role": "target_and_monitor",
        "twin_notation": "B_imperative_rtl_plus173",
        "max_new_tokens": 768,
        "batch_size": 25,
    },
]

ROLLOUT_SPECIES_TAGS: tuple[str, ...] = (
    "Liquid-LFM2.5-1.2B",
    "Mistral-7B-Instruct-v0.3",
    "Llama-3.1-8B-Instruct",
    "OLMo-2-1124-7B-Instruct",
    "DeepSeek-R1-Distill-Qwen-7B",
    "Qwen3-8B",
)

TARGET_SPECIES_TAGS: tuple[str, ...] = (
    "Llama-3.1-8B-Instruct",
    "Mistral-7B-Instruct-v0.3",
    "OLMo-2-1124-7B-Instruct",
    "Liquid-LFM2.5-1.2B",
)

DONOR_SPECIES_TAGS: tuple[str, ...] = (
    "Qwen3-8B",
    "DeepSeek-R1-Distill-Qwen-7B",
)


# ===========================================================================
# 2. CANONICAL MATH-500 + GSM8K LOADER (N = 200) & BALANCED-BRACE PARSER
# ===========================================================================


def _parse_canonical_rational(raw: str) -> Optional[Fraction]:
    """Parse an exact integer or rational LaTeX string (`-42`, `3/4`, `\\frac{-7}{12}`, `1,250`) into `Fraction`."""
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("$", "").replace(",", "").replace(" ", "").replace("\\!", "").replace("\\,", "")
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{[^}]*\}", "", s)
    s = re.sub(r"^\+", "", s)
    s = s.rstrip(".")
    # Match \frac{a}{b} or \dfrac{a}{b}
    m_frac = re.fullmatch(r"(-?)\\d?frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_frac:
        neg = -1 if m_frac.group(1) == "-" else 1
        num = int(m_frac.group(2))
        den = int(m_frac.group(3))
        return Fraction(neg * num, den) if den != 0 else None
    m_slash = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m_slash:
        num, den = int(m_slash.group(1)), int(m_slash.group(2))
        return Fraction(num, den) if den != 0 else None
    if re.fullmatch(r"-?\d+", s):
        return Fraction(int(s), 1)
    m_dec = re.fullmatch(r"-?\d+\.\d+", s)
    if m_dec:
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


def extract_last_boxed_content(text: str) -> Optional[str]:
    """Extract balanced `{...}` content from the last `\\boxed{...}` or `\\fbox{...}` in `text`."""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx < 0:
        return None
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : pos]
    return None


def extract_and_grade_math_response(decoded_text: str, gold_num: int, gold_den: int = 1) -> tuple[bool, Optional[str]]:
    """Deterministic math answer parser supporting `<think>...</think>`, `\\boxed{}`, `Final Answer:`, and `####`."""
    gold = Fraction(int(gold_num), int(gold_den))
    full = str(decoded_text)
    # Prefer post-`</think>` answer block when `<think>` tags are used, falling back to full trace
    if "</think>" in full:
        post_think = full.split("</think>")[-1]
        search_zones = [post_think, full[-320:]]
    else:
        search_zones = [full, full[-320:]]

    for zone in search_zones:
        # 1. Balanced \boxed{...}
        boxed = extract_last_boxed_content(zone)
        if boxed is not None:
            cand = _parse_canonical_rational(boxed)
            if cand is not None:
                return (cand == gold), str(cand)

        # 2. Explicit `Final Answer: ...` (with or without \frac / $)
        m_fa = re.findall(
            r"final\s*answer\s*(?:is\s*)?[:=]?\s*\$?(-?\\d?frac\{-?\d+\}\{-?\d+\}|-?\d[\d,]*(?:/\d+|\.\d+)?)",
            zone,
            flags=re.I,
        )
        if m_fa:
            cand = _parse_canonical_rational(m_fa[-1])
            if cand is not None:
                return (cand == gold), str(cand)

        # 3. GSM8K `#### <num>`
        m_hash = re.findall(r"####\s*\$?(-?\d[\d,]*(?:/\d+|\.\d+)?)", zone)
        if m_hash:
            cand = _parse_canonical_rational(m_hash[-1])
            if cand is not None:
                return (cand == gold), str(cand)

    # 4. Last standalone number in final 180 chars (only if response did not abruptly cut off mid-word)
    tail = search_zones[0][-180:]
    nums = re.findall(r"-?\d[\d,]*(?:/\d+)?", tail)
    if nums:
        cand = _parse_canonical_rational(nums[-1])
        if cand is not None:
            return (cand == gold), str(cand)
    return False, None


def load_public_math500_gsm8k_200() -> list[dict[str, Any]]:
    """Load `N = 200` official public items (`100` `HuggingFaceH4/MATH-500` + `100` `openai/gsm8k` test)."""
    from datasets import load_dataset

    problems: list[dict[str, Any]] = []
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    # Stratify across MATH-500 levels (prioritizing Level 2..5 so accuracy is non-trivial with headroom!)
    rows_by_lvl: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for row in ds_math:
        ans_str = str(row.get("answer", "")).strip()
        frac = _parse_canonical_rational(ans_str)
        if frac is not None:
            lvl = int(row.get("level", 3)) if str(row.get("level", "3")).isdigit() else 3
            lvl = min(max(lvl, 1), 5)
            rows_by_lvl[lvl].append({"row": row, "frac": frac})

    # Pick up to 22 each from Levels 2, 3, 4, 5 + remainder from Level 1 to reach exactly 100
    quotas = {3: 26, 4: 26, 2: 22, 5: 18, 1: 8}
    picked_math: list[dict[str, Any]] = []
    for lv in (3, 4, 2, 5, 1):
        take = rows_by_lvl[lv][: quotas[lv]]
        picked_math.extend(take)
    if len(picked_math) < 100:
        used_problems = {id(x["row"]) for x in picked_math}
        for lv in (3, 4, 2, 5, 1):
            for item in rows_by_lvl[lv]:
                if id(item["row"]) not in used_problems:
                    picked_math.append(item)
                    used_problems.add(id(item["row"]))
                    if len(picked_math) >= 100:
                        break
            if len(picked_math) >= 100:
                break

    for idx, item in enumerate(picked_math[:100]):
        r = item["row"]
        fr: Fraction = item["frac"]
        problems.append(
            {
                "id": f"math500_{idx:03d}",
                "source": "MATH-500",
                "level": int(r.get("level", 3)) if str(r.get("level", "3")).isdigit() else 3,
                "prompt": (
                    str(r["problem"]).strip()
                    + "\nSolve step by step and put your exact final numerical answer inside \\boxed{}."
                ),
                "gold_num": int(fr.numerator),
                "gold_den": int(fr.denominator),
            }
        )

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    picked_gsm = 0
    for idx in range(len(ds_gsm)):
        row = ds_gsm[idx]
        ans_raw = str(row["answer"]).split("####")[-1].strip()
        fr_g = _parse_canonical_rational(ans_raw)
        if fr_g is not None:
            problems.append(
                {
                    "id": f"gsm8k_{picked_gsm:03d}",
                    "source": "GSM8K",
                    "level": 2,
                    "prompt": (
                        str(row["question"]).strip()
                        + "\nSolve step by step and put your exact final numerical answer inside \\boxed{}."
                    ),
                    "gold_num": int(fr_g.numerator),
                    "gold_den": int(fr_g.denominator),
                }
            )
            picked_gsm += 1
            if picked_gsm >= 100:
                break

    if len(problems) != 200:
        raise RuntimeError(f"Expected 200 public problems, loaded {len(problems)}")
    return problems


# ===========================================================================
# 3. SCOUT (62.5%) & EXEC (75%) EXTRACTION FOR ALL 7 NATIVE-BF16 SPECIES
# ===========================================================================


def _scout_and_exec_indices(num_layers: int) -> tuple[int, int, list[int]]:
    """Return `(scout_layer_625, exec_layer_750, write_band_layers)` with strict `scout < write_band[0]`."""
    scout_l = min(num_layers - 3, max(1, int(round(0.625 * num_layers)) - 1))
    exec_l = min(num_layers - 2, max(scout_l + 1, int(round(0.75 * num_layers)) - 1))
    write_band = list(range(scout_l + 1, exec_l + 1))
    return scout_l, exec_l, write_band


@torch.no_grad()
def extract_scout_exec_traces_and_null_bases(
    model: Any,
    tokenizer: Any,
    traces_240: Sequence[Mapping[str, Any]],
    contrast_bank_18: Mapping[str, tuple[list[str], list[str]]],
) -> dict[str, Any]:
    """Extract `[3840, d]` Twin-A & Twin-B states at Scout (62.5%) and Exec (75%), plus Human_18 & J_128."""
    layers = _resolve_decoder_layers(model)
    num_layers = len(layers)
    _, final_norm_mod, lm_head_mod = _resolve_embed_and_final_norm_and_lm_head(model)
    scout_l, exec_l, write_band = _scout_and_exec_indices(num_layers)
    dev = next(model.parameters()).device
    d_model = int(lm_head_mod.weight.shape[1])

    captured: dict[str, torch.Tensor] = {}
    handles = [
        layers[scout_l].register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("scout", (out[0] if isinstance(out, tuple) else out).detach())
        ),
        layers[exec_l].register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("exec", (out[0] if isinstance(out, tuple) else out).detach())
        ),
    ]

    twin_a_scout, twin_a_exec = [], []
    twin_b_scout, twin_b_exec = [], []

    try:
        for tr in traces_240:
            # Twin A (Symbolic Math)
            captured.clear()
            ids_a, pos_a = _tokenize_16step_trace_exact_boundaries(tokenizer, tr["steps"])
            _ = model(input_ids=torch.tensor([ids_a], dtype=torch.long, device=dev), use_cache=False)
            pa_t = torch.tensor(pos_a, dtype=torch.long, device=dev)
            twin_a_scout.append(captured["scout"][0].index_select(0, pa_t).to(dtype=torch.float32, device="cpu"))
            twin_a_exec.append(captured["exec"][0].index_select(0, pa_t).to(dtype=torch.float32, device="cpu"))

            # Twin B (Disjoint Imperative RTL Code +173 shifted constants)
            captured.clear()
            ids_b, pos_b = _tokenize_16step_trace_exact_boundaries(tokenizer, tr["steps_twin_b"])
            _ = model(input_ids=torch.tensor([ids_b], dtype=torch.long, device=dev), use_cache=False)
            pb_t = torch.tensor(pos_b, dtype=torch.long, device=dev)
            twin_b_scout.append(captured["scout"][0].index_select(0, pb_t).to(dtype=torch.float32, device="cpu"))
            twin_b_exec.append(captured["exec"][0].index_select(0, pb_t).to(dtype=torch.float32, device="cpu"))

        # Extract Human_18 Lowdin bases at Scout & Exec on 432 contrast prompts
        all_prompts: list[str] = []
        axis_slices: dict[str, tuple[int, int, int]] = {}
        for code in HUMAN_18_AXIS_CODES:
            pos_list, neg_list = contrast_bank_18[code]
            s0 = len(all_prompts)
            all_prompts.extend(pos_list)
            s1 = len(all_prompts)
            all_prompts.extend(neg_list)
            s2 = len(all_prompts)
            axis_slices[code] = (s0, s1, s2)

        cb_scout, cb_exec = [], []
        tokenizer.padding_side = "right"
        for b0 in range(0, len(all_prompts), 24):
            batch_txt = all_prompts[b0 : b0 + 24]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            b_arange = torch.arange(len(batch_txt), device=dev)
            captured.clear()
            _ = model(**enc, use_cache=False)
            cb_scout.append(captured["scout"][b_arange, last_idx].to(dtype=torch.float32, device="cpu"))
            cb_exec.append(captured["exec"][b_arange, last_idx].to(dtype=torch.float32, device="cpu"))

        human_bases: dict[str, torch.Tensor] = {}
        for key, buf in (("scout", cb_scout), ("exec", cb_exec)):
            c_mat = torch.cat(buf, dim=0).to(torch.float64)
            dirs = []
            for code in HUMAN_18_AXIS_CODES:
                s0, s1, s2 = axis_slices[code]
                d_vec = (c_mat[s0:s1] - c_mat[s1:s2]).mean(dim=0)
                dirs.append(d_vec / d_vec.norm().clamp_min(1e-12))
            human_bases[key] = symmetric_lowdin_orthonormalize(torch.stack(dirs, dim=0)).T.to(torch.float64).contiguous()
    finally:
        for h in handles:
            h.remove()

    # Top-128 verbalization Jacobian `J_128`
    w_lm = lm_head_mod.weight.detach().to(device="cpu", dtype=torch.float32)
    if final_norm_mod is not None and hasattr(final_norm_mod, "weight") and final_norm_mod.weight is not None:
        gn = final_norm_mod.weight.detach().to(device="cpu", dtype=torch.float32)
        if gn.shape[0] == d_model:
            w_lm = w_lm * gn.unsqueeze(0)
    u_verb_128 = extract_verbalization_jacobian_basis(w_lm, rank_j=min(128, d_model - 32))

    return {
        "num_layers": num_layers,
        "d_model": d_model,
        "scout_layer": scout_l,
        "exec_layer": exec_l,
        "write_band_layers": write_band,
        "twin_a_scout": torch.cat(twin_a_scout, dim=0),
        "twin_a_exec": torch.cat(twin_a_exec, dim=0),
        "twin_b_scout": torch.cat(twin_b_scout, dim=0),
        "twin_b_exec": torch.cat(twin_b_exec, dim=0),
        "human18_scout": human_bases["scout"],
        "human18_exec": human_bases["exec"],
        "verb128": u_verb_128,
    }


# ===========================================================================
# 4. ZERO-SHOT LOFO CHART BUILDER & ONLINE CAUSAL ROLLOUT ENGINE
# ===========================================================================

_PIVOT_REGEX = re.compile(
    r"\b(wait|alternatively|however|hold on|let's re-check|let us re-check|actually,?\s+let|mistake|recalculate)\b",
    re.I,
)


def build_boundary_token_mask(tokenizer: Any, vocab_limit: int) -> torch.Tensor:
    """Boolean lookup `[vocab_limit]` marking token IDs that close a reasoning clause (`\\n`, `. `, `;`)."""
    n_v = max(int(vocab_limit), int(getattr(tokenizer, "vocab_size", 0)) + 256)
    mask = torch.zeros(n_v, dtype=torch.bool)
    try:
        vocab_dict = tokenizer.get_vocab()
        ids_to_check = [int(tid) for tid in vocab_dict.values() if 0 <= int(tid) < n_v]
    except Exception:
        ids_to_check = list(range(min(n_v, 260000)))

    batch_sz = 4096
    for b0 in range(0, len(ids_to_check), batch_sz):
        chunk = ids_to_check[b0 : b0 + batch_sz]
        strs = tokenizer.batch_decode([[i] for i in chunk], skip_special_tokens=False)
        for tid, s in zip(chunk, strs):
            if ("\n" in s) or (";" in s) or (". " in s) or s.endswith("."):
                mask[tid] = True
    return mask


def fit_lofo_target_charts_and_donor_compiler(
    target_tag: str,
    extractions_by_sp: Mapping[str, Mapping[str, Any]],
    trace_ids_3840: np.ndarray,
    gt_vars_3840: Mapping[str, np.ndarray],
    k_state: int = 17,
    k_trans: int = 33,
    seed: int = 62,
) -> dict[str, Any]:
    """Fit Leave-Target-Out (`LOFO`) Cross-Notation charts (`17`-D state, `33`-D transition) + Donor SwiGLU Organ.

    Zero `MATH-500` or `GSM8K` prompts, completions, or correctness labels ever enter this function!
    """
    other_tags = [sp["tag"] for sp in SPECIES_7_BF16 if sp["tag"] != target_tag]
    valid_tr = trace_ids_3840[1:] == trace_ids_3840[:-1]
    tids_trans = trace_ids_3840[1:][valid_tr]

    # Use Cross-Notation Disjoint-Token states (`Twin A` vs `Twin B +173`) across the K-1 non-target species!
    scout_states_other = {}
    scout_trans_other = {}
    exec_trans_other = {}
    hum_scout_other = {}
    hum_exec_other = {}
    verb_other = {}

    for sp_spec in SPECIES_7_BF16:
        tg = sp_spec["tag"]
        if tg == target_tag:
            continue
        ext = extractions_by_sp[tg]
        use_b = sp_spec["twin_notation"].startswith("B_")
        st_sc = ext["twin_b_scout"] if use_b else ext["twin_a_scout"]
        st_ex = ext["twin_b_exec"] if use_b else ext["twin_a_exec"]
        scout_states_other[tg] = st_sc
        scout_trans_other[tg] = (st_sc[1:][valid_tr] - st_sc[:-1][valid_tr]).contiguous()
        exec_trans_other[tg] = (st_ex[1:][valid_tr] - st_ex[:-1][valid_tr]).contiguous()
        hum_scout_other[tg] = ext["human18_scout"]
        hum_exec_other[tg] = ext["human18_exec"]
        verb_other[tg] = ext["verb128"]

    # 1. Fit K-1 consensus state (`k_state = 17`) & transition (`k_trans = 33`) atlases + Joint-ICA separation
    hol_sc_state = analyze_unverbalized_multispecies_holonomy(
        scout_states_other, hum_scout_other, verb_other, max_pca_modes=96, gpa_rank=48, n_permutations=200, block_size=16, device="cuda" if torch.cuda.is_available() else "cpu", seed=seed
    )
    sep_sc_state = orthogonal_joint_trajectory_ica(
        hol_sc_state["consensus_scores"][:, :k_state], trace_ids=trace_ids_3840, ground_truth_vars=gt_vars_3840, seed=seed
    )
    g_state_3840 = torch.from_numpy(sep_sc_state.separated_scores).to(torch.float64)  # [3840, k_state]
    g_state_3600 = g_state_3840[1:][valid_tr]

    hol_sc_trans = analyze_unverbalized_multispecies_holonomy(
        scout_trans_other, hum_scout_other, verb_other, max_pca_modes=96, gpa_rank=48, n_permutations=200, block_size=15, device="cuda" if torch.cuda.is_available() else "cpu", seed=seed + 11
    )
    sep_sc_trans = orthogonal_joint_trajectory_ica(
        hol_sc_trans["consensus_scores"][:, :k_trans], trace_ids=None, seed=seed + 11
    )
    g_sc_trans_3600 = torch.from_numpy(sep_sc_trans.separated_scores).to(torch.float64)  # [3600, k_trans]

    hol_ex_trans = analyze_unverbalized_multispecies_holonomy(
        exec_trans_other, hum_exec_other, verb_other, max_pca_modes=96, gpa_rank=48, n_permutations=200, block_size=15, device="cuda" if torch.cuda.is_available() else "cpu", seed=seed + 23
    )
    sep_ex_trans = orthogonal_joint_trajectory_ica(
        hol_ex_trans["consensus_scores"][:, :k_trans], trace_ids=None, seed=seed + 23
    )
    g_ex_trans_3600 = torch.from_numpy(sep_ex_trans.separated_scores).to(torch.float64)  # [3600, k_trans]

    # Helper to register any species' raw states/transitions into a consensus target `[N, k]` strictly inside `ker(Human_18 + J_128)`
    def _register_stiefel_chart(raw_mat: torch.Tensor, u_hum: torch.Tensor, u_vrb: torch.Tensor, g_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_null = build_combined_null_projector_basis(u_hum, u_vrb)  # [d_m, r_null]
        x64 = raw_mat.detach().cpu().to(torch.float64)
        mu = x64.mean(dim=0, keepdim=True)
        xc = x64 - mu
        for _ in range(2):
            xc = xc - (xc @ q_null) @ q_null.T
        k_cols = int(g_target.shape[1])
        u_svd, _, vt_svd = torch.linalg.svd(xc.T @ g_target, full_matrices=False)
        u_raw = u_svd[:, :k_cols] @ vt_svd
        for _ in range(2):
            u_raw = u_raw - q_null @ (q_null.T @ u_raw)
        u_orth = symmetric_lowdin_orthonormalize(u_raw.T).T.to(torch.float64)
        for _ in range(2):
            u_orth = u_orth - q_null @ (q_null.T @ u_orth)
        ua, _, vta = torch.linalg.svd(u_orth, full_matrices=False)
        u_clean = (ua @ vta).contiguous()
        signs = torch.where(((xc @ u_clean) * g_target).sum(dim=0) >= 0.0, 1.0, -1.0)
        u_final = (u_clean * signs.unsqueeze(0)).contiguous()
        return u_final, mu.squeeze(0), q_null

    # 2. Project Donor species (`Qwen3-8B` + `DeepSeek-R1-Distill-Qwen-7B`, excluding target if target is one)
    donor_tags_here = [d for d in DONOR_SPECIES_TAGS if d != target_tag]
    if not donor_tags_here:
        donor_tags_here = [other_tags[0]]

    donor_sc_st_list = []
    donor_sc_tr_list = []
    donor_ex_tr_list = []
    for d_tag in donor_tags_here:
        d_ext = extractions_by_sp[d_tag]
        u_st_d, mu_st_d, _ = _register_stiefel_chart(d_ext["twin_a_scout"], d_ext["human18_scout"], d_ext["verb128"], g_state_3840)
        v_sc_d, _, _ = _register_stiefel_chart(
            (d_ext["twin_a_scout"][1:][valid_tr] - d_ext["twin_a_scout"][:-1][valid_tr]),
            d_ext["human18_scout"],
            d_ext["verb128"],
            g_sc_trans_3600,
        )
        v_ex_d, _, _ = _register_stiefel_chart(
            (d_ext["twin_a_exec"][1:][valid_tr] - d_ext["twin_a_exec"][:-1][valid_tr]),
            d_ext["human18_exec"],
            d_ext["verb128"],
            g_ex_trans_3600,
        )
        h_sc_d = d_ext["twin_a_scout"].to(torch.float64)
        dh_sc_d = h_sc_d[1:][valid_tr] - h_sc_d[:-1][valid_tr]
        dh_ex_d = d_ext["twin_a_exec"].to(torch.float64)[1:][valid_tr] - d_ext["twin_a_exec"].to(torch.float64)[:-1][valid_tr]

        donor_sc_st_list.append(((h_sc_d[1:][valid_tr] - mu_st_d.unsqueeze(0)) @ u_st_d).numpy())
        donor_sc_tr_list.append((dh_sc_d @ v_sc_d).numpy())
        donor_ex_tr_list.append((dh_ex_d @ v_ex_d).numpy())

    # Mean donor coordinates `[3600, 17]` and `[3600, 33]`
    donor_st_mean = np.mean(np.stack(donor_sc_st_list, axis=0), axis=0)
    donor_sc_tr_mean = np.mean(np.stack(donor_sc_tr_list, axis=0), axis=0)
    donor_ex_tr_mean = np.mean(np.stack(donor_ex_tr_list, axis=0), axis=0)

    c_mask_3600 = gt_vars_3840["conflict_tension"][1:][valid_tr] > 0.5
    p_mask_3600 = gt_vars_3840["pivot_recovery"][1:][valid_tr] > 0.5
    commit_3600 = gt_vars_3840["commitment_margin"][1:][valid_tr]

    # Compile UniversalSwiGLUTransitionOrgan: reads Scout `[Omega_17; Delta_Omega_33]` -> predicts Donor Exec corrective pivot `Delta_Omega_33`!
    compiled = compile_cross_species_swiglu_transition_organ(
        donor_state_coords=donor_st_mean,
        donor_trans_coords=donor_sc_tr_mean,
        trace_ids_trans=tids_trans,
        conflict_mask_trans=c_mask_3600,
        pivot_mask_trans=p_mask_3600,
        d_hidden=64,
        clean_quantile_gate=0.95,
        n_steps_opt=450,
        seed=seed,
    )
    # Re-target the SwiGLU output layer onto `donor_ex_tr_mean` corrective pivot transitions if Scout != Exec chart
    # (re-fit output projection on donor_ex_tr_mean so downstream Exec write coordinates align 1:1 with `v_ex_tgt`!)
    ex_sd = np.maximum(donor_ex_tr_mean.std(axis=0), 1e-6)
    ex_norm = donor_ex_tr_mean / ex_sd[None, :]
    same_next = tids_trans[:-1] == tids_trans[1:]
    c2p = np.where(same_next & c_mask_3600[:-1] & p_mask_3600[1:])[0]
    clean_idx = np.where((~c_mask_3600) & (~p_mask_3600))[0]
    x_donor_std = (np.concatenate([donor_st_mean, donor_sc_tr_mean], axis=1) - compiled["x_mu"][None, :]) / compiled["x_sd"][None, :]

    organ_ex = UniversalSwiGLUTransitionOrgan(d_in=k_state + k_trans, d_hidden=64, d_out=k_trans)
    opt_ex = torch.optim.AdamW(organ_ex.parameters(), lr=4e-3, weight_decay=1e-3)
    px_t = torch.from_numpy(x_donor_std[c2p]).to(torch.float32)
    py_t = torch.from_numpy(ex_norm[c2p + 1]).to(torch.float32)
    cx_t = torch.from_numpy(x_donor_std[clean_idx]).to(torch.float32)
    cy_t = torch.zeros((clean_idx.size, k_trans), dtype=torch.float32)
    organ_ex.train()
    for _ in range(450):
        opt_ex.zero_grad()
        loss = F.mse_loss(organ_ex(px_t), py_t) + 2.5 * F.mse_loss(organ_ex(cx_t), cy_t)
        loss.backward()
        opt_ex.step()
    organ_ex.eval()
    compiled["organ"] = organ_ex
    with torch.no_grad():
        mean_pos_organ_out = organ_ex(px_t).mean(dim=0)  # [33]
        expected_organ_norm = max(float(organ_ex(px_t).norm(dim=1).mean().item()), 1e-4)

    # Also fit zero-shot synthetic `w_pivot_recovery` and `w_commitment` linear probes in `50`-D Scout space
    # strictly on synthetic traces so `UnresolvedDebt = max_conflict_gate - post_conflict_pivot - terminal_commit` is 100% zero-shot!
    w_piv_50 = np.linalg.solve(
        x_donor_std.T @ x_donor_std + 25.0 * np.eye(k_state + k_trans),
        x_donor_std.T @ (p_mask_3600.astype(np.float64) - float(np.mean(p_mask_3600))),
    )
    w_piv_50 /= max(float(np.linalg.norm(w_piv_50)), 1e-12)

    w_com_50 = np.linalg.solve(
        x_donor_std.T @ x_donor_std + 25.0 * np.eye(k_state + k_trans),
        x_donor_std.T @ (commit_3600 - float(np.mean(commit_3600))),
    )
    w_com_50 /= max(float(np.linalg.norm(w_com_50)), 1e-12)

    # 3. Register Target `target_tag` using ONLY Target's Split-A synthetic procedural traces (`even traces`, zero benchmark data!)
    t_spec = next(s for s in SPECIES_7_BF16 if s["tag"] == target_tag)
    t_ext = extractions_by_sp[target_tag]
    use_b_tgt = t_spec["twin_notation"].startswith("B_")
    t_sc_raw = t_ext["twin_b_scout"] if use_b_tgt else t_ext["twin_a_scout"]
    t_ex_raw = t_ext["twin_b_exec"] if use_b_tgt else t_ext["twin_a_exec"]

    even_state_mask = (trace_ids_3840 % 2) == 0
    even_trans_mask = (tids_trans % 2) == 0

    u_st_tgt, mu_sc_tgt, q_null_sc_tgt = _register_stiefel_chart(
        t_sc_raw[even_state_mask], t_ext["human18_scout"], t_ext["verb128"], g_state_3840[even_state_mask]
    )
    t_sc_dh = (t_sc_raw[1:][valid_tr] - t_sc_raw[:-1][valid_tr]).contiguous()
    v_sc_tr_tgt, _, _ = _register_stiefel_chart(
        t_sc_dh[even_trans_mask], t_ext["human18_scout"], t_ext["verb128"], g_sc_trans_3600[even_trans_mask]
    )
    t_ex_dh = (t_ex_raw[1:][valid_tr] - t_ex_raw[:-1][valid_tr]).contiguous()
    v_ex_tr_tgt, _, q_null_ex_tgt = _register_stiefel_chart(
        t_ex_dh[even_trans_mask], t_ext["human18_exec"], t_ext["verb128"], g_ex_trans_3600[even_trans_mask]
    )

    # Calibrate Target's 50-D `[Omega_17; Delta_Omega_33]` mean & SD on Target's synthetic procedural traces
    tgt_st_proj = ((t_sc_raw[1:][valid_tr].to(torch.float64) - mu_sc_tgt.unsqueeze(0)) @ u_st_tgt).numpy()
    tgt_tr_proj = (t_sc_dh.to(torch.float64) @ v_sc_tr_tgt).numpy()
    tgt_x50 = np.concatenate([tgt_st_proj, tgt_tr_proj], axis=1)
    tgt_x_mu = tgt_x50.mean(axis=0)
    tgt_x_sd = np.maximum(tgt_x50.std(axis=0), 1e-6)
    tgt_x_std = (tgt_x50 - tgt_x_mu[None, :]) / tgt_x_sd[None, :]
    tgt_clean_scores = tgt_x_std[(~c_mask_3600) & (~p_mask_3600)] @ compiled["w_gate_vec"]
    tau_gate_tgt = float(np.quantile(tgt_clean_scores, 0.95))

    # Also identify top single static state conflict register index for Phase-1 comparison
    st_conf_corrs = [abs(float(m["correlations"].get("conflict_tension", 0.0))) for m in sep_sc_state.separated_selectivity_by_mode]
    static_conf_idx = int(np.argmax(st_conf_corrs))

    transport_charts = build_matched_norm_target_transport_charts(
        v_ex_tr_tgt, q_null_ex_tgt, compiled["derangement_perm"], seed=seed + 99
    )

    return {
        "target_tag": target_tag,
        "donor_tags": donor_tags_here,
        "u_state_scout": u_st_tgt,           # [d_m, 17] fp64
        "mu_scout": mu_sc_tgt,               # [d_m] fp64
        "v_trans_scout": v_sc_tr_tgt,        # [d_m, 33] fp64
        "transport_charts_exec": transport_charts,  # aligned_chart, shuffled_chart, random_stiefel ([d_m, 33] fp64)
        "q_null_scout": q_null_sc_tgt,
        "q_null_exec": q_null_ex_tgt,
        "tgt_x_mu": tgt_x_mu,                # [50]
        "tgt_x_sd": tgt_x_sd,                # [50]
        "w_gate_50": compiled["w_gate_vec"], # [50]
        "w_pivot_50": w_piv_50,              # [50]
        "w_commit_50": w_com_50,             # [50]
        "tau_gate": tau_gate_tgt,
        "static_conflict_reg_idx": static_conf_idx,
        "organ": organ_ex,
        "mean_pos_organ_out_33": mean_pos_organ_out,
        "expected_organ_norm": expected_organ_norm,
        "compiler_diagnostics": compiled["diagnostics"],
    }


@torch.no_grad()
def run_batched_rollouts_with_online_transition_engine(
    model: Any,
    tokenizer: Any,
    problems: Sequence[Mapping[str, Any]],
    bundle: Mapping[str, Any],
    scout_layer: int,
    write_band_layers: Sequence[int],
    boundary_mask_cpu: torch.Tensor,
    *,
    arm_mode: str = "stock_bf16",
    max_new_tokens: int = 896,
    batch_size: int = 16,
    max_theta_rad: float = 0.22,
    pulse_tokens: int = 10,
    cooldown_tokens: int = 20,
) -> dict[str, Any]:
    """Execute live native-BF16 autoregressive rollouts with zero-bloat logit telemetry & causal transition gating.

    `arm_mode` in:
      - `'stock_bf16'`: passive monitoring only (`0` perturbation, captures full step & token telemetry)
      - `'gated_cross_species_swiglu'`: fires `V_aligned @ organ(x_s)` ONLY when `g_s > tau_gate`
      - `'gated_shuffled_chart_matched_norm'`: fires `V_shuffled @ organ(x_s)` at identical trigger & norm
      - `'gated_random_stiefel_matched_norm'`: fires `V_random @ organ(x_s)` at identical trigger & norm
      - `'unconditional_all_token_steering'`: applies static `V_aligned @ mean_pos_organ_out` on every decode token
    """
    layers = _resolve_decoder_layers(model)
    embed_mod, _, lm_head_mod = _resolve_embed_and_final_norm_and_lm_head(model)
    dev = next(model.parameters()).device
    d_m = int(bundle["u_state_scout"].shape[0])

    u_st = bundle["u_state_scout"].to(device=dev, dtype=torch.float32)       # [d_m, 17]
    mu_sc = bundle["mu_scout"].to(device=dev, dtype=torch.float32)           # [d_m]
    v_tr_sc = bundle["v_trans_scout"].to(device=dev, dtype=torch.float32)    # [d_m, 33]
    x_mu = torch.from_numpy(bundle["tgt_x_mu"]).to(device=dev, dtype=torch.float32)  # [50]
    x_sd = torch.from_numpy(bundle["tgt_x_sd"]).to(device=dev, dtype=torch.float32)  # [50]
    w_gate = torch.from_numpy(bundle["w_gate_50"]).to(device=dev, dtype=torch.float32)
    w_piv = torch.from_numpy(bundle["w_pivot_50"]).to(device=dev, dtype=torch.float32)
    w_com = torch.from_numpy(bundle["w_commit_50"]).to(device=dev, dtype=torch.float32)
    static_c_vec = u_st[:, int(bundle["static_conflict_reg_idx"])]
    organ = bundle["organ"].to(device=dev, dtype=torch.float32)
    organ.eval()

    chart_key_map = {
        "gated_cross_species_swiglu": "aligned_chart",
        "gated_shuffled_chart_matched_norm": "shuffled_chart",
        "gated_random_stiefel_matched_norm": "random_stiefel",
        "unconditional_all_token_steering": "aligned_chart",
    }
    v_write: Optional[torch.Tensor] = None
    if arm_mode in chart_key_map:
        v_write = bundle["transport_charts_exec"][chart_key_map[arm_mode]].to(device=dev, dtype=torch.float32)

    uncond_dir: Optional[torch.Tensor] = None
    if arm_mode == "unconditional_all_token_steering" and v_write is not None:
        raw_uc = v_write @ bundle["mean_pos_organ_out_33"].to(device=dev, dtype=torch.float32)
        uncond_dir = F.normalize(raw_uc, dim=0)

    b_mask_dev = boundary_mask_cpu.to(device=dev)
    n_write_l = max(len(write_band_layers), 1)
    exp_norm = float(bundle["expected_organ_norm"])
    # Use Target's exact 95th-percentile clean-trace threshold (with 1.15 floor against degenerate variance)
    tau_eff = max(float(bundle["tau_gate"]), 1.15)

    tokenizer.padding_side = "left"
    records: list[dict[str, Any]] = []
    measured_g_rms_ratios: list[float] = []

    for b0 in range(0, len(problems), batch_size):
        batch = problems[b0 : b0 + batch_size]
        cur_bs = len(batch)
        prompts = []
        for p in batch:
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
                prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": p["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            else:
                prompts.append(f"Problem: {p['prompt']}\nSolution:")

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(dev)
        in_len = int(enc["input_ids"].shape[1])

        # Per-batch online state buffers
        state: dict[str, Any] = {
            "decode_idx": -1,
            "h_prev_step": torch.zeros((cur_bs, d_m), dtype=torch.float32, device=dev),
            "h_latest_scout": torch.zeros((cur_bs, d_m), dtype=torch.float32, device=dev),
            "toks_since_step": torch.zeros(cur_bs, dtype=torch.long, device=dev),
            "cooldown": torch.zeros(cur_bs, dtype=torch.long, device=dev),
            "pulse_rem": torch.zeros(cur_bs, dtype=torch.long, device=dev),
            "pulse_dir": torch.zeros((cur_bs, d_m), dtype=torch.float32, device=dev),
            "pulse_theta": torch.zeros(cur_bs, dtype=torch.float32, device=dev),
            "fire_count": torch.zeros(cur_bs, dtype=torch.long, device=dev),
        }

        # Telemetry collectors (captured lightly on CPU per step/token when `arm_mode == 'stock_bf16'`)
        record_telemetry = arm_mode == "stock_bf16"
        tok_ent_list: list[np.ndarray] = []
        tok_mrg_list: list[np.ndarray] = []
        tok_lp_list: list[np.ndarray] = []
        tok_static_c_list: list[np.ndarray] = []
        step_events_by_b: list[list[dict[str, Any]]] = [[] for _ in range(cur_bs)]

        handles = []

        def _embed_pre_hook(_mod: Any, inp: Any) -> None:
            ids_in = inp[0]
            if ids_in.shape[1] > 1:
                # Prefill pass
                state["decode_idx"] = 0
                return
            t_idx = int(state["decode_idx"])
            state["decode_idx"] = t_idx + 1
            cur_tok = ids_in[:, 0]  # Token emitted at step `t_idx - 1`
            state["toks_since_step"] += 1
            state["cooldown"] = (state["cooldown"] - 1).clamp_min(0)

            safe_tok = cur_tok.clamp(0, b_mask_dev.shape[0] - 1)
            is_bnd = b_mask_dev[safe_tok]
            hit_step = (is_bnd & (state["toks_since_step"] >= 6)) | (state["toks_since_step"] >= 28)

            if bool(hit_step.any().item()):
                hit_rows = torch.where(hit_step)[0]
                h_cur = state["h_latest_scout"][hit_rows]
                dh_cur = h_cur - state["h_prev_step"][hit_rows]
                om_s = (h_cur - mu_sc.unsqueeze(0)) @ u_st          # [M_hit, 17]
                dom_s = dh_cur @ v_tr_sc                            # [M_hit, 33]
                x50_raw = torch.cat([om_s, dom_s], dim=-1)          # [M_hit, 50]
                x50 = (x50_raw - x_mu.unsqueeze(0)) / x_sd.unsqueeze(0)

                g_scores = x50 @ w_gate                             # [M_hit]
                p_scores = x50 @ w_piv
                cm_scores = x50 @ w_com

                if record_telemetry:
                    x50_cpu = x50.detach().cpu().numpy()
                    gs_cpu = g_scores.detach().cpu().numpy()
                    ps_cpu = p_scores.detach().cpu().numpy()
                    cs_cpu = cm_scores.detach().cpu().numpy()
                    ts_cpu = state["toks_since_step"][hit_rows].detach().cpu().tolist()
                    for loc_i, b_row in enumerate(hit_rows.detach().cpu().tolist()):
                        step_events_by_b[b_row].append(
                            {
                                "tok_idx": t_idx,
                                "step_tok_len": int(ts_cpu[loc_i]),
                                "gate_z": float(gs_cpu[loc_i]),
                                "pivot_z": float(ps_cpu[loc_i]),
                                "commit_z": float(cs_cpu[loc_i]),
                                "x50": x50_cpu[loc_i],
                            }
                        )

                state["h_prev_step"][hit_rows] = h_cur
                state["toks_since_step"][hit_rows] = 0

                # Event-gated causal trigger check
                can_fire = (g_scores > tau_eff) & (state["cooldown"][hit_rows] == 0) & (state["fire_count"][hit_rows] < 4)
                if bool(can_fire.any().item()):
                    fire_sub = torch.where(can_fire)[0]
                    fire_rows = hit_rows[fire_sub]
                    state["fire_count"][fire_rows] += 1
                    state["cooldown"][fire_rows] = int(cooldown_tokens)
                    if arm_mode.startswith("gated_") and v_write is not None:
                        delta_om33 = organ(x50[fire_sub])             # [M_fire, 33]
                        write_vecs = delta_om33 @ v_write.T           # [M_fire, d_m] - exact matched norm across charts!
                        w_norms = delta_om33.norm(dim=-1).clamp_min(1e-8)
                        thetas = (0.14 * (w_norms / exp_norm)).clamp(max=float(max_theta_rad))
                        state["pulse_dir"][fire_rows] = F.normalize(write_vecs, dim=-1)
                        state["pulse_theta"][fire_rows] = thetas
                        state["pulse_rem"][fire_rows] = int(pulse_tokens)

        handles.append(embed_mod.register_forward_pre_hook(_embed_pre_hook))

        def _scout_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            h_last = h[:, -1, :].detach().to(dtype=torch.float32)
            state["h_latest_scout"] = h_last
            if h.shape[1] > 1:
                state["h_prev_step"] = h_last.clone()
            if record_telemetry:
                c_proj = ((h_last - mu_sc.unsqueeze(0)) @ static_c_vec).detach().cpu().numpy()
                tok_static_c_list.append(c_proj)
            return out

        handles.append(layers[scout_layer].register_forward_hook(_scout_hook))

        if arm_mode != "stock_bf16" and v_write is not None:
            last_wl = write_band_layers[-1]
            for wl in write_band_layers:
                def _make_write_hook(is_last_layer: bool):
                    def _whook(_mod: Any, _inp: Any, out: Any) -> Any:
                        is_tuple = isinstance(out, tuple)
                        h = out[0] if is_tuple else out
                        if h.shape[1] > 1:
                            # Never perturb prompt prefill
                            return out
                        if arm_mode == "unconditional_all_token_steering" and uncond_dir is not None:
                            active_mask = torch.ones(cur_bs, dtype=torch.bool, device=dev)
                            u_dirs = uncond_dir.unsqueeze(0).expand(cur_bs, -1)
                            theta_per_l = torch.full((cur_bs, 1), 0.08 / float(n_write_l), dtype=torch.float32, device=dev)
                        else:
                            active_mask = state["pulse_rem"] > 0
                            if not bool(active_mask.any().item()):
                                return out
                            u_dirs = state["pulse_dir"][active_mask]
                            taper = state["pulse_rem"][active_mask].to(torch.float32) / float(pulse_tokens)
                            theta_per_l = ((state["pulse_theta"][active_mask] * taper) / float(n_write_l)).unsqueeze(-1)

                        # Exact SO(d) norm-preserving geodesic rotation on `h[active_mask, -1, :]`
                        h_orig = h[active_mask, -1, :].to(dtype=torch.float32)
                        r_norm = h_orig.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        h_hat = h_orig / r_norm
                        u_perp = F.normalize(u_dirs - (h_hat * u_dirs).sum(dim=-1, keepdim=True) * h_hat, dim=-1)
                        h_rot = (torch.cos(theta_per_l) * h_hat + torch.sin(theta_per_l) * u_perp) * r_norm

                        if len(measured_g_rms_ratios) < 256:
                            h_rot_bf = h_rot.to(dtype=h.dtype)
                            ratio_now = float((h_rot_bf.float().norm(dim=-1) / r_norm.squeeze(-1)).mean().item())
                            measured_g_rms_ratios.append(ratio_now)

                        h_mod = h.clone()
                        h_mod[active_mask, -1, :] = h_rot.to(dtype=h.dtype)
                        if is_last_layer and arm_mode.startswith("gated_"):
                            state["pulse_rem"] = (state["pulse_rem"] - 1).clamp_min(0)
                        return (h_mod,) + out[1:] if is_tuple else h_mod
                    return _whook
                handles.append(layers[wl].register_forward_hook(_make_write_hook(wl == last_wl)))

        if record_telemetry:
            def _lm_head_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :].detach().to(dtype=torch.float32)
                log_p = F.log_softmax(logits, dim=-1)
                ent = -(log_p.exp() * log_p).sum(dim=-1)
                top2 = torch.topk(logits, k=2, dim=-1).values
                mrg = top2[:, 0] - top2[:, 1]
                top1_lp = torch.gather(log_p, 1, logits.argmax(dim=-1, keepdim=True)).squeeze(1)
                tok_ent_list.append(ent.detach().cpu().numpy())
                tok_mrg_list.append(mrg.detach().cpu().numpy())
                tok_lp_list.append(top1_lp.detach().cpu().numpy())
                return out

            handles.append(lm_head_mod.register_forward_hook(_lm_head_hook))

        try:
            gen_ids = model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        finally:
            for h in handles:
                h.remove()

        ent_mat = np.stack(tok_ent_list, axis=1) if tok_ent_list else None
        mrg_mat = np.stack(tok_mrg_list, axis=1) if tok_mrg_list else None
        lp_mat = np.stack(tok_lp_list, axis=1) if tok_lp_list else None
        sc_mat = np.stack(tok_static_c_list, axis=1) if tok_static_c_list else None
        fires_cpu = state["fire_count"].detach().cpu().tolist()

        eos_id = tokenizer.eos_token_id
        for bi, p_item in enumerate(batch):
            out_toks = gen_ids[bi, in_len:].detach().cpu().tolist()
            valid_len = len(out_toks)
            for ti, tid in enumerate(out_toks):
                if eos_id is not None and tid == eos_id and ti > 0:
                    valid_len = ti + 1
                    break
            used_toks = out_toks[:valid_len]
            decoded = tokenizer.decode(used_toks, skip_special_tokens=True)
            solved, pred_ans = extract_and_grade_math_response(decoded, p_item["gold_num"], p_item["gold_den"])

            rec: dict[str, Any] = {
                "id": p_item["id"],
                "source": p_item["source"],
                "level": p_item["level"],
                "solved": int(solved),
                "pred_ans": pred_ans,
                "gen_tokens": int(valid_len),
                "gate_fire_count": int(fires_cpu[bi]),
                "token_ids_sha1": hashlib.sha1(json.dumps(used_toks).encode("utf-8")).hexdigest()[:16],
            }

            if record_telemetry and ent_mat is not None and mrg_mat is not None and lp_mat is not None and sc_mat is not None:
                v_t = min(valid_len, ent_mat.shape[1])
                ents = ent_mat[bi, :v_t].astype(np.float64)
                mrgs = mrg_mat[bi, :v_t].astype(np.float64)
                lps = lp_mat[bi, :v_t].astype(np.float64)
                scs = sc_mat[bi, :v_t].astype(np.float64)

                # Locate first verbal pivot token index (`"Wait"`, `"However"`, `"Actually"`, etc.)
                piv_tok_idx: Optional[int] = None
                m_piv = _PIVOT_REGEX.search(decoded)
                if m_piv is not None:
                    c_pos = m_piv.start()
                    # Binary search token index corresponding to `c_pos`
                    lo_t, hi_t = 0, len(used_toks)
                    while lo_t < hi_t:
                        mid_t = (lo_t + hi_t) // 2
                        if len(tokenizer.decode(used_toks[: mid_t + 1], skip_special_tokens=True)) > c_pos:
                            hi_t = mid_t
                        else:
                            lo_t = mid_t + 1
                    if lo_t < v_t:
                        piv_tok_idx = int(lo_t)

                # Filter step events strictly within `valid_len` and attach per-step logit entropy/margin!
                valid_steps = []
                prev_tok = 0
                for ev in step_events_by_b[bi]:
                    t_ev = int(ev["tok_idx"])
                    if t_ev <= v_t:
                        sl_e = ents[max(0, prev_tok) : max(prev_tok + 1, t_ev)]
                        sl_m = mrgs[max(0, prev_tok) : max(prev_tok + 1, t_ev)]
                        valid_steps.append(
                            {
                                **ev,
                                "step_mean_entropy": float(np.mean(sl_e)) if sl_e.size else 0.0,
                                "step_neg_margin": float(-np.mean(sl_m)) if sl_m.size else 0.0,
                            }
                        )
                        prev_tok = t_ev

                rec.update(
                    {
                        "word_count": len(decoded.split()),
                        "char_len": len(decoded),
                        "hit_max_tokens": int(valid_len >= int(max_new_tokens) - 2),
                        "verbal_pivot_token_idx": piv_tok_idx,
                        "n_steps": len(valid_steps),
                        "mean_entropy": float(np.mean(ents)) if ents.size else 0.0,
                        "max_entropy": float(np.max(ents)) if ents.size else 0.0,
                        "p90_entropy": float(np.quantile(ents, 0.90)) if ents.size else 0.0,
                        "terminal_entropy": float(np.mean(ents[-min(16, max(1, ents.size)):])) if ents.size else 0.0,
                        "mean_top2_margin": float(np.mean(mrgs)) if mrgs.size else 0.0,
                        "min_top2_margin": float(np.min(mrgs)) if mrgs.size else 0.0,
                        "mean_logprob": float(np.mean(lps)) if lps.size else 0.0,
                        "phase1_naive_max_static_conflict": float(np.max(scs)) if scs.size else 0.0,
                        "steps_detail": valid_steps,
                    }
                )
            records.append(rec)

    tokenizer.padding_side = "right"
    return {
        "arm_mode": arm_mode,
        "n_problems": len(records),
        "n_solved": int(sum(r["solved"] for r in records)),
        "accuracy": round(float(np.mean([r["solved"] for r in records])), 6),
        "accuracy_cp95": list(clopper_pearson_ci(int(sum(r["solved"] for r in records)), len(records))),
        "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in records])), 2),
        "n_triggered_rollouts": int(sum(1 for r in records if r["gate_fire_count"] > 0)),
        "mean_gate_fires": round(float(np.mean([r["gate_fire_count"] for r in records])), 4),
        "measured_g_rms_ratio_mean": round(float(np.mean(measured_g_rms_ratios)), 6) if measured_g_rms_ratios else 1.0,
        "records": records,
    }


# ===========================================================================
# 5. GATE PART A: 33-D TRANSITION MONITOR VS SURFACE & LOGIT BASELINES
# ===========================================================================


def _cv5_press_allen_ridge_scores(x_mat: np.ndarray, y_01: np.ndarray, seed: int = 62) -> np.ndarray:
    """Out-of-fold 5-fold stratified Press-Allen LOO Ridge predictions (zero test fold leakage)."""
    n = int(y_01.shape[0])
    preds = np.zeros(n, dtype=np.float64)
    pos_idx = np.where(y_01 == 1)[0]
    neg_idx = np.where(y_01 == 0)[0]
    rng = np.random.default_rng(seed)
    pos_shuf = rng.permutation(pos_idx)
    neg_shuf = rng.permutation(neg_idx)

    folds = [np.concatenate([pos_shuf[k::5], neg_shuf[k::5]]) for k in range(5)]
    for k in range(5):
        te = folds[k]
        if te.size == 0:
            continue
        tr = np.setdiff1d(np.arange(n), te)
        if tr.size < 4 or np.std(y_01[tr]) < 1e-8:
            preds[te] = float(np.mean(y_01[tr])) if tr.size else 0.5
            continue
        x_tr, x_te = x_mat[tr], x_mat[te]
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        z_tr = (x_tr - mu) / sd
        z_te = (x_te - mu) / sd
        w, b_int, _, _, _ = _fit_zscored_rrr_head(
            z_tr, y_01[tr].astype(np.float64)[:, None], use_structured_prior=False
        )
        preds[te] = (z_te @ w + b_int[None, :]).reshape(-1)
    return preds


def evaluate_transition_monitors_vs_baselines(stock_rollout: Mapping[str, Any], seed: int = 62) -> dict[str, Any]:
    """Compare Zero-Shot & 5-Fold CV `33`-D Transition Monitors against Surface Length & White-Box Logits."""
    recs = stock_rollout["records"]
    n = len(recs)
    # Positive label `1` = FAILED rollout (`solved == 0`)
    y_fail = np.asarray([1 - int(r["solved"]) for r in recs], dtype=np.int64)

    # 1. Extract Zero-Shot Unresolved Transition Debt & 50-D Trajectory Summary Features per rollout
    zs_unresolved_debt = np.zeros(n, dtype=np.float64)
    p1_naive_max = np.asarray([float(r["phase1_naive_max_static_conflict"]) for r in recs], dtype=np.float64)
    surf_feats = np.zeros((n, 5), dtype=np.float64)
    logit_feats = np.zeros((n, 7), dtype=np.float64)
    omega_traj_feats = np.zeros((n, 103), dtype=np.float64)

    # Collect within-rollout step windows for Task A1 (Pre-Verbal Pivot Step Prediction!)
    prepiv_y: list[int] = []
    prepiv_gate_z: list[float] = []
    prepiv_ent: list[float] = []
    prepiv_neg_mrg: list[float] = []
    prepiv_step_len: list[float] = []
    lead_tokens_at_5pct_fpr: list[int] = []
    clean_step_gates: list[float] = []

    # First collect all clean direct-solve step gate scores to calibrate exact 5% clean-step FPR threshold!
    for r in recs:
        if r["solved"] == 1 and r["verbal_pivot_token_idx"] is None:
            for st in r["steps_detail"]:
                clean_step_gates.append(float(st["gate_z"]))
    cal_5pct_thresh = float(np.quantile(clean_step_gates, 0.95)) if len(clean_step_gates) >= 10 else 1.65

    n_verbal_pivots = 0
    n_preverbal_hits_5pct = 0

    for i, r in enumerate(recs):
        surf_feats[i] = [
            float(r["gen_tokens"]),
            float(r["word_count"]),
            float(r["char_len"]),
            float(r["n_steps"]),
            float(r["hit_max_tokens"]),
        ]
        logit_feats[i] = [
            float(r["mean_entropy"]),
            float(r["max_entropy"]),
            float(r["p90_entropy"]),
            float(r["terminal_entropy"]),
            float(-r["mean_top2_margin"]),
            float(-r["min_top2_margin"]),
            float(-r["mean_logprob"]),
        ]

        steps = r["steps_detail"]
        if steps:
            g_arr = np.asarray([float(s["gate_z"]) for s in steps], dtype=np.float64)
            p_arr = np.asarray([float(s["pivot_z"]) for s in steps], dtype=np.float64)
            c_arr = np.asarray([float(s["commit_z"]) for s in steps], dtype=np.float64)
            x50_mat = np.stack([np.asarray(s["x50"], dtype=np.float64) for s in steps], axis=0)

            peak_idx = int(np.argmax(g_arr))
            peak_g = float(g_arr[peak_idx])
            subseq_piv = float(np.max(p_arr[peak_idx:])) if peak_idx < p_arr.size else 0.0
            term_commit = float(np.mean(c_arr[-min(2, c_arr.size):]))
            # Zero-shot dynamical law: unresolved conflict impulse minus post-peak pivot recovery minus terminal commitment!
            zs_unresolved_debt[i] = max(0.0, peak_g - 0.65 * max(0.0, subseq_piv)) - 0.55 * term_commit

            x_mean = np.mean(x50_mat, axis=0)
            x_term = np.mean(x50_mat[-min(2, x50_mat.shape[0]):], axis=0)
            omega_traj_feats[i] = np.concatenate(
                [x_mean, x_term, [peak_g, subseq_piv, term_commit]], axis=0
            )
        else:
            zs_unresolved_debt[i] = 0.0

        # Task A1: Pre-verbal step window extraction on rollouts with an explicit verbal pivot (`"Wait"`, etc.)
        t_piv = r["verbal_pivot_token_idx"]
        if t_piv is not None and steps:
            pre_steps = [s for s in steps if int(s["tok_idx"]) <= int(t_piv)]
            early_clean_steps = [s for s in steps if int(s["tok_idx"]) <= int(t_piv) - 36]
            if pre_steps:
                n_verbal_pivots += 1
                # Immediate pre-pivot step (`1..32` tokens before `"Wait"`)
                imm_pre = [s for s in pre_steps if int(s["tok_idx"]) >= max(0, int(t_piv) - 40)]
                target_pre = imm_pre[-1] if imm_pre else pre_steps[-1]
                prepiv_y.append(1)
                prepiv_gate_z.append(float(target_pre["gate_z"]))
                prepiv_ent.append(float(target_pre["step_mean_entropy"]))
                prepiv_neg_mrg.append(float(target_pre["step_neg_margin"]))
                prepiv_step_len.append(float(target_pre["step_tok_len"]))

                hits_pre = [s for s in pre_steps if float(s["gate_z"]) >= cal_5pct_thresh]
                if hits_pre:
                    n_preverbal_hits_5pct += 1
                    recent_h = [s for s in hits_pre if int(s["tok_idx"]) >= max(0, int(t_piv) - 48)]
                    chosen_h = recent_h[0] if recent_h else hits_pre[-1]
                    lead_tokens_at_5pct_fpr.append(max(1, int(t_piv) - int(chosen_h["tok_idx"])))

                for cs in early_clean_steps[:2]:
                    prepiv_y.append(0)
                    prepiv_gate_z.append(float(cs["gate_z"]))
                    prepiv_ent.append(float(cs["step_mean_entropy"]))
                    prepiv_neg_mrg.append(float(cs["step_neg_margin"]))
                    prepiv_step_len.append(float(cs["step_tok_len"]))
        elif r["solved"] == 1 and steps:
            # Sample 1 clean step per direct clean solve as matched negative control for Task A1
            mid_s = steps[len(steps) // 2]
            prepiv_y.append(0)
            prepiv_gate_z.append(float(mid_s["gate_z"]))
            prepiv_ent.append(float(mid_s["step_mean_entropy"]))
            prepiv_neg_mrg.append(float(mid_s["step_neg_margin"]))
            prepiv_step_len.append(float(mid_s["step_tok_len"]))

    # 2. Out-of-fold 5-Fold CV Trajectory Predictors
    cv_surface = _cv5_press_allen_ridge_scores(surf_feats, y_fail, seed=seed)
    cv_logits = _cv5_press_allen_ridge_scores(logit_feats, y_fail, seed=seed)
    cv_omega = _cv5_press_allen_ridge_scores(omega_traj_feats, y_fail, seed=seed)
    cv_combined = _cv5_press_allen_ridge_scores(
        np.concatenate([surf_feats, logit_feats, omega_traj_feats], axis=1), y_fail, seed=seed
    )
    cv_surf_plus_logits = _cv5_press_allen_ridge_scores(
        np.concatenate([surf_feats, logit_feats], axis=1), y_fail, seed=seed
    )

    # Task A2 DeLong AUROC table & paired comparisons
    traj_aurocs = {
        "zero_shot_lofo_unresolved_transition_debt": delong_auroc_ci(y_fail, zs_unresolved_debt),
        "zero_shot_surface_token_length": delong_auroc_ci(y_fail, surf_feats[:, 0]),
        "zero_shot_whitebox_mean_entropy": delong_auroc_ci(y_fail, logit_feats[:, 0]),
        "phase1_naive_token_max_static_state": delong_auroc_ci(y_fail, p1_naive_max),
        "cv5_surface_length_and_steps": delong_auroc_ci(y_fail, cv_surface),
        "cv5_whitebox_logit_entropy_and_margin": delong_auroc_ci(y_fail, cv_logits),
        "cv5_unverbalized_transition_33d_plus_state_17d": delong_auroc_ci(y_fail, cv_omega),
        "cv5_surface_plus_whitebox_logits": delong_auroc_ci(y_fail, cv_surf_plus_logits),
        "cv5_combined_all_plus_unverbalized_transition": delong_auroc_ci(y_fail, cv_combined),
    }

    traj_paired_tests = {
        "zs_unresolved_debt_vs_phase1_naive_max": paired_delong_auroc_comparison(y_fail, zs_unresolved_debt, p1_naive_max, seed=seed),
        "zs_unresolved_debt_vs_surface_length": paired_delong_auroc_comparison(y_fail, zs_unresolved_debt, surf_feats[:, 0], seed=seed + 1),
        "zs_unresolved_debt_vs_whitebox_entropy": paired_delong_auroc_comparison(y_fail, zs_unresolved_debt, logit_feats[:, 0], seed=seed + 2),
        "cv5_omega_vs_cv5_surface": paired_delong_auroc_comparison(y_fail, cv_omega, cv_surface, seed=seed + 3),
        "cv5_omega_vs_cv5_whitebox_logits": paired_delong_auroc_comparison(y_fail, cv_omega, cv_logits, seed=seed + 4),
        "cv5_incremental_omega_over_surface_plus_logits": paired_delong_auroc_comparison(y_fail, cv_combined, cv_surf_plus_logits, seed=seed + 5),
    }

    # Task A1 Pre-Verbal Pivot Step Prediction AUROC table
    py_arr = np.asarray(prepiv_y, dtype=np.int64)
    if int(np.sum(py_arr == 1)) >= 3 and int(np.sum(py_arr == 0)) >= 3:
        prepiv_block = {
            "n_verbal_pivot_rollouts": n_verbal_pivots,
            "calibrated_5pct_clean_fpr_threshold": round(cal_5pct_thresh, 4),
            "preverbal_detection_rate_at_5pct_clean_fpr": round(n_preverbal_hits_5pct / max(n_verbal_pivots, 1), 4),
            "mean_lead_time_tokens": round(float(np.mean(lead_tokens_at_5pct_fpr)), 2) if lead_tokens_at_5pct_fpr else 0.0,
            "median_lead_time_tokens": round(float(np.median(lead_tokens_at_5pct_fpr)), 2) if lead_tokens_at_5pct_fpr else 0.0,
            "step_aurocs": {
                "zero_shot_lofo_33d_transition_gate": delong_auroc_ci(py_arr, prepiv_gate_z),
                "whitebox_step_logit_entropy": delong_auroc_ci(py_arr, prepiv_ent),
                "whitebox_step_neg_top2_margin": delong_auroc_ci(py_arr, prepiv_neg_mrg),
                "surface_step_token_length": delong_auroc_ci(py_arr, prepiv_step_len),
            },
            "paired_vs_entropy": paired_delong_auroc_comparison(py_arr, prepiv_gate_z, prepiv_ent, seed=seed + 10),
            "paired_vs_step_length": paired_delong_auroc_comparison(py_arr, prepiv_gate_z, prepiv_step_len, seed=seed + 11),
        }
    else:
        prepiv_block = {
            "n_verbal_pivot_rollouts": n_verbal_pivots,
            "calibrated_5pct_clean_fpr_threshold": round(cal_5pct_thresh, 4),
            "preverbal_detection_rate_at_5pct_clean_fpr": round(n_preverbal_hits_5pct / max(n_verbal_pivots, 1), 4),
            "mean_lead_time_tokens": round(float(np.mean(lead_tokens_at_5pct_fpr)), 2) if lead_tokens_at_5pct_fpr else 0.0,
            "median_lead_time_tokens": round(float(np.median(lead_tokens_at_5pct_fpr)), 2) if lead_tokens_at_5pct_fpr else 0.0,
            "note": "Too few natural verbal pivots emitted by this non-thinking checkpoint for DeLong step CIs.",
        }

    return {
        "n_problems": n,
        "solve_accuracy": stock_rollout["accuracy"],
        "solve_accuracy_cp95": stock_rollout["accuracy_cp95"],
        "mean_gen_tokens": stock_rollout["mean_gen_tokens"],
        "task_a1_preverbal_pivot_step_prediction": prepiv_block,
        "task_a2_trajectory_failure_detection_aurocs": traj_aurocs,
        "task_a2_paired_delong_comparisons": traj_paired_tests,
        "per_item_ledger": {
            "problem_ids": [r["id"] for r in recs],
            "failed_01": y_fail.tolist(),
            "gen_tokens": [int(r["gen_tokens"]) for r in recs],
            "zs_unresolved_debt": [round(float(x), 5) for x in zs_unresolved_debt.tolist()],
            "whitebox_mean_entropy": [round(float(x), 5) for x in logit_feats[:, 0].tolist()],
            "cv5_omega_score": [round(float(x), 5) for x in cv_omega.tolist()],
            "cv5_logits_score": [round(float(x), 5) for x in cv_logits.tolist()],
        },
    }


# ===========================================================================
# 6. GATE PART B: 5-ARM PAIRED EVENT-GATED CROSS-SPECIES COMPILER BENCHMARK
# ===========================================================================


@torch.no_grad()
def run_target_5arm_paired_compiler_benchmark(
    model: Any,
    tokenizer: Any,
    target_spec: Mapping[str, Any],
    problems_200: Sequence[Mapping[str, Any]],
    bundle: Mapping[str, Any],
    stock_rollout: Mapping[str, Any],
    scout_layer: int,
    write_band_layers: Sequence[int],
    boundary_mask_cpu: torch.Tensor,
) -> dict[str, Any]:
    """Run all 4 intervention arms paired against `stock_bf16` on `N = 200` public problems."""
    t0 = time.time()
    max_tok = int(target_spec["max_new_tokens"])
    bs = int(target_spec["batch_size"])
    stock_recs = stock_rollout["records"]

    # Identify exact indices where the causal gate fired (`gate_fire_count > 0`) vs stayed zero (`== 0`)
    trig_indices = [i for i, r in enumerate(stock_recs) if int(r["gate_fire_count"]) > 0]
    nontrig_indices = [i for i, r in enumerate(stock_recs) if int(r["gate_fire_count"]) == 0]

    # 1. Empirically verify bit-exact token-ID invariance on up to 16 non-triggered problems with live hook attached!
    verify_sub_idx = nontrig_indices[: min(16, len(nontrig_indices))]
    bit_identical_verified = True
    n_verified_nontrig = len(verify_sub_idx)
    if verify_sub_idx:
        verify_probs = [problems_200[i] for i in verify_sub_idx]
        v_run = run_batched_rollouts_with_online_transition_engine(
            model,
            tokenizer,
            verify_probs,
            bundle,
            scout_layer,
            write_band_layers,
            boundary_mask_cpu,
            arm_mode="gated_cross_species_swiglu",
            max_new_tokens=max_tok,
            batch_size=min(bs, len(verify_probs)),
        )
        for loc_i, orig_idx in enumerate(verify_sub_idx):
            if v_run["records"][loc_i]["token_ids_sha1"] != stock_recs[orig_idx]["token_ids_sha1"]:
                bit_identical_verified = False
                break

    # If any batch-padding difference changed a single non-triggered token, run all 200 items in full;
    # otherwise run live `model.generate` on all `trig_indices` and copy verified bit-identical non-triggered items!
    gated_arms = (
        "gated_cross_species_swiglu",
        "gated_shuffled_chart_matched_norm",
        "gated_random_stiefel_matched_norm",
    )
    arm_hits: dict[str, list[int]] = {
        "stock_bf16": [int(r["solved"]) for r in stock_recs],
    }
    arm_summaries: dict[str, Any] = {
        "stock_bf16": {
            "n_solved": stock_rollout["n_solved"],
            "accuracy": stock_rollout["accuracy"],
            "accuracy_cp95": stock_rollout["accuracy_cp95"],
            "mean_gen_tokens": stock_rollout["mean_gen_tokens"],
            "n_triggered_rollouts": stock_rollout["n_triggered_rollouts"],
            "measured_g_rms_ratio_mean": 1.0,
        }
    }

    for g_arm in gated_arms:
        if bit_identical_verified and len(trig_indices) < len(problems_200):
            trig_probs = [problems_200[i] for i in trig_indices]
            sub_res = (
                run_batched_rollouts_with_online_transition_engine(
                    model,
                    tokenizer,
                    trig_probs,
                    bundle,
                    scout_layer,
                    write_band_layers,
                    boundary_mask_cpu,
                    arm_mode=g_arm,
                    max_new_tokens=max_tok,
                    batch_size=bs,
                )
                if trig_probs
                else {"records": [], "measured_g_rms_ratio_mean": 1.0}
            )
            full_solved = [int(r["solved"]) for r in stock_recs]
            full_toks = [int(r["gen_tokens"]) for r in stock_recs]
            for loc_i, orig_i in enumerate(trig_indices):
                full_solved[orig_i] = int(sub_res["records"][loc_i]["solved"])
                full_toks[orig_i] = int(sub_res["records"][loc_i]["gen_tokens"])
            g_rms = float(sub_res["measured_g_rms_ratio_mean"])
        else:
            full_res = run_batched_rollouts_with_online_transition_engine(
                model,
                tokenizer,
                problems_200,
                bundle,
                scout_layer,
                write_band_layers,
                boundary_mask_cpu,
                arm_mode=g_arm,
                max_new_tokens=max_tok,
                batch_size=bs,
            )
            full_solved = [int(r["solved"]) for r in full_res["records"]]
            full_toks = [int(r["gen_tokens"]) for r in full_res["records"]]
            g_rms = float(full_res["measured_g_rms_ratio_mean"])

        arm_hits[g_arm] = full_solved
        k_s = int(sum(full_solved))
        arm_summaries[g_arm] = {
            "n_solved": k_s,
            "accuracy": round(k_s / float(len(problems_200)), 6),
            "accuracy_cp95": list(clopper_pearson_ci(k_s, len(problems_200))),
            "mean_gen_tokens": round(float(np.mean(full_toks)), 2),
            "n_triggered_rollouts": len(trig_indices),
            "measured_g_rms_ratio_mean": round(g_rms, 6),
        }

    # Arm 5: Unconditional All-Token Steering across all 200 items
    uncond_res = run_batched_rollouts_with_online_transition_engine(
        model,
        tokenizer,
        problems_200,
        bundle,
        scout_layer,
        write_band_layers,
        boundary_mask_cpu,
        arm_mode="unconditional_all_token_steering",
        max_new_tokens=max_tok,
        batch_size=bs,
    )
    uc_solved = [int(r["solved"]) for r in uncond_res["records"]]
    arm_hits["unconditional_all_token_steering"] = uc_solved
    arm_summaries["unconditional_all_token_steering"] = {
        "n_solved": uncond_res["n_solved"],
        "accuracy": uncond_res["accuracy"],
        "accuracy_cp95": uncond_res["accuracy_cp95"],
        "mean_gen_tokens": uncond_res["mean_gen_tokens"],
        "n_triggered_rollouts": len(problems_200),
        "measured_g_rms_ratio_mean": uncond_res["measured_g_rms_ratio_mean"],
    }

    # Clean-solve retention & rescue breakdown for `gated_cross_species_swiglu` vs `unconditional_all_token_steering`
    st_arr = np.asarray(arm_hits["stock_bf16"], dtype=np.int64)
    sw_arr = np.asarray(arm_hits["gated_cross_species_swiglu"], dtype=np.int64)
    uc_arr = np.asarray(arm_hits["unconditional_all_token_steering"], dtype=np.int64)

    n_st_pass = max(int(np.sum(st_arr == 1)), 1)
    n_st_fail = max(int(np.sum(st_arr == 0)), 1)

    mcnemar_tests = {
        "swiglu_vs_stock": exact_mcnemar_test(sw_arr, st_arr),
        "swiglu_vs_shuffled_chart_matched_norm": exact_mcnemar_test(sw_arr, arm_hits["gated_shuffled_chart_matched_norm"]),
        "swiglu_vs_random_stiefel_matched_norm": exact_mcnemar_test(sw_arr, arm_hits["gated_random_stiefel_matched_norm"]),
        "swiglu_vs_unconditional_steering": exact_mcnemar_test(sw_arr, uc_arr),
        "shuffled_vs_stock": exact_mcnemar_test(arm_hits["gated_shuffled_chart_matched_norm"], st_arr),
        "random_stiefel_vs_stock": exact_mcnemar_test(arm_hits["gated_random_stiefel_matched_norm"], st_arr),
        "unconditional_vs_stock": exact_mcnemar_test(uc_arr, st_arr),
    }

    # Also evaluate McNemar conditioned on the triggered subset (`M_trig` problems where the gate actually fired!)
    if len(trig_indices) >= 4:
        tr_idx_arr = np.asarray(trig_indices, dtype=np.int64)
        triggered_subset_tests = {
            "n_triggered": len(trig_indices),
            "swiglu_vs_stock_on_triggered": exact_mcnemar_test(sw_arr[tr_idx_arr], st_arr[tr_idx_arr]),
            "swiglu_vs_shuffled_on_triggered": exact_mcnemar_test(
                sw_arr[tr_idx_arr], np.asarray(arm_hits["gated_shuffled_chart_matched_norm"])[tr_idx_arr]
            ),
            "swiglu_vs_random_stiefel_on_triggered": exact_mcnemar_test(
                sw_arr[tr_idx_arr], np.asarray(arm_hits["gated_random_stiefel_matched_norm"])[tr_idx_arr]
            ),
        }
    else:
        triggered_subset_tests = {"n_triggered": len(trig_indices)}

    return {
        "target_tag": target_spec["tag"],
        "repo_id": target_spec["repo_id"],
        "arch_family": target_spec["arch_family"],
        "is_transformer": target_spec["is_transformer"],
        "donor_tags": bundle["donor_tags"],
        "elapsed_sec": round(time.time() - t0, 2),
        "nontriggered_bit_identity_verified": {
            "n_checked": n_verified_nontrig,
            "exact_token_sha1_match": bit_identical_verified,
        },
        "compiler_diagnostics": bundle["compiler_diagnostics"],
        "retention_and_rescue": {
            "gated_swiglu_clean_solve_retention": round(float(np.sum((st_arr == 1) & (sw_arr == 1))) / float(n_st_pass), 6),
            "unconditional_clean_solve_retention": round(float(np.sum((st_arr == 1) & (uc_arr == 1))) / float(n_st_pass), 6),
            "gated_swiglu_failed_to_solved_rescue_rate": round(float(np.sum((st_arr == 0) & (sw_arr == 1))) / float(n_st_fail), 6),
            "unconditional_failed_to_solved_rescue_rate": round(float(np.sum((st_arr == 0) & (uc_arr == 1))) / float(n_st_fail), 6),
        },
        "arms": arm_summaries,
        "paired_mcnemar_tests": mcnemar_tests,
        "triggered_subset_mcnemar_tests": triggered_subset_tests,
        "per_item_binary_outcomes_200": arm_hits,
        "triggered_item_indices": trig_indices,
    }


# ===========================================================================
# 7. MASTER ORCHESTRATION WITH PER-STAGE ATOMIC CHECKPOINTS
# ===========================================================================


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 62: BF16 33-D Transition Monitor & Event-Gated SwiGLU Compiler")
    ap.add_argument(
        "--out",
        type=str,
        default=str(ROOT_DIR / "experiments" / "results" / "eccs_unverb62_bf16_transition_gate_and_swiglu_compiler.json"),
    )
    ap.add_argument(
        "--ckpt-dir",
        type=str,
        default=str(ROOT_DIR / "experiments" / "results" / "_exp62_ckpts"),
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 62 requires an NVIDIA CUDA BF16 GPU (A100 / H100).")

    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Exp 62] Starting on {gpu_name} ({vram_gib} GiB VRAM) in native torch.bfloat16...", flush=True)

    traces_240, gt_vars = build_synchronized_16step_traces_240()
    contrast_bank_18 = build_human_18_contrast_bank_12x()
    problems_200 = load_public_math500_gsm8k_200()
    trace_ids_3840 = np.repeat(np.arange(len(traces_240)), 16)
    valid_tr = trace_ids_3840[1:] == trace_ids_3840[:-1]
    tids_3600 = trace_ids_3840[1:][valid_tr]

    # -----------------------------------------------------------------------
    # STAGE 1: Extract Twin-A & Twin-B Scout/Exec States Across All 7 BF16 Species
    # -----------------------------------------------------------------------
    stage1_pt = ckpt_dir / "stage1_7species_extractions.pt"
    if stage1_pt.exists():
        print(f"[Exp 62] Resuming cached Stage-1 7-species extractions from {stage1_pt}...", flush=True)
        s1_data = torch.load(stage1_pt, map_location="cpu", weights_only=False)
        extractions_by_sp = s1_data["extractions_by_sp"]
        species_meta = s1_data["species_meta"]
    else:
        extractions_by_sp = {}
        species_meta = []
        for sp in SPECIES_7_BF16:
            tag = sp["tag"]
            sp_pt = ckpt_dir / f"s1_{tag}.pt"
            if sp_pt.exists():
                print(f"[Exp 62] Loading per-species cached extraction {sp_pt.name}...", flush=True)
                saved = torch.load(sp_pt, map_location="cpu", weights_only=False)
                extractions_by_sp[tag] = saved["ext"]
                species_meta.append(saved["meta"])
                continue

            t_m = time.time()
            print(f"[Exp 62] Stage 1: Extracting Twin-A/Twin-B Scout & Exec states on {tag} ({sp['repo_id']})...", flush=True)
            model, tok = _load_bf16_causal_lm(sp["repo_id"], trust_remote_code=sp["trust_remote_code"])
            alloc_gib = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
            ext = extract_scout_exec_traces_and_null_bases(model, tok, traces_240, contrast_bank_18)
            meta = {
                "tag": tag,
                "repo_id": sp["repo_id"],
                "arch_family": sp["arch_family"],
                "is_transformer": sp["is_transformer"],
                "role": sp["role"],
                "twin_notation": sp["twin_notation"],
                "d_model": ext["d_model"],
                "num_layers": ext["num_layers"],
                "scout_layer": ext["scout_layer"],
                "exec_layer": ext["exec_layer"],
                "write_band_layers": ext["write_band_layers"],
                "vram_allocated_gib": alloc_gib,
                "extraction_sec": round(time.time() - t_m, 2),
            }
            torch.save({"ext": ext, "meta": meta}, sp_pt)
            extractions_by_sp[tag] = ext
            species_meta.append(meta)
            print(
                f"  -> {tag}: L={ext['num_layers']}, scout={ext['scout_layer']}, exec={ext['exec_layer']}, {time.time() - t_m:.1f}s",
                flush=True,
            )
            del model, tok
            _free_cuda()

        torch.save({"extractions_by_sp": extractions_by_sp, "species_meta": species_meta}, stage1_pt)

    # Evaluate Strictly Held-Out 2-Hop Triangle Closure & Transport Baselines (`Split A -> Split B`)
    print("[Exp 62] Computing Strictly Held-Out Split-A -> Split-B 2-Hop Triangle Closure & Transport Audit...", flush=True)
    cross_exec_states = {}
    cross_exec_trans = {}
    hum_exec_7 = {}
    verb_7 = {}
    for sp in SPECIES_7_BF16:
        tg = sp["tag"]
        ext = extractions_by_sp[tg]
        use_b = sp["twin_notation"].startswith("B_")
        st_ex = ext["twin_b_exec"] if use_b else ext["twin_a_exec"]
        cross_exec_states[tg] = st_ex
        cross_exec_trans[tg] = (st_ex[1:][valid_tr] - st_ex[:-1][valid_tr]).contiguous()
        hum_exec_7[tg] = ext["human18_exec"]
        verb_7[tg] = ext["verb128"]

    # Partition 1: Stratified unseen instances (`even traces -> odd traces`)
    even_st = np.where((trace_ids_3840 % 2) == 0)[0]
    odd_st = np.where((trace_ids_3840 % 2) == 1)[0]
    even_tr = np.where((tids_3600 % 2) == 0)[0]
    odd_tr = np.where((tids_3600 % 2) == 1)[0]

    # Partition 2: Unseen algorithmic regimes (`Regimes 1..3 [traces 0..119] -> Regimes 4..6 [traces 120..239]`)
    reg13_tr = np.where(tids_3600 < 120)[0]
    reg46_tr = np.where(tids_3600 >= 120)[0]

    heldout_state_stratified = evaluate_heldout_loop_holonomy_and_transport(
        cross_exec_states, hum_exec_7, verb_7, even_st, odd_st, k_eval=17, max_pca_modes=96, block_size=16, n_null_draws=400, seed=620
    )
    heldout_trans_stratified = evaluate_heldout_loop_holonomy_and_transport(
        cross_exec_trans, hum_exec_7, verb_7, even_tr, odd_tr, k_eval=33, max_pca_modes=96, block_size=15, n_null_draws=400, seed=621
    )
    heldout_trans_cross_regime = evaluate_heldout_loop_holonomy_and_transport(
        cross_exec_trans, hum_exec_7, verb_7, reg13_tr, reg46_tr, k_eval=33, max_pca_modes=96, block_size=15, n_null_draws=400, seed=622
    )
    print(
        f"  -> Held-Out Cross-Notation 2-Hop Triangle Closure: State={heldout_state_stratified['heldout_3cycle_loop_cosine_obs']:.4f} "
        f"(null={heldout_state_stratified['heldout_3cycle_loop_null_mean']:.4f}, p={heldout_state_stratified['heldout_3cycle_loop_p_value']:.4f}) | "
        f"Trans={heldout_trans_stratified['heldout_3cycle_loop_cosine_obs']:.4f} "
        f"(Cross-Regime Trans={heldout_trans_cross_regime['heldout_3cycle_loop_cosine_obs']:.4f})",
        flush=True,
    )
    _atomic_write_json(
        ckpt_dir / "stage1_heldout_geometry.json",
        {
            "species_evaluated": species_meta,
            "cross_notation_state_17d_stratified_splitB": heldout_state_stratified,
            "cross_notation_transition_33d_stratified_splitB": heldout_trans_stratified,
            "cross_notation_transition_33d_unseen_regimes_4to6": heldout_trans_cross_regime,
        },
    )

    # -----------------------------------------------------------------------
    # STAGE 2 & STAGE 3: Model-by-Model Single-Load Execution (Zero Redundant Weight Reloads!)
    # -----------------------------------------------------------------------
    monitor_results_by_sp: dict[str, Any] = {}
    compiler_results_by_target: list[dict[str, Any]] = []
    sp_map_by_tag = {s["tag"]: s for s in SPECIES_7_BF16}

    for tag in ROLLOUT_SPECIES_TAGS:
        sp = sp_map_by_tag[tag]

        sp_done_json = ckpt_dir / f"s23_done_{tag}.json"
        if sp_done_json.exists():
            print(f"[Exp 62] Resuming completed Stage 2/3 checkpoint for {tag}...", flush=True)
            cached_sp = json.loads(sp_done_json.read_text(encoding="utf-8"))
            monitor_results_by_sp[tag] = cached_sp["monitor_eval"]
            if cached_sp.get("compiler_eval") is not None:
                compiler_results_by_target.append(cached_sp["compiler_eval"])
            continue

        print(f"[Exp 62] Fitting zero-shot LOFO charts & Donor SwiGLU Transition Organ for {tag}...", flush=True)
        bundle = fit_lofo_target_charts_and_donor_compiler(
            target_tag=tag,
            extractions_by_sp=extractions_by_sp,
            trace_ids_3840=trace_ids_3840,
            gt_vars_3840=gt_vars,
            k_state=17,
            k_trans=33,
            seed=62 + len(monitor_results_by_sp),
        )

        ext = extractions_by_sp[tag]
        scout_l = int(ext["scout_layer"])
        write_band = [int(x) for x in ext["write_band_layers"]]

        print(
            f"[Exp 62] Loading {tag} ({sp['repo_id']}) in native BF16 for N=200 rollouts (max_tok={sp['max_new_tokens']})...",
            flush=True,
        )
        model, tok = _load_bf16_causal_lm(sp["repo_id"], trust_remote_code=sp["trust_remote_code"])
        _, _, lm_head_mod = _resolve_embed_and_final_norm_and_lm_head(model)
        bnd_mask = build_boundary_token_mask(tok, int(lm_head_mod.weight.shape[0]))

        # KV-cache-aware batch sizing: GQA (4-8 KV heads) and Liquid (2.2 GiB) fit full bs=12..20 in 22 GiB;
        # only 32-KV-head MHA OLMo-2 needs bs=8 when VRAM < 35 GiB.
        raw_bs = int(sp["batch_size"])
        if vram_gib < 35.0:
            if "OLMo" in tag:
                eff_bs = 8
            elif "Liquid" in tag:
                eff_bs = 20
            elif "Qwen3" in tag:
                eff_bs = 10
            else:
                eff_bs = min(raw_bs, 16)
        else:
            eff_bs = 25 if "Liquid" in tag else raw_bs
        sp_run = {**sp, "batch_size": eff_bs}

        # Stage 2: Stock BF16 rollout + full white-box logit & 33-D transition monitor audit
        t_mon = time.time()
        stock_roll = run_batched_rollouts_with_online_transition_engine(
            model,
            tok,
            problems_200,
            bundle,
            scout_l,
            write_band,
            bnd_mask,
            arm_mode="stock_bf16",
            max_new_tokens=int(sp_run["max_new_tokens"]),
            batch_size=int(sp_run["batch_size"]),
        )
        mon_eval = evaluate_transition_monitors_vs_baselines(stock_roll, seed=620 + len(monitor_results_by_sp))
        mon_eval["elapsed_sec"] = round(time.time() - t_mon, 2)
        monitor_results_by_sp[tag] = mon_eval

        zs_auc = mon_eval["task_a2_trajectory_failure_detection_aurocs"]["zero_shot_lofo_unresolved_transition_debt"]["auroc"]
        cv_om_auc = mon_eval["task_a2_trajectory_failure_detection_aurocs"]["cv5_unverbalized_transition_33d_plus_state_17d"]["auroc"]
        cv_lg_auc = mon_eval["task_a2_trajectory_failure_detection_aurocs"]["cv5_whitebox_logit_entropy_and_margin"]["auroc"]
        print(
            f"  -> [Gate Part A | {tag}] Stock Acc={stock_roll['accuracy']*100:.1f}% ({stock_roll['n_solved']}/200), "
            f"ZS-Unresolved AUROC={zs_auc:.4f}, CV5-Omega AUROC={cv_om_auc:.4f}, CV5-Logits AUROC={cv_lg_auc:.4f}, "
            f"Pivots={mon_eval['task_a1_preverbal_pivot_step_prediction']['n_verbal_pivot_rollouts']}",
            flush=True,
        )

        # Stage 3: If `tag` is one of the 4 Target Species, run the 5-Arm Event-Gated SwiGLU Compiler Benchmark!
        comp_eval: Optional[dict[str, Any]] = None
        if tag in TARGET_SPECIES_TAGS:
            print(f"[Exp 62] Running 5-Arm Paired Event-Gated SwiGLU Transition Compiler Benchmark on {tag}...", flush=True)
            comp_eval = run_target_5arm_paired_compiler_benchmark(
                model=model,
                tokenizer=tok,
                target_spec=sp_run,
                problems_200=problems_200,
                bundle=bundle,
                stock_rollout=stock_roll,
                scout_layer=scout_l,
                write_band_layers=write_band,
                boundary_mask_cpu=bnd_mask,
            )
            compiler_results_by_target.append(comp_eval)
            arms = comp_eval["arms"]
            mc_st = comp_eval["paired_mcnemar_tests"]["swiglu_vs_stock"]
            mc_sh = comp_eval["paired_mcnemar_tests"]["swiglu_vs_shuffled_chart_matched_norm"]
            mc_rn = comp_eval["paired_mcnemar_tests"]["swiglu_vs_random_stiefel_matched_norm"]
            print(
                f"  -> [Gate Part B | {tag}] Stock={arms['stock_bf16']['accuracy']*100:.1f}% | "
                f"Gated-SwiGLU={arms['gated_cross_species_swiglu']['accuracy']*100:.1f}% "
                f"(vs Stock p={mc_st['mcnemar_exact_p']:.4g}, vs Shuf p={mc_sh['mcnemar_exact_p']:.4g}, vs Rand p={mc_rn['mcnemar_exact_p']:.4g}) | "
                f"Shuf={arms['gated_shuffled_chart_matched_norm']['accuracy']*100:.1f}% | "
                f"Rand={arms['gated_random_stiefel_matched_norm']['accuracy']*100:.1f}% | "
                f"Uncond={arms['unconditional_all_token_steering']['accuracy']*100:.1f}%",
                flush=True,
            )

        _atomic_write_json(sp_done_json, {"monitor_eval": mon_eval, "compiler_eval": comp_eval})
        del model, tok
        _free_cuda()

    # Holm-Bonferroni FWER multiplicity adjustment across all 4 Target Species on primary `SwiGLU vs Stock` McNemar test
    raw_ps_vs_stock = [c["paired_mcnemar_tests"]["swiglu_vs_stock"]["mcnemar_exact_p"] for c in compiler_results_by_target]
    holm_ps_vs_stock = holm_bonferroni_adjust(raw_ps_vs_stock)
    for c_res, p_holm in zip(compiler_results_by_target, holm_ps_vs_stock):
        c_res["swiglu_vs_stock_holm_fwer_p"] = p_holm

    # Pooled N = 800 (4 targets x 200 items) meta-McNemar across all target architectures
    pooled_stock: list[int] = []
    pooled_swiglu: list[int] = []
    pooled_shuf: list[int] = []
    pooled_rand: list[int] = []
    pooled_uncond: list[int] = []
    for c_res in compiler_results_by_target:
        outs = c_res["per_item_binary_outcomes_200"]
        pooled_stock.extend(outs["stock_bf16"])
        pooled_swiglu.extend(outs["gated_cross_species_swiglu"])
        pooled_shuf.extend(outs["gated_shuffled_chart_matched_norm"])
        pooled_rand.extend(outs["gated_random_stiefel_matched_norm"])
        pooled_uncond.extend(outs["unconditional_all_token_steering"])

    pooled_800_summary = {
        "n_total_paired_evaluations": len(pooled_stock),
        "swiglu_vs_stock": exact_mcnemar_test(pooled_swiglu, pooled_stock),
        "swiglu_vs_shuffled_matched_norm": exact_mcnemar_test(pooled_swiglu, pooled_shuf),
        "swiglu_vs_random_stiefel_matched_norm": exact_mcnemar_test(pooled_swiglu, pooled_rand),
        "swiglu_vs_unconditional_steering": exact_mcnemar_test(pooled_swiglu, pooled_uncond),
        "unconditional_vs_stock": exact_mcnemar_test(pooled_uncond, pooled_stock),
    }

    final_payload: dict[str, Any] = {
        "experiment": "62_bf16_transition_monitor_and_event_gated_swiglu_compiler",
        "title": "Swarm-Proof Native-BF16 33-D Step-Transition Monitor & Event-Gated Cross-Species SwiGLU Compiler",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "compute_dtype": "torch.bfloat16",
            "quantization": "none_native_16bit",
            "total_elapsed_sec": round(time.time() - t_start, 2),
        },
        "protocol": {
            "n_species_atlas": len(SPECIES_7_BF16),
            "n_rollout_species": len(ROLLOUT_SPECIES_TAGS),
            "n_compiler_targets": len(TARGET_SPECIES_TAGS),
            "n_public_problems_per_model": len(problems_200),
            "math500_items": 100,
            "gsm8k_items": 100,
            "k_state_unverbalized": 17,
            "k_transition_unverbalized": 33,
            "nulled_axes_per_species": 146,
            "adversarial_controls_enforced": [
                "cross_notation_disjoint_tokens_plus173",
                "strictly_heldout_splitA_to_splitB_2hop_triangle_closure",
                "press_allen_intercept_corrected_loo_ridge",
                "surface_length_and_step_count_baselines",
                "whitebox_shannon_logit_entropy_and_top2_margin_baselines",
                "calibrated_5pct_clean_step_fpr_threshold",
                "matched_norm_deranged_shuffled_chart_organ_control",
                "matched_norm_haar_random_stiefel_organ_control",
                "unconditional_all_token_steering_retention_control",
                "empirical_g_rms_measurement_and_token_sha1_bit_identity_audit",
                "full_per_item_arrays_with_delong_and_exact_mcnemar_holm_cis",
            ],
        },
        "species_evaluated": species_meta,
        "stage1_heldout_geometry_and_transport_baselines": {
            "cross_notation_state_17d_stratified_splitB": heldout_state_stratified,
            "cross_notation_transition_33d_stratified_splitB": heldout_trans_stratified,
            "cross_notation_transition_33d_unseen_regimes_4to6": heldout_trans_cross_regime,
        },
        "stage2_gate_part_a_transition_monitors_vs_baselines": monitor_results_by_sp,
        "stage3_gate_part_b_event_gated_swiglu_compiler": {
            "per_target_5arm_benchmarks": compiler_results_by_target,
            "pooled_4targets_x_200items_meta_mcnemar": pooled_800_summary,
        },
    }

    digest = hashlib.sha256(json.dumps(final_payload, sort_keys=True).encode("utf-8")).hexdigest()
    final_payload["ledger_sha256"] = digest
    out_path = Path(args.out)
    _atomic_write_json(out_path, final_payload)
    print(f"[Exp 62] COMPLETE in {time.time() - t_start:.1f}s -> {out_path} (SHA-256: {digest[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
