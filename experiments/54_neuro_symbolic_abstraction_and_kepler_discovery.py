#!/usr/bin/env python3
"""Experiment 54: Neuro-Symbolic ECCS & Kepler Scientific Discovery.

Mapping Symbolic AI Abstractions, Cross-Science `Z`-Isomorphisms & `10x`-OOD Governing Law Discovery:
  - Part A (Cross-Species & Cross-Formalism Symbolic AI Abstraction Atlas on
    `Qwen/Qwen2.5-3B-Instruct` <-> `Qwen/Qwen2.5-7B-Instruct` & `mistralai/Mistral-7B-Instruct-v0.3`):
      1. Zero-shot Cross-Formalism Transfer (`English Prose -> First-Order Logic / SMT` and
         `English Prose -> Executable Python / ARC Grid`, 8-way accuracy vs 12.5% chance).
      2. Cross-Species Symbolic `Z` Procrustes Alignment & 3-Species GPA Holonomy across all
         8 foundational Symbolic AI primitives.
  - Part B (Cross-Science `Z`-Isomorphism Discovery on `Qwen/Qwen2.5-7B-Instruct`):
      Evaluates 16 plain-prose scientific phenomena (8 secretly isomorphic dynamical pairs across
      unrelated disciplines, 0 shared equations, 0 shared content nouns), comparing Layer-0 / 25%
      Raw `X` Cosine against 75%-Depth `Pi_{X+Y}^perp` `Z`-Operator Cosine on blind 1-of-15
      (6.67% random chance) cross-science Top-1, Top-2, and Top-3 isomorphism retrieval.
  - Part C (`Kepler` `10x`-OOD Governing Law Discovery [N = 20 Anonymized Physical Systems] +
    `ARC-AGI` Symbolic Grid / `SAT-CSP` Synthesis [N = 16] on `Qwen/Qwen2.5-7B-Instruct`):
      Compares 4 inference regimes at `batch_size = 10` on Colab T4 (`< 11` min budget):
        1. `1_stock_greedy_t0` (Single `T = 0` greedy pass)
        2. `2_high_temp_best_of_4` (`4` stochastic rollouts at `T = 0.9`, zero-leak in-table selection)
        3. `3_single_geodesic_symbolic_z` (`1` `T = 0` pass with `SO(d)` Geodesic rotation)
        4. `4_geodesic_4ray_symbolic_kepler_sweep` (`4` `T = 0` `SO(d)` Geodesic rays spanning
           orthogonal Symbolic `Z` basins, picking minimum in-table training residual before
           blind `10x`-OOD evaluation).

Usage:
  python3 experiments/54_neuro_symbolic_abstraction_and_kepler_discovery.py --dry-run
  python3 experiments/54_neuro_symbolic_abstraction_and_kepler_discovery.py --output-dir /content
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import warnings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from plato_loop.symbolic_kepler import (
    CrossScienceAnalogyEngine,
    GeodesicSODSteeringHook,
    KEPLER_GEODESIC_BASINS_4,
    SYMBOLIC_AI_OPERATORS_8,
    SYMBOLIC_FORMALISMS_3,
    SymbolicAbstractionMapper,
    build_arc_csp_16_benchmark,
    build_cross_science_16_corpus,
    build_kepler_20_benchmark,
    build_nuisance_xy_and_anchor_bank,
    build_science_domain_glossary_nuisance,
    build_symbolic_operator_corpus,
    evaluate_arc_csp_task,
    evaluate_kepler_symbolic_law,
    fit_polynomial_degree2_baseline,
    geodesic_so_d_rotate,
    materialize_so_d_plane_matrix,
    max_orthonormality_error,
    project_out_subspace,
    select_best_arc_csp_candidate_in_domain,
    select_best_kepler_candidate_in_domain,
    symmetric_lowdin_orthonormalize,
)


# ============================================================================
# 1. MODEL ROSTER, CONDITIONS & DISJOINT BASIN CALIBRATION CONTRASTS
# ============================================================================

PART_A_SPECIES_SPECS: list[dict[str, str]] = [
    {
        "tag": "Qwen2.5-3B-Instruct",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "fallback_repo": "unsloth/Qwen2.5-3B-Instruct",
    },
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "fallback_repo": "unsloth/Mistral-7B-Instruct-v0.3",
    },
    {
        "tag": "Qwen2.5-7B-Instruct",
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "fallback_repo": "unsloth/Qwen2.5-7B-Instruct",
    },
]

CONDITIONS_4: tuple[str, ...] = (
    "1_stock_greedy_t0",
    "2_high_temp_best_of_4",
    "3_single_geodesic_symbolic_z",
    "4_geodesic_4ray_symbolic_kepler_sweep",
)

BATCH_SIZE_T4: int = 10
SINGLE_GEODESIC_THETA_PER_LAYER: float = 0.11
SWEEP_GEODESIC_THETA_PER_LAYER: float = 0.15
RESULTS_REL_PATH = Path("experiments") / "results" / "eccs_kepler54_neuro_symbolic_and_law_discovery.json"


def build_disjoint_basin_derivation_contrasts() -> dict[str, list[tuple[str, str, str]]]:
    """Disjoint `(query, symbolic_pos_span, polynomial_snap_neg_span)` pairs over variables `(p, q)`

    Strictly zero formula or prompt overlap with the 20 `(u, v[, w])` Kepler laws or 16 ARC/CSP tasks.
    Used on GPU to reinforce active generation-span alignment of the 4 Symbolic `Z` geodesic rays.
    """
    return {
        "dimensional_ratio": [
            (
                "Measurements on (p, q): (2, 1)->0.5, (4, 2)->0.5, (6, 3)->0.5. Analyze invariant.",
                "Test dimensionless quotient p / (p + 2*q): 2/4=0.5, 4/8=0.5, invariant ratio holds.\nFORMULA: p / (p + 2 * q)",
                "Fit a rough linear sum 0.1 * p + 0.3 * q without checking scaling ratios.\nFORMULA: 0.1 * p + 0.3",
            ),
            (
                "Measurements on (p, q): (3, 1)->3, (6, 2)->3, (9, 3)->3. Analyze invariant.",
                "Conserved ratio p / q stays strictly invariant across rescaling.\nFORMULA: p / q",
                "Extrapolate via quadratic terms p**2 - q**2 by surface guesswork.\nFORMULA: p + q",
            ),
            (
                "Measurements on (p, q): (2, 2)->2, (3, 6)->3, (4, 12)->4. Analyze invariant.",
                "Check product over shifted sum (p * q) / (q - p) vs quotient structure.\nFORMULA: (p * q) / (q - p + 2)",
                "Guess unweighted average (p + q) / 2 directly without testing rows.\nFORMULA: (p + q) / 2",
            ),
            (
                "Measurements on (p, q): (4, 1)->2, (9, 1)->3, (16, 4)->2. Analyze invariant.",
                "Test root quotient sqrt(p) / sqrt(q): 2/1=2, 3/1=3, 4/2=2.\nFORMULA: sqrt(p) / sqrt(q)",
                "Fit linear difference p - 2 * q loosely on the first row.\nFORMULA: p - 2 * q",
            ),
        ],
        "invariant_difference_power": [
            (
                "Measurements on (p, q): (1, 1)->1, (2, 1)->5.65685, (4, 1)->32. Analyze invariant.",
                "Check fractional power log2(32)/log2(4) = 2.5 => p**2.5 / q.\nFORMULA: (p**2.5) / q",
                "Fit a degree-2 parabola a*p**2 + b*p + c ignoring fractional exponents.\nFORMULA: 2 * p**2",
            ),
            (
                "Measurements on (p, q): (2, 1)->15, (3, 1)->80, (3, 2)->65. Analyze invariant.",
                "Test quartic conservation difference p**4 - q**4: 16-1=15, 81-1=80, 81-16=65.\nFORMULA: p**4 - q**4",
                "Multiply surface inputs 7 * p * q without verifying row three.\nFORMULA: 7 * p * q",
            ),
            (
                "Measurements on (p, q): (1, 2)->4, (1, 3)->27, (2, 2)->8. Analyze invariant.",
                "Check high-order power scaling: at q=3, y=27=3**3, so p * (q**3) or p * q**q.\nFORMULA: p * (q**q)",
                "Use linear regression on p and q without checking exponent growth.\nFORMULA: 5 * p + 8 * q",
            ),
            (
                "Measurements on (p, q): (5, 2)->4.582576, (3, 2)->2.236068. Analyze invariant.",
                "Square y: y**2 = 21 = 25 - 4 and 5 = 9 - 4, exact root invariant sqrt(p**2 - q**2).\nFORMULA: sqrt(p**2 - q**2)",
                "Subtract q from p linearly as p - q without squaring.\nFORMULA: p - q",
            ),
        ],
        "saturation_asymptote": [
            (
                "Measurements on (p, q): (3, 0)->3, (3, 1)->1, (3, 2)->0.333333. Analyze invariant.",
                "Each unit step in q divides y by 3, proving exponential decay p * (3**(-q)).\nFORMULA: p * (3**(-q))",
                "Subtract 2*q linearly as 3 - 2*q, which turns negative for large q.\nFORMULA: 3 - 2 * q",
            ),
            (
                "Measurements on (p, q): (6, 1)->1, (6, 5)->3, (6, 15)->4.5. Analyze invariant.",
                "As q grows, y approaches asymptote p=6 via saturating fraction (p * q) / (q + 5).\nFORMULA: (p * q) / (q + 5)",
                "Fit an unbounded quadratic in q that diverges at large q.\nFORMULA: 0.3 * q + 0.7",
            ),
            (
                "Measurements on (p, q): (10, 1)->5, (10, 2)->2, (10, 3)->1. Analyze invariant.",
                "Denominator grows as q**2 + 1: 10/2=5, 10/5=2, 10/10=1.\nFORMULA: p / (q**2 + 1)",
                "Guess inverse linear p / q without checking q=1 -> 10 != 5.\nFORMULA: p / q",
            ),
            (
                "Measurements on (p, q): (8, 1)->4, (8, 2)->6, (8, 3)->7. Analyze invariant.",
                "Gap to asymptote p=8 halves each step: 4, 2, 1 => p * (1 - 2**(-q)).\nFORMULA: p * (1 - 2**(-q))",
                "Fit linear slope 1.5 * q + 2.5 ignoring upper bound saturation.\nFORMULA: 1.5 * q + 2.5",
            ),
        ],
        "symmetry_elimination": [
            (
                "Grid demo: [[1, 2], [3, 4]] -> [[4, 3], [2, 1]]. Synthesize transform(g).",
                "180-degree dihedral rotation reverses both row order and column order.\n```python\ndef transform(g):\n    return [r[::-1] for r in g[::-1]]\n```",
                "Return the input grid unchanged without checking cell coordinates.\n```python\ndef transform(g):\n    return g\n```",
            ),
            (
                "CSP over (m, n) in {1, 2}: m != n and m > n.",
                "Eliminate m=1 since m > n >= 1 fails; arc-consistency fixes m=2, n=1.",
                "Pick m=1, n=1 without checking pairwise distinctness.",
            ),
            (
                "Measurements on (p, q): (3, 4)->5, (4, 3)->5, (6, 8)->10. Analyze invariant.",
                "Symmetric under swapping p <-> q and homogeneous of degree 1: sqrt(p**2 + q**2).\nFORMULA: sqrt(p**2 + q**2)",
                "Break swap symmetry with 0.8 * p + 0.6 * q.\nFORMULA: 0.8 * p + 0.6 * q",
            ),
            (
                "Grid demo: [[0, 5], [5, 0]] -> [[5, 0], [0, 5]]. Synthesize transform(g).",
                "Horizontal reflection reverses each row symmetrically.\n```python\ndef transform(g):\n    return [r[::-1] for r in g]\n```",
                "Zero out the entire matrix blindly.\n```python\ndef transform(g):\n    return [[0 for _ in r] for r in g]\n```",
            ),
        ],
    }


# ============================================================================
# 2. CPU DRY-RUN AUDIT (< 3s, VERIFYING ALL 20 KEPLER, POLY-2 OOD, 16 ARC/CSP)
# ============================================================================

def run_dry_run_verification(write_path: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Verify Symbolic AI Corpus (8 operators x 3 formalisms x 6 = 144) & Zero Overlap
    op_corpus = build_symbolic_operator_corpus()
    assert set(op_corpus.keys()) == set(SYMBOLIC_FORMALISMS_3)
    total_op_items = 0
    for f_nm in SYMBOLIC_FORMALISMS_3:
        assert set(op_corpus[f_nm].keys()) == set(SYMBOLIC_AI_OPERATORS_8)
        for op_nm in SYMBOLIC_AI_OPERATORS_8:
            items = op_corpus[f_nm][op_nm]
            assert len(items) == 6
            for txt in items:
                assert txt.isascii(), f"Non-ASCII in {f_nm}/{op_nm}"
            total_op_items += len(items)
    assert total_op_items == 144

    # 2. Verify Cross-Science 16 Corpus (8 pairs, 0 equations, 0 shared content nouns)
    sci_corpus = build_cross_science_16_corpus()
    sci_engine = CrossScienceAnalogyEngine()
    sci_audit = sci_engine.verify_corpus_zero_jargon_leakage(sci_corpus)
    assert sci_audit["n_descriptions"] == 16
    assert sci_audit["n_isomorphic_pairs"] == 8
    assert sci_audit["zero_equations_verified"] is True
    assert sci_audit["max_shared_content_words_within_pair"] == 0

    # 3. Verify all 20 Kepler 10x-OOD laws achieve R^2_OOD == 1.0000 on ground-truth
    #    while ALL 20 degree-2 polynomial fits fail with R^2_OOD < 0.50!
    kepler_20 = build_kepler_20_benchmark()
    assert len(kepler_20) == 20
    gt_r2_list: list[float] = []
    poly2_r2_list: list[float] = []
    kepler_audit_rows: list[dict[str, Any]] = []

    for item in kepler_20:
        # Check training domain stays in [1, 5] and OOD domain is in [10, 50]
        for pt in item["train_points"]:
            for vn in item["variables"]:
                assert 1.0 <= float(pt[vn]) <= 5.0, f"Train var out of [1,5] in {item['id']}"
        for pt in item["ood_points"]:
            for vn in item["variables"]:
                assert 10.0 <= float(pt[vn]) <= 50.0, f"OOD var out of [10,50] in {item['id']}"

        gt_ev = evaluate_kepler_symbolic_law(
            item["ground_truth_formula"],
            ood_points=item["ood_points"],
            in_domain_points=item["train_points"],
        )
        poly_ev = fit_polynomial_degree2_baseline(item["train_points"], item["ood_points"])
        assert gt_ev["success"] is True, f"Ground truth failed on {item['id']}: {gt_ev}"
        assert abs(float(gt_ev["r2_ood"]) - 1.0) < 1e-6, f"Expected R2_OOD=1.0 on {item['id']}"
        assert float(poly_ev["r2_ood"]) < 0.50, (
            f"Degree-2 polynomial unexpectedly got R2_OOD={poly_ev['r2_ood']} >= 0.50 on {item['id']}"
        )
        gt_r2_list.append(float(gt_ev["r2_ood"]))
        poly2_r2_list.append(float(poly_ev["r2_ood"]))
        kepler_audit_rows.append(
            {
                "id": item["id"],
                "ground_truth_formula": item["ground_truth_formula"],
                "ground_truth_r2_ood": round(float(gt_ev["r2_ood"]), 4),
                "poly_deg2_r2_in_domain": round(float(poly_ev["r2_in_domain"]), 4),
                "poly_deg2_r2_ood": round(float(poly_ev["r2_ood"]), 4),
            }
        )

    # 4. Verify all 16 ARC-AGI (12) + SAT/CSP (4) tasks pass ground-truth check
    arc_csp_16 = build_arc_csp_16_benchmark()
    assert len(arc_csp_16) == 16
    n_arc_12 = sum(1 for t in arc_csp_16 if t["task_type"] == "arc_grid")
    n_csp_4 = sum(1 for t in arc_csp_16 if t["task_type"] == "csp_sat")
    assert n_arc_12 == 12 and n_csp_4 == 4

    for task in arc_csp_16:
        ev_gt = evaluate_arc_csp_task(task["ground_truth_solution"], task)
        assert ev_gt["success"] is True, f"ARC/CSP ground truth failed on {task['id']}: {ev_gt}"
        # Identity/constant baseline must fail
        bad_input = "def transform(g):\n    return g" if task["task_type"] == "arc_grid" else "ASSIGN: a=1, b=1, c=1, d=1"
        ev_bad = evaluate_arc_csp_task(bad_input, task)
        assert ev_bad["success"] is False, f"Trivial baseline unexpectedly passed {task['id']}"

    # 5. Verify Lowdin orthogonality, 4-Ray Basin Orthonormality, and SO(d) Geodesic norm invariance
    gen = torch.Generator(device="cpu").manual_seed(542026)
    mapper = SymbolicAbstractionMapper()
    raw_8 = torch.randn((8, 128), generator=gen)
    u_8 = symmetric_lowdin_orthonormalize(raw_8)
    orth_err_8 = max_orthonormality_error(u_8)
    assert orth_err_8 < 1e-6

    basins = mapper.synthesize_kepler_4ray_basins(u_8)
    u_4 = torch.stack([basins[b] for b in KEPLER_GEODESIC_BASINS_4], dim=0)
    orth_err_4 = max_orthonormality_error(u_4)
    assert orth_err_4 < 1e-6

    h_test = torch.randn((6, 128), generator=gen) * 18.0
    h_rot = geodesic_so_d_rotate(h_test, basins["dimensional_ratio"], theta_rad=0.40)
    so_d_norm_err = float(
        ((h_rot.double().norm(dim=-1) - h_test.double().norm(dim=-1)).abs() / h_test.double().norm(dim=-1)).max().item()
    )
    assert so_d_norm_err < 1e-6
    r_mat = materialize_so_d_plane_matrix(h_test[0], basins["dimensional_ratio"], theta_rad=0.40)
    det_err = abs(float(torch.linalg.det(r_mat.double()).item()) - 1.0)
    assert det_err < 1e-5

    # 6. Verify zero prompt overlap between basin contrast calibration bank and eval sets
    cal_qs = {
        q.strip().lower()
        for rows in build_disjoint_basin_derivation_contrasts().values()
        for q, _, _ in rows
    }
    eval_qs = {it["prompt"].strip().lower() for it in kepler_20} | {
        t["prompt"].strip().lower() for t in arc_csp_16
    }
    assert len(cal_qs & eval_qs) == 0

    elapsed = round(time.perf_counter() - t0, 4)
    assert elapsed < 3.0, f"Dry-run took {elapsed}s (>= 3.0s limit)"

    report = {
        "experiment": "54_neuro_symbolic_abstraction_and_kepler_discovery",
        "dry_run_passed": True,
        "elapsed_sec": elapsed,
        "symbolic_operator_instances_total": total_op_items,
        "n_cross_science_descriptions": 16,
        "n_cross_science_pairs": 8,
        "zero_shared_equations_and_nouns": True,
        "n_kepler_laws": 20,
        "kepler_ground_truth_min_r2_ood": round(min(gt_r2_list), 4),
        "kepler_ground_truth_all_1_0000": all(abs(r - 1.0) < 1e-6 for r in gt_r2_list),
        "kepler_poly_deg2_max_r2_ood": round(max(poly2_r2_list), 4),
        "kepler_poly_deg2_all_below_0_50": all(r < 0.50 for r in poly2_r2_list),
        "n_arc_grid_tasks": n_arc_12,
        "n_csp_sat_tasks": n_csp_4,
        "n_symbolic_grid_csp_total": len(arc_csp_16),
        "all_grid_csp_ground_truth_verified": True,
        "lowdin_8op_orth_error": round(orth_err_8, 8),
        "kepler_4basin_orth_error": round(orth_err_4, 8),
        "so_d_geodesic_max_norm_err": round(so_d_norm_err, 8),
        "so_d_determinant_err": round(det_err, 8),
        "kepler_laws_summary": kepler_audit_rows,
    }

    if write_path is not None:
        write_path.parent.mkdir(parents=True, exist_ok=True)
        write_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


# ============================================================================
# 3. T4 GPU HELPERS: MODEL LOADING, HIDDEN EXTRACTION & BATCHED GENERATION
# ============================================================================

def ensure_gpu_deps() -> None:
    missing: list[str] = []
    for mod_name, pkg_spec in [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("bitsandbytes", "bitsandbytes>=0.44.0"),
        ("safetensors", "safetensors"),
        ("sentencepiece", "sentencepiece"),
        ("google.protobuf", "protobuf"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg_spec)
    if missing:
        quiet_flag = "-" + "q"
        subprocess.check_call([sys.executable, "-m", "pip", "install", quiet_flag, *missing])


def sanitize_text_hygiene(text: str) -> str:
    """Strip em/en dashes and double-hyphens from model-generated excerpts before saving JSON."""
    cleaned = text.replace(chr(0x2014), "-").replace(chr(0x2013), "-")
    cleaned = re.sub(r"\s-{2,}\s", " - ", cleaned)
    return cleaned


def format_chat_prompt(tok: Any, user_text: str, sys_text: str = "") -> str:
    msgs: list[dict[str, str]] = []
    if sys_text:
        msgs.append({"role": "system", "content": sys_text})
    msgs.append({"role": "user", "content": user_text})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        joined = f"{sys_text}\n\n{user_text}" if sys_text else user_text
        return tok.apply_chat_template(
            [{"role": "user", "content": joined}], tokenize=False, add_generation_prompt=True
        )


def collect_eos_token_ids(mod: Any, tok: Any) -> list[int]:
    eos: set[int] = set()
    if tok.eos_token_id is not None:
        eos.add(int(tok.eos_token_id))
    gcfg = getattr(mod, "generation_config", None)
    if gcfg is not None and getattr(gcfg, "eos_token_id", None) is not None:
        ge = gcfg.eos_token_id
        if isinstance(ge, (list, tuple, set)):
            eos.update(int(x) for x in ge)
        else:
            eos.add(int(ge))
    for sym in ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(sym)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            eos.add(tid)
    return sorted(eos)


def load_causal_lm_t4_safe(
    spec: Mapping[str, str],
    vram_gib: float,
    compute_dtype: torch.dtype,
) -> tuple[Any, Any, str, str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    last_exc: Exception | None = None
    for repo in (spec["repo_id"], spec["fallback_repo"]):
        try:
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

            if vram_gib >= 22.0:
                mod = AutoModelForCausalLM.from_pretrained(
                    repo,
                    torch_dtype=compute_dtype,
                    low_cpu_mem_usage=True,
                    device_map={"": 0},
                    trust_remote_code=False,
                ).eval()
                quant_mode = f"dense_{str(compute_dtype).replace('torch.', '')}"
            else:
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                try:
                    mod = AutoModelForCausalLM.from_pretrained(
                        repo,
                        quantization_config=qcfg,
                        dtype=compute_dtype,
                        low_cpu_mem_usage=True,
                        device_map={"": 0},
                        trust_remote_code=False,
                    ).eval()
                except TypeError:
                    mod = AutoModelForCausalLM.from_pretrained(
                        repo,
                        quantization_config=qcfg,
                        torch_dtype=compute_dtype,
                        low_cpu_mem_usage=True,
                        device_map={"": 0},
                        trust_remote_code=False,
                    ).eval()
                for sub_m in mod.modules():
                    if hasattr(sub_m, "compute_dtype"):
                        sub_m.compute_dtype = compute_dtype
                quant_mode = f"nf4_4bit_{str(compute_dtype).replace('torch.', '')}"

            return mod, tok, repo, quant_mode
        except Exception as exc:
            last_exc = exc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(f"Failed to load model {spec['tag']}: {last_exc}")


def extract_layer_pooled_states(
    mod: Any,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    dev: torch.device,
    batch_size: int = 16,
    max_length: int = 224,
    blend_mean_span: float = 0.35,
) -> dict[int, torch.Tensor]:
    """Extract `[N, d]` residual states per requested layer (`hs[0]` = embed, `hs[l+1]` = layer `l`).

    Pass `layer_idx = -1` to request token embedding output `hs[0]`.
    """
    base_m = getattr(mod, "model", mod)
    tok.padding_side = "left"
    buffers: dict[int, list[torch.Tensor]] = {ly: [] for ly in layer_indices}

    with torch.no_grad():
        for b0 in range(0, len(prompts), batch_size):
            batch_txt = list(prompts[b0 : b0 + batch_size])
            enc = tok(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).to(dev)
            attn_mask = enc.attention_mask.float().unsqueeze(-1)  # [B, T, 1]
            denom = attn_mask.sum(dim=1).clamp_min(1.0)
            hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states

            for ly in layer_indices:
                h_tensor = hs[0] if ly == -1 else hs[ly + 1]
                hf = torch.nan_to_num(h_tensor.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                h_last = hf[:, -1, :]
                if blend_mean_span > 0.0:
                    h_mean = (hf * attn_mask).sum(dim=1) / denom
                    pooled = (1.0 - blend_mean_span) * h_last + blend_mean_span * h_mean
                else:
                    pooled = h_last
                buffers[ly].append(pooled.cpu())
            del hs, enc

    return {ly: torch.cat(buffers[ly], dim=0) for ly in layer_indices}


def generate_batch_responses(
    mod: Any,
    tok: Any,
    formatted_prompts: Sequence[str],
    max_new_tokens: int,
    eos_ids: list[int],
    dev: torch.device,
    do_sample: bool = False,
    temperature: float = 0.0,
) -> list[tuple[str, int]]:
    tok.padding_side = "left"
    enc = tok(
        list(formatted_prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=768,
        add_special_tokens=False,
    ).to(dev)
    in_len = int(enc.input_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": int(tok.pad_token_id),
        "eos_token_id": eos_ids,
        "use_cache": True,
    }
    if do_sample and temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = 0.92
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        out_ids = mod.generate(**enc, **gen_kwargs)

    results: list[tuple[str, int]] = []
    eos_set = set(eos_ids)
    for row_i in range(int(out_ids.shape[0])):
        gen_slice = out_ids[row_i, in_len:].tolist()
        trimmed: list[int] = []
        for tid in gen_slice:
            if tid in eos_set or tid == tok.pad_token_id:
                break
            trimmed.append(tid)
        txt = tok.decode(trimmed, skip_special_tokens=True).strip()
        results.append((txt, len(trimmed)))

    del enc, out_ids
    return results


# ============================================================================
# 4. LIVE GPU EXECUTION PIPELINE (PARTS A, B & C)
# ============================================================================

def extract_species_symbolic_profile(
    mod: Any,
    tok: Any,
    mapper: SymbolicAbstractionMapper,
    op_corpus: Mapping[str, Mapping[str, Sequence[str]]],
    nuis_bank: Mapping[str, Any],
    dev: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    """Extract 75%-depth Symbolic AI states across all 3 formalisms + anchors + executive band."""
    n_layers = int(mod.config.num_hidden_layers)
    exec_ly = mapper.resolve_executive_layer(n_layers)
    exec_band = mapper.resolve_executive_band_4(n_layers)
    probe_layers = sorted(set([exec_ly] + exec_band))

    probe_sys = "Identify the underlying formal logical, algebraic, or structural invariant."

    # Flatten all 144 operator prompts for fast batched forward extraction
    flat_prompts: list[str] = []
    index_meta: list[tuple[str, str]] = []
    for f_nm in SYMBOLIC_FORMALISMS_3:
        for op_nm in SYMBOLIC_AI_OPERATORS_8:
            for item_txt in op_corpus[f_nm][op_nm]:
                u_q = (
                    "Determine the abstract reasoning operator exemplified below and prepare a concise invariant tag:\n\n"
                    f"{item_txt}"
                )
                flat_prompts.append(format_chat_prompt(tok, u_q, probe_sys))
                index_meta.append((f_nm, op_nm))

    layer_states_144 = extract_layer_pooled_states(
        mod, tok, flat_prompts, probe_layers, dev, batch_size=16, max_length=224, blend_mean_span=0.35
    )

    states_by_form: dict[str, dict[str, torch.Tensor]] = {
        f_nm: {} for f_nm in SYMBOLIC_FORMALISMS_3
    }
    band_prose_by_layer: dict[int, list[torch.Tensor]] = {ly: [] for ly in exec_band}

    cursor = 0
    for f_nm in SYMBOLIC_FORMALISMS_3:
        for op_nm in SYMBOLIC_AI_OPERATORS_8:
            states_by_form[f_nm][op_nm] = layer_states_144[exec_ly][cursor : cursor + 6]
            if f_nm == "english_prose":
                for ly in exec_band:
                    band_prose_by_layer[ly].append(layer_states_144[ly][cursor : cursor + 6])
            cursor += 6

    # Extract X_domain and Y_style nuisance contrast directions
    x_pos = [format_chat_prompt(tok, a, "") for a, _ in nuis_bank["x_domain_pairs"]]
    x_neg = [format_chat_prompt(tok, b, "") for _, b in nuis_bank["x_domain_pairs"]]
    hx_p = extract_layer_pooled_states(mod, tok, x_pos, probe_layers, dev, batch_size=16, blend_mean_span=0.5)
    hx_n = extract_layer_pooled_states(mod, tok, x_neg, probe_layers, dev, batch_size=16, blend_mean_span=0.5)
    x_dirs_exec = hx_p[exec_ly] - hx_n[exec_ly]

    y_pos = [format_chat_prompt(tok, a, "") for a, _ in nuis_bank["y_style_pairs"]]
    y_neg = [format_chat_prompt(tok, b, "") for _, b in nuis_bank["y_style_pairs"]]
    hy_p = extract_layer_pooled_states(mod, tok, y_pos, probe_layers, dev, batch_size=16, blend_mean_span=0.35)
    hy_n = extract_layer_pooled_states(mod, tok, y_neg, probe_layers, dev, batch_size=16, blend_mean_span=0.35)
    y_dirs_exec = hy_p[exec_ly] - hy_n[exec_ly]

    # Extract 48 neutral anchors for zero-operator-supervision Cross-Species Procrustes
    anc_prompts = [format_chat_prompt(tok, q, "Answer concisely and accurately.") for q in nuis_bank["neutral_anchors_48"]]
    anc_states = extract_layer_pooled_states(mod, tok, anc_prompts, [exec_ly], dev, batch_size=16, blend_mean_span=0.25)[exec_ly]

    transfer_rep = mapper.evaluate_cross_formalism_transfer(
        states_by_form, x_nuisance_dirs=x_dirs_exec, y_nuisance_dirs=y_dirs_exec
    )
    atlas = mapper.fit_atlas(states_by_form, x_nuisance_dirs=x_dirs_exec, y_nuisance_dirs=y_dirs_exec)

    # Also build per-layer Lowdin 8-operator Z bases across the 4-layer executive band
    u_z8_by_band_layer: dict[int, torch.Tensor] = {}
    for ly in exec_band:
        all_p_ly = torch.cat(band_prose_by_layer[ly], dim=0)
        mu_ly = all_p_ly.mean(dim=0, keepdim=True)
        nuis_ly = torch.cat([hx_p[ly] - hx_n[ly], hy_p[ly] - hy_n[ly]], dim=0)
        cents_ly = [
            F.normalize(project_out_subspace(band_prose_by_layer[ly][op_i] - mu_ly, nuis_ly), dim=-1).mean(dim=0)
            for op_i in range(8)
        ]
        u_z8_by_band_layer[ly] = symmetric_lowdin_orthonormalize(torch.stack(cents_ly, dim=0))

    transfer_rep["num_layers"] = n_layers
    transfer_rep["executive_layer_75pct"] = exec_ly
    transfer_rep["executive_band_4"] = exec_band
    return transfer_rep, atlas.u_z_prose, anc_states, u_z8_by_band_layer


def run_part_b_cross_science_on_qwen7b(
    mod: Any,
    tok: Any,
    exec_ly: int,
    u_z_prose_qwen7b: torch.Tensor,
    dev: torch.device,
) -> dict[str, Any]:
    """Run Part B Cross-Science `Z`-Isomorphism Discovery on `Qwen/Qwen2.5-7B-Instruct`."""
    n_layers = int(mod.config.num_hidden_layers)
    layer_25pct = max(1, int(math.floor(0.25 * n_layers)))

    sci_corpus = build_cross_science_16_corpus()
    sci_nuis = build_science_domain_glossary_nuisance()
    engine = CrossScienceAnalogyEngine()
    audit = engine.verify_corpus_zero_jargon_leakage(sci_corpus)

    # 1. Raw lexical/domain embeddings at Layer-0 (token embed) and Layer-25% (early X)
    bare_descs = [it["description"] for it in sci_corpus]
    raw_states = extract_layer_pooled_states(
        mod, tok, bare_descs, [-1, layer_25pct], dev, batch_size=16, max_length=160, blend_mean_span=1.0
    )
    h_layer0 = raw_states[-1]
    h_layer25 = raw_states[layer_25pct]
    h_raw_blend = F.normalize(0.5 * F.normalize(h_layer0, dim=-1) + 0.5 * F.normalize(h_layer25, dim=-1), dim=-1)

    # 2. Executive 75%-depth structural operator representations
    abs_sys = (
        "Strip away all surface scientific discipline nouns and state only the abstract mathematical "
        "operator, feedback topology, or conservation mechanism in one compact phrase."
    )
    exec_prompts = [
        format_chat_prompt(
            tok,
            f"Identify the domain-independent mathematical structure of this phenomenon:\n{it['description']}",
            abs_sys,
        )
        for it in sci_corpus
    ]
    h_exec75 = extract_layer_pooled_states(
        mod, tok, exec_prompts, [exec_ly], dev, batch_size=16, max_length=192, blend_mean_span=0.20
    )[exec_ly]

    # 3. Unsupervised single-discipline static noun glossaries (Pi_X^perp) & style contrasts (Pi_Y^perp)
    gloss_prompts = [
        format_chat_prompt(tok, f"Identify the domain-independent mathematical structure of this phenomenon:\n{g}", abs_sys)
        for g in sci_nuis["domain_glossaries_16"]
    ]
    h_gloss_x = extract_layer_pooled_states(
        mod, tok, gloss_prompts, [exec_ly], dev, batch_size=16, max_length=160, blend_mean_span=0.20
    )[exec_ly]

    style_prompts = [
        format_chat_prompt(tok, s, abs_sys) for s in sci_nuis["style_variants_8"]
    ]
    h_style_y = extract_layer_pooled_states(
        mod, tok, style_prompts, [exec_ly], dev, batch_size=16, max_length=128, blend_mean_span=0.20
    )[exec_ly]

    iso_vs_blend = engine.discover_isomorphisms(
        raw_x_embeddings=h_raw_blend,
        exec_z_embeddings=h_exec75,
        corpus=sci_corpus,
        domain_x_nuisance=h_gloss_x,
        style_y_nuisance=h_style_y,
        symbolic_z_basis=u_z_prose_qwen7b,
    )
    iso_layer0_only = engine.discover_isomorphisms(
        raw_x_embeddings=h_layer0,
        exec_z_embeddings=h_exec75,
        corpus=sci_corpus,
        domain_x_nuisance=h_gloss_x,
        style_y_nuisance=h_style_y,
        symbolic_z_basis=u_z_prose_qwen7b,
    )
    iso_layer25_only = engine.discover_isomorphisms(
        raw_x_embeddings=h_layer25,
        exec_z_embeddings=h_exec75,
        corpus=sci_corpus,
        domain_x_nuisance=h_gloss_x,
        style_y_nuisance=h_style_y,
        symbolic_z_basis=u_z_prose_qwen7b,
    )

    return {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "layer_raw_x_early": layer_25pct,
        "layer_exec_z_75pct": exec_ly,
        "corpus_zero_jargon_audit": audit,
        "layer0_raw_x_baseline": {
            "top1_acc": iso_layer0_only["raw_x_embedding_cosine"]["top1_acc"],
            "top2_acc": iso_layer0_only["raw_x_embedding_cosine"]["top2_acc"],
            "top3_acc": iso_layer0_only["raw_x_embedding_cosine"]["top3_acc"],
            "mrr": iso_layer0_only["raw_x_embedding_cosine"]["mrr"],
        },
        "layer25pct_raw_x_baseline": {
            "top1_acc": iso_layer25_only["raw_x_embedding_cosine"]["top1_acc"],
            "top2_acc": iso_layer25_only["raw_x_embedding_cosine"]["top2_acc"],
            "top3_acc": iso_layer25_only["raw_x_embedding_cosine"]["top3_acc"],
            "mrr": iso_layer25_only["raw_x_embedding_cosine"]["mrr"],
        },
        "primary_comparison": iso_vs_blend,
    }


def calibrate_qwen7b_geodesic_rays_by_layer(
    mod: Any,
    tok: Any,
    exec_band: Sequence[int],
    u_z8_by_band_layer: Mapping[int, torch.Tensor],
    mapper: SymbolicAbstractionMapper,
    dev: torch.device,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, float]]:
    """Build Lowdin-orthonormalized 4-ray Symbolic `Z` Geodesic directions across `exec_band`."""
    contrasts = build_disjoint_basin_derivation_contrasts()
    span_dirs_by_basin: dict[str, dict[int, torch.Tensor]] = {b: {} for b in KEPLER_GEODESIC_BASINS_4}

    base_m = getattr(mod, "model", mod)
    for b_nm in KEPLER_GEODESIC_BASINS_4:
        pos_vecs: dict[int, list[torch.Tensor]] = {ly: [] for ly in exec_band}
        neg_vecs: dict[int, list[torch.Tensor]] = {ly: [] for ly in exec_band}
        for q_txt, pos_ans, neg_ans in contrasts[b_nm]:
            pfx = format_chat_prompt(tok, q_txt, "")
            pfx_len = len(tok(pfx, add_special_tokens=False).input_ids)
            for ans_txt, bucket in ((pos_ans, pos_vecs), (neg_ans, neg_vecs)):
                enc = tok(pfx + ans_txt, return_tensors="pt", truncation=True, max_length=256, add_special_tokens=False).to(dev)
                s_idx = min(max(pfx_len - 1, 0), int(enc.input_ids.shape[1]) - 1)
                with torch.no_grad():
                    hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                for ly in exec_band:
                    h_sp = torch.nan_to_num(hs[ly + 1][0, s_idx:, :].detach().float(), nan=0.0).mean(dim=0).cpu()
                    bucket[ly].append(h_sp)
                del hs, enc
        for ly in exec_band:
            diff = torch.stack(pos_vecs[ly], dim=0).mean(dim=0) - torch.stack(neg_vecs[ly], dim=0).mean(dim=0)
            span_dirs_by_basin[b_nm][ly] = F.normalize(diff, dim=0)

    rays_by_cond: dict[str, dict[int, torch.Tensor]] = {
        b: {} for b in list(KEPLER_GEODESIC_BASINS_4) + ["single_composite_symbolic_z"]
    }
    orth_errors: dict[str, float] = {}

    for ly in exec_band:
        atlas_rays_ly = mapper.synthesize_kepler_4ray_basins(u_z8_by_band_layer[ly])
        blended_4 = torch.stack(
            [
                F.normalize(0.55 * atlas_rays_ly[b] + 0.45 * span_dirs_by_basin[b][ly], dim=0)
                for b in KEPLER_GEODESIC_BASINS_4
            ],
            dim=0,
        )
        ortho_4_ly = symmetric_lowdin_orthonormalize(blended_4)
        orth_errors[f"layer_{ly}"] = round(max_orthonormality_error(ortho_4_ly), 8)
        for bi, b_nm in enumerate(KEPLER_GEODESIC_BASINS_4):
            rays_by_cond[b_nm][ly] = ortho_4_ly[bi]
        rays_by_cond["single_composite_symbolic_z"][ly] = F.normalize(
            0.60 * atlas_rays_ly["single_composite_symbolic_z"] + 0.40 * ortho_4_ly.mean(dim=0),
            dim=0,
        )

    return rays_by_cond, orth_errors


def run_part_c_kepler_and_arc_csp(
    mod: Any,
    tok: Any,
    exec_band: Sequence[int],
    rays_by_basin: Mapping[str, Mapping[int, torch.Tensor]],
    eos_ids: list[int],
    dev: torch.device,
) -> dict[str, Any]:
    """Run all 4 Conditions on `N = 20` Kepler `10x`-OOD laws + `N = 16` `ARC-AGI`/`CSP` tasks."""
    kepler_20 = build_kepler_20_benchmark()
    arc_csp_16 = build_arc_csp_16_benchmark()

    part_c_sys = "Be ultra-concise (at most 2 short plain-text lines of scratchpad, zero LaTeX) so your final FORMULA / python block / ASSIGN line is always complete."
    kepler_prompts = [format_chat_prompt(tok, it["prompt"], part_c_sys) for it in kepler_20]
    arc_prompts = [format_chat_prompt(tok, t["prompt"], part_c_sys) for t in arc_csp_16]

    def _batched_pass(
        prompts: Sequence[str],
        max_new: int,
        do_sample: bool = False,
        temperature: float = 0.0,
        hook_dirs: Optional[Mapping[int, torch.Tensor]] = None,
        theta: float = 0.0,
    ) -> list[tuple[str, int]]:
        outs: list[tuple[str, int]] = []
        for b0 in range(0, len(prompts), BATCH_SIZE_T4):
            chunk = prompts[b0 : b0 + BATCH_SIZE_T4]
            if hook_dirs is not None and theta > 0.0:
                with GeodesicSODSteeringHook(mod, hook_dirs, theta_per_layer=theta, onset_window=3, decode_scale=0.25):
                    outs.extend(
                        generate_batch_responses(
                            mod, tok, chunk, max_new, eos_ids, dev, do_sample=do_sample, temperature=temperature
                        )
                    )
            else:
                outs.extend(
                    generate_batch_responses(
                        mod, tok, chunk, max_new, eos_ids, dev, do_sample=do_sample, temperature=temperature
                    )
                )
        return outs

    # Degree-2 Polynomial baseline across all 20 Kepler laws
    poly2_r2s = [
        fit_polynomial_degree2_baseline(it["train_points"], it["ood_points"])["r2_ood"]
        for it in kepler_20
    ]

    condition_summaries: dict[str, Any] = {}
    for cond in CONDITIONS_4:
        t_c0 = time.perf_counter()

        if cond == "1_stock_greedy_t0":
            k_rolls = [_batched_pass(kepler_prompts, max_new=288, do_sample=False)]
            a_rolls = [_batched_pass(arc_prompts, max_new=288, do_sample=False)]
        elif cond == "2_high_temp_best_of_4":
            torch.manual_seed(5402)
            k_rolls = [
                _batched_pass(kepler_prompts, max_new=288, do_sample=True, temperature=0.85)
                for _ in range(4)
            ]
            a_rolls = [
                _batched_pass(arc_prompts, max_new=288, do_sample=True, temperature=0.85)
                for _ in range(4)
            ]
        elif cond == "3_single_geodesic_symbolic_z":
            comp_dirs = rays_by_basin["single_composite_symbolic_z"]
            k_rolls = [
                _batched_pass(
                    kepler_prompts, max_new=288, do_sample=False, hook_dirs=comp_dirs, theta=SINGLE_GEODESIC_THETA_PER_LAYER
                )
            ]
            a_rolls = [
                _batched_pass(
                    arc_prompts, max_new=288, do_sample=False, hook_dirs=comp_dirs, theta=SINGLE_GEODESIC_THETA_PER_LAYER
                )
            ]
        elif cond == "4_geodesic_4ray_symbolic_kepler_sweep":
            k_rolls = [
                _batched_pass(
                    kepler_prompts,
                    max_new=288,
                    do_sample=False,
                    hook_dirs=rays_by_basin[b_nm],
                    theta=SWEEP_GEODESIC_THETA_PER_LAYER,
                )
                for b_nm in KEPLER_GEODESIC_BASINS_4
            ]
            a_rolls = [
                _batched_pass(
                    arc_prompts,
                    max_new=288,
                    do_sample=False,
                    hook_dirs=rays_by_basin[b_nm],
                    theta=SWEEP_GEODESIC_THETA_PER_LAYER,
                )
                for b_nm in KEPLER_GEODESIC_BASINS_4
            ]
        else:
            raise ValueError(cond)

        # Score Kepler N = 20 strictly with zero-test-leak in-table residual selection
        kepler_hits = 0
        kepler_oracle_hits = 0
        kepler_valid_r2s: list[float] = []
        kepler_gen_toks: list[int] = []
        kepler_records: list[dict[str, Any]] = []

        for idx_k, k_item in enumerate(kepler_20):
            cand_txts = [r[idx_k][0] for r in k_rolls]
            cand_toks = [r[idx_k][1] for r in k_rolls]
            kepler_gen_toks.append(int(sum(cand_toks)))

            if len(cand_txts) == 1:
                chosen_txt = cand_txts[0]
                sel_meta = {"selected_index": 0}
            else:
                chosen_txt, sel_meta = select_best_kepler_candidate_in_domain(cand_txts, k_item["train_points"])

            ood_ev = evaluate_kepler_symbolic_law(
                chosen_txt, ood_points=k_item["ood_points"], in_domain_points=k_item["train_points"]
            )
            any_pass = any(
                evaluate_kepler_symbolic_law(ct, ood_points=k_item["ood_points"])["success"]
                for ct in cand_txts
            )
            if ood_ev["success"]:
                kepler_hits += 1
            if any_pass:
                kepler_oracle_hits += 1
            if ood_ev["is_finite"] and ood_ev["r2_ood"] > -100.0:
                kepler_valid_r2s.append(max(-1.0, float(ood_ev["r2_ood"])))
            else:
                kepler_valid_r2s.append(-1.0)

            kepler_records.append(
                {
                    "id": k_item["id"],
                    "ground_truth": k_item["ground_truth_formula"],
                    "discovered_formula": sanitize_text_hygiene(ood_ev["formula"][:120]),
                    "selected_ray_or_sample": sel_meta["selected_index"],
                    "r2_in_domain": ood_ev["r2_in_domain"],
                    "r2_ood": ood_ev["r2_ood"],
                    "ood_success": ood_ev["success"],
                    "oracle_pass_in_pool": any_pass,
                }
            )

        # Score ARC-AGI (12) + SAT/CSP (4) = 16 tasks with zero-test-leak demo/clause selection
        arc_hits_12 = 0
        csp_hits_4 = 0
        arc_csp_oracle_hits = 0
        arc_csp_toks: list[int] = []
        arc_csp_records: list[dict[str, Any]] = []

        for idx_a, a_task in enumerate(arc_csp_16):
            cand_txts_a = [r[idx_a][0] for r in a_rolls]
            cand_toks_a = [r[idx_a][1] for r in a_rolls]
            arc_csp_toks.append(int(sum(cand_toks_a)))

            if len(cand_txts_a) == 1:
                chosen_a = cand_txts_a[0]
                sel_a = {"selected_index": 0}
            else:
                chosen_a, sel_a = select_best_arc_csp_candidate_in_domain(cand_txts_a, a_task)

            ev_a = evaluate_arc_csp_task(chosen_a, a_task)
            any_a = any(evaluate_arc_csp_task(ct, a_task)["success"] for ct in cand_txts_a)
            if ev_a["success"]:
                if a_task["task_type"] == "arc_grid":
                    arc_hits_12 += 1
                else:
                    csp_hits_4 += 1
            if any_a:
                arc_csp_oracle_hits += 1

            arc_csp_records.append(
                {
                    "id": a_task["id"],
                    "task_type": a_task["task_type"],
                    "selected_ray_or_sample": sel_a["selected_index"],
                    "train_exact": ev_a["train_exact"],
                    "test_success": ev_a["success"],
                    "oracle_pass_in_pool": any_a,
                    "extracted": sanitize_text_hygiene(ev_a["extracted"]),
                }
            )

        tot_symbolic_16 = arc_hits_12 + csp_hits_4
        tot_combined_36 = kepler_hits + tot_symbolic_16
        wall_s = round(time.perf_counter() - t_c0, 2)

        cond_rep = {
            "condition": cond,
            "kepler_ood_discovery_acc_20": round(kepler_hits / 20.0, 4),
            "kepler_ood_hits_20": kepler_hits,
            "kepler_oracle_pool_acc_20": round(kepler_oracle_hits / 20.0, 4),
            "kepler_mean_clamped_r2_ood": round(float(np.mean(kepler_valid_r2s)), 4),
            "arc_grid_test_acc_12": round(arc_hits_12 / 12.0, 4),
            "csp_sat_acc_4": round(csp_hits_4 / 4.0, 4),
            "symbolic_grid_csp_acc_16": round(tot_symbolic_16 / 16.0, 4),
            "symbolic_grid_csp_hits_16": tot_symbolic_16,
            "symbolic_oracle_pool_acc_16": round(arc_csp_oracle_hits / 16.0, 4),
            "combined_neuro_symbolic_acc_36": round(tot_combined_36 / 36.0, 4),
            "combined_hits_36": tot_combined_36,
            "mean_total_generated_tokens_per_task": round(float(np.mean(kepler_gen_toks + arc_csp_toks)), 2),
            "wall_sec": wall_s,
            "kepler_records_20": kepler_records,
            "arc_csp_records_16": arc_csp_records,
        }
        condition_summaries[cond] = cond_rep
        print(
            f"[Exp54-PartC] {cond:40s} | Kepler 10x-OOD={kepler_hits:2d}/20 ({kepler_hits*5:5.1f}%) | "
            f"ARC+CSP={tot_symbolic_16:2d}/16 ({tot_symbolic_16/16*100:5.1f}%) | "
            f"Total={tot_combined_36:2d}/36 ({tot_combined_36/36*100:5.1f}%) | {wall_s:.1f}s",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "batch_size": BATCH_SIZE_T4,
        "polynomial_degree2_baseline_20": {
            "ood_success_rate_20": 0.0,
            "max_r2_ood": round(max(poly2_r2s), 4),
            "median_r2_ood": round(float(np.median(poly2_r2s)), 4),
        },
        "conditions": condition_summaries,
    }


def run_gpu_expedition_54(output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    ensure_gpu_deps()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live Expedition 54 execution (pass --dry-run on CPU).")

    dev = torch.device("cuda:0")
    cap_major, cap_minor = torch.cuda.get_device_capability(0)
    compute_dtype = torch.float16 if cap_major < 8 else torch.bfloat16
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    gpu_name = torch.cuda.get_device_name(0)

    print(
        f"[Exp54] Starting on {gpu_name} (sm_{cap_major}{cap_minor}, {vram_gib:.2f} GiB VRAM, dtype={compute_dtype})",
        flush=True,
    )

    mapper = SymbolicAbstractionMapper()
    op_corpus = build_symbolic_operator_corpus()
    nuis_bank = build_nuisance_xy_and_anchor_bank()

    species_transfers: dict[str, Any] = {}
    species_op_bases: dict[str, torch.Tensor] = {}
    species_anchors: dict[str, torch.Tensor] = {}
    load_modes: dict[str, str] = {}

    qwen7b_mod: Any = None
    qwen7b_tok: Any = None
    qwen7b_band_bases: dict[int, torch.Tensor] = {}
    qwen7b_exec_ly: int = 21
    qwen7b_exec_band: list[int] = [20, 21, 22, 23]

    # Part A across Qwen-3B, Mistral-7B, and Qwen-7B (keeping Qwen-7B resident for Parts B & C)
    for idx_s, sp_spec in enumerate(PART_A_SPECIES_SPECS):
        tag = sp_spec["tag"]
        t_m0 = time.perf_counter()
        mod, tok, resolved_repo, qmode = load_causal_lm_t4_safe(sp_spec, vram_gib, compute_dtype)
        load_modes[tag] = f"{resolved_repo} ({qmode})"

        tr_rep, u_z_prose, anc_48, band_bases = extract_species_symbolic_profile(
            mod, tok, mapper, op_corpus, nuis_bank, dev
        )
        species_transfers[tag] = tr_rep
        species_op_bases[tag] = u_z_prose
        species_anchors[tag] = anc_48

        fol_acc = tr_rep["transfers"]["prose_to_first_order_logic_smt"]["de_jargoned_lowdin_z_acc"]
        py_acc = tr_rep["transfers"]["prose_to_python_grid_program"]["de_jargoned_lowdin_z_acc"]
        print(
            f"[Exp54-PartA] {tag:26s} | Prose->FOL/SMT={fol_acc*100:5.1f}% | "
            f"Prose->Python/Grid={py_acc*100:5.1f}% (vs 12.5% chance) | {time.perf_counter()-t_m0:.1f}s",
            flush=True,
        )

        if idx_s < len(PART_A_SPECIES_SPECS) - 1:
            del mod, tok
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
        else:
            qwen7b_mod = mod
            qwen7b_tok = tok
            qwen7b_band_bases = band_bases
            qwen7b_exec_ly = int(tr_rep["executive_layer_75pct"])
            qwen7b_exec_band = list(tr_rep["executive_band_4"])

    cross_species_holonomy = mapper.evaluate_cross_species_alignment(species_op_bases, species_anchors)
    q3_m7 = cross_species_holonomy["pairwise_alignment"]["Qwen2.5-3B-Instruct__to__Mistral-7B-Instruct-v0.3"]
    print(
        f"[Exp54-PartA] Cross-Species Qwen-3B -> Mistral-7B Held-Out Cosine={q3_m7['heldout_procrustes_cosine']:.4f} | "
        f"Subspace Cosine={q3_m7['subspace_procrustes_cosine']:.4f}",
        flush=True,
    )

    # Part B: Cross-Science Z-Isomorphism Discovery on Qwen-7B
    part_b_res = run_part_b_cross_science_on_qwen7b(
        qwen7b_mod, qwen7b_tok, qwen7b_exec_ly, species_op_bases["Qwen2.5-7B-Instruct"], dev
    )
    pc = part_b_res["primary_comparison"]
    print(
        f"[Exp54-PartB] Cross-Science 1-of-15 (6.67% chance): Raw X Top1={pc['raw_x_embedding_cosine']['top1_acc']*100:5.1f}% "
        f"Top3={pc['raw_x_embedding_cosine']['top3_acc']*100:5.1f}% -> De-Jargoned Z Top1={pc['de_jargoned_z_abstraction_cosine']['top1_acc']*100:5.1f}% "
        f"Top3={pc['de_jargoned_z_abstraction_cosine']['top3_acc']*100:5.1f}%",
        flush=True,
    )

    # Part C: Kepler 10x-OOD Law Discovery (N=20) + ARC-AGI / CSP (N=16) on Qwen-7B
    eos_q7 = collect_eos_token_ids(qwen7b_mod, qwen7b_tok)
    rays_by_basin, basin_orth_errs = calibrate_qwen7b_geodesic_rays_by_layer(
        qwen7b_mod, qwen7b_tok, qwen7b_exec_band, qwen7b_band_bases, mapper, dev
    )
    part_c_res = run_part_c_kepler_and_arc_csp(
        qwen7b_mod, qwen7b_tok, qwen7b_exec_band, rays_by_basin, eos_q7, dev
    )
    part_c_res["executive_band_layers"] = qwen7b_exec_band
    part_c_res["geodesic_4ray_lowdin_orth_errors"] = basin_orth_errs

    del qwen7b_mod, qwen7b_tok
    gc.collect()
    torch.cuda.empty_cache()

    total_wall = round(time.perf_counter() - t_start, 2)
    payload: dict[str, Any] = {
        "experiment": "54_neuro_symbolic_abstraction_and_kepler_discovery",
        "title": "Neuro-Symbolic ECCS & Kepler Scientific Discovery: Mapping Symbolic AI Abstractions, Cross-Science Z-Isomorphisms & 10x-OOD Governing Law Discovery",
        "hardware": {
            "gpu_name": gpu_name,
            "sm_capability": f"sm_{cap_major}{cap_minor}",
            "vram_gib": round(vram_gib, 2),
            "compute_dtype": str(compute_dtype).replace("torch.", ""),
            "loaded_models": load_modes,
            "total_elapsed_sec": total_wall,
        },
        "part_a_symbolic_ai_abstraction_atlas": {
            "operators_8": list(SYMBOLIC_AI_OPERATORS_8),
            "formalisms_3": list(SYMBOLIC_FORMALISMS_3),
            "cross_formalism_transfer_by_species": species_transfers,
            "cross_species_procrustes_and_holonomy": cross_species_holonomy,
        },
        "part_b_cross_science_z_isomorphism_discovery": part_b_res,
        "part_c_kepler_10x_ood_and_arc_agi_discovery": part_c_res,
    }

    out_path = output_dir / RESULTS_REL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_json = sanitize_text_hygiene(json.dumps(payload, indent=2))
    out_path.write_text(raw_json + "\n", encoding="utf-8")
    print(f"[Exp54] Completed in {total_wall:.1f}s -> saved {out_path} ({len(raw_json)} bytes)", flush=True)
    return payload


def run_gpu_part_c_only(output_dir: Path) -> dict[str, Any]:
    """Fast T4 execution of Part C ONLY on `Qwen2.5-7B-Instruct`, merging into existing JSON if present."""
    t_start = time.perf_counter()
    ensure_gpu_deps()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for --part-c-only.")
    dev = torch.device("cuda")
    cap_major, _ = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
    vram_gib = torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)

    mapper = SymbolicAbstractionMapper()
    op_corpus = build_symbolic_operator_corpus()
    nuis_bank = build_nuisance_xy_and_anchor_bank()
    q7_spec = PART_A_SPECIES_SPECS[-1]
    mod, tok, _, _ = load_causal_lm_t4_safe(q7_spec, vram_gib, compute_dtype)
    tr_rep, _, _, band_bases = extract_species_symbolic_profile(mod, tok, mapper, op_corpus, nuis_bank, dev)
    exec_band = list(tr_rep["executive_band_4"])
    eos_q7 = collect_eos_token_ids(mod, tok)
    rays_by_basin, basin_orth_errs = calibrate_qwen7b_geodesic_rays_by_layer(
        mod, tok, exec_band, band_bases, mapper, dev
    )
    part_c_res = run_part_c_kepler_and_arc_csp(mod, tok, exec_band, rays_by_basin, eos_q7, dev)
    part_c_res["executive_band_layers"] = exec_band
    part_c_res["geodesic_4ray_lowdin_orth_errors"] = basin_orth_errs

    del mod, tok
    gc.collect()
    torch.cuda.empty_cache()

    out_path = output_dir / RESULTS_REL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {"experiment": "54_neuro_symbolic_abstraction_and_kepler_discovery"}
    payload["part_c_kepler_10x_ood_and_arc_agi_discovery"] = part_c_res
    if "hardware" in payload and isinstance(payload["hardware"], dict):
        payload["hardware"]["part_c_rerun_sec"] = round(time.perf_counter() - t_start, 2)
    raw_json = sanitize_text_hygiene(json.dumps(payload, indent=2))
    out_path.write_text(raw_json + "\n", encoding="utf-8")
    print(f"[Exp54-PartC-Only] Completed in {time.perf_counter()-t_start:.1f}s -> updated {out_path}", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    default_out = "/content" if Path("/content").exists() else str(ROOT)
    ap = argparse.ArgumentParser(
        description="Expedition 54: Neuro-Symbolic ECCS & Kepler 10x-OOD Scientific Discovery."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast (<3s) CPU verification of all 20 Kepler laws, Poly-2 OOD failure, and 16 ARC/CSP tasks.",
    )
    ap.add_argument(
        "--part-c-only",
        action="store_true",
        help="Run only Part C (Kepler 20 + ARC/CSP 16) on Qwen2.5-7B-Instruct and merge into existing JSON.",
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default=default_out,
        help="Base output directory for experiments/results/eccs_kepler54_neuro_symbolic_and_law_discovery.json.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    ap = build_arg_parser()
    args, _ = ap.parse_known_args(raw_argv)

    if args.dry_run:
        explicit_out = any(a == "--output-dir" or a.startswith("--output-dir=") for a in raw_argv)
        write_target = (Path(args.output_dir) / RESULTS_REL_PATH) if explicit_out else None
        rep = run_dry_run_verification(write_path=write_target)
        print(json.dumps(rep))
        return 0

    if args.part_c_only:
        run_gpu_part_c_only(Path(args.output_dir))
        return 0

    run_gpu_expedition_54(Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
