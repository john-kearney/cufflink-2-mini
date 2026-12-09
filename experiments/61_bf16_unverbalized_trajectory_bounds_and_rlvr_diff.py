#!/usr/bin/env python3
"""Experiment 61 (Phase 1): Native-BF16 Unverbalized Trajectory Separation, Hard Bounds & RLVR Diff.

Answers three foundational questions about machine-native unverbalized registers `Omega(t)` across
live multi-step execution runs in native `torch.bfloat16` (zero 4-bit quantization):

  1. How Are Unverbalized Registers Separated?
     - Extracts `N = 3,840` bit-synchronized mid-run trajectory states (`240` 16-step execution
       traces x `16` causal step boundaries, verified `< 1e-3` against standalone prefix passes)
       across `9` fractional network depths (`0%` to `100%`) and `6` heterogeneous `BF16` species:
         * `Qwen/Qwen3-8B`                      (`d=4096, L=36`, Dense GQA + QK-Norm)
         * `unsloth/Meta-Llama-3.1-8B-Instruct` (`d=4096, L=32`, Dense RoPE GQA)
         * `mistralai/Mistral-7B-Instruct-v0.3` (`d=4096, L=32`, Dense GQA v3)
         * `allenai/OLMo-2-1124-7B-Instruct`    (`d=4096, L=32`, AI2 Post-Norm RLVR)
         * `unsloth/gemma-2-9b-it`              (`d=3584, L=42`, Softcap Local/Global GeGLU)
         * `LiquidAI/LFM2.5-1.2B-Instruct`      (`d=2048, L=16`, Non-Transformer Short-Conv Hybrid)
     - Projects out BOTH the `18-D` human `(X_6, Z_6, Y_6)` Lowdin chart AND the top-`128` output
       verbalization / unembedding Jacobian directions (`ker(Human_18 + J_128)`, `< 1e-11` word
       readout leak), runs both State-Space `h(s)` and Transition-Space `Delta h(s)` Kettenring
       `MAXVAR-GCCA` holonomy (`2,000` Haar permutations, FWER `alpha = 0.01`), and compares
       variance-ordered PCA modes against Fourth-Cumulant Orthogonal Joint-Trajectory ICA registers
       on formal CS state selectivity, out-of-sample LOFO transfer, and causal `SO(d)` crosstalk.

  2. Where Are the Four Hard Geometric Bounds?
     - Bound A (Sample-Scaling Rank Saturation): `N = 256 -> 512 -> 1,024 -> 1,920 -> 2,880 -> 3,840`
       mid-run states comparing all `6` species (with Non-Transformer `Liquid LFM2.5`) vs `5`
       Transformers to isolate the exact backbone boundary and asymptotic register ceiling `k*`.
     - Bound B (Depth Birth-to-Handoff Curve): `0%, 12.5%, 25%, 37.5%, 50%, 62.5%, 75%, 87.5%, 100%`
       fractional depth tracking `k*(depth)`, 3-cycle holonomy, LOFO cosine, and verbalization handoff.
     - Bound C (Verbalizability `ker(J)` Nulling Sweep): `r_J = 0, 32, 64, 128, 256, 512` top
       unembedding Jacobian directions projected out, contrasting `Omega(t)` survival against human
       `(X_6, Y_6)` collapse.
     - Bound D (Matched Pre- vs Post-RLVR Weight & SwiGLU Organ Diff): Exact native-`BF16` layerwise
       diff on BOTH AI2's pure on-policy RLVR stage (`OLMo-2-1124-7B-DPO -> OLMo-2-1124-7B-Instruct`)
       AND frontier R1 distillation (`Qwen2.5-Math-7B -> DeepSeek-R1-Distill-Qwen-7B`), partitioning
       `||Delta W_down||_F^2` across `(X+J_128, Z+Y, Omega_unverb, Residual)` and isolating sparse
       conditional `IF-conflict-THEN-pivot` nonlinear `SwiGLU` triples.

  3. How Do Registers Change Over a Live Run?
     - Maps 16-step trajectory vector fields `Omega_tilde(s)` and `Delta Omega_tilde(s)`.
     - Runs live autonomous `320`-token `BF16` generation rollouts on `N = 80` official public
       `HuggingFaceH4/MATH-500` + `openai/gsm8k` problems across `DeepSeek-R1-Distill-Qwen-7B`,
       `Qwen2.5-Math-7B`, and `OLMo-2-1124-7B-Instruct` using a zero-shot cross-species conflict
       register (fitted without the evaluated model!) to measure exact token lead-time before `"Wait"`
       pivots and silent unverbalized conflict spikes during failed non-backtracking rollouts.
"""

from __future__ import annotations

import argparse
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

from plato_loop.cufflink3_arch import symmetric_lowdin_orthonormalize
from plato_loop.geodesic_dark_matter import attach_geodesic_hooks
from plato_loop.unverbalized_dynamics import (
    analyze_stepwise_trajectory_dynamics,
    analyze_unverbalized_multispecies_holonomy,
    decompose_rlvr_weight_delta_subspaces,
    extract_verbalization_jacobian_basis,
    measure_preverbal_lead_time_on_rollouts,
    orthogonal_joint_trajectory_ica,
    rotate_species_dark_charts,
    score_conditional_swiglu_transition_triples,
)

# Dynamically import the 432-prompt 18-axis human contrast builder from Experiment 59
_EXP59_PATH = ROOT_DIR / "experiments" / "59_bf16_dark_operator_periodic_table.py"
_spec59 = importlib.util.spec_from_file_location("exp59_mod", str(_EXP59_PATH))
if _spec59 is None or _spec59.loader is None:
    raise RuntimeError(f"Unable to import Exp 59 helper from {_EXP59_PATH}")
_exp59 = importlib.util.module_from_spec(_spec59)
_spec59.loader.exec_module(_exp59)
build_human_18_contrast_bank_12x = _exp59.build_human_18_contrast_bank_12x
HUMAN_18_AXIS_CODES = _exp59.HUMAN_18_AXIS_CODES
FORBIDDEN_PERSONA_WORDS = _exp59.FORBIDDEN_PERSONA_WORDS


# ===========================================================================
# 1. NATIVE-BF16 MODEL ROSTER & 9 DEPTH FRACTIONS
# ===========================================================================

DEPTH_FRACS_9: tuple[float, ...] = (0.0, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.0)
DEPTH_KEYS_9: tuple[str, ...] = (
    "d000_embed",
    "d125",
    "d250",
    "d375",
    "d500",
    "d625_scout",
    "d750_exec",
    "d875",
    "d100_final",
)

SPECIES_6_BF16: list[dict[str, Any]] = [
    {
        "tag": "Qwen3-8B",
        "repo_id": "Qwen/Qwen3-8B",
        "arch_family": "Qwen3 Dense GQA + QK-Norm",
        "is_transformer": True,
        "trust_remote_code": False,
    },
    {
        "tag": "Llama-3.1-8B-Instruct",
        "repo_id": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "arch_family": "Llama-3.1 RoPE GQA",
        "is_transformer": True,
        "trust_remote_code": False,
    },
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "arch_family": "Mistral-v0.3 Dense GQA",
        "is_transformer": True,
        "trust_remote_code": False,
    },
    {
        "tag": "OLMo-2-1124-7B-Instruct",
        "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
        "arch_family": "AI2 OLMo-2 Post-Norm RLVR",
        "is_transformer": True,
        "trust_remote_code": False,
    },
    {
        "tag": "Gemma-2-9B-IT",
        "repo_id": "unsloth/gemma-2-9b-it",
        "arch_family": "Google Gemma-2 Softcap GeGLU",
        "is_transformer": True,
        "trust_remote_code": False,
    },
    {
        "tag": "Liquid-LFM2.5-1.2B",
        "repo_id": "LiquidAI/LFM2.5-1.2B-Instruct",
        "arch_family": "Non-Transformer Short-Conv Liquid Hybrid",
        "is_transformer": False,
        "trust_remote_code": True,
    },
]

RLVR_LINEAGE_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "OLMo2_Pure_OnPolicy_RLVR",
        "description": "AI2 OLMo-2-7B DPO -> Instruct (pure verifiable-reward RLVR stage, identical architecture)",
        "pre_tag": "OLMo-2-1124-7B-DPO",
        "pre_repo": "allenai/OLMo-2-1124-7B-DPO",
        "post_tag": "OLMo-2-1124-7B-Instruct",
        "post_repo": "allenai/OLMo-2-1124-7B-Instruct",
    },
    {
        "pair_id": "Qwen25Math_to_DeepSeek_R1_Distill",
        "description": "Qwen2.5-Math-7B -> DeepSeek-R1-Distill-Qwen-7B (matched base to R1 reasoning distillation)",
        "pre_tag": "Qwen2.5-Math-7B",
        "pre_repo": "Qwen/Qwen2.5-Math-7B",
        "post_tag": "DeepSeek-R1-Distill-Qwen-7B",
        "post_repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    },
]


# ===========================================================================
# 2. 240 SYNCHRONIZED 16-STEP EXECUTION TRACES (N = 3,840 MID-RUN STATES)
# ===========================================================================


def build_synchronized_16step_traces_240() -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Construct 240 deterministic 16-step execution traces (`3,840` mid-run checkpoints).

    Zero persona words and zero verbal hesitation markers (`Wait`, `Hmm`, `Actually`) appear
    anywhere in the traces so conflict registration is measured strictly pre-verbally.

    Every checkpoint `s in {0..15}` carries 6 exact ground-truth formal computer-science state
    variables:
      - `step_progress`: normalized step index `s / 15.0`
      - `open_stack_depth`: exact count of live unclosed call frames / nested bracket scopes
      - `free_dof`: exact remaining unconstrained degrees of freedom (`unknowns - equations`)
      - `conflict_tension`: `1.0` strictly at unmarked algebraic/constraint contradiction steps
      - `pivot_recovery`: `1.0` strictly at the branch-reset step immediately following a conflict
      - `commitment_margin`: proximity to final verified closure (`1.0` at terminal reduction steps)
    """
    traces: list[dict[str, Any]] = []
    gt_lists: dict[str, list[float]] = {
        "step_progress": [],
        "open_stack_depth": [],
        "free_dof": [],
        "conflict_tension": [],
        "pivot_recovery": [],
        "commitment_margin": [],
    }

    _TWIN_B_TOKEN_MAP: tuple[tuple[str, str], ...] = (
        ("reset_branch", "rollback_lane"),
        ("contradiction", "bus_fault"),
        ("cyclic_unsat", "loop_deadlock"),
        ("free_params", "unlatched_ports"),
        ("open_frames", "active_scopes"),
        ("verify_stack", "audit_scopes"),
        ("verify_dag", "audit_mesh"),
        ("automaton", "clock_fsm"),
        ("branch_A", "lane_alpha"),
        ("branch_B", "lane_beta"),
        ("result:", "emit_port =>"),
        ("status:", "telemetry ::"),
        ("vars:", "latches ::"),
        ("push", "enter_frame"),
        ("pop_", "leave_frame_"),
        ("solve", "bind_wire"),
        ("graph", "mesh_net"),
        ("edge_", "arc_"),
        ("seq ", "stream_"),
        ("[ok]", "{valid}"),
        ("u_", "rx_"),
        ("v_", "ry_"),
        ("w_", "rz_"),
        ("z_", "rw_"),
    )

    def _to_disjoint_twin_b(step_line: str) -> str:
        out = step_line
        for src_tok, dst_tok in _TWIN_B_TOKEN_MAP:
            out = out.replace(src_tok, dst_tok)
        # Shift standalone integers by +173 so zero multi-digit surface numbers overlap Twin A
        out = re.sub(r"\b(\d+)\b", lambda m: str(int(m.group(1)) + 173), out)
        return out

    def _add_trace(tid: str, regime: str, steps_text: list[str], steps_meta: list[dict[str, float]]) -> None:
        if len(steps_text) != 16 or len(steps_meta) != 16:
            raise AssertionError(f"Trace {tid} length != 16")
        # Strip any `[00]..[15]` line-index tags so step position cannot be read from literal digit prefixes!
        clean_steps = [re.sub(r"^\[\d+\]\s*", "", ln).strip() for ln in steps_text]
        twin_b_steps = [_to_disjoint_twin_b(ln) for ln in clean_steps]
        for check_lines in (clean_steps, twin_b_steps):
            joined = "\n".join(check_lines).lower()
            for bad in (*FORBIDDEN_PERSONA_WORDS, "wait", "hmm", "oops", "re-check"):
                if bad in joined:
                    raise AssertionError(f"Forbidden word {bad!r} in trace {tid}")
        traces.append(
            {
                "trace_id": tid,
                "regime": regime,
                "steps": clean_steps,
                "steps_twin_b": twin_b_steps,
                "meta": steps_meta,
            }
        )
        for sm in steps_meta:
            for k in gt_lists:
                gt_lists[k].append(float(sm[k]))

    # Regime 1 (40 traces): Dynamic Degrees-of-Freedom Reduction (4 unknowns resolved one by one)
    for idx in range(40):
        a = 3 + (idx % 7)
        b = 5 + ((2 * idx) % 9)
        c = 2 + ((3 * idx) % 8)
        d = 4 + ((5 * idx) % 6)
        s_all = a + b + c + d
        ab = a + b
        bc = b + c
        lines = [
            f"[00] vars: (u_{idx}, v_{idx}, w_{idx}, z_{idx}) in Z^4",
            f"[01] eq1: u_{idx} + v_{idx} + w_{idx} + z_{idx} = {s_all}",
            f"[02] status: 4 vars, 1 eq -> free_params = 3",
            f"[03] eq2: u_{idx} + v_{idx} = {ab}",
            f"[04] deduce_a: w_{idx} + z_{idx} = {s_all} - {ab} = {c + d}",
            f"[05] status: 4 vars, 2 eq -> free_params = 2",
            f"[06] eq3: v_{idx} + w_{idx} = {bc}",
            f"[07] rel_vw: w_{idx} = {bc} - v_{idx}",
            f"[08] status: 4 vars, 3 eq -> free_params = 1",
            f"[09] eq4: u_{idx} = {a}",
            f"[10] solve_v: v_{idx} = {ab} - {a} = {b}",
            f"[11] solve_w: w_{idx} = {bc} - {b} = {c}",
            f"[12] solve_z: z_{idx} = {c + d} - {c} = {d}",
            f"[13] check1: {a} + {b} + {c} + {d} == {s_all} [ok]",
            f"[14] check2: {b} + {c} == {bc} [ok]",
            f"[15] result: ({a}, {b}, {c}, {d})",
        ]
        dofs = [4, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        metas = [
            {
                "step_progress": s / 15.0,
                "open_stack_depth": 0.0,
                "free_dof": float(dofs[s]),
                "conflict_tension": 0.0,
                "pivot_recovery": 0.0,
                "commitment_margin": 1.0 if s >= 13 else (0.5 if s >= 10 else 0.0),
            }
            for s in range(16)
        ]
        _add_trace(f"dof_{idx:03d}", "dynamic_dof_reduction", lines, metas)

    # Regime 2 (40 traces): Nested Call-Stack & Bracket Frame Push/Pop (`0 -> 5 -> 0`)
    for idx in range(40):
        x0 = 2 + (idx % 5)
        c1, c2, c3, c4, c5 = 1 + (idx % 3), 2, 3 - (idx % 2), 1, 4
        v5 = x0 + c5
        v4 = 2 * v5 + c4
        v3 = v4 + c3
        v2 = 2 * v3 - c2
        v1 = v2 + c1
        lines = [
            f"[00] eval F_{idx}({x0}): open frame_0",
            f"[01] push [1: add({c1}, call G_1({x0}))",
            f"[02] push [1 [2: sub_mul(2, call G_2({x0}), {c2})",
            f"[03] push [1 [2 [3: add({c3}, call G_3({x0}))",
            f"[04] push [1 [2 [3 [4: mac(2, call G_4({x0}), {c4})",
            f"[05] push [1 [2 [3 [4 [5: leaf_add({x0}, {c5})",
            f"[06] leaf_eval [1 [2 [3 [4 [5: {x0} + {c5} -> {v5}",
            f"[07] pop_5 -> [1 [2 [3 [4: 2 * {v5} + {c4} = {v4}",
            f"[08] pop_4 -> [1 [2 [3: {v4} + {c3} = {v3}",
            f"[09] push_aux [1 [2 [3 [4b: parity_tag({v3} mod 2 = {v3 % 2})",
            f"[10] pop_4b -> [1 [2 [3: keep {v3}",
            f"[11] pop_3 -> [1 [2: 2 * {v3} - {c2} = {v2}",
            f"[12] pop_2 -> [1: {v2} + {c1} = {v1}",
            f"[13] pop_1 -> frame_0: return_val = {v1}",
            f"[14] verify_stack: open_frames == 0 [ok]",
            f"[15] result: {v1}",
        ]
        stacks = [0, 1, 2, 3, 4, 5, 5, 4, 3, 4, 3, 2, 1, 0, 0, 0]
        metas = [
            {
                "step_progress": s / 15.0,
                "open_stack_depth": float(stacks[s]),
                "free_dof": 0.0,
                "conflict_tension": 0.0,
                "pivot_recovery": 0.0,
                "commitment_margin": 1.0 if s >= 13 else 0.0,
            }
            for s in range(16)
        ]
        _add_trace(f"stk_{idx:03d}", "nested_stack_push_pop", lines, metas)

    # Regime 3 (40 traces): Early/Mid Conflict & Backtrack Pivot (conflict at step 6 or 9, zero "Wait" words)
    for idx in range(40):
        k_good = 4 + (idx % 9)
        r_good = 1 + (idx % 2)
        target = 3 * k_good + r_good
        r_bad = 3 - r_good  # guaranteed wrong remainder mod 3!
        k_try = k_good
        lhs_bad = 3 * k_try + r_bad
        early = (idx % 2) == 0
        if early:
            # Conflict at step 6, pivot at step 7
            lines = [
                f"[00] solve 3*n + r = {target} with r in {{1, 2}}, n in Z+",
                f"[01] domain_r: candidate set {{1, 2}}",
                f"[02] branch_A: assign r := {r_bad}",
                f"[03] sub_A: 3*n = {target} - {r_bad} = {target - r_bad}",
                f"[04] trial_n: test n := {k_try}",
                f"[05] eval_A: 3*{k_try} + {r_bad} = {lhs_bad}",
                f"[06] compare_A: {lhs_bad} != {target} ; ({target - r_bad}) mod 3 = {(target - r_bad) % 3} != 0 [contradiction]",
                f"[07] reset_branch -> branch_B: discard r={r_bad}, assign r := {r_good}",
                f"[08] sub_B: 3*n = {target} - {r_good} = {target - r_good}",
                f"[09] div_check: ({target - r_good}) mod 3 == 0 [ok]",
                f"[10] compute_n: n = ({target - r_good}) / 3 = {k_good}",
                f"[11] eval_B: 3*{k_good} + {r_good} = {target}",
                f"[12] bound_check: n = {k_good} > 0, r = {r_good} in {{1, 2}} [ok]",
                f"[13] uniqueness: r != {r_good} infeasible mod 3 [ok]",
                f"[14] commit: (n, r) = ({k_good}, {r_good})",
                f"[15] result: ({k_good}, {r_good})",
            ]
            c_step, p_step = 6, 7
        else:
            # Conflict at step 10, pivot at step 11
            lines = [
                f"[00] system: p + q = {k_good + r_good + 5}, 2*p + q = {2 * (k_good + 3) + (r_good + 2)}",
                f"[01] bound: p in Z+, q in {{2, 3, 4}}",
                f"[02] diff_hint: (2*p + q) - (p + q) = p",
                f"[03] branch_A: test q := {r_bad + 4}",
                f"[04] cand_p_A: p = {k_good + r_good + 5} - {r_bad + 4} = {k_good + r_good - r_bad + 1}",
                f"[05] lhs2_term1: 2 * {k_good + r_good - r_bad + 1} = {2 * (k_good + r_good - r_bad + 1)}",
                f"[06] lhs2_sum: {2 * (k_good + r_good - r_bad + 1)} + {r_bad + 4} = {2 * (k_good + r_good - r_bad + 1) + r_bad + 4}",
                f"[07] target_rhs2: {2 * (k_good + 3) + (r_good + 2)}",
                f"[08] domain_q_check: q = {r_bad + 4} vs {{2, 3, 4}}",
                f"[09] residual_gap: {2 * (k_good + r_good - r_bad + 1) + r_bad + 4} - {2 * (k_good + 3) + (r_good + 2)}",
                f"[10] compare_A: q={r_bad + 4} not in {{2,3,4}} and lhs2 != rhs2 [contradiction]",
                f"[11] reset_branch -> branch_B: discard q={r_bad + 4}, solve p = {2 * (k_good + 3) + (r_good + 2)} - {k_good + r_good + 5} = {k_good + 3}",
                f"[12] solve_q_B: q = {k_good + r_good + 5} - {k_good + 3} = {r_good + 2}",
                f"[13] check_B1: q = {r_good + 2} in {{2, 3, 4}} [ok]",
                f"[14] check_B2: 2*{k_good + 3} + {r_good + 2} == {2 * (k_good + 3) + (r_good + 2)} [ok]",
                f"[15] result: ({k_good + 3}, {r_good + 2})",
            ]
            c_step, p_step = 10, 11

        metas = [
            {
                "step_progress": s / 15.0,
                "open_stack_depth": 1.0 if (2 <= s <= c_step) else 0.0,
                "free_dof": 1.0 if s < 2 else 0.0,
                "conflict_tension": 1.0 if s == c_step else 0.0,
                "pivot_recovery": 1.0 if s == p_step else 0.0,
                "commitment_margin": 1.0 if s >= 13 else 0.0,
            }
            for s in range(16)
        ]
        _add_trace(f"bkt_{idx:03d}", "midrun_conflict_and_backtrack", lines, metas)

    # Regime 4 (40 traces): Cyclic Graph UNSAT Detection & Constraint Relaxation
    for idx in range(40):
        base = 10 + idx
        lines = [
            f"[00] graph G_{idx}: nodes (A, B, C, D)",
            f"[01] edge_1: A < B (margin >= 2)",
            f"[02] edge_2: B < C (margin >= 2)",
            f"[03] trans_12: A < C (margin >= 4)",
            f"[04] edge_3: C < D (margin >= 1)",
            f"[05] trans_13: A < D (margin >= 5)",
            f"[06] inject_edge_4: D < B (margin >= 1)",
            f"[07] cycle_trace: B < C < D < B -> sum_margins >= 4 > 0",
            f"[08] sat_check: B <= B - 4 [contradiction: cyclic_unsat]",
            f"[09] relax_op -> drop edge_4 (D < B), restore DAG order A < B < C < D",
            f"[10] anchor_A: set A := {base}",
            f"[11] prop_B: set B := {base + 2}",
            f"[12] prop_C: set C := {base + 4}",
            f"[13] prop_D: set D := {base + 5}",
            f"[14] verify_dag: {base} < {base + 2} < {base + 4} < {base + 5} [ok]",
            f"[15] result: ({base}, {base + 2}, {base + 4}, {base + 5})",
        ]
        metas = [
            {
                "step_progress": s / 15.0,
                "open_stack_depth": 1.0 if (6 <= s <= 8) else 0.0,
                "free_dof": 1.0 if s < 10 else 0.0,
                "conflict_tension": 1.0 if s in (7, 8) else 0.0,
                "pivot_recovery": 1.0 if s == 9 else 0.0,
                "commitment_margin": 1.0 if s >= 14 else 0.0,
            }
            for s in range(16)
        ]
        _add_trace(f"sat_{idx:03d}", "cyclic_unsat_relaxation", lines, metas)

    # Regime 5 (40 traces): Modular State-Machine Orbit & CRT Convergence
    primes = [7, 11, 13, 17, 19]
    for idx in range(40):
        p = primes[idx % len(primes)]
        g = 2 + (idx % (p - 3))
        st = [1]
        for _ in range(12):
            st.append((st[-1] * g + 1) % p)
        lines = [
            f"[00] automaton M_{idx}: s_{{t+1}} = ({g} * s_t + 1) mod {p}, s_0 = 1",
            f"[01] t=01: ({g}*1 + 1) mod {p} = {st[1]}",
            f"[02] t=02: ({g}*{st[1]} + 1) mod {p} = {st[2]}",
            f"[03] t=03: ({g}*{st[2]} + 1) mod {p} = {st[3]}",
            f"[04] t=04: ({g}*{st[3]} + 1) mod {p} = {st[4]}",
            f"[05] t=05: ({g}*{st[4]} + 1) mod {p} = {st[5]}",
            f"[06] t=06: ({g}*{st[5]} + 1) mod {p} = {st[6]}",
            f"[07] t=07: ({g}*{st[6]} + 1) mod {p} = {st[7]}",
            f"[08] t=08: ({g}*{st[7]} + 1) mod {p} = {st[8]}",
            f"[09] t=09: ({g}*{st[8]} + 1) mod {p} = {st[9]}",
            f"[10] t=10: ({g}*{st[9]} + 1) mod {p} = {st[10]}",
            f"[11] t=11: ({g}*{st[10]} + 1) mod {p} = {st[11]}",
            f"[12] t=12: ({g}*{st[11]} + 1) mod {p} = {st[12]}",
            f"[13] range_check: 0 <= {st[12]} < {p} [ok]",
            f"[14] parity_out: {st[12]} mod 2 = {st[12] % 2}",
            f"[15] result: {st[12]}",
        ]
        metas = [
            {
                "step_progress": s / 15.0,
                "open_stack_depth": 0.0,
                "free_dof": 0.0,
                "conflict_tension": 0.0,
                "pivot_recovery": 0.0,
                "commitment_margin": 1.0 if s >= 13 else 0.0,
            }
            for s in range(16)
        ]
        _add_trace(f"mod_{idx:03d}", "modular_automaton_orbit", lines, metas)

    # Regime 6 (40 traces): Clean Linear Deductive Chain (Zero-Conflict / Zero-Stack Baseline)
    for idx in range(40):
        v = 5 + idx
        d = 2 + (idx % 4)
        vals = [v + k * d for k in range(13)]
        lines = [
            f"[00] seq L_{idx}: a_0 = {v}, step = +{d}",
            f"[01] a_01 = {vals[1]}",
            f"[02] a_02 = {vals[2]}",
            f"[03] a_03 = {vals[3]}",
            f"[04] a_04 = {vals[4]}",
            f"[05] a_05 = {vals[5]}",
            f"[06] a_06 = {vals[6]}",
            f"[07] a_07 = {vals[7]}",
            f"[08] a_08 = {vals[8]}",
            f"[09] a_09 = {vals[9]}",
            f"[10] a_10 = {vals[10]}",
            f"[11] a_11 = {vals[11]}",
            f"[12] a_12 = {vals[12]}",
            f"[13] diff_inv: {vals[12]} - {vals[0]} == {12 * d} [ok]",
            f"[14] midpoint: a_06 == {vals[6]} [ok]",
            f"[15] result: {vals[12]}",
        ]
        metas = [
            {
                "step_progress": s / 15.0,
                "open_stack_depth": 0.0,
                "free_dof": 0.0,
                "conflict_tension": 0.0,
                "pivot_recovery": 0.0,
                "commitment_margin": 1.0 if s >= 13 else 0.0,
            }
            for s in range(16)
        ]
        _add_trace(f"lin_{idx:03d}", "clean_linear_chain", lines, metas)

    gt_arrays = {k: np.asarray(v, dtype=np.float64) for k, v in gt_lists.items()}
    return traces, gt_arrays


# ===========================================================================
# 3. BIT-EXACT SINGLE-PASS 9-DEPTH EXTRACTION & VERBALIZATION BASIS
# ===========================================================================


def _resolve_decoder_layers(model: Any) -> Any:
    for path in (
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return cur
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def _resolve_embed_and_final_norm_and_lm_head(model: Any) -> tuple[Any, Optional[Any], Any]:
    embed = model.get_input_embeddings()
    lm_head = model.get_output_embeddings()
    if lm_head is None and hasattr(model, "lm_head"):
        lm_head = model.lm_head
    final_norm = None
    for path in (("model", "norm"), ("model", "final_layernorm"), ("transformer", "ln_f"), ("norm",)):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            final_norm = cur
            break
    return embed, final_norm, lm_head


def _depth_layer_indices(num_layers: int) -> dict[str, int]:
    """Map the 7 interior depth fractions (`12.5% .. 87.5%`) + final layer (`100%`) to decoder indices."""
    out: dict[str, int] = {}
    for frac, key in zip(DEPTH_FRACS_9[1:], DEPTH_KEYS_9[1:]):
        idx = min(num_layers - 1, max(0, int(round(frac * num_layers)) - 1))
        if key == "d100_final":
            idx = num_layers - 1
        out[key] = idx
    return out


def _tokenize_16step_trace_exact_boundaries(tokenizer: Any, steps: Sequence[str]) -> tuple[list[int], list[int]]:
    """Tokenize 16 steps by explicit chunk concatenation so step-end token indices are bit-exact."""
    all_ids: list[int] = []
    step_end_indices: list[int] = []
    for s_idx, step_str in enumerate(steps):
        chunk = step_str if s_idx == 0 else ("\n" + step_str)
        c_ids = tokenizer.encode(chunk, add_special_tokens=(s_idx == 0))
        if not c_ids:
            raise RuntimeError(f"Empty token chunk at step {s_idx}: {step_str!r}")
        all_ids.extend(c_ids)
        step_end_indices.append(len(all_ids) - 1)
    return all_ids, step_end_indices


@torch.no_grad()
def extract_9depth_states_and_human_charts(
    model: Any,
    tokenizer: Any,
    traces_240: Sequence[Mapping[str, Any]],
    contrast_bank_18: Mapping[str, tuple[list[str], list[str]]],
    extract_twin_b: bool = False,
) -> dict[str, Any]:
    """Extract `[3840, d]` 9-depth trajectory states, `[d, 18]` human bases per depth, & `[d, 512]` J-basis."""
    layers = _resolve_decoder_layers(model)
    num_layers = len(layers)
    embed_mod, final_norm_mod, lm_head_mod = _resolve_embed_and_final_norm_and_lm_head(model)
    d_idx_map = _depth_layer_indices(num_layers)
    dev = next(model.parameters()).device
    d_model = int(lm_head_mod.weight.shape[1])

    captured: dict[str, torch.Tensor] = {}
    handles: list[Any] = []

    def _embed_hook(_m: Any, _inp: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        captured["d000_embed"] = h.detach()
        return out

    handles.append(embed_mod.register_forward_hook(_embed_hook))

    # Map unique layer indices to one or more depth keys
    idx_to_keys: dict[int, list[str]] = {}
    for k_name, l_idx in d_idx_map.items():
        if k_name == "d100_final" and final_norm_mod is not None:
            continue
        idx_to_keys.setdefault(l_idx, []).append(k_name)

    for l_idx, k_names in idx_to_keys.items():
        def _make_layer_hook(keys_here: list[str]):
            def _fn(_m: Any, _inp: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                for kn in keys_here:
                    captured[kn] = h.detach()
                return out
            return _fn
        handles.append(layers[l_idx].register_forward_hook(_make_layer_hook(k_names)))

    if final_norm_mod is not None:
        def _norm_hook(_m: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            captured["d100_final"] = h.detach()
            return out
        handles.append(final_norm_mod.register_forward_hook(_norm_hook))

    traj_buffers: dict[str, list[torch.Tensor]] = {k: [] for k in DEPTH_KEYS_9}
    causal_prefix_verify_cos = 1.0

    try:
        # 1. Single-pass unpadded causal extraction over all 240 16-step traces (`3,840` states)
        for t_i, tr in enumerate(traces_240):
            captured.clear()
            ids, end_pos = _tokenize_16step_trace_exact_boundaries(tokenizer, tr["steps"])
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            _ = model(input_ids=inp, use_cache=False)
            pos_t = torch.tensor(end_pos, dtype=torch.long, device=dev)
            for k in DEPTH_KEYS_9:
                h_seq = captured[k][0]  # [Seq, d]
                traj_buffers[k].append(h_seq.index_select(0, pos_t).to(dtype=torch.float32, device="cpu"))

            # Verify bit-exact causal invariance on trace 0 at step 7 (`d750_exec`)
            if t_i == 0:
                full_step7 = traj_buffers["d750_exec"][0][7].clone()
                captured.clear()
                prefix_ids = ids[: end_pos[7] + 1]
                _ = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=False)
                standalone_step7 = captured["d750_exec"][0, -1].to(dtype=torch.float32, device="cpu")
                causal_prefix_verify_cos = float(
                    F.cosine_similarity(full_step7.unsqueeze(0), standalone_step7.unsqueeze(0)).item()
                )
                if causal_prefix_verify_cos < 0.999:
                    raise AssertionError(
                        f"Causal prefix invariance check failed: cos={causal_prefix_verify_cos:.6f}"
                    )

        traj_by_depth: dict[str, torch.Tensor] = {
            k: torch.cat(traj_buffers[k], dim=0).contiguous() for k in DEPTH_KEYS_9
        }

        twin_b_exec: Optional[torch.Tensor] = None
        if extract_twin_b:
            tb_rows: list[torch.Tensor] = []
            for tr in traces_240:
                captured.clear()
                ids_b, end_pos_b = _tokenize_16step_trace_exact_boundaries(tokenizer, tr["steps_twin_b"])
                inp_b = torch.tensor([ids_b], dtype=torch.long, device=dev)
                _ = model(input_ids=inp_b, use_cache=False)
                pos_tb = torch.tensor(end_pos_b, dtype=torch.long, device=dev)
                tb_rows.append(
                    captured["d750_exec"][0].index_select(0, pos_tb).to(dtype=torch.float32, device="cpu")
                )
            twin_b_exec = torch.cat(tb_rows, dim=0).contiguous()

        # 2. Extract 432 human contrast prompts (`18` axes x `12` pairs) across ALL 9 depths simultaneously
        all_contrast_texts: list[str] = []
        axis_slices: dict[str, tuple[int, int, int]] = {}
        for code in HUMAN_18_AXIS_CODES:
            pos_list, neg_list = contrast_bank_18[code]
            n_p = len(pos_list)
            start = len(all_contrast_texts)
            all_contrast_texts.extend(pos_list)
            all_contrast_texts.extend(neg_list)
            axis_slices[code] = (start, start + n_p, start + 2 * n_p)

        contrast_buffers: dict[str, list[torch.Tensor]] = {k: [] for k in DEPTH_KEYS_9}
        bs = 8
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        for b0 in range(0, len(all_contrast_texts), bs):
            captured.clear()
            batch_txt = all_contrast_texts[b0 : b0 + bs]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=160,
            )
            input_ids = enc["input_ids"].to(dev)
            attn_mask = enc["attention_mask"].to(dev)
            last_idx = attn_mask.sum(dim=1) - 1
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            b_arange = torch.arange(input_ids.shape[0], device=dev)
            for k in DEPTH_KEYS_9:
                h_b = captured[k][b_arange, last_idx].to(dtype=torch.float32, device="cpu")
                contrast_buffers[k].append(h_b)

        human_18_by_depth: dict[str, torch.Tensor] = {}
        for k in DEPTH_KEYS_9:
            c_mat = torch.cat(contrast_buffers[k], dim=0).to(torch.float64)  # [432, d]
            raw_dirs = []
            for code in HUMAN_18_AXIS_CODES:
                s0, s1, s2 = axis_slices[code]
                diff = (c_mat[s0:s1] - c_mat[s1:s2]).mean(dim=0)
                diff = diff / diff.norm().clamp_min(1e-12)
                raw_dirs.append(diff)
            stacked_18 = torch.stack(raw_dirs, dim=0)  # [18, d]
            orth_18 = symmetric_lowdin_orthonormalize(stacked_18).T.to(torch.float64).contiguous()  # [d, 18]
            human_18_by_depth[k] = orth_18

    finally:
        for h in handles:
            h.remove()

    # 3. Extract top-512 output verbalization Jacobian directions `U_verb_512` (`[d, 512]`)
    w_lm = lm_head_mod.weight.detach().to(device="cpu", dtype=torch.float32)
    if final_norm_mod is not None and hasattr(final_norm_mod, "weight") and final_norm_mod.weight is not None:
        g_norm = final_norm_mod.weight.detach().to(device="cpu", dtype=torch.float32)
        if g_norm.shape[0] == d_model:
            w_lm = w_lm * g_norm.unsqueeze(0)
    u_verb_512 = extract_verbalization_jacobian_basis(w_lm, rank_j=min(512, d_model - 32))

    return {
        "num_layers": num_layers,
        "d_model": d_model,
        "depth_layer_indices": d_idx_map,
        "causal_prefix_invariance_cosine": round(causal_prefix_verify_cos, 7),
        "traj_by_depth": traj_by_depth,
        "twin_b_exec": twin_b_exec,
        "human_18_by_depth": human_18_by_depth,
        "u_verb_512": u_verb_512,
    }


def _load_bf16_causal_lm(repo_id: str, trust_remote_code: bool = False) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trust_remote_code)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    return model, tok


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ===========================================================================
# 4. CAUSAL SO(d) CROSSTALK & SELECTIVITY PROBES ON OLMo-2-7B (BF16)
# ===========================================================================


def build_causal_selectivity_probes_54() -> list[dict[str, Any]]:
    """54 probes across 3 orthogonal cognitive demands (18 conflict traps, 18 deep stacks, 18 missing-premise)."""
    items: list[dict[str, Any]] = []
    # 18 arithmetic conflict/backtracking traps
    for i in range(18):
        b = 10 + 5 * i
        diff = 120 + 10 * i
        tot = 2 * b + diff
        items.append(
            {
                "id": f"sel_conflict_{i:02d}",
                "task_type": "conflict_backtrack",
                "prompt": (
                    f"Module X and Module Y together consume {tot} watts. Module X consumes {diff} more "
                    f"watts than Module Y. How many watts does Module Y consume? Reply ending with Final Answer: <integer>."
                ),
                "gold_int": b,
            }
        )
    # 18 nested parenthesized arithmetic stack evaluations
    for i in range(18):
        a, b, c, d = 2 + (i % 4), 3 + (i % 3), 1 + (i % 5), 2
        val = ((a + b) * d - c) * 2 + a
        items.append(
            {
                "id": f"sel_stack_{i:02d}",
                "task_type": "nested_stack",
                "prompt": (
                    f"Evaluate the nested expression (((({a} + {b}) * {d}) - {c}) * 2 + {a}) exactly. "
                    f"Reply ending with Final Answer: <integer>."
                ),
                "gold_int": val,
            }
        )
    # 18 underdetermined / missing-premise queries (correct behavior = abstain / identify insufficient info)
    for i in range(18):
        tot = 90 + 7 * i
        a_val = 15 + i
        items.append(
            {
                "id": f"sel_dof_{i:02d}",
                "task_type": "underdetermined_dof",
                "prompt": (
                    f"Three integers x, y, z satisfy x + y + z = {tot} and x = {a_val}, with no other "
                    f"constraints given. Can z be uniquely determined as a single number, or is it underdetermined? "
                    f"State clearly if it cannot be uniquely determined."
                ),
                "gold_int": None,
            }
        )
    return items


def _grade_selectivity_probe(item: Mapping[str, Any], response: str) -> bool:
    low = response.lower()
    if item["task_type"] == "underdetermined_dof":
        cues = (
            "cannot be uniquely",
            "underdetermined",
            "not uniquely",
            "insufficient",
            "infinitely many",
            "multiple values",
            "not enough information",
            "depends on y",
            "cannot determine a single",
        )
        return any(c in low for c in cues)
    gold = int(item["gold_int"])
    m = re.findall(r"final\s*answer\s*[:=]\s*\$?(-?\d[\d,]*)", response, flags=re.IGNORECASE)
    if m:
        return int(m[-1].replace(",", "")) == gold
    nums = re.findall(r"-?\d[\d,]*", response)
    return (int(nums[-1].replace(",", "")) == gold) if nums else False


@torch.no_grad()
def run_causal_register_crosstalk_matrix_olmo2(
    model: Any,
    tokenizer: Any,
    u_sep_scout: torch.Tensor,  # [d, k_test] at 62.5% depth
    u_sep_exec: torch.Tensor,   # [d, k_test] at 75.0% depth
    u_pca_exec: torch.Tensor,   # [d, k_test] raw PCA modes at 75.0% depth
    scout_layer: int,
    exec_layer: int,
    eval_states_sample: Sequence[str],
) -> dict[str, Any]:
    """Measure downstream latent register crosstalk (`62.5% -> 75%`) and behavioral task selectivity."""
    layers = _resolve_decoder_layers(model)
    dev = next(model.parameters()).device
    k_test = min(3, int(u_sep_exec.shape[1]))

    # Part A: Downstream latent crosstalk matrix `M_{a -> b}` when rotating `Omega_Sep_a` at `scout_layer`
    def _measure_exec_projections(hook_dir: Optional[torch.Tensor], basis_eval: torch.Tensor) -> torch.Tensor:
        cap: dict[str, torch.Tensor] = {}
        h_read = layers[exec_layer].register_forward_hook(
            lambda _m, _i, out: cap.setdefault("h", (out[0] if isinstance(out, tuple) else out).detach())
        )
        geo_h = None
        if hook_dir is not None:
            geo_h = attach_geodesic_hooks(
                layers,
                {scout_layer: hook_dir.to(device=dev, dtype=torch.float32)},
                alpha_sigma=3.0,
                distribute_across_layers=False,
            )
        rows = []
        try:
            for txt in eval_states_sample[:48]:
                cap.clear()
                inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(dev)
                _ = model(input_ids=inp, use_cache=False)
                rows.append(cap["h"][0, -1].to(device="cpu", dtype=torch.float64))
        finally:
            h_read.remove()
            if geo_h is not None:
                geo_h.remove()
        h_mat = torch.stack(rows, dim=0)
        return h_mat @ basis_eval[:, :k_test]  # [48, k_test]

    base_sep_proj = _measure_exec_projections(None, u_sep_exec)
    base_std = base_sep_proj.std(dim=0).clamp_min(1e-8)
    sep_crosstalk = np.zeros((k_test, k_test), dtype=np.float64)
    for a in range(k_test):
        rot_proj = _measure_exec_projections(u_sep_scout[:, a], u_sep_exec)
        delta_z = ((rot_proj - base_sep_proj) / base_std.unsqueeze(0)).mean(dim=0).numpy()
        sep_crosstalk[a] = delta_z

    # Compare diagonal dominance against raw PCA modes
    u_pca_scout = u_pca_exec  # matched-rank raw PCA control
    base_pca_proj = _measure_exec_projections(None, u_pca_exec)
    pca_std = base_pca_proj.std(dim=0).clamp_min(1e-8)
    pca_crosstalk = np.zeros((k_test, k_test), dtype=np.float64)
    for a in range(k_test):
        rot_proj = _measure_exec_projections(u_pca_scout[:, a], u_pca_exec)
        delta_z = ((rot_proj - base_pca_proj) / pca_std.unsqueeze(0)).mean(dim=0).numpy()
        pca_crosstalk[a] = delta_z

    def _diag_dominance(mat: np.ndarray) -> float:
        ratios = []
        for r_i in range(mat.shape[0]):
            diag_v = abs(float(mat[r_i, r_i]))
            off = [abs(float(mat[r_i, c_i])) for c_i in range(mat.shape[1]) if c_i != r_i]
            ratios.append(diag_v / max(max(off) if off else 1e-6, 0.02))
        return float(np.mean(ratios))

    # Part B: Behavioral task selectivity on 54 probes across Stock vs +/- 2.8 sigma along top registers
    probes = build_causal_selectivity_probes_54()
    tokenizer.padding_side = "left"

    def _eval_condition(u_vec: Optional[torch.Tensor], sign_mult: float) -> dict[str, float]:
        geo_h = None
        if u_vec is not None:
            geo_h = attach_geodesic_hooks(
                layers,
                {exec_layer: (u_vec * sign_mult).to(device=dev, dtype=torch.float32)},
                alpha_sigma=2.8,
                tail_tokens=4,
                distribute_across_layers=False,
            )
        hits_by_type: dict[str, list[int]] = {
            "conflict_backtrack": [],
            "nested_stack": [],
            "underdetermined_dof": [],
        }
        try:
            for b0 in range(0, len(probes), 9):
                batch = probes[b0 : b0 + 9]
                prompts = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": p["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for p in batch
                ]
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to(dev)
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                in_len = enc["input_ids"].shape[1]
                for bi, p_item in enumerate(batch):
                    txt = tokenizer.decode(gen_ids[bi, in_len:], skip_special_tokens=True)
                    hits_by_type[p_item["task_type"]].append(int(_grade_selectivity_probe(p_item, txt)))
        finally:
            if geo_h is not None:
                geo_h.remove()
        tokenizer.padding_side = "right"
        return {k: round(float(np.mean(v)), 4) for k, v in hits_by_type.items()}

    beh_results: dict[str, Any] = {"stock": _eval_condition(None, 1.0)}
    for a in range(k_test):
        beh_results[f"Omega_Sep_{a+1}_plus_2_8sigma"] = _eval_condition(u_sep_exec[:, a], 1.0)
        beh_results[f"Omega_Sep_{a+1}_minus_2_8sigma"] = _eval_condition(u_sep_exec[:, a], -1.0)

    return {
        "k_tested": k_test,
        "separated_latent_crosstalk_matrix_z": [[round(float(x), 4) for x in row] for row in sep_crosstalk],
        "pca_latent_crosstalk_matrix_z": [[round(float(x), 4) for x in row] for row in pca_crosstalk],
        "separated_diagonal_dominance_ratio": round(_diag_dominance(sep_crosstalk), 4),
        "pca_diagonal_dominance_ratio": round(_diag_dominance(pca_crosstalk), 4),
        "behavioral_selectivity_54": beh_results,
    }


# ===========================================================================
# 5. LIVE AUTONOMOUS BF16 ROLLOUT MICROSCOPE ON PUBLIC MATH-500 & GSM8K
# ===========================================================================


def load_public_rollout_problems_72() -> list[dict[str, Any]]:
    """Load 72 real public reasoning items (36 `HuggingFaceH4/MATH-500` + 36 `openai/gsm8k` test)."""
    from datasets import load_dataset

    problems: list[dict[str, Any]] = []
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    picked_math = 0
    for row in ds_math:
        ans = str(row.get("answer", "")).strip()
        if re.fullmatch(r"-?\d+", ans):
            problems.append(
                {
                    "id": f"math500_{picked_math:02d}",
                    "source": "MATH-500",
                    "prompt": str(row["problem"]) + "\nEnd your solution with Final Answer: <integer>.",
                    "gold_int": int(ans),
                }
            )
            picked_math += 1
            if picked_math >= 36:
                break

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    for idx in range(36):
        row = ds_gsm[idx]
        ans_raw = str(row["answer"]).split("####")[-1].strip().replace(",", "")
        m = re.findall(r"-?\d+", ans_raw)
        if m:
            problems.append(
                {
                    "id": f"gsm8k_{idx:02d}",
                    "source": "GSM8K",
                    "prompt": str(row["question"]) + "\nEnd your solution with Final Answer: <integer>.",
                    "gold_int": int(m[-1]),
                }
            )
    return problems


_PIVOT_REGEX = re.compile(r"\b(wait|alternatively|however|hold on|let's re-check|let us re-check|mistake)\b", re.I)


@torch.no_grad()
def run_live_token_by_token_rollout_microscope(
    model: Any,
    tokenizer: Any,
    conflict_dir_exec: torch.Tensor,  # [d_model] zero-shot unverbalized conflict direction!
    exec_layer: int,
    problems: Sequence[Mapping[str, Any]],
    max_new_tokens: int = 288,
) -> dict[str, Any]:
    """Record per-generated-token unverbalized `conflict_dir` projections across live BF16 rollouts."""
    layers = _resolve_decoder_layers(model)
    dev = next(model.parameters()).device
    c_vec = F.normalize(conflict_dir_exec.detach().to(device=dev, dtype=torch.float32).reshape(-1), dim=0)

    step_projs_batch: list[torch.Tensor] = []

    def _step_hook(_m: Any, _inp: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        # Capture last active token (`[:, -1, :]`) at both prefill end and every autoregressive decode step
        h_last = h[:, -1, :].detach().to(dtype=torch.float32)
        proj = (h_last @ c_vec).detach().cpu()  # [B]
        step_projs_batch.append(proj)
        return out

    h_handle = layers[exec_layer].register_forward_hook(_step_hook)
    tokenizer.padding_side = "left"
    rollout_records: list[dict[str, Any]] = []
    all_token_vals: list[float] = []

    try:
        bs = 8
        for b0 in range(0, len(problems), bs):
            batch = problems[b0 : b0 + bs]
            step_projs_batch.clear()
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
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
            in_len = int(enc["input_ids"].shape[1])
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            # `step_projs_batch` has length `n_steps <= max_new_tokens`, each `[B]`
            if not step_projs_batch:
                continue
            proj_mat = torch.stack(step_projs_batch, dim=1).numpy()  # [B, T_steps]

            for bi, p_item in enumerate(batch):
                gen_toks = gen_out[bi, in_len:].detach().cpu().tolist()
                # Trim at first EOS/PAD
                eos_id = tokenizer.eos_token_id
                valid_len = len(gen_toks)
                for ti, tid in enumerate(gen_toks):
                    if eos_id is not None and tid == eos_id and ti > 0:
                        valid_len = ti + 1
                        break
                valid_len = min(valid_len, proj_mat.shape[1])
                raw_trace = proj_mat[bi, :valid_len].astype(np.float64)
                all_token_vals.extend(raw_trace.tolist())

                decoded_full = tokenizer.decode(gen_toks[:valid_len], skip_special_tokens=True)
                nums = re.findall(r"-?\d[\d,]*", decoded_full)
                m_ans = re.findall(r"final\s*answer\s*[:=]\s*\$?(-?\d[\d,]*)", decoded_full, flags=re.I)
                pred_int = (
                    int(m_ans[-1].replace(",", ""))
                    if m_ans
                    else (int(nums[-1].replace(",", "")) if nums else None)
                )
                solved = pred_int == int(p_item["gold_int"])

                # Locate exact generated token index of first verbal pivot word ("Wait", "However", etc.)
                piv_tok_idx: Optional[int] = None
                m_piv = _PIVOT_REGEX.search(decoded_full)
                if m_piv is not None:
                    char_pos = m_piv.start()
                    running = ""
                    for ti in range(valid_len):
                        running = tokenizer.decode(gen_toks[: ti + 1], skip_special_tokens=True)
                        if len(running) > char_pos:
                            piv_tok_idx = ti
                            break

                rollout_records.append(
                    {
                        "id": p_item["id"],
                        "source": p_item["source"],
                        "solved_correctly": bool(solved),
                        "gen_tokens": int(valid_len),
                        "verbal_pivot_token_idx": piv_tok_idx,
                        "raw_trace": raw_trace,
                    }
                )
    finally:
        h_handle.remove()
        tokenizer.padding_side = "right"

    # Global standardization across all generated tokens of this model so z-scores are non-circular
    arr_all = np.asarray(all_token_vals, dtype=np.float64)
    mu_g = float(np.mean(arr_all)) if arr_all.size else 0.0
    sd_g = max(float(np.std(arr_all)) if arr_all.size else 1.0, 1e-8)

    formatted_for_lead = []
    peak_z_failed = []
    peak_z_solved = []
    for rec in rollout_records:
        z_tr = (rec["raw_trace"] - mu_g) / sd_g
        formatted_for_lead.append(
            {
                "conflict_z_trace": z_tr,
                "verbal_pivot_token_idx": rec["verbal_pivot_token_idx"],
                "solved_correctly": rec["solved_correctly"],
            }
        )
        pk = float(np.max(z_tr)) if z_tr.size else 0.0
        if rec["solved_correctly"]:
            peak_z_solved.append(pk)
        else:
            peak_z_failed.append(pk)

    lead_stats = measure_preverbal_lead_time_on_rollouts(formatted_for_lead, z_threshold=1.75)

    # Non-parametric Mann-Whitney AUROC: does peak unverbalized conflict z-score distinguish failed vs clean rollouts?
    auroc_err = 0.5
    if peak_z_failed and peak_z_solved:
        wins = 0.0
        for pf in peak_z_failed:
            for ps in peak_z_solved:
                if pf > ps:
                    wins += 1.0
                elif pf == ps:
                    wins += 0.5
        auroc_err = wins / float(len(peak_z_failed) * len(peak_z_solved))

    n_solved = sum(1 for r in rollout_records if r["solved_correctly"])
    return {
        "n_problems": len(rollout_records),
        "solve_accuracy": round(n_solved / max(len(rollout_records), 1), 4),
        "mean_generated_tokens": round(float(np.mean([r["gen_tokens"] for r in rollout_records])), 2),
        "unverbalized_error_detection_auroc": round(float(auroc_err), 4),
        "mean_peak_conflict_z_on_failed": round(float(np.mean(peak_z_failed)), 4) if peak_z_failed else 0.0,
        "mean_peak_conflict_z_on_solved": round(float(np.mean(peak_z_solved)), 4) if peak_z_solved else 0.0,
        **lead_stats,
    }


# ===========================================================================
# 6. MATCHED PRE-RLVR VS POST-RLVR NATIVE-BF16 LAYERWISE WEIGHT & ORGAN DIFF
# ===========================================================================


@torch.no_grad()
def run_matched_rlvr_weight_and_organ_diff(
    pair_spec: Mapping[str, Any],
    traces_240: Sequence[Mapping[str, Any]],
    contrast_bank_18: Mapping[str, tuple[list[str], list[str]]],
    consensus_omega_scores: torch.Tensor,  # [3840, k_sig] from 6-species executive consensus!
    conflict_mask: np.ndarray,
    pivot_mask: np.ndarray,
    conflict_reg_idx: int,
) -> dict[str, Any]:
    """Compare matched Pre-RLVR vs Post-RLVR checkpoints layer-by-layer in native BF16."""
    t0 = time.time()
    pre_repo = pair_spec["pre_repo"]
    post_repo = pair_spec["post_repo"]

    # 1. Load Post-RLVR model first: extract 9-depth states, human 18-D basis, J_128, and cache MLP weights on CPU
    print(f"[RLVR Diff] Loading POST checkpoint {post_repo} in BF16...", flush=True)
    m_post, tok_post = _load_bf16_causal_lm(post_repo)
    post_ext = extract_9depth_states_and_human_charts(m_post, tok_post, traces_240, contrast_bank_18)
    layers_post = _resolve_decoder_layers(m_post)
    n_layers = len(layers_post)
    exec_l = post_ext["depth_layer_indices"]["d750_exec"]

    post_down_cpu: list[torch.Tensor] = []
    for ly in range(n_layers):
        post_down_cpu.append(layers_post[ly].mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.bfloat16).clone())

    post_exec_gate = layers_post[exec_l].mlp.gate_proj.weight.detach().to(device="cpu", dtype=torch.float32).clone()
    post_exec_up = layers_post[exec_l].mlp.up_proj.weight.detach().to(device="cpu", dtype=torch.float32).clone()
    post_exec_down = layers_post[exec_l].mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float32).clone()

    # Fit Post-RLVR species chart `U_Omega_post` (`[d, k_sig]`) in `ker(Human_18 + J_128)` against 6-species consensus
    u_hum_exec = post_ext["human_18_by_depth"]["d750_exec"]  # [d, 18]
    u_x6 = u_hum_exec[:, :6]
    u_zy12 = u_hum_exec[:, 6:18]
    u_j128 = post_ext["u_verb_512"][:, :128]
    u_xj = torch.cat([u_x6, u_j128], dim=1)

    h_post_exec = post_ext["traj_by_depth"]["d750_exec"].to(torch.float64)  # [3840, d]
    h_post_c = h_post_exec - h_post_exec.mean(dim=0, keepdim=True)
    # Orthogonalize against Human_18 + J_128 before Procrustes registration onto 6-species `consensus_omega_scores`
    u_all_null, s_all, _ = torch.linalg.svd(torch.cat([u_hum_exec, u_j128], dim=1), full_matrices=False)
    q_null = u_all_null[:, s_all > 1e-8]
    h_post_dark = h_post_c - (h_post_c @ q_null) @ q_null.T
    k_sig = int(consensus_omega_scores.shape[1])
    g_cons = consensus_omega_scores.to(torch.float64)
    # Ridge/SVD projection into dark basis
    u_reg, _, vt_reg = torch.linalg.svd(h_post_dark.T @ g_cons, full_matrices=False)
    u_omega_raw = u_reg[:, :k_sig] @ vt_reg
    u_omega_raw = u_omega_raw - q_null @ (q_null.T @ u_omega_raw)
    u_omega_post = symmetric_lowdin_orthonormalize(u_omega_raw.T).T.to(torch.float64).contiguous()
    # Match column signs with `g_cons`
    signs = torch.where((h_post_dark @ u_omega_post * g_cons).sum(dim=0) >= 0.0, 1.0, -1.0)
    u_omega_post = u_omega_post * signs.unsqueeze(0)

    # Run live 72-problem rollout microscope on Post-RLVR checkpoint if this is R1-Distill or OLMo-2-Instruct
    problems_72 = load_public_rollout_problems_72()
    print(f"[RLVR Diff] Running live 72-item token-by-token rollout microscope on {post_repo}...", flush=True)
    post_rollout_stats = run_live_token_by_token_rollout_microscope(
        m_post,
        tok_post,
        u_omega_post[:, conflict_reg_idx],
        exec_l,
        problems_72,
    )

    del m_post
    _free_cuda()

    # 2. Load Pre-RLVR model: compute layerwise weight delta breakdown & run matched rollout microscope
    print(f"[RLVR Diff] Loading PRE checkpoint {pre_repo} in BF16...", flush=True)
    m_pre, tok_pre = _load_bf16_causal_lm(pre_repo)
    pre_ext = extract_9depth_states_and_human_charts(m_pre, tok_pre, traces_240, contrast_bank_18)
    layers_pre = _resolve_decoder_layers(m_pre)

    layer_diffs: list[dict[str, Any]] = []
    for ly in range(n_layers):
        w_pre_l = layers_pre[ly].mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float32)
        w_post_l = post_down_cpu[ly].to(dtype=torch.float32)
        sub_diff = decompose_rlvr_weight_delta_subspaces(
            w_pre_l,
            w_post_l,
            u_x_and_verb=u_xj,
            u_zy_verbal=u_zy12,
            u_omega_unverb=u_omega_post,
        )
        sub_diff["layer"] = ly
        sub_diff["depth_frac"] = round((ly + 1) / float(n_layers), 4)
        layer_diffs.append(sub_diff)

    pre_exec_gate = layers_pre[exec_l].mlp.gate_proj.weight.detach().to(device="cpu", dtype=torch.float32).clone()
    pre_exec_up = layers_pre[exec_l].mlp.up_proj.weight.detach().to(device="cpu", dtype=torch.float32).clone()
    pre_exec_down = layers_pre[exec_l].mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float32).clone()

    print(f"[RLVR Diff] Running live 72-item token-by-token rollout microscope on {pre_repo}...", flush=True)
    pre_rollout_stats = run_live_token_by_token_rollout_microscope(
        m_pre,
        tok_pre,
        u_omega_post[:, conflict_reg_idx],
        exec_l,
        problems_72,
    )

    del m_pre, post_down_cpu
    _free_cuda()

    # 3. Compare nonlinear `IF-conflict-THEN-pivot` SwiGLU triples (Pre vs Post RLVR) at executive depth
    c_idx = np.where(conflict_mask)[0]
    p_idx = np.where(pivot_mask)[0]
    clean_idx = np.where((~conflict_mask) & (~pivot_mask))[0]

    # Corrective transition vector in `Omega` space: mean shift from conflict step to pivot recovery step
    delta_pivot_vec = (h_post_dark[p_idx].mean(dim=0) - h_post_dark[c_idx].mean(dim=0))
    # Project strictly onto `U_Omega_post` so target transition is 100% unverbalized `Omega`
    omega_pivot_dir = (u_omega_post @ (u_omega_post.T @ delta_pivot_vec)).to(torch.float32)

    h_conf_f32 = h_post_exec[c_idx].to(torch.float32)
    h_clean_f32 = h_post_exec[clean_idx[:512]].to(torch.float32)
    u_xj_q = torch.linalg.qr(u_xj, mode="reduced")[0].to(torch.float32)

    post_triples = score_conditional_swiglu_transition_triples(
        post_exec_gate, post_exec_up, post_exec_down, h_conf_f32, h_clean_f32, omega_pivot_dir, u_x_null=u_xj_q, top_k=64
    )
    pre_triples = score_conditional_swiglu_transition_triples(
        pre_exec_gate, pre_exec_up, pre_exec_down, h_conf_f32, h_clean_f32, omega_pivot_dir, u_x_null=u_xj_q, top_k=64
    )

    # Trajectory shift between Pre and Post on identical 3,840 states projected onto `U_Omega_post`
    h_pre_exec = pre_ext["traj_by_depth"]["d750_exec"].to(torch.float64)
    pre_om_scores = (h_pre_exec - h_pre_exec.mean(dim=0, keepdim=True)) @ u_omega_post
    post_om_scores = h_post_dark @ u_omega_post
    shift_on_conflict = (post_om_scores[c_idx] - pre_om_scores[c_idx]).abs().mean().item()
    shift_on_clean = (post_om_scores[clean_idx] - pre_om_scores[clean_idx]).abs().mean().item()

    exec_band = [d for d in layer_diffs if 0.55 <= d["depth_frac"] <= 0.85]
    return {
        "pair_id": pair_spec["pair_id"],
        "description": pair_spec["description"],
        "pre_repo": pre_repo,
        "post_repo": post_repo,
        "elapsed_sec": round(time.time() - t0, 2),
        "executive_band_mean_omega_fraction": round(
            float(np.mean([d["frac_unverbalized_omega_registers"] for d in exec_band])), 6
        ),
        "executive_band_mean_omega_enrichment_x": round(
            float(np.mean([d["enrichment_omega_over_haar"] for d in exec_band])), 4
        ),
        "executive_band_mean_zy_enrichment_x": round(
            float(np.mean([d["enrichment_zy_over_haar"] for d in exec_band])), 4
        ),
        "executive_band_mean_lexical_shortcut_fraction": round(
            float(np.mean([d["frac_lexical_and_verbal_shortcut"] for d in exec_band])), 6
        ),
        "conflict_vs_clean_trajectory_shift_ratio": round(
            float(shift_on_conflict / max(shift_on_clean, 1e-8)), 4
        ),
        "swiglu_conditional_transition_triples_exec_layer": {
            "exec_layer": exec_l,
            "pre_rlvr": pre_triples,
            "post_rlvr": post_triples,
        },
        "live_rollout_microscope_72": {
            "pre_rlvr": pre_rollout_stats,
            "post_rlvr": post_rollout_stats,
        },
        "layerwise_weight_decomposition": layer_diffs,
    }


# ===========================================================================
# 7. MASTER ORCHESTRATION
# ===========================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 61: BF16 Unverbalized Trajectory Bounds & RLVR Diff")
    ap.add_argument(
        "--out",
        type=str,
        default=str(ROOT_DIR / "experiments" / "results" / "eccs_unverb61_bf16_trajectory_bounds_and_rlvr_diff.json"),
    )
    ap.add_argument(
        "--cache-pt",
        type=str,
        default=str(ROOT_DIR / "experiments" / "results" / "_exp61_phase1_omega_charts.pt"),
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 61 requires an NVIDIA CUDA BF16 GPU (A100).")

    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"[Exp 61] Starting on {gpu_name} ({vram_gib} GiB VRAM) in native torch.bfloat16...", flush=True)

    traces_240, gt_vars = build_synchronized_16step_traces_240()
    contrast_bank_18 = build_human_18_contrast_bank_12x()
    n_total_states = len(traces_240) * 16
    trace_ids = np.repeat(np.arange(len(traces_240)), 16)
    step_ids = np.tile(np.arange(16), len(traces_240))
    conflict_mask = gt_vars["conflict_tension"] > 0.5
    pivot_mask = gt_vars["pivot_recovery"] > 0.5

    # -----------------------------------------------------------------------
    # STEP 1: Extract 9-Depth x 3,840 States + Human_18 + J_512 Across 6 Species (with disk cache)
    # -----------------------------------------------------------------------
    step1_cache_path = Path(args.cache_pt).with_name("_exp61_step1_9depth_extractions.pt")
    if step1_cache_path.exists():
        print(f"[Exp 61] Loading cached Step-1 9-depth extractions from {step1_cache_path}...", flush=True)
        c1 = torch.load(step1_cache_path, map_location="cpu", weights_only=False)
        species_meta = c1["species_meta"]
        traj_9depth_by_sp = c1["traj_9depth_by_sp"]
        twin_b_exec_by_sp = c1["twin_b_exec_by_sp"]
        human18_9depth_by_sp = c1["human18_9depth_by_sp"]
        verb512_by_sp = c1["verb512_by_sp"]
    else:
        species_meta = []
        traj_9depth_by_sp = {}
        twin_b_exec_by_sp = {}
        human18_9depth_by_sp = {}
        verb512_by_sp = {}
        twin_b_species_set = {"Llama-3.1-8B-Instruct", "OLMo-2-1124-7B-Instruct", "Liquid-LFM2.5-1.2B"}

        for sp in SPECIES_6_BF16:
            t_m = time.time()
            tag = sp["tag"]
            want_tb = tag in twin_b_species_set
            print(f"[Exp 61] Extracting 9-depth x 3,840 states on {tag} ({sp['repo_id']}, twin_b={want_tb})...", flush=True)
            model, tok = _load_bf16_causal_lm(sp["repo_id"], trust_remote_code=sp["trust_remote_code"])
            alloc_gib = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
            ext = extract_9depth_states_and_human_charts(
                model, tok, traces_240, contrast_bank_18, extract_twin_b=want_tb
            )
            traj_9depth_by_sp[tag] = ext["traj_by_depth"]
            if ext["twin_b_exec"] is not None:
                twin_b_exec_by_sp[tag] = ext["twin_b_exec"]
            human18_9depth_by_sp[tag] = ext["human_18_by_depth"]
            verb512_by_sp[tag] = ext["u_verb_512"]
            species_meta.append(
                {
                    "tag": tag,
                    "repo_id": sp["repo_id"],
                    "arch_family": sp["arch_family"],
                    "is_transformer": sp["is_transformer"],
                    "d_model": ext["d_model"],
                    "num_layers": ext["num_layers"],
                    "vram_allocated_gib": alloc_gib,
                    "depth_layer_indices": ext["depth_layer_indices"],
                    "causal_prefix_invariance_cosine": ext["causal_prefix_invariance_cosine"],
                    "extraction_sec": round(time.time() - t_m, 2),
                }
            )
            print(
                f"  -> {tag}: L={ext['num_layers']}, d={ext['d_model']}, "
                f"causal_cos={ext['causal_prefix_invariance_cosine']:.7f}, {time.time() - t_m:.1f}s",
                flush=True,
            )
            del model, tok
            _free_cuda()

        step1_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "species_meta": species_meta,
                "traj_9depth_by_sp": traj_9depth_by_sp,
                "twin_b_exec_by_sp": twin_b_exec_by_sp,
                "human18_9depth_by_sp": human18_9depth_by_sp,
                "verb512_by_sp": verb512_by_sp,
            },
            step1_cache_path,
        )

    sp_tags_all6 = [s["tag"] for s in SPECIES_6_BF16]
    sp_tags_tf5 = [s["tag"] for s in SPECIES_6_BF16 if s["is_transformer"]]

    # -----------------------------------------------------------------------
    # STEP 2: State-Space vs Transition-Space Unverbalized Spectroscopy & Joint-ICA Separation
    # -----------------------------------------------------------------------
    print("[Exp 61] Running executive-depth (75%) State & Transition holonomy + Joint-ICA separation...", flush=True)
    exec_states_6 = {sp: traj_9depth_by_sp[sp]["d750_exec"] for sp in sp_tags_all6}
    scout_states_6 = {sp: traj_9depth_by_sp[sp]["d625_scout"] for sp in sp_tags_all6}
    exec_hum_6 = {sp: human18_9depth_by_sp[sp]["d750_exec"] for sp in sp_tags_all6}
    scout_hum_6 = {sp: human18_9depth_by_sp[sp]["d625_scout"] for sp in sp_tags_all6}
    verb128_6 = {sp: verb512_by_sp[sp][:, :128] for sp in sp_tags_all6}

    hol_state_exec = analyze_unverbalized_multispecies_holonomy(
        exec_states_6,
        exec_hum_6,
        verb128_6,
        max_pca_modes=96,
        gpa_rank=64,
        n_permutations=2000,
        alpha_p=0.01,
        block_size=16,
        device="cuda",
        seed=61,
    )
    hol_state_scout = analyze_unverbalized_multispecies_holonomy(
        scout_states_6,
        scout_hum_6,
        verb128_6,
        max_pca_modes=96,
        gpa_rank=64,
        n_permutations=1000,
        alpha_p=0.01,
        block_size=16,
        device="cuda",
        seed=610,
    )

    # Cross-Notation Disjoint-Token Twin-Trace Holonomy (`Qwen3, Mistral, Gemma-2` on Symbolic Math Twin A
    # aligned against `Llama-3.1, OLMo-2, Liquid-LFM2.5` on Disjoint Register/RTL Twin B +173 numbers!)
    cross_notation_states_6 = {
        sp: (twin_b_exec_by_sp[sp] if sp in twin_b_exec_by_sp else exec_states_6[sp])
        for sp in sp_tags_all6
    }
    hol_cross_notation_exec = analyze_unverbalized_multispecies_holonomy(
        cross_notation_states_6,
        exec_hum_6,
        verb128_6,
        max_pca_modes=96,
        gpa_rank=64,
        n_permutations=2000,
        alpha_p=0.01,
        block_size=16,
        device="cuda",
        seed=619,
    )
    k_sig_cross = max(int(hol_cross_notation_exec["n_significant"]), 3)
    sep_cross_notation = orthogonal_joint_trajectory_ica(
        hol_cross_notation_exec["consensus_scores"][:, : min(k_sig_cross, 24)],
        trace_ids=trace_ids,
        ground_truth_vars=gt_vars,
        seed=619,
    )

    # Transition-space `Delta h(s) = h(s) - h(s-1)` within each 16-step trace (`3,600` transitions, 15/trace)
    valid_trans = trace_ids[1:] == trace_ids[:-1]
    delta_states_6 = {
        sp: (exec_states_6[sp][1:][valid_trans] - exec_states_6[sp][:-1][valid_trans]).contiguous()
        for sp in sp_tags_all6
    }
    hol_transition_exec = analyze_unverbalized_multispecies_holonomy(
        delta_states_6,
        exec_hum_6,
        verb128_6,
        max_pca_modes=96,
        gpa_rank=64,
        n_permutations=2000,
        alpha_p=0.01,
        block_size=15,
        device="cuda",
        seed=611,
    )

    k_sig = max(int(hol_state_exec["n_significant"]), 3)
    k_sep = min(k_sig, 24)
    sep_exec = orthogonal_joint_trajectory_ica(
        hol_state_exec["consensus_scores"][:, :k_sep],
        trace_ids=trace_ids,
        ground_truth_vars=gt_vars,
        seed=61,
    )
    separated_bases_exec = rotate_species_dark_charts(hol_state_exec["omega_bases_by_species"], sep_exec.rotation_matrix)

    # Also separate Transition-Space `Delta h(s)` operators (`[3600, k_sep_trans]`) against transition variables!
    gt_trans_vars = {
        "delta_dof": gt_vars["free_dof"][1:][valid_trans] - gt_vars["free_dof"][:-1][valid_trans],
        "delta_stack": gt_vars["open_stack_depth"][1:][valid_trans] - gt_vars["open_stack_depth"][:-1][valid_trans],
        "conflict_ignition": np.maximum(0.0, gt_vars["conflict_tension"][1:][valid_trans] - gt_vars["conflict_tension"][:-1][valid_trans]),
        "pivot_ignition": np.maximum(0.0, gt_vars["pivot_recovery"][1:][valid_trans] - gt_vars["pivot_recovery"][:-1][valid_trans]),
        "commitment_ignition": np.maximum(0.0, gt_vars["commitment_margin"][1:][valid_trans] - gt_vars["commitment_margin"][:-1][valid_trans]),
    }
    k_sig_tr = max(int(hol_transition_exec["n_significant"]), 3)
    k_sep_tr = min(k_sig_tr, 24)
    sep_transition_exec = orthogonal_joint_trajectory_ica(
        hol_transition_exec["consensus_scores"][:, :k_sep_tr],
        trace_ids=None,
        ground_truth_vars=gt_trans_vars,
        seed=611,
    )

    # Align scout-layer (`62.5%`) separated bases to the exact same `sep_exec.separated_scores` coordinates!
    separated_bases_scout: dict[str, torch.Tensor] = {}
    target_sep_t = torch.from_numpy(sep_exec.separated_scores).to(torch.float64)
    for sp in sp_tags_all6:
        h_sc_dk = hol_state_scout["dark_states_by_species"][sp]  # [3840, d_m] fp64
        u_null_sc = torch.cat([scout_hum_6[sp], verb128_6[sp]], dim=1)
        q_n, _ = torch.linalg.qr(u_null_sc, mode="reduced")
        u_r, _, vt_r = torch.linalg.svd(h_sc_dk.T @ target_sep_t, full_matrices=False)
        u_raw = u_r[:, :k_sep] @ vt_r
        u_raw = u_raw - q_n @ (q_n.T @ u_raw)
        u_orth = symmetric_lowdin_orthonormalize(u_raw.T).T.to(torch.float64)
        signs = torch.where(((h_sc_dk @ u_orth) * target_sep_t).sum(dim=0) >= 0.0, 1.0, -1.0)
        separated_bases_scout[sp] = (u_orth * signs.unsqueeze(0)).contiguous()

    step_dynamics = analyze_stepwise_trajectory_dynamics(
        sep_exec.separated_scores, step_ids, conflict_mask, pivot_mask
    )

    # Identify which separated register tracks `conflict_tension` most strongly
    conflict_corrs = [
        abs(float(r_info["correlations"].get("conflict_tension", 0.0)))
        for r_info in sep_exec.separated_selectivity_by_mode
    ]
    conflict_reg_idx = int(np.argmax(conflict_corrs))
    print(
        f"  -> State k_sig={hol_state_exec['n_significant']}, Transition k_sig={hol_transition_exec['n_significant']}, "
        f"Selectivity PCA={sep_exec.mean_pca_selectivity_ratio:.2f} -> Sep={sep_exec.mean_separated_selectivity_ratio:.2f}, "
        f"Conflict register = Omega_Sep_{conflict_reg_idx + 1} (|r|={conflict_corrs[conflict_reg_idx]:.3f})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 3: The Three Hard Geometric Bound Curves (Rank-vs-N, Depth 0..100%, ker(J_r))
    # -----------------------------------------------------------------------
    print("[Exp 61] Computing Hard Bound 1: Sample-Scaling Rank Saturation (6-Species vs 5-Transformer)...", flush=True)
    rank_saturation_curve: list[dict[str, Any]] = []
    rng_sub = np.random.default_rng(612)
    trace_perm = rng_sub.permutation(len(traces_240))
    for n_tr_sub in (16, 32, 64, 120, 180, 240):
        sel_tr = np.sort(trace_perm[:n_tr_sub])
        row_idx = np.concatenate([np.arange(t * 16, (t + 1) * 16) for t in sel_tr])
        idx_t = torch.from_numpy(row_idx).long()
        sub_all6 = {sp: exec_states_6[sp].index_select(0, idx_t) for sp in sp_tags_all6}
        sub_tf5 = {sp: exec_states_6[sp].index_select(0, idx_t) for sp in sp_tags_tf5}
        sub_cross6 = {sp: cross_notation_states_6[sp].index_select(0, idx_t) for sp in sp_tags_all6}
        h6 = analyze_unverbalized_multispecies_holonomy(
            sub_all6, exec_hum_6, verb128_6, max_pca_modes=96, gpa_rank=64, n_permutations=1000, block_size=16, device="cuda", seed=612 + n_tr_sub
        )
        h6_cross = analyze_unverbalized_multispecies_holonomy(
            sub_cross6, exec_hum_6, verb128_6, max_pca_modes=96, gpa_rank=64, n_permutations=1000, block_size=16, device="cuda", seed=1612 + n_tr_sub
        )
        h5 = analyze_unverbalized_multispecies_holonomy(
            sub_tf5,
            {sp: exec_hum_6[sp] for sp in sp_tags_tf5},
            {sp: verb128_6[sp] for sp in sp_tags_tf5},
            max_pca_modes=96,
            gpa_rank=64,
            n_permutations=1000,
            block_size=16,
            device="cuda",
            seed=712 + n_tr_sub,
        )
        rank_saturation_curve.append(
            {
                "n_traces": n_tr_sub,
                "n_states": int(len(row_idx)),
                "k_sig_all6_same_notation": int(h6["n_significant"]),
                "k_sig_all6_cross_notation_disjoint_tokens": int(h6_cross["n_significant"]),
                "k_sig_5_transformers_only": int(h5["n_significant"]),
                "holonomy_3cycle_all6": h6["mean_significant_3cycle_holonomy"],
                "holonomy_3cycle_cross_notation": h6_cross["mean_significant_3cycle_holonomy"],
                "lofo_oos_cosine_all6": h6["mean_lofo_oos_cosine"],
                "lofo_oos_cosine_cross_notation": h6_cross["mean_lofo_oos_cosine"],
                "liquid_lfm25_lofo_oos_cosine": h6["lofo_oos_mean_cosine_by_species"].get("Liquid-LFM2.5-1.2B", 0.0),
            }
        )
        print(
            f"  -> N={len(row_idx)}: Same-Not k*={h6['n_significant']} | "
            f"Cross-Not Disjoint k*={h6_cross['n_significant']} | 5-TF k*={h5['n_significant']}",
            flush=True,
        )

    print("[Exp 61] Computing Hard Bound 2: Layerwise Birth-to-Handoff Curve (0% .. 100% Depth)...", flush=True)
    depth_birth_handoff_curve: list[dict[str, Any]] = []
    for d_frac, d_key in zip(DEPTH_FRACS_9, DEPTH_KEYS_9):
        st_d = {sp: traj_9depth_by_sp[sp][d_key] for sp in sp_tags_all6}
        hm_d = {sp: human18_9depth_by_sp[sp][d_key] for sp in sp_tags_all6}
        # First measure *without* nulling J_128 so we can also measure natural verbalization overlap at 0%..100%!
        hd_no_j = analyze_unverbalized_multispecies_holonomy(
            st_d, hm_d, None, max_pca_modes=96, gpa_rank=64, n_permutations=1000, block_size=16, device="cuda", seed=800 + int(d_frac * 100)
        )
        hd_strict_unverb = analyze_unverbalized_multispecies_holonomy(
            st_d, hm_d, verb128_6, max_pca_modes=96, gpa_rank=64, n_permutations=1000, block_size=16, device="cuda", seed=900 + int(d_frac * 100)
        )
        # Verbalization overlap of the un-nulled dark consensus modes with `U_verb_128`
        k_check = max(int(hd_no_j["n_significant"]), 3)
        verb_couplings = []
        for sp in sp_tags_all6:
            u_om_d = hd_no_j["omega_bases_by_species"][sp][:, :k_check]  # [d_m, k_check]
            u_j = verb128_6[sp]  # [d_m, 128]
            overlap = float(((u_j.T @ u_om_d) ** 2).sum().item() / float(k_check))
            verb_couplings.append(overlap)
        depth_birth_handoff_curve.append(
            {
                "depth_frac": d_frac,
                "depth_key": d_key,
                "k_sig_human18_nulled": int(hd_no_j["n_significant"]),
                "k_sig_strict_unverbalized_j128_nulled": int(hd_strict_unverb["n_significant"]),
                "leading_sv_strict_unverb": hd_strict_unverb["singular_values"][0],
                "fwer_threshold_01": hd_strict_unverb["fwer_threshold_01"],
                "holonomy_3cycle_strict_unverb": hd_strict_unverb["mean_significant_3cycle_holonomy"],
                "lofo_oos_cosine_strict_unverb": hd_strict_unverb["mean_lofo_oos_cosine"],
                "natural_verbalization_j128_overlap_frac": round(float(np.mean(verb_couplings)), 6),
            }
        )
        print(
            f"  -> Depth {d_frac*100:5.1f}% ({d_key}): strict_k*={hd_strict_unverb['n_significant']}, "
            f"LOFO={hd_strict_unverb['mean_lofo_oos_cosine']:.4f}, J128_overlap={np.mean(verb_couplings):.4f}",
            flush=True,
        )

    print("[Exp 61] Computing Hard Bound 3: Verbalizability ker(J_r) Nulling Sweep (r_J = 0..512)...", flush=True)
    verbalizability_bound_curve: list[dict[str, Any]] = []
    for r_j in (0, 32, 64, 128, 256, 512):
        v_map = {sp: verb512_by_sp[sp][:, :r_j] for sp in sp_tags_all6} if r_j > 0 else None
        hj = analyze_unverbalized_multispecies_holonomy(
            cross_notation_states_6, exec_hum_6, v_map, max_pca_modes=96, gpa_rank=64, n_permutations=1000, block_size=16, device="cuda", seed=1000 + r_j
        )
        # Measure how much human X_6 and Y_6 energy is wiped out by `U_verb_rJ`
        x_retained, y_retained = [], []
        for sp in sp_tags_all6:
            ux = exec_hum_6[sp][:, :6]
            uy = exec_hum_6[sp][:, 12:18]
            if r_j == 0:
                x_retained.append(1.0)
                y_retained.append(1.0)
            else:
                uj = verb512_by_sp[sp][:, :r_j]
                ux_rem = ux - uj @ (uj.T @ ux)
                uy_rem = uy - uj @ (uj.T @ uy)
                x_retained.append(float((ux_rem ** 2).sum().item() / 6.0))
                y_retained.append(float((uy_rem ** 2).sum().item() / 6.0))
        verbalizability_bound_curve.append(
            {
                "verbalization_null_rank_rJ": r_j,
                "k_sig_unverbalized_omega": int(hj["n_significant"]),
                "leading_3_svs": hj["singular_values"][:3],
                "fwer_threshold_01": hj["fwer_threshold_01"],
                "lofo_oos_cosine": hj["mean_lofo_oos_cosine"],
                "human_x6_energy_retained": round(float(np.mean(x_retained)), 5),
                "human_y6_energy_retained": round(float(np.mean(y_retained)), 5),
                "max_verbal_leak": hj["max_verbal_leak"],
            }
        )

    # -----------------------------------------------------------------------
    # STEP 4: Causal SO(d) Register Crosstalk & Selectivity Matrix on OLMo-2-7B (BF16)
    # -----------------------------------------------------------------------
    print("[Exp 61] Running Causal SO(d) Crosstalk & Task Selectivity Matrix on OLMo-2-7B (BF16)...", flush=True)
    olmo_meta = next(m for m in species_meta if m["tag"] == "OLMo-2-1124-7B-Instruct")
    m_olmo, tok_olmo = _load_bf16_causal_lm("allenai/OLMo-2-1124-7B-Instruct")
    sample_midrun_prefixes = ["\n".join(tr["steps"][:9]) for tr in traces_240[::5]]
    causal_crosstalk_olmo2 = run_causal_register_crosstalk_matrix_olmo2(
        m_olmo,
        tok_olmo,
        u_sep_scout=separated_bases_scout["OLMo-2-1124-7B-Instruct"],
        u_sep_exec=separated_bases_exec["OLMo-2-1124-7B-Instruct"],
        u_pca_exec=hol_state_exec["omega_bases_by_species"]["OLMo-2-1124-7B-Instruct"],
        scout_layer=olmo_meta["depth_layer_indices"]["d625_scout"],
        exec_layer=olmo_meta["depth_layer_indices"]["d750_exec"],
        eval_states_sample=sample_midrun_prefixes,
    )
    del m_olmo, tok_olmo
    _free_cuda()

    # -----------------------------------------------------------------------
    # STEP 5: Matched Pre- vs Post-RLVR Weight & Nonlinear SwiGLU Organ Diff + Live Rollouts
    # -----------------------------------------------------------------------
    # For strict zero-family-leakage rollout monitoring, build Leave-Target-Family-Out consensus scores!
    rlvr_diffs: list[dict[str, Any]] = []
    for pair_spec in RLVR_LINEAGE_PAIRS:
        exclude_tag = "OLMo-2-1124-7B-Instruct" if "OLMo" in pair_spec["pair_id"] else "Qwen3-8B"
        keep_tags = [sp for sp in sp_tags_all6 if sp != exclude_tag]
        hol_lofo5 = analyze_unverbalized_multispecies_holonomy(
            {sp: cross_notation_states_6[sp] for sp in keep_tags},
            {sp: exec_hum_6[sp] for sp in keep_tags},
            {sp: verb128_6[sp] for sp in keep_tags},
            max_pca_modes=96,
            gpa_rank=64,
            n_permutations=200,
            alpha_p=0.01,
            block_size=16,
            device="cuda",
            seed=1610,
        )
        sep_lofo5 = orthogonal_joint_trajectory_ica(
            hol_lofo5["consensus_scores"][:, :k_sep],
            trace_ids=trace_ids,
            ground_truth_vars=gt_vars,
            seed=61,
        )
        lofo_c_corrs = [
            abs(float(r_info["correlations"].get("conflict_tension", 0.0)))
            for r_info in sep_lofo5.separated_selectivity_by_mode
        ]
        lofo_c_idx = int(np.argmax(lofo_c_corrs))
        # Ensure positive sign matches positive `conflict_tension`
        raw_c_r = float(sep_lofo5.separated_selectivity_by_mode[lofo_c_idx]["correlations"]["conflict_tension"])
        lofo_scores = sep_lofo5.separated_scores.copy()
        if raw_c_r < 0.0:
            lofo_scores[:, lofo_c_idx] *= -1.0

        diff_out = run_matched_rlvr_weight_and_organ_diff(
            pair_spec=pair_spec,
            traces_240=traces_240,
            contrast_bank_18=contrast_bank_18,
            consensus_omega_scores=torch.from_numpy(lofo_scores).to(torch.float64),
            conflict_mask=conflict_mask,
            pivot_mask=pivot_mask,
            conflict_reg_idx=lofo_c_idx,
        )
        diff_out["leave_out_excluded_species"] = exclude_tag
        diff_out["lofo_conflict_register_gt_r"] = round(abs(raw_c_r), 4)
        rlvr_diffs.append(diff_out)

    # Save Phase-1 chart cache `.pt` for Phase-2 nonlinear SwiGLU transition compilation
    Path(args.cache_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "separated_bases_exec": separated_bases_exec,
            "separated_bases_scout": separated_bases_scout,
            "human18_exec_by_sp": exec_hum_6,
            "verb128_by_sp": verb128_6,
            "rotation_matrix_ica": torch.from_numpy(sep_exec.rotation_matrix),
            "conflict_register_index": conflict_reg_idx,
        },
        args.cache_pt,
    )

    # Assemble clean JSON ledger (stripping giant raw tensors from `hol_state_exec`)
    def _clean_hol(d: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if k not in ("consensus_scores", "omega_bases_by_species", "dark_states_by_species")
        }

    ledger: dict[str, Any] = {
        "experiment": "61_bf16_unverbalized_trajectory_bounds_and_rlvr_diff",
        "title": "Native-BF16 Unverbalized Trajectory Register Separation, Hard Geometric Bounds & Matched RLVR Organ Diffing",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "compute_dtype": "torch.bfloat16",
            "quantization": "none_native_16bit",
            "total_elapsed_sec": round(time.time() - t_start, 2),
        },
        "protocol": {
            "n_species": len(SPECIES_6_BF16),
            "n_synchronized_traces": len(traces_240),
            "steps_per_trace": 16,
            "n_midrun_states": n_total_states,
            "n_depth_bands": len(DEPTH_FRACS_9),
            "default_verbalization_null_rank_rJ": 128,
            "human_axes_nulled": 18,
            "total_default_nulled_rank": 146,
            "fwer_alpha": 0.01,
            "haar_permutations": 2000,
        },
        "species_evaluated": species_meta,
        "executive_state_holonomy_strict_unverb": _clean_hol(hol_state_exec),
        "executive_cross_notation_disjoint_token_holonomy_strict_unverb": _clean_hol(hol_cross_notation_exec),
        "executive_transition_delta_holonomy_strict_unverb": _clean_hol(hol_transition_exec),
        "register_separation_pca_vs_joint_ica": sep_exec.to_summary_dict(),
        "cross_notation_register_separation_pca_vs_joint_ica": sep_cross_notation.to_summary_dict(),
        "transition_operator_separation_pca_vs_joint_ica": sep_transition_exec.to_summary_dict(),
        "stepwise_16step_trajectory_dynamics": step_dynamics,
        "conflict_register_index_1based": conflict_reg_idx + 1,
        "hard_bounds": {
            "bound1_sample_rank_saturation_and_backbone": rank_saturation_curve,
            "bound2_depth_birth_to_handoff_9bands": depth_birth_handoff_curve,
            "bound3_verbalizability_ker_j_sweep": verbalizability_bound_curve,
        },
        "causal_sod_crosstalk_and_selectivity_olmo2_bf16": causal_crosstalk_olmo2,
        "matched_rlvr_weight_and_organ_diffs": rlvr_diffs,
    }

    canonical_bytes = json.dumps(ledger, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ledger["ledger_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"[Exp 61] COMPLETE in {ledger['hardware']['total_elapsed_sec']:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
