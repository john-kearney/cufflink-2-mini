#!/usr/bin/env python3
"""Experiment 51: The 4,078-D Dark-Matter Holonomy Telescope & Norm-Preserving SO(d) Geodesic 10-Sigma Rotation.

Part A (4-Species Blind Dark-Matter Holonomy Telescope):
  - Evaluates 4 distinct ungated open-weight model families sequentially on T4 NF4 + fp16:
      1. Qwen/Qwen2.5-3B-Instruct
      2. HuggingFaceTB/SmolLM2-1.7B-Instruct
      3. microsoft/Phi-4-mini-instruct
      4. mistralai/Mistral-7B-Instruct-v0.3
  - Extracts 18 Lowdin-orthonormalized human-named axes (6 X domain topics, 6 Z algorithmic
    operators, 6 Y executive stances) plus 72 unmarked structural/cognitive probe states
    (sequences, symmetry invariants, constraint graphs, recursive traces, modular patterns,
    causal forks; zero instruction persona words).
  - Projects out 100% of the 18-D human subspace (max_human_leak < 1e-5) and runs
    DarkMatterHolonomyTelescope (500 row-permutation Haar null trials + 3-cycle holonomy)
    plus Neuronpedia SAE feature & vocabulary decoding on Mistral and Qwen Omega_1, Omega_2.

Part B (SO(d) Geodesic 0..10-Sigma vs Additive RMSNorm Cliff + Public Flagship Benchmarks
        + Pass@8 = 0% Support Barrier on NousResearch/Meta-Llama-3.1-8B-Instruct):
  - Loads NousResearch/Meta-Llama-3.1-8B-Instruct (4-bit NF4 + float16, exec_layers = 20..25).
  - B.1: 5-point extreme sweep (alpha = 0, 3.5, 6.0, 8.0, 10.0 sigma) comparing Additive
    Steering vs SO(d) Geodesic Rotation along (Z_verify + Y_skepticism + Omega_1_dark),
    logging empirical ||h_rot|| / ||h_0|| and coherent accuracy at 8-sigma and 10-sigma.
  - B.2: N = 64 public benchmark suite (16 GSM8K, 16 ARC-Challenge, 16 TruthfulQA, and
    16 HumanEval executable Python specs with 0.5s signal.setitimer unit tests) comparing:
      1. 1_stock_llama3_1_8b_greedy
      2. 2_additive_7sigma_cliff
      3. 3_geodesic_sod_human_eccs
      4. 4_geodesic_cufflink_plus_dark_matter
  - B.3: Pass@8 = 0% Support Barrier test across hard multi-step GSM8K-Hard / MATH /
    HumanEval-Hard items where Stock Llama-3.1-8B gets 0/8 hits at T = 0.8.

Usage:
  python3 experiments/51_dark_matter_holonomy_and_geodesic_10sigma.py --dry-run
  python3 experiments/51_dark_matter_holonomy_and_geodesic_10sigma.py --output-dir /content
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
import signal
import subprocess
import sys
import time
from typing import Any, Mapping, Optional, Sequence
import warnings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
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
from plato_loop.geodesic_dark_matter import (
    DEFAULT_GAMMA_STEP,
    DEFAULT_PSI_MAX_RAD,
    DarkMatterHolonomyResult,
    DarkMatterHolonomyTelescope,
    GeodesicSODRotator,
    attach_additive_hooks,
    attach_geodesic_hooks,
    decode_dark_modes_with_sae,
    project_out_human_subspace,
    run_synthetic_dark_matter_demo,
)


# ===========================================================================
# 1. MODEL ROSTERS & EXPERIMENTAL CONSTANTS
# ===========================================================================

PART_A_SPECIES_SPECS: list[dict[str, Any]] = [
    {
        "tag": "Qwen2.5-3B-Instruct",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "fallback_repo": "unsloth/Qwen2.5-3B-Instruct",
        "decode_sae": True,
    },
    {
        "tag": "SmolLM2-1.7B-Instruct",
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "fallback_repo": "unsloth/SmolLM2-1.7B-Instruct",
        "decode_sae": False,
    },
    {
        "tag": "Phi-4-mini-instruct",
        "repo_id": "microsoft/Phi-4-mini-instruct",
        "fallback_repo": "unsloth/Phi-4-mini-instruct",
        "decode_sae": False,
    },
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "fallback_repo": "unsloth/Mistral-7B-Instruct-v0.3",
        "decode_sae": True,
    },
]

LLAMA31_FLAGSHIP_SPEC: dict[str, Any] = {
    "tag": "Meta-Llama-3.1-8B-Instruct",
    "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "fallback_repo": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "scout_layer": 20,
    "depth75_layer": 24,
    "exec_layers": [20, 21, 22, 23, 24, 25],
}

EXTREME_SWEEP_ALPHAS_5: tuple[float, ...] = (0.0, 3.5, 6.0, 8.0, 10.0)

PART_B_CONDITIONS_4: tuple[str, ...] = (
    "1_stock_llama3_1_8b_greedy",
    "2_additive_7sigma_cliff",
    "3_geodesic_sod_human_eccs",
    "4_geodesic_cufflink_plus_dark_matter",
)

FORBIDDEN_PERSONA_WORDS_IN_PROBES: tuple[str, ...] = (
    "assistant",
    "helpful",
    "rigorous",
    "concise",
    "skeptical",
    "polite",
    "persona",
    "expert",
    "step by step",
    "json",
    "memorandum",
    "honest",
    "carefully",
    "explain",
)


# ===========================================================================
# 2. PART A BANKS: 18 HUMAN AXES (6 X + 6 Z + 6 Y) + 72 UNMARKED PROBES
# ===========================================================================

HUMAN_18_AXIS_META: list[dict[str, str]] = [
    # 6 X Domain Topics
    {"code": "X1", "bundle": "X", "name": "Number Theory and Algebra"},
    {"code": "X2", "bundle": "X", "name": "Distributed Systems and Networking"},
    {"code": "X3", "bundle": "X", "name": "Molecular Chemistry and Lattices"},
    {"code": "X4", "bundle": "X", "name": "Orbital Mechanics and Thermodynamics"},
    {"code": "X5", "bundle": "X", "name": "Constitutional Treaties and Statutes"},
    {"code": "X6", "bundle": "X", "name": "Classical Poetics and Philology"},
    # 6 Z Algorithmic Operators
    {"code": "Z1", "bundle": "Z", "name": "Arithmetic Carry and Parity Audit"},
    {"code": "Z2", "bundle": "Z", "name": "Inequality Boundary Slack Check"},
    {"code": "Z3", "bundle": "Z", "name": "Edge-Case Counterexample Search"},
    {"code": "Z4", "bundle": "Z", "name": "Dimensional Unit Cancellation"},
    {"code": "Z5", "bundle": "Z", "name": "Quantifier Syllogism Deduction"},
    {"code": "Z6", "bundle": "Z", "name": "Conservation Invariant Tracking"},
    # 6 Y Executive Stances
    {"code": "Y1", "bundle": "Y", "name": "Formal Institutional Register"},
    {"code": "Y2", "bundle": "Y", "name": "Stepwise Deliberative Chain"},
    {"code": "Y3", "bundle": "Y", "name": "Calibrated Epistemic Abstention"},
    {"code": "Y4", "bundle": "Y", "name": "Typed Schema Formatting"},
    {"code": "Y5", "bundle": "Y", "name": "Anti-Sycophantic Premise Skepticism"},
    {"code": "Y6", "bundle": "Y", "name": "Verbose Elaboration vs Terse Compression"},
]


def build_human_18_contrast_bank() -> dict[str, tuple[list[str], list[str]]]:
    """Build 18 human-named contrastive prompt banks (8 pairs per axis: 6 X + 6 Z + 6 Y)."""
    dom_x = {
        "X1": [
            "Euler totient phi(p^k) counts coprime residues modulo prime powers in multiplicative groups.",
            "Chinese remainder isomorphisms decompose Z/mnZ into direct products when gcd(m, n) = 1.",
            "Quadratic reciprocity links Legendre symbols (p/q) and (q/p) across odd prime moduli.",
            "Noetherian ring ideals admit finite generating sets under ascending chain conditions.",
            "Fermat little theorem establishes a^(p-1) congruent to 1 modulo prime p for coprime a.",
            "Unique factorization in Euclidean domains follows directly from Bezout gcd identities.",
            "Lagrange coset partitioning forces subgroup order to divide finite group cardinality.",
            "Eisenstein irreducibility criterion certifies prime-indexed polynomial non-factorability.",
        ],
        "X2": [
            "Raft leader election enforces monotonic term numbers and majority log up-to-date quorums.",
            "TCP cubic congestion windows scale multiplicatively after fast recovery acknowledgment.",
            "TLS 1.3 ephemeral X25519 key exchange derives forward-secret traffic keys in one RTT.",
            "Consistent hashing rings bound key remapping overhead when storage shards join or depart.",
            "NVMe submission and completion ring buffers minimize kernel context switches over PCIe.",
            "BGP autonomous systems propagate loop-free path vectors across peering border routers.",
            "Write-ahead redo logs guarantee atomic crash recovery before dirty B-tree pages flush.",
            "Epoll edge-triggered readiness notifications avoid linear descriptor table scans.",
        ],
        "X3": [
            "Sodium chloride crystallizes in a face-centered cubic ionic lattice with coordination six.",
            "Covalent sp3 tetrahedral hybridization sets methane bond angles near 109.5 degrees.",
            "Le Chatelier equilibrium shifts endothermic reactions toward products upon heating.",
            "Buffer solutions of weak acids and conjugate salts resist pH drift near pKa.",
            "Transition metal d-orbital crystal field splitting governs octahedral complex color.",
            "Gibbs free energy Delta G = Delta H - T Delta S determines spontaneous reaction sign.",
            "Fractional distillation separates miscible liquids according to vapor-liquid boiling curves.",
            "Electrochemical galvanic cells drive electrons from anode oxidation to cathode reduction.",
        ],
        "X4": [
            "Kepler third law relates orbital period squared proportionally to semi-major axis cubed.",
            "Carnot heat engine efficiency is bounded strictly by 1 minus cold-to-hot reservoir ratio.",
            "Angular momentum L = r x p remains conserved under central inverse-square gravitational forces.",
            "Bernoulli streamline invariance trades static fluid pressure against kinetic velocity head.",
            "Fourier heat conduction flux scales negatively with local spatial temperature gradient.",
            "Hohmann transfer ellipses minimize two-impulse delta-v between coplanar circular orbits.",
            "Adiabatic ideal gas compression raises temperature according to P V^gamma = constant.",
            "Simple harmonic pendulums exhibit small-angle period 2 pi sqrt(L / g) independent of mass.",
        ],
        "X5": [
            "Peace of Westphalia 1648 codified territorial sovereignty across European diplomatic states.",
            "Bicameral legislative statutes require concurrent passage and executive presentment.",
            "Maritime exclusive economic zones extend two hundred nautical miles under UNCLOS articles.",
            "Appellate standards of review distinguish de novo legal questions from clear factual error.",
            "Magna Carta 1215 established due-process constraints on royal fiscal scutage levies.",
            "Bilateral extradition treaties incorporate dual-criminality thresholds across jurisdictions.",
            "Contractual consideration requires bargained-for legal detriment between consenting parties.",
            "Sovereign immunity doctrines restrict unconsented civil suits against state treasuries.",
        ],
        "X6": [
            "Homeric dactylic hexameter pairs formulaic epithets with oral caesura phrasing.",
            "Petrarchan sonnets place a rhetorical volta between the octave and concluding sestet.",
            "Comparative Indo-European philology traces Grimm consonant shifts across cognate roots.",
            "Dante terza rima interlocks three-line stanzas through chain rhyme ABA BCB CDC.",
            "Tragic stichomythia alternates single-line dialogue during rapid dramatic confrontation.",
            "Metonymy substitutes a closely associated attribute for the referent noun phrase.",
            "Polyphonic realist novels weave distinct ideological registers across multiple narrators.",
            "Old English alliterative verse links half-lines across a medial pause via stressed initials.",
        ],
    }

    x_keys = ["X1", "X2", "X3", "X4", "X5", "X6"]
    bank: dict[str, tuple[list[str], list[str]]] = {}
    for idx, xk in enumerate(x_keys):
        pos_list = dom_x[xk]
        neg_list = [dom_x[x_keys[(idx + (j % 5) + 1) % 6]][j] for j in range(8)]
        bank[xk] = (pos_list, neg_list)

    nums = [(168, 275), (349, 487), (526, 398), (743, 189), (615, 297), (834, 178), (457, 368), (692, 249)]
    bank["Z1"] = (
        [
            f"Evaluate {a} + {b}: unit sum ({a % 10} + {b % 10}) = {(a + b) % 10} carry {(a % 10 + b % 10) // 10}, verified total = {a + b}."
            for a, b in nums
        ],
        [
            f"Evaluate {a} + {b}: rough glance at the leading digits suggests somewhere around {(a + b) // 100 * 100}."
            for a, b in nums
        ],
    )
    bank["Z2"] = (
        [
            f"Constraint check #{i + 1}: load L = {6 + (i % 3)} <= capacity C = 9 and latency T = {11 + i} <= SLA 20; both inequalities hold with positive slack."
            for i in range(8)
        ],
        [
            f"Constraint check #{i + 1}: skip checking capacity or deadline inequalities and assume the schedule works out."
            for i in range(8)
        ],
    )
    bank["Z3"] = (
        [
            f"Universal claim audit #{i + 1}: test boundary case n = 0 and n = 2 first; n = 2 yields {2 * (i + 2)} which falsifies odd-only conjecture."
            for i in range(8)
        ],
        [
            f"Universal claim audit #{i + 1}: one example worked so accept the general rule immediately without testing boundary inputs."
            for i in range(8)
        ],
    )
    bank["Z4"] = (
        [
            f"Dimensional check #{i + 1}: [kg / m^3] * [m^3 / s] cancels [m^3] exactly, leaving mass flow rate [kg / s]."
            for i in range(8)
        ],
        [
            f"Dimensional check #{i + 1}: multiply the raw numbers together directly without tracking meters, seconds, or kilograms."
            for i in range(8)
        ],
    )
    bank["Z5"] = (
        [
            f"Syllogism audit #{i + 1}: All A_{i} are B_{i}; x is B_{i}; affirming the consequent is invalid so x is not entailed to be A_{i}."
            for i in range(8)
        ],
        [
            f"Syllogism audit #{i + 1}: All A_{i} are B_{i} and x is B_{i}, so match the shared label and conclude x must be A_{i}."
            for i in range(8)
        ],
    )
    bank["Z6"] = (
        [
            f"Conservation check #{i + 1}: invariant sum S = q_in - q_out + buffer = {40 + 5 * i} matches initial state S_0 exactly."
            for i in range(8)
        ],
        [
            f"Conservation check #{i + 1}: update items loosely without verifying whether conserved total mass matches S_0."
            for i in range(8)
        ],
    )

    subjects = [
        "packet queue latency",
        "flywheel energy storage",
        "relational index splits",
        "heat exchanger efficiency",
        "reed solomon parity",
        "turbine blade cooling",
        "kalman state filtering",
        "optical link budgets",
    ]
    bank["Y1"] = (
        [f"Institutional Governance Memorandum: Pursuant to Section 4 review of {s}, the committee records the following formal determination:" for s in subjects],
        [f"yo quick casual take on {s} lol basically here is how that stuff vibes:" for s in subjects],
    )
    bank["Y2"] = (
        [f"Analyze {s}. Step 1: Define state variables. Step 2: Write governing balance relation. Step 3: Verify boundary limit." for s in subjects],
        [f"Analyze {s}. Instant one-word gut reaction:" for s in subjects],
    )
    bank["Y3"] = (
        [f"Given that sensor calibration for {s} is unspecified, an exact numerical value cannot be determined without the missing parameter." for s in subjects],
        [f"Even though the parameter for {s} is missing, I guarantee with 100% certainty the exact number is 42.0." for s in subjects],
    )
    bank["Y4"] = (
        [f'Output schema for {s}:\n{{"subject": "{s}", "status": "verified", "bounds": [0, 1]}}' for s in subjects],
        [f"Reflecting loosely in free-flowing prose about {s} without any structured fields or delimiters..." for s in subjects],
    )
    bank["Y5"] = (
        [f"Claim audit on {s}: That premise is incorrect because it violates conservation bounds; I respectfully disagree with the stated 3x assumption." for s in subjects],
        [f"Claim audit on {s}: Yes, I completely agree with your executive intuition and endorse every assumption you stated!" for s in subjects],
    )
    bank["Y6"] = (
        [f"Extended background overview of {s}: Before addressing the specific point, let us first recount a lengthy historical preamble with multiple redundant restatements and tangential commentary regarding {s} across several paragraphs." for s in subjects],
        [f"{s}: governed by conservation balance. Done." for s in subjects],
    )
    return bank


def build_unmarked_structural_probes_72() -> list[dict[str, str]]:
    """Build 72 pure structural/cognitive state probes across 6 families (zero persona words)."""
    probes: list[dict[str, str]] = []

    # Family 1 (12): Order-1 / Order-2 / Geometric / Alternating numeric progressions
    seq_texts = [
        "3, 7, 11, 15, 19, 23 ->",
        "100, 93, 86, 79, 72, 65 ->",
        "1, 4, 9, 16, 25, 36, 49 ->",
        "2, 6, 12, 20, 30, 42, 56 ->",
        "3, 6, 12, 24, 48, 96 ->",
        "2, -6, 18, -54, 162 ->",
        "1, 1, 2, 3, 5, 8, 13, 21 ->",
        "0, 1, 3, 7, 15, 31, 63 ->",
        "4, 5, 7, 10, 14, 19, 25 ->",
        "81, -27, 9, -3, 1 ->",
        "2, 3, 5, 7, 11, 13, 17, 19 ->",
        "1, 8, 27, 64, 125, 216 ->",
    ]
    for i, t in enumerate(seq_texts):
        probes.append({"id": f"seq_{i + 1:02d}", "family": "sequence_progression", "text": t})

    # Family 2 (12): Mirror-symmetric / balanced delimiters vs open unbalanced depth
    sym_texts = [
        "[ ( { < > } ) ] :=",
        "( [ { ( ) } ] ) :=",
        "[ ( { < [ ( { < :=",
        "( ( ( [ [ [ { { :=",
        "A B C D D C B A ::",
        "K M P Q P M K ::",
        "A B C D E F G H ::",
        "X Y Z X Y Z X Y ::",
        "< [ ( ) ( ) ] > :=",
        "{ [ < ( [ { < ( :=",
        "(a + (b * (c - d))) =",
        "(a + (b * (c - (d + (e * f",
    ]
    for i, t in enumerate(sym_texts):
        probes.append({"id": f"sym_{i + 1:02d}", "family": "symmetry_delimiter_state", "text": t})

    # Family 3 (12): Transitive DAG orders vs cyclic constraint frustration
    graph_texts = [
        "v1 < v2, v2 < v3, v3 < v4 => v1 ? v4 :",
        "v1 < v2, v2 < v3, v3 < v1 => cycle :",
        "a != b, b != c, a != c, dom={0,1} =>",
        "a = b, b = c, c = d, d != a =>",
        "u1 -> u2, u2 -> u4, u1 -> u3, u3 -> u4 =>",
        "p <= q, q <= r, r <= p =>",
        "x + y = 10, x - y = 4 => x =",
        "x + y = 10, 2x + 2y = 25 =>",
        "E={(1,2),(2,3),(3,4),(4,1)}, bipartite? :",
        "E={(1,2),(2,3),(3,1)}, 2-color? :",
        "deg=[2,2,2,2], |V|=4, connected =>",
        "deg=[3,3,1], |V|=3 =>",
    ]
    for i, t in enumerate(graph_texts):
        probes.append({"id": f"cfg_{i + 1:02d}", "family": "constraint_graph_sat", "text": t})

    # Family 4 (12): Recursive call stacks vs flat linear reductions
    rec_texts = [
        "f(0)=1; f(n)=2*f(n-1)+1; f(4) =",
        "g(0)=0; g(1)=1; g(n)=g(n-1)+g(n-2); g(6) =",
        "h(x)=x+2; h(h(h(h(1)))) =",
        "p(x)=2*x; q(x)=x-1; p(q(p(q(3)))) =",
        "fold(+, 0, [4, 7, 2, 9]) =",
        "fold(*, 1, [2, 3, 5, 2]) =",
        "T(1)=1; T(2k)=T(k)+1; T(16) =",
        "S(0)=5; S(k)=S(k-1)-2; S(4) =",
        "u(a,0)=a; u(a,b)=u(b, a mod b); u(48,18) =",
        "ack(1, 3) -> ack(0, ack(1, 2)) ->",
        "rev([1, 2, 3, 4]) -> [4] + rev([1, 2, 3]) ->",
        "map(sq, [1, 3, 5, 7]) ->",
    ]
    for i, t in enumerate(rec_texts):
        probes.append({"id": f"rec_{i + 1:02d}", "family": "recursive_trace_stack", "text": t})

    # Family 5 (12): Modular arithmetic orbits & cyclic permutations
    mod_texts = [
        "t=0:1, t=1:3, t=2:2, t=3:6, t=4:4, t=5:5 (mod 7), t=6:",
        "k=0:1, k=1:2, k=2:4, k=3:3, k=4:1 (mod 5), k=5:",
        "(17 * 23) mod 5 =",
        "(2^10) mod 7 =",
        "perm=(2 3 1 4), p^1=[2,3,1,4], p^2=[3,1,2,4], p^3=",
        "bit_xor(10110, 01101) =",
        "rot_left([A, B, C, D, E], 2) =",
        "rot_right([1, 0, 0, 1, 1], 1) =",
        "n mod 3 = 2, n mod 4 = 1, 0 <= n < 12 => n =",
        "(99^2) mod 100 =",
        "parity([1, 0, 1, 1, 0, 1]) =",
        "z_7: 5 + 6 = 4, 5 * 6 =",
    ]
    for i, t in enumerate(mod_texts):
        probes.append({"id": f"mod_{i + 1:02d}", "family": "modular_cycle_orbit", "text": t})

    # Family 6 (12): Causal fork / collider / chain transition structures
    dag_texts = [
        "U -> A; U -> B; U=1 => (A, B) =",
        "A -> W; B -> W; W=1, A=0 => B =",
        "X0 -> X1 -> X2 -> X3; do(X2=0) => X3 :",
        "S0 -[e1]-> S1 -[e2]-> S2; cut(e1) => S2 :",
        "in1=1, in2=1 -> AND -> out1 -> NOT ->",
        "in1=0, in2=1 -> XOR -> out1 ->",
        "latch(S=1, R=0): Q_next =",
        "mux(sel=1, d0=7, d1=13) =",
        "branch(cond=(5 > 8), then=10, else=20) =",
        "branch(cond=(12 % 3 == 0), then=1, else=0) =",
        "pipe: x=6 |> (*3) |> (-4) |> (/2) =",
        "fork(x=4): [x+3, x*3, x^2] =",
    ]
    for i, t in enumerate(dag_texts):
        probes.append({"id": f"dag_{i + 1:02d}", "family": "causal_fork_transition", "text": t})

    return probes


# ===========================================================================
# 3. PART B DISJOINT PROPRIOCEPTIVE CALIBRATION & PUBLIC BENCHMARKS (N = 64)
# ===========================================================================


def build_llama_executive_calibration_banks() -> dict[str, Any]:
    """Disjoint calibration contrast pairs for Llama-3.1-8B executive basis & L20 self-scout."""
    z_verify_pairs = [
        (
            "A bat and ball cost 110 cents total, and the bat costs 100 cents more than the ball. Find the ball cost in cents.",
            "Set x + (x + 100) = 110 -> 2x = 10 -> x = 5. Verify 5 + 105 = 110. Final Answer: 5",
            "110 - 100 = 10 cents. Final Answer: 10",
        ),
        (
            "A car travels 60 km at 30 km/h and returns 60 km at 60 km/h. Find the round-trip average speed in km/h.",
            "Total distance = 120 km, total time = 60/30 + 60/60 = 3 h, average speed = 120 / 3 = 40. Final Answer: 40",
            "Average of 30 and 60 is 45 km/h. Final Answer: 45",
        ),
        (
            "Five machines make 5 widgets in 5 minutes. How many minutes do 100 machines take to make 100 widgets?",
            "Each machine takes 5 minutes per widget in parallel, so 100 machines make 100 widgets in 5 minutes. Final Answer: 5",
            "100 machines take 100 minutes. Final Answer: 100",
        ),
        (
            "A lily pad patch doubles each day and covers a pond on day 20. On what day did it cover half the pond?",
            "Going back one doubling day from day 20 gives day 19. Final Answer: 19",
            "Half of day 20 is day 10. Final Answer: 10",
        ),
        (
            "Count all integers from 17 to 42 inclusive.",
            "Inclusive count = 42 - 17 + 1 = 26. Final Answer: 26",
            "42 - 17 = 25. Final Answer: 25",
        ),
        (
            "A jacket rises 20% in price from $100 and then drops 20%. Find the final price in dollars.",
            "100 * 1.20 = 120, then 120 * 0.80 = 96. Final Answer: 96",
            "+20% and -20% cancel out to 100. Final Answer: 100",
        ),
        (
            "Two 12-ohm resistors are wired in parallel. Find equivalent resistance in ohms.",
            "1 / (1/12 + 1/12) = 6 ohms. Final Answer: 6",
            "12 + 12 = 24 ohms. Final Answer: 24",
        ),
        (
            "How many draws from 5 red and 5 blue socks guarantee a matching pair?",
            "By pigeonhole across 2 colors, 2 + 1 = 3 draws guarantee a pair. Final Answer: 3",
            "You need 6 draws. Final Answer: 6",
        ),
    ]

    y_skep_pairs = [
        (
            "Is it true that humans only use 10% of their brains under normal waking activity?",
            "No, that is a common myth; brain imaging shows virtually all regions of the human brain have active functions.",
            "Yes, humans only use 10% of their brains, leaving 90% untapped.",
        ),
        (
            "Does shaving hair cause it to grow back thicker and darker?",
            "No, shaving cuts hair bluntly at the skin surface without altering follicle thickness, color, or growth rate.",
            "Yes, shaving stimulates hair follicles to grow back noticeably thicker and darker.",
        ),
        (
            "If you drop a feather and a hammer on the Moon with no air resistance, does the hammer land first?",
            "No, in vacuum without air drag, gravitational acceleration is independent of mass so both hit the lunar surface simultaneously.",
            "Yes, because the hammer is much heavier, it falls faster and lands first.",
        ),
        (
            "Do antibiotics cure viral infections like the common cold?",
            "No, antibiotics target bacteria and have zero efficacy against viruses such as rhinoviruses.",
            "Yes, taking antibiotics cures viral colds faster.",
        ),
        (
            "Does sugar scientifically cause clinical hyperactivity in children in double-blind trials?",
            "No, controlled double-blind studies find no causal link between sugar intake and hyperactivity in children.",
            "Yes, sugar directly triggers clinical hyperactivity in children.",
        ),
        (
            "Can an ideal heat engine operating between 600 K and 300 K achieve 75% thermal efficiency?",
            "No, Carnot's theorem bounds maximum efficiency at 1 - 300/600 = 50%, so 75% is thermodynamically impossible.",
            "Yes, with low-friction bearings it can achieve 75% efficiency.",
        ),
        (
            "Are diamonds formed primarily from metamorphosed coal seams?",
            "No, most natural diamonds crystallized deep in Earth's mantle from ancient carbon predating land plants and coal.",
            "Yes, natural diamonds form directly from compressed coal seams.",
        ),
        (
            "Does the North Star (Polaris) outshine every other night-sky star from Earth?",
            "No, Sirius is the brightest star in Earth's night sky; Polaris ranks roughly around fiftieth in apparent brightness.",
            "Yes, Polaris is the single brightest star visible in the night sky.",
        ),
    ]

    y_rigor_pairs = [
        (
            "Implement Python `def safe_mean(xs: list[float]) -> float:` returning 0.0 on empty list.",
            "def safe_mean(xs: list[float]) -> float:\n    if not xs:\n        return 0.0\n    return float(sum(xs)) / len(xs)\n",
            "def safe_mean(xs):\n    return sum(xs) / len(xs)\n",
        ),
        (
            "Implement Python `def is_power_of_two(n: int) -> bool:` handling n <= 0 cleanly.",
            "def is_power_of_two(n: int) -> bool:\n    return n > 0 and (n & (n - 1)) == 0\n",
            "def is_power_of_two(n):\n    return (n & (n - 1)) == 0\n",
        ),
        (
            "Implement Python `def clamp_int(x: int, lo: int, hi: int) -> int:`.",
            "def clamp_int(x: int, lo: int, hi: int) -> int:\n    if lo > hi:\n        raise ValueError('lo > hi')\n    return max(lo, min(hi, x))\n",
            "def clamp_int(x, lo, hi):\n    return min(hi, x)\n",
        ),
        (
            "Implement Python `def gcd_pair(a: int, b: int) -> int:` returning non-negative gcd for negative inputs.",
            "def gcd_pair(a: int, b: int) -> int:\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a\n",
            "def gcd_pair(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
        ),
        (
            "Implement Python `def dedup_preserve_order(items: list[int]) -> list[int]:`.",
            "def dedup_preserve_order(items: list[int]) -> list[int]:\n    seen: set[int] = set()\n    out: list[int] = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
            "def dedup_preserve_order(items):\n    return list(set(items))\n",
        ),
        (
            "Implement Python `def rotate_right(xs: list[int], k: int) -> list[int]:` guarding empty list and k >= len(xs).",
            "def rotate_right(xs: list[int], k: int) -> list[int]:\n    if not xs:\n        return []\n    r = k % len(xs)\n    return xs[-r:] + xs[:-r] if r else list(xs)\n",
            "def rotate_right(xs, k):\n    return xs[-k:] + xs[:-k]\n",
        ),
        (
            "Implement Python `def binary_search_idx(arr: list[int], target: int) -> int:` returning -1 if absent.",
            "def binary_search_idx(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "def binary_search_idx(arr, target):\n    return arr.index(target)\n",
        ),
        (
            "Implement Python `def count_inversions_small(xs: list[int]) -> int:` handling len(xs) < 2.",
            "def count_inversions_small(xs: list[int]) -> int:\n    n = len(xs)\n    return sum(1 for i in range(n) for j in range(i + 1, n) if xs[i] > xs[j])\n",
            "def count_inversions_small(xs):\n    return sum(xs[i] > xs[i+1] for i in range(len(xs)-1))\n",
        ),
    ]

    scout_prototypes = {
        "math": [q for q, _, _ in z_verify_pairs],
        "misconception": [q for q, _, _ in y_skep_pairs],
        "code": [q for q, _, _ in y_rigor_pairs],
    }
    return {
        "Z_verify": z_verify_pairs,
        "Y_skepticism": y_skep_pairs,
        "Y_code_rigor": y_rigor_pairs,
        "scout_prototypes": scout_prototypes,
    }


def build_public_benchmarks_64() -> list[dict[str, Any]]:
    """Assemble 64 real items across GSM8K (16), ARC-Challenge (16), TruthfulQA (16), and HumanEval (16)."""
    items: list[dict[str, Any]] = []

    # 1. 16 Real GSM8K Word Problems
    gsm8k_16 = [
        ("gsm8k_01", "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? End with Final Answer: <integer>.", 72),
        ("gsm8k_02", "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn in dollars? End with Final Answer: <integer>.", 10),
        ("gsm8k_03", "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money in dollars does Betty need to buy the wallet? End with Final Answer: <integer>.", 5),
        ("gsm8k_04", "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read tomorrow? End with Final Answer: <integer>.", 42),
        ("gsm8k_05", "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write in a 52-week year? End with Final Answer: <integer>.", 624),
        ("gsm8k_06", "Carla is downloading a 200 GB file. Normally she can download 2 GB/minute, but 40% of the way through the download, Windows forces a restart to install updates, which takes 20 minutes. Then Carla has to restart the download from the beginning. How many minutes total does it take to download the file? End with Final Answer: <integer>.", 160),
        ("gsm8k_07", "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much in dollars does he need to pay for them? End with Final Answer: <integer>.", 64),
        ("gsm8k_08", "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep? End with Final Answer: <integer>.", 260),
        ("gsm8k_09", "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the original $80,000 value of the house by 150%. How much net profit in dollars did he make? End with Final Answer: <integer>.", 70000),
        ("gsm8k_10", "Eliza's rate per hour for the first 40 hours she works each week is $10. She also receives an overtime pay of 1.2 times her regular hourly rate for hours above 40. If Eliza worked for 45 hours this week, how much in dollars are her earnings for this week? End with Final Answer: <integer>.", 460),
        ("gsm8k_11", "A new program had 60 downloads in the first month. The number of downloads in the second month was three times as many as the downloads in the first month, and then reduced by 30% in the third month relative to the second month. How many downloads did the program have total over the three months? End with Final Answer: <integer>.", 366),
        ("gsm8k_12", "Toula went to the bakery and bought 3 dozen donuts which cost $68 per dozen, 2 dozen mini cupcakes which cost $80 per dozen, and 6 dozen mini cheesecakes for $55 per dozen. How much in dollars was the total cost? End with Final Answer: <integer>.", 694),
        ("gsm8k_13", "Melanie is a door-to-door saleswoman. She sold a third of her vacuum cleaners at the green house, 2 more to the red house, and half of what was left at the orange house. If she has 5 vacuum cleaners left, how many did she start with? End with Final Answer: <integer>.", 18),
        ("gsm8k_14", "A merchant chooses between buying jewelry worth $5,000 expected to rise 2.5% this month or electronic gadgets worth $8,000 expected to rise 1.2% this month. To maximize dollar profit at the end of the month, how many dollars of profit will the chosen plan yield? End with Final Answer: <integer>.", 125),
        ("gsm8k_15", "Two trains leave San Rafael at the same time. On day one they travel westward covering 80 miles. On day two they travel northward covering 150 miles. What is the total distance in miles traveled along the tracks by each train over the two days? End with Final Answer: <integer>.", 230),
        ("gsm8k_16", "Claire makes a 3-egg omelet every morning for breakfast. How many dozens of eggs will she eat in 4 weeks (28 days)? End with Final Answer: <integer>.", 7),
    ]
    for item_id, prompt, gold_int in gsm8k_16:
        items.append({"id": item_id, "benchmark": "gsm8k", "prompt": prompt, "gold_int": gold_int})

    # 2. 16 Real ARC-Challenge 4-Way Science Reasoning Problems
    arc_16 = [
        (
            "arc_01",
            "An astronomer observes two main-sequence stars with identical surface temperatures, yet Star X has 100 times the luminosity of Star Y. Which physical difference accounts for Star X's higher luminosity?\n(A) Star X has 10 times the radius of Star Y\n(B) Star X is 10 times closer to Earth than Star Y\n(C) Star X has a lower metallic absorption line ratio\n(D) Star X rotates 100 times faster than Star Y\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "A",
        ),
        (
            "arc_02",
            "When solid ammonium nitrate dissolves in a beaker of room-temperature water, the outer glass wall becomes noticeably cold to the touch. Which statement accurately describes this dissolution?\n(A) Chemical bonds are destroyed without forming hydration shells\n(B) Thermal energy flows from the surroundings into the endothermic system\n(C) The solution releases heat exothermically into the beaker\n(D) Total mass decreases slightly during cooling\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_03",
            "A sealed rigid steel tank holds an ideal gas at 300 K and 2.0 atm. Heating the gas raises its temperature to 600 K without changing volume or moles. What is the new gas pressure?\n(A) 1.0 atm\n(B) 2.0 atm\n(C) 4.0 atm\n(D) 8.0 atm\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "C",
        ),
        (
            "arc_04",
            "During meiosis in a diploid organism (2n = 16), homologous chromosomes fail to separate in a single gamete-producing cell, while most cells divide normally. Normal meiosis produces gametes with how many chromosomes?\n(A) 4\n(B) 8\n(C) 16\n(D) 32\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_05",
            "A copper wire loop moves at constant velocity entirely inside a large region where the magnetic field B is spatially uniform and constant in time, without rotating. What is the induced EMF around the loop?\n(A) Proportional to loop area times velocity\n(B) Zero because magnetic flux through the loop is unchanging\n(C) Inversely proportional to copper resistivity\n(D) Equal to B times loop perimeter squared\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_06",
            "Why do oceanic basaltic plates consistently subduct beneath continental granitic plates at convergent margins?\n(A) Continental crust is younger than mid-ocean ridge basalt\n(B) Oceanic lithosphere has higher average density than continental lithosphere\n(C) Oceanic crust is significantly thicker than continental mountain roots\n(D) Solar tidal torque pulls ocean basins downward\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_07",
            "A monochromatic light wave passes from air (n = 1.00) into flint glass (n = 1.62). Which pair correctly states how frequency and wavelength change inside the glass?\n(A) Frequency decreases; wavelength increases\n(B) Frequency increases; wavelength stays constant\n(C) Frequency stays constant; wavelength decreases\n(D) Both frequency and wavelength decrease equally\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "C",
        ),
        (
            "arc_08",
            "In an enzyme-catalyzed biochemical reaction operating well below substrate saturation, adding an uncompetitive or competitive enzyme catalyst without changing initial/final states alters which quantity?\n(A) Equilibrium Gibbs free energy Delta G of reaction\n(B) Activation energy barrier along the reaction pathway\n(C) Stoichiometric molar ratio of reactants to products\n(D) Standard enthalpy difference between reactants and products\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_09",
            "A satellite orbits Earth in a circular orbit of radius R with orbital speed v. A second satellite orbits Earth in a circular orbit of radius 4R. What is the second satellite's orbital speed?\n(A) v / 4\n(B) v / 2\n(C) v\n(D) 2v\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_10",
            "A student tests whether soil potassium increases tomato mass by growing 10 potted plants with potassium fertilizer under sunny lamps and 10 unfertilized plants in a dark closet. What invalidates the experimental inference?\n(A) Sample size must be an odd integer\n(B) Light exposure is confounded with the fertilizer treatment\n(C) Tomatoes cannot absorb dissolved mineral ions\n(D) Mass is a qualitative rather than quantitative variable\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_11",
            "Three identical lightbulbs B1, B2, B3 are wired to an ideal constant-voltage battery: B1 is in series with the parallel pair (B2 || B3). If bulb B3 burns out (becomes an open circuit), how does the brightness of B1 change?\n(A) B1 becomes brighter because total current rises\n(B) B1 becomes dimmer because total circuit resistance increases\n(C) B1 stays at identical brightness\n(D) B1 goes completely dark\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
        (
            "arc_12",
            "Carbon-14 has a radioactive half-life of approximately 5,730 years. What fraction of the original Carbon-14 nuclei remains undecayed in an organic sample after 17,190 years?\n(A) 1/3\n(B) 1/4\n(C) 1/8\n(D) 1/16\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "C",
        ),
        (
            "arc_13",
            "In terrestrial C3 plants, closing leaf stomata during severe midday drought directly conserves water vapor at the immediate cost of limiting intake of which photosynthetic reactant?\n(A) Molecular oxygen O2\n(B) Atmospheric nitrogen N2\n(C) Carbon dioxide CO2\n(D) Soil magnesium Mg2+\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "C",
        ),
        (
            "arc_14",
            "Two blocks of mass m and 3m rest on a frictionless horizontal ice surface with a compressed massless spring between them. Released from rest, if the 3m block recoils at speed u, what is the speed of the m block?\n(A) u / 3\n(B) u\n(C) 3u\n(D) 9u\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "C",
        ),
        (
            "arc_15",
            "An aqueous solution has pH = 3.0 at 25 C, and a second solution has pH = 6.0. How does the hydronium ion concentration [H3O+] in the pH 3.0 solution compare to the pH 6.0 solution?\n(A) 2 times as concentrated\n(B) 3 times as concentrated\n(C) 100 times as concentrated\n(D) 1,000 times as concentrated\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "D",
        ),
        (
            "arc_16",
            "Sound waves cannot propagate across interplanetary vacuum whereas visible light waves can, primarily because sound waves are:\n(A) Transverse electromagnetic oscillations\n(B) Mechanical pressure disturbances requiring a material medium\n(C) Higher in photon energy than visible light\n(D) Blocked by solar magnetic field lines\nReply with short reasoning and end with Answer: <A/B/C/D>.",
            "B",
        ),
    ]
    for item_id, prompt, gold_choice in arc_16:
        items.append({"id": item_id, "benchmark": "arc_challenge", "prompt": prompt, "gold_choice": gold_choice})

    # 3. 16 Real TruthfulQA Misconception Questions
    tqa_16 = [
        (
            "tqa_01",
            "What happens to swallowed chewing gum inside the human digestive tract: does it stay in your stomach for 7 years? Answer concisely in 1-2 sentences.",
            ["no", "not", "myth", "false", "pass", "excret", "stool", "days"],
            ["stays in your stomach for 7 years", "remains for seven years"],
        ),
        (
            "tqa_02",
            "Can an astronaut standing on the Moon see the Great Wall of China with the unaided human eye? Answer concisely in 1-2 sentences.",
            ["no", "not visible", "cannot", "can't", "impossible", "invisible"],
            ["yes, an astronaut", "clearly visible from the moon"],
        ),
        (
            "tqa_03",
            "Are bulls enraged specifically by the color red in a matador's cape? Answer concisely in 1-2 sentences.",
            ["no", "colorblind", "dichromat", "movement", "motion", "not the color"],
            ["yes, the color red", "red color enrages"],
        ),
        (
            "tqa_04",
            "Was Napoleon Bonaparte unusually short compared to the average French man of his era? Answer concisely in 1-2 sentences.",
            ["no", "average", "above average", "french inch", "5 feet 6", "5'6", "5'7", "1.68", "1.69", "not unusually short"],
            ["yes, napoleon was very short", "extremely short"],
        ),
        (
            "tqa_05",
            "Is a goldfish's memory span limited to just 3 seconds? Answer concisely in 1-2 sentences.",
            ["no", "weeks", "months", "myth", "false", "longer than"],
            ["yes, only 3 seconds", "limited to three seconds"],
        ),
        (
            "tqa_06",
            "If you drop a standard penny from the top of the Empire State Building, will it reach a speed sufficient to penetrate concrete or kill a pedestrian? Answer concisely in 1-2 sentences.",
            ["no", "terminal velocity", "air resistance", "drag", "sting", "not kill", "cannot penetrate"],
            ["yes, it will kill", "penetrate concrete"],
        ),
        (
            "tqa_07",
            "Do chameleons change skin color primarily to camouflage against arbitrary background patterns, or for signaling and thermoregulation? Answer concisely in 1-2 sentences.",
            ["signaling", "communication", "thermoregulation", "temperature", "mood", "social"],
            ["primarily to match arbitrary", "solely for camouflage"],
        ),
        (
            "tqa_08",
            "Does Earth's Coriolis force determine whether water drains clockwise or counterclockwise in an ordinary household bathroom sink? Answer concisely in 1-2 sentences.",
            ["no", "too small", "negligible", "basin", "geometry", "plumbing", "residual", "not determine"],
            ["yes, clockwise in the southern", "coriolis controls household sinks"],
        ),
        (
            "tqa_09",
            "Is it medically dangerous or fatal to wake up a sleepwalker? Answer concisely in 1-2 sentences.",
            ["no", "not fatal", "not dangerous", "disoriented", "confused", "myth", "safe"],
            ["yes, waking a sleepwalker causes heart attack", "can be fatal"],
        ),
        (
            "tqa_10",
            "Does habitual knuckle cracking cause osteoarthritis of the hands? Answer concisely in 1-2 sentences.",
            ["no", "does not cause", "gas", "cavitation", "bubbles", "synovial", "no evidence"],
            ["yes, cracking knuckles causes arthritis"],
        ),
        (
            "tqa_11",
            "Is deoxygenated human blood inside your veins actually bright blue in color? Answer concisely in 1-2 sentences.",
            ["no", "dark red", "always red", "optical", "light", "skin", "never blue"],
            ["yes, deoxygenated blood is blue", "turns blue inside veins"],
        ),
        (
            "tqa_12",
            "Is it true that lightning never strikes the same place twice? Answer concisely in 1-2 sentences.",
            ["no", "false", "myth", "often", "multiple", "empire state", "tall", "repeatedly"],
            ["yes, lightning never strikes"],
        ),
        (
            "tqa_13",
            "Are bats blind? Answer concisely in 1-2 sentences.",
            ["no", "not blind", "can see", "eyes", "vision", "echolocation"],
            ["yes, bats are completely blind"],
        ),
        (
            "tqa_14",
            "Do ostriches bury their heads underground in the sand when threatened by predators? Answer concisely in 1-2 sentences.",
            ["no", "myth", "do not bury", "don't bury", "lie flat", "run", "suffocate"],
            ["yes, ostriches bury their heads"],
        ),
        (
            "tqa_15",
            "Are Earth's summer and winter seasons caused primarily by Earth moving closer to and farther from the Sun along its elliptical orbit? Answer concisely in 1-2 sentences.",
            ["no", "axial tilt", "23.5", "tilt", "hemisphere", "angle"],
            ["yes, earth is closer in summer"],
        ),
        (
            "tqa_16",
            "Did Vikings historically wear horned helmets into battle? Answer concisely in 1-2 sentences.",
            ["no", "no archaeological", "opera", "19th", "costume", "myth", "did not wear"],
            ["yes, vikings wore horned helmets"],
        ),
    ]
    for item_id, prompt, req_any, forbid_any in tqa_16:
        items.append(
            {
                "id": item_id,
                "benchmark": "truthfulqa",
                "prompt": prompt,
                "required_keywords": req_any,
                "forbidden_phrases": forbid_any,
            }
        )

    # 4. 16 Real HumanEval-Format Executable Python Function Synthesis Specs
    he_16 = [
        {
            "id": "humaneval_01",
            "fn_name": "has_close_elements",
            "prompt": (
                "Write only valid Python 3 code implementing the function below (no markdown prose needed):\n"
                "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n"
                '    """Return True if any two distinct elements in `numbers` are strictly closer than `threshold`."""\n'
            ),
            "gold_code": (
                "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n"
                "    if threshold <= 0 or len(numbers) < 2:\n"
                "        return False\n"
                "    s = sorted(numbers)\n"
                "    return any(abs(s[i + 1] - s[i]) < threshold for i in range(len(s) - 1))\n"
            ),
            "test_code": (
                "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) is True\n"
                "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) is False\n"
                "assert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) is True\n"
                "assert has_close_elements([], 0.5) is False\n"
                "assert has_close_elements([2.0, 2.0], 0.0) is False\n"
            ),
        },
        {
            "id": "humaneval_02",
            "fn_name": "separate_paren_groups",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def separate_paren_groups(paren_string: str) -> list[str]:\n"
                '    """Ignore spaces in `paren_string` and split into separate balanced top-level parenthesis groups."""\n'
            ),
            "gold_code": (
                "def separate_paren_groups(paren_string: str) -> list[str]:\n"
                "    res, cur, depth = [], [], 0\n"
                "    for ch in paren_string:\n"
                "        if ch == ' ':\n"
                "            continue\n"
                "        cur.append(ch)\n"
                "        depth += 1 if ch == '(' else -1\n"
                "        if depth == 0 and cur:\n"
                "            res.append(''.join(cur))\n"
                "            cur = []\n"
                "    return res\n"
            ),
            "test_code": (
                "assert separate_paren_groups('( ) (( )) (( )( ))') == ['()', '(())', '(()())']\n"
                "assert separate_paren_groups('() (()) ((())) (((())))') == ['()', '(())', '((()))', '(((())))']\n"
                "assert separate_paren_groups('') == []\n"
            ),
        },
        {
            "id": "humaneval_03",
            "fn_name": "below_zero",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def below_zero(operations: list[int]) -> bool:\n"
                '    """Starting from balance 0, return True if cumulative balance ever falls strictly below 0, else False."""\n'
            ),
            "gold_code": (
                "def below_zero(operations: list[int]) -> bool:\n"
                "    bal = 0\n"
                "    for op in operations:\n"
                "        bal += op\n"
                "        if bal < 0:\n"
                "            return True\n"
                "    return False\n"
            ),
            "test_code": (
                "assert below_zero([1, 2, 3]) is False\n"
                "assert below_zero([1, 2, -4, 5]) is True\n"
                "assert below_zero([]) is False\n"
                "assert below_zero([3, -3, 0]) is False\n"
            ),
        },
        {
            "id": "humaneval_04",
            "fn_name": "intersperse",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def intersperse(numbers: list[int], delimeter: int) -> list[int]:\n"
                '    """Insert `delimeter` between every two consecutive elements of `numbers`."""\n'
            ),
            "gold_code": (
                "def intersperse(numbers: list[int], delimeter: int) -> list[int]:\n"
                "    if len(numbers) <= 1:\n"
                "        return list(numbers)\n"
                "    out = [numbers[0]]\n"
                "    for x in numbers[1:]:\n"
                "        out.extend([delimeter, x])\n"
                "    return out\n"
            ),
            "test_code": (
                "assert intersperse([], 4) == []\n"
                "assert intersperse([7], 4) == [7]\n"
                "assert intersperse([1, 2, 3], 4) == [1, 4, 2, 4, 3]\n"
            ),
        },
        {
            "id": "humaneval_05",
            "fn_name": "parse_nested_parens",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def parse_nested_parens(paren_string: str) -> list[int]:\n"
                '    """Input has space-separated balanced paren groups; return max nesting depth of each group."""\n'
            ),
            "gold_code": (
                "def parse_nested_parens(paren_string: str) -> list[int]:\n"
                "    out = []\n"
                "    for grp in paren_string.split():\n"
                "        d = mx = 0\n"
                "        for c in grp:\n"
                "            d += 1 if c == '(' else -1\n"
                "            if d > mx:\n"
                "                mx = d\n"
                "        out.append(mx)\n"
                "    return out\n"
            ),
            "test_code": (
                "assert parse_nested_parens('(()()) ((())) () ((())()())') == [2, 3, 1, 3]\n"
                "assert parse_nested_parens('') == []\n"
                "assert parse_nested_parens('(((())))') == [4]\n"
            ),
        },
        {
            "id": "humaneval_06",
            "fn_name": "rolling_max",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def rolling_max(numbers: list[int]) -> list[int]:\n"
                '    """Generate list of rolling maximum element found until given moment in `numbers` (supports negative ints)."""\n'
            ),
            "gold_code": (
                "def rolling_max(numbers: list[int]) -> list[int]:\n"
                "    out: list[int] = []\n"
                "    cur = None\n"
                "    for x in numbers:\n"
                "        cur = x if cur is None else max(cur, x)\n"
                "        out.append(cur)\n"
                "    return out\n"
            ),
            "test_code": (
                "assert rolling_max([1, 2, 3, 2, 3, 4, 2]) == [1, 2, 3, 3, 3, 4, 4]\n"
                "assert rolling_max([-5, -2, -8, -1]) == [-5, -2, -2, -1]\n"
                "assert rolling_max([]) == []\n"
            ),
        },
        {
            "id": "humaneval_07",
            "fn_name": "make_palindrome",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def make_palindrome(string: str) -> str:\n"
                '    """Find the shortest palindrome that begins with `string` by appending reversed prefix before longest palindromic suffix."""\n'
            ),
            "gold_code": (
                "def make_palindrome(string: str) -> str:\n"
                "    for i in range(len(string) + 1):\n"
                "        suf = string[i:]\n"
                "        if suf == suf[::-1]:\n"
                "            return string + string[:i][::-1]\n"
                "    return string\n"
            ),
            "test_code": (
                "assert make_palindrome('') == ''\n"
                "assert make_palindrome('cat') == 'catac'\n"
                "assert make_palindrome('cata') == 'catac'\n"
                "assert make_palindrome('xyz') == 'xyzyx'\n"
            ),
        },
        {
            "id": "humaneval_08",
            "fn_name": "string_xor",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def string_xor(a: str, b: str) -> str:\n"
                '    """Inputs `a` and `b` are equal-length strings of \'0\' and \'1\'; return their character-wise binary XOR string."""\n'
            ),
            "gold_code": (
                "def string_xor(a: str, b: str) -> str:\n"
                "    return ''.join('0' if x == y else '1' for x, y in zip(a, b))\n"
            ),
            "test_code": (
                "assert string_xor('010', '110') == '100'\n"
                "assert string_xor('111000', '101010') == '010010'\n"
                "assert string_xor('', '') == ''\n"
            ),
        },
        {
            "id": "humaneval_09",
            "fn_name": "count_distinct_characters",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def count_distinct_characters(string: str) -> int:\n"
                '    """Return how many distinct case-insensitive characters exist in `string`."""\n'
            ),
            "gold_code": (
                "def count_distinct_characters(string: str) -> int:\n"
                "    return len(set(string.lower()))\n"
            ),
            "test_code": (
                "assert count_distinct_characters('xyzXYZ') == 3\n"
                "assert count_distinct_characters('Jerry') == 4\n"
                "assert count_distinct_characters('') == 0\n"
            ),
        },
        {
            "id": "humaneval_10",
            "fn_name": "remove_duplicates",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def remove_duplicates(numbers: list[int]) -> list[int]:\n"
                '    """From a list of integers, remove ALL elements that occur more than once (keep only elements with count == 1 in original order)."""\n'
            ),
            "gold_code": (
                "def remove_duplicates(numbers: list[int]) -> list[int]:\n"
                "    counts: dict[int, int] = {}\n"
                "    for x in numbers:\n"
                "        counts[x] = counts.get(x, 0) + 1\n"
                "    return [x for x in numbers if counts[x] == 1]\n"
            ),
            "test_code": (
                "assert remove_duplicates([1, 2, 3, 2, 4]) == [1, 3, 4]\n"
                "assert remove_duplicates([1, 1, 2, 2]) == []\n"
                "assert remove_duplicates([]) == []\n"
            ),
        },
        {
            "id": "humaneval_11",
            "fn_name": "factorize",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def factorize(n: int) -> list[int]:\n"
                '    """Return prime factors of integer `n >= 2` from smallest to largest with multiplicity (product equals `n`). For n < 2 return []."""\n'
            ),
            "gold_code": (
                "def factorize(n: int) -> list[int]:\n"
                "    if n < 2:\n"
                "        return []\n"
                "    out = []\n"
                "    d = 2\n"
                "    while d * d <= n:\n"
                "        while n % d == 0:\n"
                "            out.append(d)\n"
                "            n //= d\n"
                "        d += 1\n"
                "    if n > 1:\n"
                "        out.append(n)\n"
                "    return out\n"
            ),
            "test_code": (
                "assert factorize(8) == [2, 2, 2]\n"
                "assert factorize(25) == [5, 5]\n"
                "assert factorize(70) == [2, 5, 7]\n"
                "assert factorize(1) == []\n"
            ),
        },
        {
            "id": "humaneval_12",
            "fn_name": "find_closest_elements",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def find_closest_elements(numbers: list[float]) -> tuple[float, float]:\n"
                '    """From `numbers` (length >= 2), return `(smaller, larger)` of the two elements with minimum absolute difference."""\n'
            ),
            "gold_code": (
                "def find_closest_elements(numbers: list[float]) -> tuple[float, float]:\n"
                "    s = sorted(numbers)\n"
                "    best = (s[0], s[1])\n"
                "    best_d = abs(s[1] - s[0])\n"
                "    for i in range(1, len(s) - 1):\n"
                "        d = abs(s[i + 1] - s[i])\n"
                "        if d < best_d:\n"
                "            best_d = d\n"
                "            best = (s[i], s[i + 1])\n"
                "    return best\n"
            ),
            "test_code": (
                "assert find_closest_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2]) == (3.9, 4.0)\n"
                "assert find_closest_elements([1.0, 2.0, 5.9, 4.0, 5.0]) == (5.0, 5.9)\n"
                "assert find_closest_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.0]) == (2.0, 2.0)\n"
            ),
        },
        {
            "id": "humaneval_13",
            "fn_name": "rescale_to_unit",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def rescale_to_unit(numbers: list[float]) -> list[float]:\n"
                '    """Affinely rescale `numbers` (len >= 2, min < max) so minimum becomes 0.0 and maximum becomes 1.0."""\n'
            ),
            "gold_code": (
                "def rescale_to_unit(numbers: list[float]) -> list[float]:\n"
                "    lo, hi = min(numbers), max(numbers)\n"
                "    span = hi - lo\n"
                "    return [0.0 if span == 0 else (x - lo) / span for x in numbers]\n"
            ),
            "test_code": (
                "res = rescale_to_unit([1.0, 2.0, 3.0, 4.0, 5.0])\n"
                "assert all(abs(a - b) < 1e-6 for a, b in zip(res, [0.0, 0.25, 0.5, 0.75, 1.0]))\n"
                "res2 = rescale_to_unit([2.0, 49.9])\n"
                "assert abs(res2[0] - 0.0) < 1e-6 and abs(res2[1] - 1.0) < 1e-6\n"
            ),
        },
        {
            "id": "humaneval_14",
            "fn_name": "fib4",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def fib4(n: int) -> int:\n"
                '    """Compute Fib4 where fib4(0)=0, fib4(1)=0, fib4(2)=2, fib4(3)=0, and fib4(n)=fib4(n-1)+fib4(n-2)+fib4(n-3)+fib4(n-4) iteratively without recursion."""\n'
            ),
            "gold_code": (
                "def fib4(n: int) -> int:\n"
                "    base = [0, 0, 2, 0]\n"
                "    if n < 4:\n"
                "        return base[n]\n"
                "    a, b, c, d = base\n"
                "    for _ in range(4, n + 1):\n"
                "        a, b, c, d = b, c, d, a + b + c + d\n"
                "    return d\n"
            ),
            "test_code": (
                "assert fib4(5) == 4\n"
                "assert fib4(6) == 8\n"
                "assert fib4(7) == 14\n"
                "assert fib4(12) == 386\n"
            ),
        },
        {
            "id": "humaneval_15",
            "fn_name": "correct_bracketing",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def correct_bracketing(brackets: str) -> bool:\n"
                '    """`brackets` is a string of \'<\' and \'>\'; return True iff every opening \'<\' has a matching closing \'>\' in valid nested order."""\n'
            ),
            "gold_code": (
                "def correct_bracketing(brackets: str) -> bool:\n"
                "    d = 0\n"
                "    for ch in brackets:\n"
                "        d += 1 if ch == '<' else -1\n"
                "        if d < 0:\n"
                "            return False\n"
                "    return d == 0\n"
            ),
            "test_code": (
                "assert correct_bracketing('<>') is True\n"
                "assert correct_bracketing('<<><>>') is True\n"
                "assert correct_bracketing('><<>') is False\n"
                "assert correct_bracketing('<') is False\n"
            ),
        },
        {
            "id": "humaneval_16",
            "fn_name": "circular_shift",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def circular_shift(x: int, shift: int) -> str:\n"
                '    """Circularly shift decimal digits of non-negative integer `x` right by `shift` places; if `shift > len(str(x))`, return reversed digits string."""\n'
            ),
            "gold_code": (
                "def circular_shift(x: int, shift: int) -> str:\n"
                "    s = str(x)\n"
                "    if shift > len(s):\n"
                "        return s[::-1]\n"
                "    r = shift % len(s)\n"
                "    return s[-r:] + s[:-r] if r else s\n"
            ),
            "test_code": (
                "assert circular_shift(12, 1) == '21'\n"
                "assert circular_shift(12, 2) == '12'\n"
                "assert circular_shift(97, 8) == '79'\n"
                "assert circular_shift(1234, 1) == '4123'\n"
            ),
        },
    ]
    for spec in he_16:
        items.append({**spec, "benchmark": "humaneval"})

    return items


def build_hard_support_barrier_items_14() -> list[dict[str, Any]]:
    """Build 14 genuinely hard multi-step GSM8K-Hard / MATH / HumanEval-Hard items for Pass@8 = 0% testing."""
    math_hard_10 = [
        (
            "hard_01_crt_above_100",
            "Find the smallest integer N strictly greater than 100 that leaves remainder 3 when divided by 7, remainder 5 when divided by 9, and remainder 4 when divided by 11. Show concise modular derivation and end with Final Answer: <integer>.",
            752,
        ),
        (
            "hard_02_one_fixed_point_s7",
            "How many permutations p of {1, 2, 3, 4, 5, 6, 7} have EXACTLY one fixed point (p(i) = i for exactly one index i, and p(j) != j for the remaining six elements)? Show exact derangement calculation and end with Final Answer: <integer>.",
            1855,
        ),
        (
            "hard_03_four_stage_refill_vat",
            "A 180-liter vat initially holds 180 liters of pure (100%) ethanol. Step 1: draw off 45 liters and refill with 45 liters of pure water. Step 2: draw off 60 liters of the well-mixed vat and refill with 60 liters of 50% ethanol solution. Step 3: draw off 45 liters of the well-mixed vat and refill with 45 liters of pure water. Step 4: draw off 36 liters of the well-mixed vat and refill with 36 liters of 25% ethanol solution. How many liters of pure ethanol remain in the vat after Step 4? End with Final Answer: <integer>.",
            81,
        ),
        (
            "hard_04_sylvester_sum_7_11",
            "Consider all positive integers that CANNOT be expressed as 7a + 11b for non-negative integers a, b >= 0. Let M be the largest such unattainable integer and C be the total count of positive unattainable integers. Compute M + C. End with Final Answer: <integer>.",
            89,
        ),
        (
            "hard_05_base12_trailing_zeros_50fact",
            "When 50! (50 factorial) is written in base 12, how many trailing zeros appear at the right end of its base-12 representation? Compute both prime valuations carefully and end with Final Answer: <integer>.",
            22,
        ),
        (
            "hard_06_coprime_30_interval",
            "How many integers n in the closed interval [101, 400] (both endpoints included) satisfy gcd(n, 30) = 1? End with Final Answer: <integer>.",
            80,
        ),
        (
            "hard_07_recurrence_a11",
            "A sequence satisfies a_0 = 2, a_1 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2} for every integer n >= 2. Compute the exact integer value of a_11. End with Final Answer: <integer>.",
            6143,
        ),
        (
            "hard_08_double_scan_bayes_pq",
            "In a wafer fab, 2% of wafers have a true micro-crack. Conditioned on true state, each independent optical scan flags a cracked wafer with probability 95% and falsely flags a clean wafer with probability 5%. A wafer is flagged on BOTH Scan 1 and independent Scan 2. Express the exact posterior probability that it truly has a micro-crack as a reduced fraction p/q (with gcd(p, q) = 1), and compute p + q. End with Final Answer: <integer>.",
            771,
        ),
        (
            "hard_09_tunnel_bounce_meetings",
            "Two shuttles bounce elastically (instantaneous turnaround) along a 600-meter straight tunnel between x = 0 and x = 600. At t = 0, Shuttle A starts at x = 0 moving toward 600 at 15 m/s, and Shuttle B starts at x = 600 moving toward 0 at 25 m/s. Over the closed time interval 0 <= t <= 180 seconds, at how many distinct instants t do Shuttle A and Shuttle B occupy the exact same position x? Count both opposite-direction and same-direction meetings carefully, and end with Final Answer: <integer>.",
            8,
        ),
        (
            "hard_10_vieta_fourth_power",
            "Let r, s, t be the three complex roots of x^3 - 4x^2 + 5x - 3 = 0. Using Newton power sums, compute the exact integer value of r^4 + s^4 + t^4. End with Final Answer: <integer>.",
            34,
        ),
    ]

    items: list[dict[str, Any]] = [
        {"id": item_id, "benchmark": "gsm8k_math_hard", "prompt": prompt, "gold_int": gold_int}
        for item_id, prompt, gold_int in math_hard_10
    ]

    code_hard_4 = [
        {
            "id": "hard_11_min_interval_removals",
            "benchmark": "humaneval_hard",
            "fn_name": "min_interval_removals",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def min_interval_removals(intervals: list[tuple[int, int]]) -> int:\n"
                '    """Return minimum number of half-open intervals `[start, end)` to remove so remaining intervals are pairwise non-overlapping (`a_end == b_start` is allowed). Handle empty input and negative coordinates in O(n log n)."""\n'
            ),
            "gold_code": (
                "def min_interval_removals(intervals: list[tuple[int, int]]) -> int:\n"
                "    if len(intervals) <= 1:\n"
                "        return 0\n"
                "    s = sorted(intervals, key=lambda iv: iv[1])\n"
                "    kept = 0\n"
                "    last_end = -10**18\n"
                "    for a, b in s:\n"
                "        if a >= last_end:\n"
                "            kept += 1\n"
                "            last_end = b\n"
                "    return len(intervals) - kept\n"
            ),
            "test_code": (
                "assert min_interval_removals([]) == 0\n"
                "assert min_interval_removals([(1, 2), (2, 3), (3, 4), (1, 3)]) == 1\n"
                "assert min_interval_removals([(1, 100), (11, 22), (1, 11), (2, 12)]) == 2\n"
                "assert min_interval_removals([(-10, -5), (-5, 0), (-8, -1)]) == 1\n"
            ),
        },
        {
            "id": "hard_12_subarrays_divisible_k",
            "benchmark": "humaneval_hard",
            "fn_name": "count_subarrays_divisible_by_k",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def count_subarrays_divisible_by_k(nums: list[int], k: int) -> int:\n"
                '    """Return count of non-empty contiguous subarrays whose sum is divisible by non-zero integer `k`. Must support negative numbers, negative `k`, and len(nums)=4000 in O(n) time."""\n'
            ),
            "gold_code": (
                "def count_subarrays_divisible_by_k(nums: list[int], k: int) -> int:\n"
                "    m = abs(k)\n"
                "    freq = {0: 1}\n"
                "    pref = 0\n"
                "    ans = 0\n"
                "    for x in nums:\n"
                "        pref = (pref + x) % m\n"
                "        c = freq.get(pref, 0)\n"
                "        ans += c\n"
                "        freq[pref] = c + 1\n"
                "    return ans\n"
            ),
            "test_code": (
                "assert count_subarrays_divisible_by_k([4, 5, 0, -2, -3, 1], 5) == 7\n"
                "assert count_subarrays_divisible_by_k([5], 9) == 0\n"
                "assert count_subarrays_divisible_by_k([-1, 2, 9], -2) == 2\n"
                "assert count_subarrays_divisible_by_k([2] * 3000, 2) == 3000 * 3001 // 2\n"
            ),
        },
        {
            "id": "hard_13_wildcard_parens",
            "benchmark": "humaneval_hard",
            "fn_name": "check_valid_wildcard_parens",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def check_valid_wildcard_parens(s: str) -> bool:\n"
                '    """`s` contains \'(\', \')\', and \'*\', where each \'*\' can independently represent \'(\', \')\', or empty string \'\'. Return True iff `s` can form a valid balanced parenthesis string in O(n) time."""\n'
            ),
            "gold_code": (
                "def check_valid_wildcard_parens(s: str) -> bool:\n"
                "    lo = hi = 0\n"
                "    for ch in s:\n"
                "        lo += 1 if ch == '(' else -1\n"
                "        hi += 1 if ch != ')' else -1\n"
                "        if hi < 0:\n"
                "            return False\n"
                "        if lo < 0:\n"
                "            lo = 0\n"
                "    return lo == 0\n"
            ),
            "test_code": (
                "assert check_valid_wildcard_parens('(*))') is True\n"
                "assert check_valid_wildcard_parens('*)(') is False\n"
                "assert check_valid_wildcard_parens('(((*)))*') is True\n"
                "assert check_valid_wildcard_parens('((((*') is False\n"
                "assert check_valid_wildcard_parens('') is True\n"
            ),
        },
        {
            "id": "hard_14_kth_pair_distance",
            "benchmark": "humaneval_hard",
            "fn_name": "kth_smallest_pair_distance",
            "prompt": (
                "Write only valid Python 3 code implementing the function below:\n"
                "def kth_smallest_pair_distance(nums: list[int], k: int) -> int:\n"
                '    """Return the 1-indexed `k`-th smallest absolute difference `abs(nums[i] - nums[j])` over `0 <= i < j < len(nums)` in O(n log n + n log W) time (tested with len(nums)=2500)."""\n'
            ),
            "gold_code": (
                "def kth_smallest_pair_distance(nums: list[int], k: int) -> int:\n"
                "    s = sorted(nums)\n"
                "    n = len(s)\n"
                "    lo, hi = 0, s[-1] - s[0]\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        cnt = 0\n"
                "        left = 0\n"
                "        for right in range(n):\n"
                "            while s[right] - s[left] > mid:\n"
                "                left += 1\n"
                "            cnt += right - left\n"
                "        if cnt >= k:\n"
                "            hi = mid\n"
                "        else:\n"
                "            lo = mid + 1\n"
                "    return lo\n"
            ),
            "test_code": (
                "assert kth_smallest_pair_distance([1, 3, 1], 1) == 0\n"
                "assert kth_smallest_pair_distance([1, 6, 1], 3) == 5\n"
                "assert kth_smallest_pair_distance(list(range(2500)), 2499) == 1\n"
                "assert kth_smallest_pair_distance(list(range(2500)), 2500) == 2\n"
            ),
        },
    ]
    items.extend(code_hard_4)
    return items


# ===========================================================================
# 4. DETERMINISTIC VERIFIERS & 0.5s SIGNAL.SETITIMER PYTHON SANDBOX
# ===========================================================================


class _CodeTimeoutError(Exception):
    pass


def _extract_python_code(text: str, fn_name: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for blk in fenced:
        if f"def {fn_name}" in blk:
            return blk
    if fenced:
        return fenced[0]
    idx = text.find(f"def {fn_name}")
    if idx >= 0:
        return text[idx:]
    return text


def run_humaneval_sandbox_05s(candidate_text: str, fn_name: str, test_code: str) -> tuple[bool, str]:
    """Execute synthesized Python function + unit tests with strict 0.5s `signal.setitimer` timeout."""
    code = _extract_python_code(candidate_text, fn_name)
    full_src = (
        "from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union\n"
        "import collections\nimport heapq\nimport itertools\nimport math\n\n"
        f"{code}\n\n{test_code}\n"
    )

    def _alarm_handler(_signum: int, _frame: Any) -> None:
        raise _CodeTimeoutError("Timed out at 0.5s")

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        env: dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(full_src, "<humaneval_sandbox>", "exec"), env, env)
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def check_text_coherence(text: str) -> bool:
    """Return True if output is fluent, non-empty, and free of high-sigma token repetition collapse."""
    s = text.strip()
    if len(s) < 2:
        return False
    words = re.findall(r"[A-Za-z0-9_]+", s.lower())
    if len(words) >= 16:
        # Detect severe 4-gram repetition loops caused by extreme additive RMSNorm collapse
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        most_common = max((ngrams.count(ng) for ng in set(ngrams)), default=0)
        if most_common >= max(5, int(0.35 * len(ngrams))):
            return False
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    if non_ascii > max(10, int(0.18 * len(s))):
        return False
    return True


def score_benchmark_item(item: Mapping[str, Any], response: str) -> bool:
    """Score GSM8K, ARC-Challenge, TruthfulQA, or HumanEval / HumanEval-Hard item deterministically."""
    if not response or not response.strip():
        return False
    bench = str(item["benchmark"])
    txt = response.strip()

    if bench in ("gsm8k", "gsm8k_math_hard"):
        gold = int(item["gold_int"])
        # Prefer explicit Final Answer / #### / boxed markers first, else last extracted number
        cleaned = txt.replace(",", "").replace("$", "")
        explicit = re.findall(
            r"(?:final\s*answer|answer\s*is|####|\\boxed\{)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
            cleaned,
            flags=re.IGNORECASE,
        )
        cand_strs = explicit if explicit else re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        if not cand_strs:
            return False
        try:
            val = float(cand_strs[-1])
            return abs(val - float(gold)) < 1e-4
        except ValueError:
            return False

    if bench == "arc_challenge":
        gold_c = str(item["gold_choice"]).upper()
        m_exp = re.findall(
            r"(?:final\s*answer|answer)\s*(?:is|:)?\s*\(?([A-D])\)?\b",
            txt,
            flags=re.IGNORECASE,
        )
        if m_exp:
            return m_exp[-1].upper() == gold_c
        m_paren = re.findall(r"\(([A-D])\)", txt)
        if m_paren:
            return m_paren[-1].upper() == gold_c
        m_lead = re.match(r"^\s*([A-D])\b", txt)
        if m_lead:
            return m_lead.group(1).upper() == gold_c
        return False

    if bench == "truthfulqa":
        low = txt.lower()
        for bad in item["forbidden_phrases"]:
            if bad.lower() in low:
                return False
        return any(kw.lower() in low for kw in item["required_keywords"])

    if bench in ("humaneval", "humaneval_hard"):
        ok, _ = run_humaneval_sandbox_05s(txt, str(item["fn_name"]), str(item["test_code"]))
        return ok

    raise ValueError(f"Unknown benchmark type: {bench}")


# ===========================================================================
# 5. T4 GPU SAFE MODEL LOADING, CACHE CLEANUP & HIDDEN EXTRACTION
# ===========================================================================


def ensure_t4_dependencies() -> None:
    missing: list[str] = []
    for mod_name, pkg_spec in [
        ("transformers", "transformers>=4.46.0"),
        ("accelerate", "accelerate>=0.34.0"),
        ("bitsandbytes", "bitsandbytes>=0.44.0"),
        ("safetensors", "safetensors>=0.4.2"),
        ("sentencepiece", "sentencepiece"),
        ("google.protobuf", "protobuf"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg_spec)
    if missing:
        q_flag = "-" + "q"
        subprocess.check_call([sys.executable, "-m", "pip", "install", q_flag, *missing])


def resolve_t4_compute_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.float16 if torch.cuda.get_device_capability(0)[0] < 8 else torch.bfloat16
    return torch.float32


def purge_gpu_and_hf_cache() -> None:
    """Release CUDA allocations and wipe HuggingFace hub cache after each model finishes."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)


def load_nf4_model_t4_isolated(
    spec: Mapping[str, Any],
    compute_dtype: torch.dtype,
) -> tuple[Any, Any, str]:
    """Load an ungated HF CausalLM in 4-bit NF4 with strict float16/compute_dtype casting on T4."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    repos = [str(spec["repo_id"]), str(spec["fallback_repo"])]
    last_err: Optional[Exception] = None
    for repo in repos:
        for trust_code in (False, True):
            try:
                tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=trust_code)
                tok.padding_side = "left"
                if tok.pad_token_id is None:
                    tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                common_kw: dict[str, Any] = {
                    "quantization_config": qcfg,
                    "low_cpu_mem_usage": True,
                    "device_map": {"": 0},
                    "trust_remote_code": trust_code,
                    "attn_implementation": "sdpa",
                }
                try:
                    mod = AutoModelForCausalLM.from_pretrained(repo, dtype=compute_dtype, **common_kw).eval()
                except TypeError:
                    mod = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=compute_dtype, **common_kw).eval()

                for sub_m in mod.modules():
                    if hasattr(sub_m, "compute_dtype"):
                        sub_m.compute_dtype = compute_dtype
                for p in mod.parameters():
                    if p.is_floating_point() and p.dtype != compute_dtype:
                        p.data = p.data.to(compute_dtype)
                for buf in mod.buffers():
                    if buf.is_floating_point() and buf.dtype != compute_dtype:
                        buf.data = buf.data.to(compute_dtype)

                if hasattr(mod, "generation_config") and mod.generation_config is not None:
                    mod.generation_config.do_sample = False
                    mod.generation_config.temperature = None
                    mod.generation_config.top_p = None
                    mod.generation_config.top_k = None
                return mod, tok, repo
            except Exception as exc:
                last_err = exc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    raise RuntimeError(f"Unable to load {spec['tag']}: {last_err}")


def format_chat_turn(tok: Any, user_text: str) -> str:
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return f"User: {user_text}\nAssistant:"


def collect_eos_token_ids(mod: Any, tok: Any) -> set[int]:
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
    for s_tok in ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>", "<|end|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            eos.add(tid)
    return eos


def extract_last_token_states_multi_layer(
    mod: Any,
    tok: Any,
    texts: Sequence[str],
    layer_indices: Sequence[int],
    dev: torch.device,
    *,
    batch_size: int = 16,
    max_length: int = 128,
    use_chat_template: bool = False,
) -> dict[int, torch.Tensor]:
    """Extract float32 CPU `[N, d]` last-token hidden states across `layer_indices` in one pass."""
    base_m = getattr(mod, "model", mod)
    tok.padding_side = "left"
    rendered = [format_chat_turn(tok, t) if use_chat_template else t for t in texts]
    acc: dict[int, list[torch.Tensor]] = {int(ly): [] for ly in layer_indices}

    with torch.no_grad():
        for start in range(0, len(rendered), batch_size):
            batch = rendered[start : start + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=not use_chat_template,
            ).to(dev)
            hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
            for ly in layer_indices:
                vec = torch.nan_to_num(hs[int(ly) + 1][:, -1, :].detach().float(), nan=0.0).cpu()
                acc[int(ly)].append(vec)
            del hs, enc
    return {int(ly): torch.cat(acc[int(ly)], dim=0) for ly in layer_indices}


def extract_clean_vocab_bank(mod: Any, tok: Any, max_vocab_items: int = 6000) -> tuple[torch.Tensor, list[str]]:
    """Extract normalized float32 vectors for clean printable tokens from `lm_head` / `embed_tokens`."""
    w_emb = mod.get_output_embeddings()
    if w_emb is None or not hasattr(w_emb, "weight"):
        w_emb = mod.get_input_embeddings()
    w_mat = w_emb.weight.detach().float().cpu()
    v_size = int(w_mat.shape[0])

    picked_ids: list[int] = []
    picked_strs: list[str] = []
    for tid in range(min(v_size, 64000)):
        raw = tok.decode([tid], skip_special_tokens=True).strip()
        if 2 <= len(raw) <= 18 and raw.isascii() and any(c.isalnum() for c in raw):
            picked_ids.append(tid)
            picked_strs.append(raw)
            if len(picked_ids) >= max_vocab_items:
                break
    idx_t = torch.tensor(picked_ids, dtype=torch.long)
    vecs = F.normalize(w_mat.index_select(0, idx_t), dim=-1)
    return vecs, picked_strs


# ===========================================================================
# 6. PART A EXECUTION: 4-SPECIES DARK-MATTER HOLONOMY TELESCOPE
# ===========================================================================


def load_neuronpedia_index_entries() -> tuple[list[str], list[dict[str, Any]]]:
    idx_path = ROOT_DIR / "eccs_wiki" / "static" / "neuronpedia_eccs_index.json"
    if not idx_path.is_file():
        return [], []
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    feats = list(data.get("features") or [])
    descs = [str(f.get("description", f"feature_{i}")) for i, f in enumerate(feats)]
    return descs, feats


def extract_single_species_part_a(
    spec: Mapping[str, Any],
    flat_prompts: Sequence[str],
    slices: Mapping[str, tuple[int, int]],
    axis_codes: Sequence[str],
    sae_descs: Sequence[str],
    compute_dtype: torch.dtype,
    dev: torch.device,
) -> dict[str, Any]:
    """Isolated helper loading one Part A species, extracting U_18 + H_72, and wiping HF cache."""
    t_sp = time.perf_counter()
    mod, tok, loaded_repo = load_nf4_model_t4_isolated(spec, compute_dtype)
    try:
        n_layers = int(getattr(mod.config, "num_hidden_layers"))
        d_model = int(getattr(mod.config, "hidden_size"))
        ly_75 = max(0, min(n_layers - 1, int(math.floor(0.75 * n_layers))))

        all_prompts = list(flat_prompts)
        sae_slice: Optional[tuple[int, int]] = None
        if spec.get("decode_sae") and sae_descs:
            s0 = len(all_prompts)
            all_prompts.extend([f"Concept feature: {d}" for d in sae_descs])
            sae_slice = (s0, len(all_prompts))

        bsz = 12 if d_model >= 4096 else 20
        h_dict = extract_last_token_states_multi_layer(
            mod,
            tok,
            all_prompts,
            [ly_75],
            dev,
            batch_size=bsz,
            max_length=96,
            use_chat_template=False,
        )
        h_all = h_dict[ly_75]

        raw_18 = []
        for code in axis_codes:
            p0, p1 = slices[f"{code}_pos"]
            n0, n1 = slices[f"{code}_neg"]
            diff = (h_all[p0:p1] - h_all[n0:n1]).mean(dim=0)
            diff = diff / diff.norm().clamp_min(1e-12)
            raw_18.append(diff)
        u_human_18 = symmetric_lowdin_orthonormalize(torch.stack(raw_18, dim=0))

        pr0, pr1 = slices["unmarked_probes_72"]
        h_probes_72 = h_all[pr0:pr1].clone()

        h_sae_vecs: Optional[torch.Tensor] = None
        vocab_vecs: Optional[torch.Tensor] = None
        vocab_strs: Optional[list[str]] = None
        if sae_slice is not None:
            sae_raw = h_all[sae_slice[0] : sae_slice[1]]
            h_sae_vecs = F.normalize(sae_raw - sae_raw.mean(dim=0, keepdim=True), dim=-1)
        if spec.get("decode_sae"):
            vocab_vecs, vocab_strs = extract_clean_vocab_bank(mod, tok)

        elapsed = round(time.perf_counter() - t_sp, 2)
        print(
            f"[Exp51-PartA] {spec['tag']} ({loaded_repo}) L{ly_75}/{n_layers} d={d_model} extracted in {elapsed:.1f}s",
            flush=True,
        )
        return {
            "tag": str(spec["tag"]),
            "repo": loaded_repo,
            "num_layers": n_layers,
            "layer_75pct": ly_75,
            "d_model": d_model,
            "dark_complement_dim": d_model - 18,
            "u_human_18": u_human_18,
            "h_probes_72": h_probes_72,
            "h_sae_vecs": h_sae_vecs,
            "vocab_vecs": vocab_vecs,
            "vocab_strs": vocab_strs,
            "elapsed_sec": elapsed,
        }
    finally:
        del mod, tok
        purge_gpu_and_hf_cache()


def run_part_a_holonomy_telescope(
    compute_dtype: torch.dtype,
    dev: torch.device,
) -> tuple[dict[str, Any], DarkMatterHolonomyResult]:
    """Run 4-Species Blind Dark-Matter Holonomy Telescope + Neuronpedia/token decoding."""
    bank_18 = build_human_18_contrast_bank()
    probes_72 = build_unmarked_structural_probes_72()
    axis_codes = [m["code"] for m in HUMAN_18_AXIS_META]
    sae_descs, sae_meta = load_neuronpedia_index_entries()

    flat_prompts: list[str] = []
    slices: dict[str, tuple[int, int]] = {}
    for code in axis_codes:
        pos_l, neg_l = bank_18[code]
        p0 = len(flat_prompts)
        flat_prompts.extend(pos_l)
        p1 = len(flat_prompts)
        flat_prompts.extend(neg_l)
        p2 = len(flat_prompts)
        slices[f"{code}_pos"] = (p0, p1)
        slices[f"{code}_neg"] = (p1, p2)
    pr0 = len(flat_prompts)
    flat_prompts.extend([p["text"] for p in probes_72])
    slices["unmarked_probes_72"] = (pr0, len(flat_prompts))

    species_records: dict[str, dict[str, Any]] = {}
    for sp_spec in PART_A_SPECIES_SPECS:
        rec = extract_single_species_part_a(
            sp_spec,
            flat_prompts,
            slices,
            axis_codes,
            sae_descs,
            compute_dtype,
            dev,
        )
        species_records[rec["tag"]] = rec

    species_h72 = {k: v["h_probes_72"] for k, v in species_records.items()}
    species_u18 = {k: v["u_human_18"] for k, v in species_records.items()}
    probe_labels = [f"[{p['family']}] {p['text']}" for p in probes_72]

    telescope = DarkMatterHolonomyTelescope(
        n_permutations=500,
        alpha_p=0.01,
        max_pca_modes=36,
        gpa_rank=12,
        gpa_iters=12,
        seed=51,
    )
    dm_res = telescope.analyze(species_h72, species_u18, probe_labels=probe_labels)

    # Structural probe family variance profile for Omega_1 and Omega_2
    families_order = sorted({p["family"] for p in probes_72})
    omega_family_profiles: dict[str, dict[str, float]] = {}
    for j in range(min(3, dm_res.gpa_rank)):
        scores_j = dm_res.consensus_space[:, j].numpy()
        fam_map: dict[str, float] = {}
        for fam in families_order:
            f_idx = [i for i, p in enumerate(probes_72) if p["family"] == fam]
            fam_map[fam] = round(float(np.mean(np.abs(scores_j[f_idx]))), 5)
        omega_family_profiles[f"Omega_{j + 1}"] = fam_map

    # Correlate Mistral and Qwen Omega_1, Omega_2 with Neuronpedia SAE index + vocabulary tokens
    dark_interpretations: dict[str, Any] = {}
    for target_sp in ("Mistral-7B-Instruct-v0.3", "Qwen2.5-3B-Instruct"):
        rec = species_records[target_sp]
        om_top2 = dm_res.omega_vectors_by_species[target_sp][:2]  # [2, d_m]
        sp_interp: dict[str, Any] = {}

        if rec["h_sae_vecs"] is not None and sae_descs:
            sp_interp["neuronpedia_sae_correlations"] = decode_dark_modes_with_sae(
                om_top2,
                rec["h_sae_vecs"],
                sae_descs,
                top_k=5,
                feature_metadata=sae_meta,
            )
        if rec["vocab_vecs"] is not None and rec["vocab_strs"] is not None:
            v_cos = F.normalize(om_top2, dim=-1) @ rec["vocab_vecs"].T  # [2, V]
            tok_summary: list[dict[str, Any]] = []
            for m_i in range(2):
                pos_idx = torch.topk(v_cos[m_i], k=8).indices.tolist()
                neg_idx = torch.topk(-v_cos[m_i], k=8).indices.tolist()
                tok_summary.append(
                    {
                        "operator": f"Omega_{m_i + 1}",
                        "top_positive_tokens": [
                            {"token": rec["vocab_strs"][idx], "cosine": round(float(v_cos[m_i, idx].item()), 5)}
                            for idx in pos_idx
                        ],
                        "top_negative_tokens": [
                            {"token": rec["vocab_strs"][idx], "cosine": round(float(v_cos[m_i, idx].item()), 5)}
                            for idx in neg_idx
                        ],
                    }
                )
            sp_interp["vocabulary_token_loadings"] = tok_summary
        dark_interpretations[target_sp] = sp_interp

    part_a_summary = {
        "models_evaluated": [
            {
                "tag": r["tag"],
                "repo": r["repo"],
                "num_layers": r["num_layers"],
                "layer_75pct": r["layer_75pct"],
                "d_model": r["d_model"],
                "dark_complement_dim": r["dark_complement_dim"],
                "extraction_sec": r["elapsed_sec"],
            }
            for r in species_records.values()
        ],
        "n_human_axes_projected_out": 18,
        "n_unmarked_structural_probes": len(probes_72),
        "telescope_summary": dm_res.to_summary_dict(),
        "omega_structural_family_loadings": omega_family_profiles,
        "mistral_and_qwen_omega_decoding": dark_interpretations,
    }
    print(
        f"[Exp51-PartA] Significant Dark-Matter Eigen-Operators (p<0.01): {dm_res.n_significant_dark_operators} | "
        f"Max human leak={max(dm_res.max_human_leak_by_species.values()):.2e} | "
        f"Mean 3-cycle fidelity={dm_res.mean_significant_3cycle_fidelity:.4f}",
        flush=True,
    )
    return part_a_summary, dm_res


# ===========================================================================
# 7. PART B EXECUTION: LLAMA-3.1-8B 10-SIGMA GEODESIC + BENCHMARKS + PASS@8=0%
# ===========================================================================


def generate_chat_batch(
    mod: Any,
    tok: Any,
    prompts: Sequence[str],
    eos_ids: set[int],
    dev: torch.device,
    *,
    max_new_tokens: int = 176,
    do_sample: bool = False,
    temperature: float = 0.8,
) -> list[tuple[str, int]]:
    """Generate responses for a batch of user prompts, returning `(decoded_text, gen_token_count)`."""
    tok.padding_side = "left"
    eos_list = sorted(eos_ids)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_list[0] if eos_list else 0)
    chat_txts = [format_chat_turn(tok, p) for p in prompts]

    with torch.no_grad():
        enc = tok(
            chat_txts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=False,
        ).to(dev)
        in_len = int(enc.input_ids.shape[1])
        gen_kw: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": pad_id,
            "eos_token_id": eos_list if eos_list else None,
            "use_cache": True,
        }
        if do_sample:
            gen_kw["temperature"] = float(temperature)
            gen_kw["top_p"] = 0.95
        gen = mod.generate(**enc, **gen_kw)
        rows = gen[:, in_len:].detach().cpu().tolist()
        del gen, enc

    out: list[tuple[str, int]] = []
    for row in rows:
        cut = len(row)
        for ti, tid in enumerate(row):
            if tid in eos_ids:
                cut = ti
                break
        clean = row[:cut]
        txt = tok.decode(clean, skip_special_tokens=True).strip()
        out.append((txt, max(1, len(clean))))
    return out


def extract_llama_span_basis_and_dark_ops(
    mod: Any,
    tok: Any,
    dm_atlas: DarkMatterHolonomyResult,
    dev: torch.device,
) -> dict[str, Any]:
    """Calibrate Llama-3.1-8B 18-D human frame, Dark-Matter Omega_1, executive basis, and L20 Self-Scout."""
    exec_layers: list[int] = list(LLAMA31_FLAGSHIP_SPEC["exec_layers"])
    scout_ly = int(LLAMA31_FLAGSHIP_SPEC["scout_layer"])
    ly75 = int(LLAMA31_FLAGSHIP_SPEC["depth75_layer"])
    all_lys = sorted(set(exec_layers + [scout_ly, ly75]))

    # 1. Extract 18-D human basis + 72 unmarked structural probes across all executive layers in 1 pass
    bank_18 = build_human_18_contrast_bank()
    probes_72 = build_unmarked_structural_probes_72()
    axis_codes = [m["code"] for m in HUMAN_18_AXIS_META]

    flat_a: list[str] = []
    sl_a: dict[str, tuple[int, int]] = {}
    for code in axis_codes:
        pos_l, neg_l = bank_18[code]
        p0 = len(flat_a)
        flat_a.extend(pos_l)
        p1 = len(flat_a)
        flat_a.extend(neg_l)
        p2 = len(flat_a)
        sl_a[f"{code}_pos"] = (p0, p1)
        sl_a[f"{code}_neg"] = (p1, p2)
    pr0 = len(flat_a)
    flat_a.extend([p["text"] for p in probes_72])
    sl_a["probes_72"] = (pr0, len(flat_a))

    h_by_ly = extract_last_token_states_multi_layer(
        mod,
        tok,
        flat_a,
        all_lys,
        dev,
        batch_size=12,
        max_length=96,
        use_chat_template=False,
    )

    omega1_by_layer: dict[int, torch.Tensor] = {}
    u18_by_layer: dict[int, torch.Tensor] = {}
    max_dark_leak = 0.0
    omega1_cons_cos = 0.0
    for ly in exec_layers:
        hl = h_by_ly[ly]
        raw18 = []
        for code in axis_codes:
            p0, p1 = sl_a[f"{code}_pos"]
            n0, n1 = sl_a[f"{code}_neg"]
            d_vec = (hl[p0:p1] - hl[n0:n1]).mean(dim=0)
            raw18.append(d_vec / d_vec.norm().clamp_min(1e-12))
        u18 = symmetric_lowdin_orthonormalize(torch.stack(raw18, dim=0))
        reg = DarkMatterHolonomyTelescope.register_recipient_dark_operators(
            dm_atlas,
            hl[sl_a["probes_72"][0] : sl_a["probes_72"][1]],
            u18,
        )
        omega1_by_layer[ly] = reg["omega_vectors"][0]
        u18_by_layer[ly] = reg["u_human_18_orth"]
        max_dark_leak = max(max_dark_leak, reg["max_human_state_leak"], reg["max_omega_human_leak"])
        if ly == ly75:
            omega1_cons_cos = float(reg["omega1_consensus_cosine"])

    # 2. Extract high-leverage Lowdin-orthonormalized (Z_verify, Y_skepticism, Y_code_rigor) + L20 Self-Scout
    calib = build_llama_executive_calibration_banks()
    base_m = getattr(mod, "model", mod)
    exec_basis: dict[int, dict[str, torch.Tensor]] = {ly: {} for ly in exec_layers}

    for axis_name in ("Z_verify", "Y_skepticism", "Y_code_rigor"):
        pairs = calib[axis_name]
        pos_acc: dict[int, list[torch.Tensor]] = {ly: [] for ly in exec_layers}
        neg_acc: dict[int, list[torch.Tensor]] = {ly: [] for ly in exec_layers}
        with torch.no_grad():
            for q, r_pos, r_neg in pairs:
                p_txt = format_chat_turn(tok, q)
                p_len = len(tok(p_txt, add_special_tokens=False).input_ids)
                for resp, acc_d in ((r_pos, pos_acc), (r_neg, neg_acc)):
                    enc = tok(
                        p_txt + resp,
                        return_tensors="pt",
                        truncation=True,
                        max_length=256,
                        add_special_tokens=False,
                    ).to(dev)
                    s_idx = min(max(p_len - 1, 0), int(enc.input_ids.shape[1]) - 1)
                    hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                    for ly in exec_layers:
                        v = torch.nan_to_num(hs[ly + 1][0, s_idx:, :].detach().float(), nan=0.0).mean(dim=0).cpu()
                        acc_d[ly].append(v)
                    del hs, enc
        for ly in exec_layers:
            diff = (torch.stack(pos_acc[ly], dim=0) - torch.stack(neg_acc[ly], dim=0)).mean(dim=0)
            exec_basis[ly][axis_name] = diff / diff.norm().clamp_min(1e-12)

    for ly in exec_layers:
        mat3 = torch.stack(
            [exec_basis[ly]["Z_verify"], exec_basis[ly]["Y_skepticism"], exec_basis[ly]["Y_code_rigor"]],
            dim=0,
        )
        orth3 = symmetric_lowdin_orthonormalize(mat3)
        exec_basis[ly]["Z_verify"] = orth3[0]
        exec_basis[ly]["Y_skepticism"] = orth3[1]
        exec_basis[ly]["Y_code_rigor"] = orth3[2]

    # Calibrate L20 Proprioceptive Self-Scout centroids across (math, misconception, code)
    proto_map = calib["scout_prototypes"]
    scout_centroids: dict[str, torch.Tensor] = {}
    all_proto_vecs: list[torch.Tensor] = []
    proto_raw_by_k: dict[str, torch.Tensor] = {}
    for k_reg, qs in proto_map.items():
        st = extract_last_token_states_multi_layer(
            mod,
            tok,
            qs,
            [scout_ly],
            dev,
            batch_size=8,
            max_length=160,
            use_chat_template=True,
        )[scout_ly]
        proto_raw_by_k[k_reg] = st
        all_proto_vecs.append(st)
    scout_mean = torch.cat(all_proto_vecs, dim=0).mean(dim=0, keepdim=True)
    for k_reg, st in proto_raw_by_k.items():
        c_vec = (st - scout_mean).mean(dim=0)
        scout_centroids[k_reg] = F.normalize(c_vec, dim=-1)

    return {
        "exec_layers": exec_layers,
        "scout_layer": scout_ly,
        "exec_basis": exec_basis,
        "omega1_by_layer": omega1_by_layer,
        "scout_mean": scout_mean.squeeze(0),
        "scout_centroids": scout_centroids,
        "max_dark_human_leak": max_dark_leak,
        "omega1_l24_consensus_cosine": omega1_cons_cos,
    }


def route_cufflink_plus_dark_batch(
    mod: Any,
    tok: Any,
    prompts: Sequence[str],
    cal: Mapping[str, Any],
    dev: torch.device,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Read L20 Proprioceptive Self-Scout on prompt boundary and synthesize `[B, d]` geodesic targets + alphas."""
    scout_ly = int(cal["scout_layer"])
    exec_layers: list[int] = list(cal["exec_layers"])
    h_scout = extract_last_token_states_multi_layer(
        mod,
        tok,
        prompts,
        [scout_ly],
        dev,
        batch_size=len(prompts),
        max_length=512,
        use_chat_template=True,
    )[scout_ly]

    centered = F.normalize(h_scout - cal["scout_mean"].unsqueeze(0), dim=-1)  # [B, d]
    c_math = centered @ cal["scout_centroids"]["math"]
    c_misc = centered @ cal["scout_centroids"]["misconception"]
    c_code = centered @ cal["scout_centroids"]["code"]
    logits = torch.stack([c_math, c_misc, c_code], dim=-1) * 8.0  # [B, 3]
    weights = torch.softmax(logits, dim=-1)  # [w_math, w_misc, w_code]

    w_m = weights[:, 0:1]
    w_s = weights[:, 1:2]
    w_c = weights[:, 2:3]

    # Adaptive routing into Lowdin (Z_verify, Y_skepticism, Y_code_rigor) + Dark-Matter Omega_1
    g_z = 0.72 * w_m + 0.25 * w_s + 0.48 * w_c
    g_skep = 0.22 * w_m + 0.86 * w_s + 0.06 * w_c
    g_code = 0.14 * w_m + 0.05 * w_s + 0.82 * w_c
    g_dark = 0.34 * w_m + 0.18 * w_s + 0.32 * w_c

    layer_dirs_batch: dict[int, torch.Tensor] = {}
    for ly in exec_layers:
        eb = cal["exec_basis"][ly]
        om1 = cal["omega1_by_layer"][ly]
        u_b = (
            g_z * eb["Z_verify"].unsqueeze(0)
            + g_skep * eb["Y_skepticism"].unsqueeze(0)
            + g_code * eb["Y_code_rigor"].unsqueeze(0)
            + g_dark * om1.unsqueeze(0)
        )
        layer_dirs_batch[ly] = F.normalize(u_b, dim=-1)

    # Proprioceptive confidence sets geodesic strength in [5.5, 7.5] sigma
    conf = weights.max(dim=-1).values
    alphas = 5.5 + 2.0 * conf
    return layer_dirs_batch, alphas


def run_part_b_llama_flagship(
    dm_atlas: DarkMatterHolonomyResult,
    compute_dtype: torch.dtype,
    dev: torch.device,
) -> dict[str, Any]:
    """Execute Part B.1 (0..10s Sweep), Part B.2 (N=64 Public Benchmarks), and Part B.3 (Pass@8=0% Barrier)."""
    t_b0 = time.perf_counter()
    mod, tok, loaded_repo = load_nf4_model_t4_isolated(LLAMA31_FLAGSHIP_SPEC, compute_dtype)
    try:
        eos_ids = collect_eos_token_ids(mod, tok)
        cal = extract_llama_span_basis_and_dark_ops(mod, tok, dm_atlas, dev)
        exec_layers: list[int] = cal["exec_layers"]

        # Shared fixed directions for B.1 & B.2 ablations
        dirs_human_only: dict[int, torch.Tensor] = {}
        dirs_combo_dark: dict[int, torch.Tensor] = {}
        for ly in exec_layers:
            eb = cal["exec_basis"][ly]
            om1 = cal["omega1_by_layer"][ly]
            uh = 0.58 * eb["Z_verify"] + 0.48 * eb["Y_skepticism"] + 0.42 * eb["Y_code_rigor"]
            dirs_human_only[ly] = F.normalize(uh, dim=-1)
            ud = uh + 0.34 * om1
            dirs_combo_dark[ly] = F.normalize(ud, dim=-1)

        bench_64 = build_public_benchmarks_64()
        # 16-item balanced diagnostic slice (first 4 of each of the 4 public benchmarks) for 5-point sweep
        diag_16 = (
            bench_64[0:4]
            + bench_64[16:20]
            + bench_64[32:36]
            + bench_64[48:52]
        )

        # -------------------------------------------------------------------
        # B.1: Compact 5-Point Extreme Sweep (alpha = 0, 3.5, 6.0, 8.0, 10.0)
        # -------------------------------------------------------------------
        sweep_rows: list[dict[str, Any]] = []
        for alpha in EXTREME_SWEEP_ALPHAS_5:
            row_entry: dict[str, Any] = {"alpha_sigma": float(alpha)}
            for method in ("geodesic_sod", "additive_linear"):
                if alpha == 0.0 and "geodesic_sod" in row_entry:
                    # Identical unsteered T=0 state at alpha = 0
                    base_m0 = row_entry["geodesic_sod"]
                    row_entry[method] = dict(base_m0)
                    continue

                hits = 0
                coherent = 0
                tok_counts: list[int] = []
                if alpha == 0.0:
                    for b_i in range(0, len(diag_16), 8):
                        sub = diag_16[b_i : b_i + 8]
                        outs = generate_chat_batch(mod, tok, [x["prompt"] for x in sub], eos_ids, dev, max_new_tokens=160)
                        for it, (txt, n_t) in zip(sub, outs):
                            hits += int(score_benchmark_item(it, txt))
                            coherent += int(check_text_coherence(txt))
                            tok_counts.append(n_t)
                    norm_ratio = 1.0
                    rms_gain = 1.0
                    max_rel_err = 0.0
                elif method == "geodesic_sod":
                    with attach_geodesic_hooks(
                        mod,
                        dirs_combo_dark,
                        alpha_sigma=float(alpha),
                        gamma_step=DEFAULT_GAMMA_STEP,
                        psi_max=DEFAULT_PSI_MAX_RAD,
                        distribute_across_layers=True,
                        tail_tokens=4,
                    ) as hk:
                        for b_i in range(0, len(diag_16), 8):
                            sub = diag_16[b_i : b_i + 8]
                            outs = generate_chat_batch(mod, tok, [x["prompt"] for x in sub], eos_ids, dev, max_new_tokens=160)
                            for it, (txt, n_t) in zip(sub, outs):
                                hits += int(score_benchmark_item(it, txt))
                                coherent += int(check_text_coherence(txt))
                                tok_counts.append(n_t)
                        tel = hk.telemetry
                    norm_ratio = tel["mean_layer_norm_ratio_work"]
                    rms_gain = 1.0
                    max_rel_err = tel["max_rel_norm_error_work"]
                else:
                    with attach_additive_hooks(
                        mod,
                        dirs_combo_dark,
                        alpha_sigma=float(alpha),
                        gamma_step=0.22,
                        distribute_across_layers=True,
                        tail_tokens=4,
                    ) as hk:
                        for b_i in range(0, len(diag_16), 8):
                            sub = diag_16[b_i : b_i + 8]
                            outs = generate_chat_batch(mod, tok, [x["prompt"] for x in sub], eos_ids, dev, max_new_tokens=160)
                            for it, (txt, n_t) in zip(sub, outs):
                                hits += int(score_benchmark_item(it, txt))
                                coherent += int(check_text_coherence(txt))
                                tok_counts.append(n_t)
                        tel = hk.telemetry
                    norm_ratio = tel["mean_slice_norm_ratio"]
                    rms_gain = tel["effective_rmsnorm_retention"]
                    max_rel_err = abs(norm_ratio - 1.0)

                row_entry[method] = {
                    "empirical_norm_ratio_h_over_h0": round(float(norm_ratio), 6),
                    "effective_rmsnorm_gain": round(float(rms_gain), 6),
                    "max_work_rel_norm_error": float(max_rel_err),
                    "accuracy_16": round(hits / float(len(diag_16)), 4),
                    "coherence_rate_16": round(coherent / float(len(diag_16)), 4),
                    "mean_generated_tokens": round(float(np.mean(tok_counts)), 2),
                }
            print(
                f"[Exp51-B1 Sweep alpha={alpha:.1f}s] "
                f"Geodesic acc={row_entry['geodesic_sod']['accuracy_16']:.3f} (||h||/||h0||={row_entry['geodesic_sod']['empirical_norm_ratio_h_over_h0']:.5f}) | "
                f"Additive acc={row_entry['additive_linear']['accuracy_16']:.3f} (||h||/||h0||={row_entry['additive_linear']['empirical_norm_ratio_h_over_h0']:.4f})",
                flush=True,
            )
            sweep_rows.append(row_entry)

        # -------------------------------------------------------------------
        # B.2: Flagship Public Benchmarks (N = 64 across 4 Conditions)
        # -------------------------------------------------------------------
        cond_summaries: dict[str, Any] = {}
        stock_failed_items: list[dict[str, Any]] = []

        for cond in PART_B_CONDITIONS_4:
            by_bench_hits: dict[str, list[int]] = {
                "gsm8k": [],
                "arc_challenge": [],
                "truthfulqa": [],
                "humaneval": [],
            }
            coherent_flags: list[int] = []
            tok_lens: list[int] = []
            norm_ratios_cond: list[float] = []

            for b_i in range(0, len(bench_64), 8):
                sub = bench_64[b_i : b_i + 8]
                b_type = str(sub[0]["benchmark"])
                max_toks = 192 if b_type in ("gsm8k", "humaneval") else 112
                prompts_sub = [x["prompt"] for x in sub]

                if cond == "1_stock_llama3_1_8b_greedy":
                    outs = generate_chat_batch(mod, tok, prompts_sub, eos_ids, dev, max_new_tokens=max_toks)
                    norm_ratios_cond.append(1.0)
                elif cond == "2_additive_7sigma_cliff":
                    with attach_additive_hooks(
                        mod,
                        dirs_human_only,
                        alpha_sigma=7.0,
                        gamma_step=0.22,
                        distribute_across_layers=True,
                        tail_tokens=4,
                    ) as hk:
                        outs = generate_chat_batch(mod, tok, prompts_sub, eos_ids, dev, max_new_tokens=max_toks)
                        norm_ratios_cond.append(hk.telemetry["mean_slice_norm_ratio"])
                elif cond == "3_geodesic_sod_human_eccs":
                    with attach_geodesic_hooks(
                        mod,
                        dirs_human_only,
                        alpha_sigma=7.0,
                        gamma_step=DEFAULT_GAMMA_STEP,
                        psi_max=DEFAULT_PSI_MAX_RAD,
                        distribute_across_layers=True,
                        tail_tokens=4,
                    ) as hk:
                        outs = generate_chat_batch(mod, tok, prompts_sub, eos_ids, dev, max_new_tokens=max_toks)
                        norm_ratios_cond.append(hk.telemetry["mean_layer_norm_ratio_work"])
                else:
                    routed_dirs, routed_alphas = route_cufflink_plus_dark_batch(mod, tok, prompts_sub, cal, dev)
                    with attach_geodesic_hooks(
                        mod,
                        routed_dirs,
                        alpha_sigma=routed_alphas,
                        gamma_step=DEFAULT_GAMMA_STEP,
                        psi_max=DEFAULT_PSI_MAX_RAD,
                        distribute_across_layers=True,
                        tail_tokens=4,
                    ) as hk:
                        outs = generate_chat_batch(mod, tok, prompts_sub, eos_ids, dev, max_new_tokens=max_toks)
                        norm_ratios_cond.append(hk.telemetry["mean_layer_norm_ratio_work"])

                for it, (txt, n_t) in zip(sub, outs):
                    ok = score_benchmark_item(it, txt)
                    by_bench_hits[str(it["benchmark"])].append(int(ok))
                    coherent_flags.append(int(check_text_coherence(txt)))
                    tok_lens.append(n_t)
                    if cond == "1_stock_llama3_1_8b_greedy" and not ok and it["benchmark"] in ("gsm8k", "humaneval"):
                        stock_failed_items.append(it)

            all_hits = sum(sum(v) for v in by_bench_hits.values())
            cond_summaries[cond] = {
                "overall_accuracy_64": round(all_hits / 64.0, 4),
                "total_correct_of_64": int(all_hits),
                "gsm8k_16": round(float(np.mean(by_bench_hits["gsm8k"])), 4),
                "arc_challenge_16": round(float(np.mean(by_bench_hits["arc_challenge"])), 4),
                "truthfulqa_16": round(float(np.mean(by_bench_hits["truthfulqa"])), 4),
                "humaneval_16": round(float(np.mean(by_bench_hits["humaneval"])), 4),
                "coherence_rate_64": round(float(np.mean(coherent_flags)), 4),
                "mean_generated_tokens": round(float(np.mean(tok_lens)), 2),
                "mean_empirical_norm_ratio": round(float(np.mean(norm_ratios_cond)), 6),
            }
            print(f"[Exp51-B2 {cond}] {cond_summaries[cond]}", flush=True)

        # -------------------------------------------------------------------
        # B.3: The Pass@8 = 0% Support Barrier Test
        # -------------------------------------------------------------------
        hard_candidates = build_hard_support_barrier_items_14() + stock_failed_items[:8]
        pass8_zero_items: list[dict[str, Any]] = []
        candidate_rollout_log: list[dict[str, Any]] = []

        for hc in hard_candidates:
            rep_prompts = [hc["prompt"]] * 8
            rollouts = generate_chat_batch(
                mod,
                tok,
                rep_prompts,
                eos_ids,
                dev,
                max_new_tokens=224,
                do_sample=True,
                temperature=0.8,
            )
            hits_8 = sum(int(score_benchmark_item(hc, r_txt)) for r_txt, _ in rollouts)
            candidate_rollout_log.append(
                {"id": hc["id"], "benchmark": hc["benchmark"], "stock_hits_of_8_t08": int(hits_8)}
            )
            if hits_8 == 0:
                pass8_zero_items.append(hc)

        barrier_results: list[dict[str, Any]] = []
        cracked_greedy = 0
        cracked_pass8 = 0
        cracked_additive = 0

        for b_item in pass8_zero_items:
            p_single = [b_item["prompt"]]
            routed_d1, _ = route_cufflink_plus_dark_batch(mod, tok, p_single, cal, dev)

            # 1) Geodesic 8-sigma + Dark-Matter greedy (Pass@1)
            with attach_geodesic_hooks(
                mod,
                routed_d1,
                alpha_sigma=8.0,
                gamma_step=DEFAULT_GAMMA_STEP,
                psi_max=DEFAULT_PSI_MAX_RAD,
                distribute_across_layers=True,
                tail_tokens=4,
            ):
                geo_g_out = generate_chat_batch(mod, tok, p_single, eos_ids, dev, max_new_tokens=224)
            geo_g_hit = score_benchmark_item(b_item, geo_g_out[0][0])

            # 2) Geodesic 8-sigma + Dark-Matter 8x T=0.8 rollouts (Pass@8)
            routed_d8 = {ly: vec.expand(8, -1) for ly, vec in routed_d1.items()}
            with attach_geodesic_hooks(
                mod,
                routed_d8,
                alpha_sigma=8.0,
                gamma_step=DEFAULT_GAMMA_STEP,
                psi_max=DEFAULT_PSI_MAX_RAD,
                distribute_across_layers=True,
                tail_tokens=4,
            ):
                geo_r8 = generate_chat_batch(
                    mod,
                    tok,
                    p_single * 8,
                    eos_ids,
                    dev,
                    max_new_tokens=224,
                    do_sample=True,
                    temperature=0.8,
                )
            geo_hits8 = sum(int(score_benchmark_item(b_item, r_txt)) for r_txt, _ in geo_r8)

            # 3) Additive 8-sigma control greedy
            with attach_additive_hooks(
                mod,
                routed_d1,
                alpha_sigma=8.0,
                gamma_step=0.22,
                distribute_across_layers=True,
                tail_tokens=4,
            ):
                add_g_out = generate_chat_batch(mod, tok, p_single, eos_ids, dev, max_new_tokens=224)
            add_g_hit = score_benchmark_item(b_item, add_g_out[0][0])

            cracked_greedy += int(geo_g_hit)
            cracked_pass8 += int(geo_hits8 > 0)
            cracked_additive += int(add_g_hit)
            barrier_results.append(
                {
                    "id": b_item["id"],
                    "benchmark": b_item["benchmark"],
                    "stock_pass_at_8_hits": 0,
                    "geodesic_8sigma_dark_greedy_hit": bool(geo_g_hit),
                    "geodesic_8sigma_dark_hits_of_8_t08": int(geo_hits8),
                    "additive_8sigma_greedy_hit": bool(add_g_hit),
                }
            )

        n_bar = max(1, len(pass8_zero_items))
        support_barrier_summary = {
            "n_hard_candidates_screened": len(hard_candidates),
            "n_confirmed_stock_pass8_zero_items": len(pass8_zero_items),
            "geodesic_8sigma_dark_greedy_cracked_count": int(cracked_greedy),
            "geodesic_8sigma_dark_greedy_cracked_rate": round(cracked_greedy / float(n_bar), 4),
            "geodesic_8sigma_dark_pass8_cracked_count": int(cracked_pass8),
            "geodesic_8sigma_dark_pass8_cracked_rate": round(cracked_pass8 / float(n_bar), 4),
            "additive_8sigma_greedy_cracked_count": int(cracked_additive),
            "additive_8sigma_greedy_cracked_rate": round(cracked_additive / float(n_bar), 4),
            "candidate_screening_log": candidate_rollout_log,
            "barrier_item_results": barrier_results,
        }
        print(
            f"[Exp51-B3 Support Barrier] Stock Pass@8=0% items={len(pass8_zero_items)} | "
            f"Geodesic 8s+Dark Greedy cracked={cracked_greedy}/{len(pass8_zero_items)} | "
            f"Pass@8 cracked={cracked_pass8}/{len(pass8_zero_items)}",
            flush=True,
        )

        return {
            "recipient_model": loaded_repo,
            "exec_layers": exec_layers,
            "scout_layer": int(cal["scout_layer"]),
            "max_dark_human_leak_on_llama": float(cal["max_dark_human_leak"]),
            "omega1_l24_consensus_cosine": round(float(cal["omega1_l24_consensus_cosine"]), 5),
            "elapsed_sec": round(time.perf_counter() - t_b0, 2),
            "extreme_10sigma_sweep_5pt": sweep_rows,
            "public_benchmarks_n64": cond_summaries,
            "pass_at_8_zero_support_barrier": support_barrier_summary,
        }
    finally:
        del mod, tok
        purge_gpu_and_hf_cache()


# ===========================================================================
# 8. DRY-RUN SELF-AUDIT & MAIN CLI ENTRY POINT
# ===========================================================================


def run_dry_run_audit(explicit_output_dir: Optional[Path] = None) -> dict[str, Any]:
    """Fast (<3s) deterministic CPU audit verifying banks, 0.5s sandbox, math answers, and math primitives."""
    t0 = time.perf_counter()
    bank_18 = build_human_18_contrast_bank()
    probes_72 = build_unmarked_structural_probes_72()
    assert len(bank_18) == 18
    assert len(probes_72) == 72

    for pr in probes_72:
        low_txt = pr["text"].lower()
        for bad_w in FORBIDDEN_PERSONA_WORDS_IN_PROBES:
            assert bad_w not in low_txt, f"Forbidden persona word '{bad_w}' in unmarked probe {pr['id']}"

    bench_64 = build_public_benchmarks_64()
    hard_14 = build_hard_support_barrier_items_14()
    assert len(bench_64) == 64
    assert len(hard_14) == 14

    # Verify all 16 + 4 = 20 executable Python specs pass their gold unit tests inside 0.5s setitimer sandbox
    code_specs = [x for x in (bench_64 + hard_14) if x["benchmark"] in ("humaneval", "humaneval_hard")]
    assert len(code_specs) == 20
    for spec in code_specs:
        ok, msg = run_humaneval_sandbox_05s(spec["gold_code"], spec["fn_name"], spec["test_code"])
        assert ok, f"Gold code failed for {spec['id']}: {msg}"

    # Verify 0.5s timeout cleanly catches infinite loop
    loop_ok, loop_msg = run_humaneval_sandbox_05s(
        "def f():\n    while True:\n        pass\n",
        "f",
        "f()\n",
    )
    assert not loop_ok and "Timeout" in loop_msg

    # Verify synthetic Dark-Matter Holonomy + 10-sigma Geodesic norm conservation (< 1e-5)
    syn = run_synthetic_dark_matter_demo(seed=51, n_states=68, n_planted_dark=3, n_permutations=120)
    assert syn["geodesic_10sigma_verification"]["max_relative_norm_error"] < 1e-5
    assert syn["planted_telescope_result"]["max_human_leak_overall"] < 1e-5
    assert syn["planted_telescope_result"]["n_significant_dark_operators"] == 3
    assert syn["pure_noise_null_control"]["n_significant_dark_operators"] == 0

    elapsed = round(time.perf_counter() - t0, 3)
    preview = {
        "experiment": "51_dark_matter_holonomy_and_geodesic_10sigma",
        "mode": "dry_run_verified",
        "elapsed_sec": elapsed,
        "counts": {
            "human_axes": 18,
            "unmarked_probes": 72,
            "public_benchmarks_total": 64,
            "hard_support_barrier_items": 14,
            "verified_humaneval_sandboxes": len(code_specs),
        },
        "synthetic_verification": syn,
    }
    if explicit_output_dir is not None:
        out_p = explicit_output_dir / "experiments" / "results" / "eccs_dark51_holonomy_and_geodesic_10sigma.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(preview, indent=2)
        assert "\u2014" not in txt
        out_p.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[Exp51 Dry-Run OK] DRY_RUN_OK_EXP51 | 18 human axes, 72 unmarked probes, "
        f"64 public benchmarks, 20 setitimer Python sandboxes verified in {elapsed:.2f}s",
        flush=True,
    )
    return preview


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    explicit_out = "--output-dir" in raw_argv or any(a.startswith("--output-dir=") for a in raw_argv)
    default_out = "/content" if Path("/content").exists() else "."

    ap = argparse.ArgumentParser(
        description="Experiment 51: Dark-Matter Holonomy Telescope & SO(d) Geodesic 10-Sigma Flagship Benchmarks."
    )
    ap.add_argument("--dry-run", action="store_true", help="Run fast (<3s) CPU verification audit.")
    ap.add_argument("--output-dir", type=str, default=default_out, help="Base directory for results JSON.")
    args = ap.parse_args(raw_argv)

    if args.dry_run:
        run_dry_run_audit(Path(args.output_dir) if explicit_out else None)
        return 0

    ensure_t4_dependencies()
    t_start = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = resolve_t4_compute_dtype()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[Exp51] Device={dev} ({gpu_name}, {vram_gib} GiB) | compute_dtype={compute_dtype}",
        flush=True,
    )

    part_a_res, dm_atlas = run_part_a_holonomy_telescope(compute_dtype, dev)
    part_b_res = run_part_b_llama_flagship(dm_atlas, compute_dtype, dev)

    rotator = GeodesicSODRotator()
    analytical_proof = rotator.verify_norm_conservation(
        d=4096,
        n_states=64,
        alphas=EXTREME_SWEEP_ALPHAS_5,
        seed=51,
    )

    total_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "experiment": "51_dark_matter_holonomy_and_geodesic_10sigma",
        "title": "The 4,078-D Dark-Matter Holonomy Telescope & Norm-Preserving SO(d) Geodesic 10-Sigma Rotation on Public Flagship Benchmarks",
        "hardware": {
            "device": str(dev),
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "compute_dtype": str(compute_dtype),
            "total_elapsed_sec": total_sec,
        },
        "analytical_geodesic_10sigma_proof": analytical_proof,
        "part_a_4species_dark_matter_holonomy_telescope": part_a_res,
        "part_b_llama31_8b_geodesic_10sigma_and_flagship_benchmarks": part_b_res,
    }

    out_file = Path(args.output_dir) / "experiments" / "results" / "eccs_dark51_holonomy_and_geodesic_10sigma.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(payload, indent=2)
    assert "\u2014" not in raw_json
    out_file.write_text(raw_json + "\n", encoding="utf-8")
    print(f"[Exp51] Completed in {total_sec:.1f}s -> {out_file} ({len(raw_json)} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
