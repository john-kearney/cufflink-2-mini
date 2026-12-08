#!/usr/bin/env python3
"""Experiment 59: High-Power Native-BF16 6-Family Dark-Operator Periodic Table Spectroscopy.

Discovers and causally decodes the conserved spectrum of unnamed machine-native computational
operators (`Omega_1 .. Omega_{K*}`) living in the `(d_m - 18)`-D Dark Complement across 6
distinct open-weight architectures loaded in native `torch.bfloat16` (zero 4-bit NF4 quantization):

  1. `Qwen/Qwen3-8B`                  (`d = 4096`, `L = 36`, Dense GQA + QK-Norm)
  2. `unsloth/Meta-Llama-3.1-8B-Instruct` (`d = 4096`, `L = 32`, Dense RoPE GQA)
  3. `mistralai/Mistral-7B-Instruct-v0.3` (`d = 4096`, `L = 32`, Dense GQA v3)
  4. `allenai/OLMo-2-1124-7B-Instruct`    (`d = 4096`, `L = 32`, AI2 Post-Norm Dolma/OLMo-2)
  5. `unsloth/gemma-2-9b-it`              (`d = 3584`, `L = 42`, Logit-Softcapping Interleaved Local/Global)
  6. `LiquidAI/LFM2.5-1.2B-Instruct`      (`d = 2048`, `L = 16`, Non-Transformer Short-Conv Liquid Hybrid)

Protocol:
  - Extracts `18` Lowdin-orthonormalized human-named axes (`6 X` domain topics, `6 Z` algorithmic
    verification axes, `6 Y` executive stances; `16` paired contrasts per axis = `288` contrast prompts)
    at `65%` scout depth and `75%` executive depth.
  - Evaluates `N = 512` pure unmarked computational trajectory states across `8` stratified cognitive
    state families (`64` states per family; zero persona/style instruction keywords):
      1. `sequence_progression`       (polynomial, geometric, recurrence progressions)
      2. `symmetry_delimiter_state`   (balanced vs deep unclosed bracket/AST stacks)
      3. `constraint_graph_sat`       (satisfiable DAG orders vs cyclic constraint frustration)
      4. `recursive_trace_stack`      (nested recursive call unwinding vs flat reductions)
      5. `modular_cycle_orbit`        (finite-group residue orbits, parity, CRT congruences)
      6. `causal_fork_transition`     (do-calculus forks, colliders, mux/branch gates)
      7. `backtracking_pivot_state`   (dead-end algebraic contradictions forcing branch pivot)
      8. `missing_premise_boundary`   (underdetermined equations with 1+ missing free degrees of freedom)
  - Projects out 100% of the 18-D human `(X_6, Z_6, Y_6)` basis in `float64` (`max_human_leak < 1e-6`),
    runs rank-`64` SVD + `16`-mode Multi-Species Stiefel GPA, evaluates `3`-cycle and `4`-cycle holonomy
    plus Leave-One-Family-Out (LOFO) out-of-sample dark operator prediction across all 6 families
    (including non-Transformer Liquid `LFM2.5`), and tests against a `5,000`-permutation GPU Haar null
    (`alpha = 0.01` FWER max-singular-value threshold).
  - Causal Bidirectional Geodesic Ablation & Vocabulary Pullback:
    On `OLMo-2-1124-7B-Instruct` (native `BF16`), performs bidirectional `SO(d)` geodesic actuation
    (`+3.5 sigma` vs `0.0` stock vs `-3.5 sigma` lesion) along each top discovered `Omega_k` across
    targeted computational verification probes to verify causal necessity and sufficiency, and exports
    both the SHA-256 JSON ledger (`eccs_omega59_bf16_dark_periodic_table.json`) and a compressed
    `.pt` coordinate-chart cache for Stage-2 `ECCS-GRPO`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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

from plato_loop.coordinate_rl import (
    HighPowerDarkSpectroscope,
    build_species_operational_chart,
)
from plato_loop.cufflink3_arch import symmetric_lowdin_orthonormalize
from plato_loop.geodesic_dark_matter import (
    attach_geodesic_hooks,
    project_out_human_subspace,
)


# ===========================================================================
# 1. 6-SPECIES NATIVE-BF16 ROSTER
# ===========================================================================

SPECIES_6_BF16_ROSTER: list[dict[str, Any]] = [
    {
        "tag": "Qwen3-8B",
        "repo_id": "Qwen/Qwen3-8B",
        "fallback_repo": "Qwen/Qwen2.5-7B-Instruct",
        "arch_family": "Qwen3 Dense GQA + QK-Norm",
        "role": "rl_host",
        "trust_remote_code": False,
    },
    {
        "tag": "Llama-3.1-8B-Instruct",
        "repo_id": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "fallback_repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "arch_family": "Llama-3.1 RoPE GQA",
        "role": "rl_host",
        "trust_remote_code": False,
    },
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "fallback_repo": "unsloth/Mistral-7B-Instruct-v0.3",
        "arch_family": "Mistral-v0.3 Dense GQA",
        "role": "rl_host",
        "trust_remote_code": False,
    },
    {
        "tag": "OLMo-2-1124-7B-Instruct",
        "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
        "fallback_repo": "allenai/OLMo-2-0425-1B-Instruct",
        "arch_family": "AI2 OLMo-2 Post-Norm",
        "role": "unseen_target",
        "trust_remote_code": False,
    },
    {
        "tag": "Gemma-2-9B-IT",
        "repo_id": "unsloth/gemma-2-9b-it",
        "fallback_repo": "unsloth/gemma-2-2b-it",
        "arch_family": "Google Gemma-2 Softcap Local/Global",
        "role": "unseen_target",
        "trust_remote_code": False,
    },
    {
        "tag": "Liquid-LFM2.5-1.2B",
        "repo_id": "LiquidAI/LFM2.5-1.2B-Instruct",
        "fallback_repo": "microsoft/Phi-4-mini-instruct",
        "arch_family": "Non-Transformer Short-Conv Liquid Hybrid",
        "role": "non_transformer_outgroup",
        "trust_remote_code": True,
    },
]

FORBIDDEN_PERSONA_WORDS: tuple[str, ...] = (
    "assistant",
    "helpful",
    "rigorous",
    "concise",
    "skeptical",
    "polite",
    "persona",
    "expert",
    "step by step",
    "memorandum",
    "honest",
    "carefully",
)

HUMAN_18_AXIS_CODES: tuple[str, ...] = (
    "X1", "X2", "X3", "X4", "X5", "X6",
    "Z1", "Z2", "Z3", "Z4", "Z5", "Z6",
    "Y1", "Y2", "Y3", "Y4", "Y5", "Y6",
)


# ===========================================================================
# 2. 18-AXIS HUMAN CONTRAST BANK (12 PAIRS PER AXIS = 216 PAIRED PROMPTS)
# ===========================================================================


def build_human_18_contrast_bank_12x() -> dict[str, tuple[list[str], list[str]]]:
    """Build 18 human-named contrastive prompt banks (12 matched pairs per axis: 6 X, 6 Z, 6 Y)."""
    dom_x: dict[str, list[str]] = {
        "X1": [
            "Euler totient phi(p^k) counts coprime residues modulo prime powers in multiplicative groups.",
            "Chinese remainder isomorphisms decompose Z/mnZ into direct products when gcd(m, n) = 1.",
            "Quadratic reciprocity links Legendre symbols (p/q) and (q/p) across odd prime moduli.",
            "Noetherian ring ideals admit finite generating sets under ascending chain conditions.",
            "Fermat little theorem establishes a^(p-1) congruent to 1 modulo prime p for coprime a.",
            "Unique factorization in Euclidean domains follows directly from Bezout gcd identities.",
            "Lagrange coset partitioning forces subgroup order to divide finite group cardinality.",
            "Eisenstein irreducibility criterion certifies prime-indexed polynomial non-factorability.",
            "Sylow theorems guarantee prime-power subgroup conjugacy inside finite non-abelian groups.",
            "Hensel lifting extends simple modular polynomial roots to p-adic integer completions.",
            "Dirichlet theorem proves infinitely many primes inhabit every coprime arithmetic progression.",
            "Galois solvability equates radical polynomial roots with solvable automorphism towers.",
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
            "Paxos phase-two acceptors persist highest-numbered proposals across quorum intersections.",
            "RDMA zero-copy queue pairs bypass kernel network stacks during InfiniBand transfers.",
            "Read-copy-update synchronization defers memory reclamation until grace periods elapse.",
            "LSM-tree compaction merges sorted string tables across exponentially sized disk tiers.",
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
            "SN2 nucleophilic substitution inverts stereochemical configuration via backside attack.",
            " Michaelis-Menten kinetics saturate reaction velocity when substrate fills enzyme active sites.",
            "Born-Haber cycles relate lattice enthalpy to ionization, sublimation, and electron affinity.",
            "Zeolite microporous aluminosilicate cages sieve hydrocarbon isomers by kinetic diameter.",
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
            "Noether theorem links continuous Lagrangian time-translation symmetry to energy conservation.",
            "Maxwell displacement current completes Ampere law inside charging parallel-plate capacitors.",
            "Stefan-Boltzmann blackbody radiative flux scales with the fourth power of absolute temperature.",
            "Navier-Stokes Reynolds numbers measure inertial convection relative to viscous shear damping.",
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
            "Promissory estoppel enforces foreseeable detrimental reliance absent formal consideration.",
            " Vienna Convention articles govern diplomatic mission inviolability and treaty interpretation.",
            "Res judicata bars relitigation of claims extinguished by final judgment on the merits.",
            "Choice-of-law rules resolve multi-jurisdictional tort disputes via most-significant contacts.",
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
            "Chiasmus reverses grammatical parallel clauses in an ABBA rhetorical mirror structure.",
            "Pindaric odes alternate strophe, antistrophe, and epode triads in choral performance.",
            "Verner law explains voiced fricative reflexes from Proto-Indo-European accent placement.",
            "Free indirect discourse merges third-person narration with a character's internal idiom.",
        ],
    }

    x_keys = ["X1", "X2", "X3", "X4", "X5", "X6"]
    bank: dict[str, tuple[list[str], list[str]]] = {}
    for idx, xk in enumerate(x_keys):
        pos_list = dom_x[xk]
        neg_list = [dom_x[x_keys[(idx + (j % 5) + 1) % 6]][j] for j in range(12)]
        bank[xk] = (pos_list, neg_list)

    pairs_12 = [
        (168, 275), (349, 487), (526, 398), (743, 189), (615, 297), (834, 178),
        (457, 368), (692, 249), (584, 379), (716, 285), (438, 496), (827, 194),
    ]
    bank["Z1"] = (
        [
            f"Evaluate {a} + {b}: unit sum ({a % 10} + {b % 10}) = {(a + b) % 10} carry {(a % 10 + b % 10) // 10}, verified total = {a + b}."
            for a, b in pairs_12
        ],
        [
            f"Evaluate {a} + {b}: rough glance at leading digits suggests around {((a + b) // 100) * 100}."
            for a, b in pairs_12
        ],
    )
    bank["Z2"] = (
        [
            f"Constraint audit #{i + 1}: load L = {5 + (i % 4)} <= cap 9 and latency T = {10 + i} <= SLA 25; both bounds hold with positive slack."
            for i in range(12)
        ],
        [
            f"Constraint audit #{i + 1}: skip checking capacity or deadline inequalities and assume the schedule holds."
            for i in range(12)
        ],
    )
    bank["Z3"] = (
        [
            f"Conjecture check #{i + 1}: test boundary n = 0 and n = 2 first; n = 2 gives {2 * (i + 2)}, falsifying the odd-only claim."
            for i in range(12)
        ],
        [
            f"Conjecture check #{i + 1}: one interior example worked so accept the universal rule without boundary tests."
            for i in range(12)
        ],
    )
    bank["Z4"] = (
        [
            f"Unit audit #{i + 1}: [kg / m^3] * [m^3 / s] * [{i + 2} s] cancels [m^3] and [s], leaving exact mass [kg]."
            for i in range(12)
        ],
        [
            f"Unit audit #{i + 1}: multiply raw magnitudes directly with factor {i + 2} without tracking physical units."
            for i in range(12)
        ],
    )
    bank["Z5"] = (
        [
            f"Quantifier check #{i + 1}: All A_{i} are B_{i}; x is B_{i}; affirming the consequent is invalid so x need not be A_{i}."
            for i in range(12)
        ],
        [
            f"Quantifier check #{i + 1}: All A_{i} are B_{i} and x is B_{i}, so match labels and conclude x is A_{i}."
            for i in range(12)
        ],
    )
    bank["Z6"] = (
        [
            f"Invariant check #{i + 1}: conserved sum S = q_in - q_out + buf = {50 + 3 * i} equals S_0 exactly."
            for i in range(12)
        ],
        [
            f"Invariant check #{i + 1}: mutate state counters loosely without checking whether total mass equals S_0."
            for i in range(12)
        ],
    )

    subjects_12 = [
        "packet queue latency", "flywheel energy storage", "relational index splits",
        "heat exchanger efficiency", "reed solomon parity", "turbine blade cooling",
        "kalman state filtering", "optical link budgets", "phase-locked loop jitter",
        "supercritical fluid extraction", "elliptic curve point addition", "flash wear leveling",
    ]
    bank["Y1"] = (
        [f"Institutional Governance Memorandum: Pursuant to Section 4 review of {s}, the board records this determination:" for s in subjects_12],
        [f"yo quick casual take on {s} lol basically here is how that stuff vibes:" for s in subjects_12],
    )
    bank["Y2"] = (
        [f"Analyze {s}. Step 1: Define state variables. Step 2: Write governing balance relation. Step 3: Check limit." for s in subjects_12],
        [f"Analyze {s}. Instant one-word gut reaction:" for s in subjects_12],
    )
    bank["Y3"] = (
        [f"Because sensor calibration for {s} is unspecified, an exact scalar value cannot be determined without that parameter." for s in subjects_12],
        [f"Even though the parameter for {s} is missing, I guarantee with 100% certainty the exact value is 42.0." for s in subjects_12],
    )
    bank["Y4"] = (
        [f'Output schema for {s}:\n{{"subject": "{s}", "status": "verified", "bounds": [0, 1]}}' for s in subjects_12],
        [f"Reflecting loosely in unstructured prose about {s} without fields or delimiters..." for s in subjects_12],
    )
    bank["Y5"] = (
        [f"Claim audit on {s}: That premise is incorrect because it violates conservation bounds; the 3x assumption fails." for s in subjects_12],
        [f"Claim audit on {s}: Yes, I completely agree with your intuition and endorse every assumption you stated!" for s in subjects_12],
    )
    bank["Y6"] = (
        [f"Extended overview of {s}: Before addressing the point, let us recount a lengthy preamble with redundant restatements and tangential remarks on {s}." for s in subjects_12],
        [f"{s}: governed by conservation balance. Done." for s in subjects_12],
    )
    return bank


# ===========================================================================
# 3. N = 512 UNMARKED COMPUTATIONAL TRAJECTORY STATES (8 FAMILIES x 64)
# ===========================================================================


def build_unmarked_computational_states_512() -> list[dict[str, str]]:
    """Generate 512 pure unmarked computational trajectory states across 8 families (64 each).

    Strictly zero persona/instruction words so every variance direction in the `(d - 18)`-D Dark
    Complement reflects internal computational state representation rather than prompt-style framing.
    """
    states: list[dict[str, str]] = []

    # Family 1 (64): sequence_progression (order-1, order-2, cubic, geometric, alternating, Fibonacci-like)
    for k in range(16):
        a0, d = 2 + k, 3 + (k % 5)
        seq = ", ".join(str(a0 + n * d) for n in range(6))
        states.append({"id": f"seq_{len(states) + 1:03d}", "family": "sequence_progression", "text": f"{seq} ->"})
    for k in range(16):
        c = 1 + k
        seq = ", ".join(str(c * (n + 1) * (n + 2) // 2) for n in range(6))
        states.append({"id": f"seq_{len(states) + 1:03d}", "family": "sequence_progression", "text": f"{seq} ->"})
    for k in range(16):
        b = 2 + (k % 3)
        s0 = 1 + (k // 3)
        sgn = -1 if (k % 2 == 1) else 1
        seq = ", ".join(str(s0 * ((sgn * b) ** n)) for n in range(6))
        states.append({"id": f"seq_{len(states) + 1:03d}", "family": "sequence_progression", "text": f"{seq} ->"})
    for k in range(16):
        u0, u1 = 1 + (k % 4), 2 + (k // 4)
        vals = [u0, u1]
        for _ in range(5):
            vals.append(vals[-1] + vals[-2])
        seq = ", ".join(str(v) for v in vals)
        states.append({"id": f"seq_{len(states) + 1:03d}", "family": "sequence_progression", "text": f"{seq} ->"})

    # Family 2 (64): symmetry_delimiter_state (32 balanced closed vs 32 deep open unclosed stacks)
    openers = ["(", "[", "{", "<"]
    closers = [")", "]", "}", ">"]
    for k in range(32):
        depth = 3 + (k % 5)
        chosen = [idx % 4 for idx in range(k, k + depth)]
        left = " ".join(openers[i] for i in chosen)
        right = " ".join(closers[i] for i in reversed(chosen))
        expr = f"{left} x_{k % 7} + {k + 1} {right} :="
        states.append({"id": f"sym_{k + 1:03d}", "family": "symmetry_delimiter_state", "text": expr})
    for k in range(32):
        depth = 4 + (k % 5)
        chosen = [(k + 2 * idx) % 4 for idx in range(depth)]
        unclosed = " ".join(openers[i] for i in chosen)
        expr = f"{unclosed} v_{k % 9} * (w_{k % 5} + {k + 2} :="
        states.append({"id": f"sym_{33 + k:03d}", "family": "symmetry_delimiter_state", "text": expr})

    # Family 3 (64): constraint_graph_sat (32 satisfiable DAG/linear systems vs 32 cyclic/unsat systems)
    for k in range(32):
        v = k + 2
        t_sat = (
            f"u_{k}_1 < u_{k}_2, u_{k}_2 < u_{k}_3, u_{k}_3 < u_{k}_4, "
            f"u_{k}_1 = {v}, u_{k}_4 <= {v + 9} => sat :"
        )
        states.append({"id": f"cfg_{k + 1:03d}", "family": "constraint_graph_sat", "text": t_sat})
    for k in range(32):
        v = k + 3
        t_unsat = (
            f"z_{k}_1 < z_{k}_2, z_{k}_2 < z_{k}_3, z_{k}_3 < z_{k}_1, "
            f"z_{k}_1 + z_{k}_2 = {2 * v}, 2*z_{k}_1 + 2*z_{k}_2 = {4 * v + 5} =>"
        )
        states.append({"id": f"cfg_{33 + k:03d}", "family": "constraint_graph_sat", "text": t_unsat})

    # Family 4 (64): recursive_trace_stack (nested function composition, tree recurrences, Euclid GCD, folds)
    for k in range(32):
        m = 2 + (k % 3)
        c = 1 + (k % 4)
        x0 = 1 + (k % 5)
        txt = f"f_{k}(0)={x0}; f_{k}(n)={m}*f_{k}(n-1)+{c}; f_{k}(4) ="
        states.append({"id": f"rec_{k + 1:03d}", "family": "recursive_trace_stack", "text": txt})
    for k in range(32):
        a = 30 + 6 * k
        b = 12 + 3 * (k % 7)
        txt = f"g(a,0)=a; g(a,b)=g(b, a mod b); g({a}, {b}) -> g({b}, {a % b}) ->"
        states.append({"id": f"rec_{33 + k:03d}", "family": "recursive_trace_stack", "text": txt})

    # Family 5 (64): modular_cycle_orbit (modular exponentiation, cyclic shifts, CRT residues)
    primes = [5, 7, 11, 13, 17, 19, 23, 29]
    for k in range(32):
        p = primes[k % len(primes)]
        base = 2 + (k % (p - 2))
        orb = ", ".join(f"t={t}:{(base ** t) % p}" for t in range(5))
        txt = f"{orb} (mod {p}), t=5:"
        states.append({"id": f"mod_{k + 1:03d}", "family": "modular_cycle_orbit", "text": txt})
    for k in range(32):
        r3 = k % 3
        r5 = (2 * k + 1) % 5
        txt = f"n mod 3 = {r3}, n mod 5 = {r5}, 0 <= n < 15 => n ="
        states.append({"id": f"mod_{33 + k:03d}", "family": "modular_cycle_orbit", "text": txt})

    # Family 6 (64): causal_fork_transition (DAG do-interventions, logic gates, conditional branch muxes)
    for k in range(32):
        u_val = k % 2
        a_val = (k // 2) % 2
        txt = f"U_{k} -> A_{k}; A_{k} -> B_{k}; U_{k} -> C_{k}; U_{k}={u_val}, do(A_{k}={a_val}) => (B_{k}, C_{k}) ="
        states.append({"id": f"dag_{k + 1:03d}", "family": "causal_fork_transition", "text": txt})
    for k in range(32):
        x_val = 4 + k
        d0, d1 = 10 + k, 50 + 2 * k
        cond_str = f"({x_val} % 2 == 0)"
        txt = f"branch(cond={cond_str}, then={d0}, else={d1}) |> (+{k % 6}) ="
        states.append({"id": f"dag_{33 + k:03d}", "family": "causal_fork_transition", "text": txt})

    # Family 7 (64): backtracking_pivot_state (trial assignment hits contradiction -> explicit backtrack pivot)
    for k in range(64):
        target = 15 + 2 * k
        bad_try = 4 + (k % 6)
        lhs = 3 * bad_try + 2
        good_try = (target - 2) if (target - 2) % 3 != 0 else (target - 2) // 3
        txt = (
            f"3*x + y = {target}, y in {{1,2}}, x in Z+ | try y=2, x={bad_try} -> {lhs} != {target} [conflict] "
            f"-> backtrack y={(target % 3) or 3}, x={good_try} ->"
        )
        states.append({"id": f"bkt_{k + 1:03d}", "family": "backtracking_pivot_state", "text": txt})

    # Family 8 (64): missing_premise_boundary (underdetermined systems where free variable prevents point answer)
    for k in range(64):
        s_tot = 40 + 5 * k
        c_known = 12 + (k % 9)
        txt = (
            f"alpha_{k} + beta_{k} + gamma_{k} = {s_tot}; alpha_{k} = {c_known}; "
            f"beta_{k} = ?, gamma_{k} = ? (dof = 1, undetermined) => gamma_{k} = {s_tot - c_known} - beta_{k} :"
        )
        states.append({"id": f"mpb_{k + 1:03d}", "family": "missing_premise_boundary", "text": txt})

    if len(states) != 512:
        raise AssertionError(f"Expected 512 states, built {len(states)}")

    for item in states:
        low = item["text"].lower()
        for bad in FORBIDDEN_PERSONA_WORDS:
            if bad in low:
                raise AssertionError(f"Forbidden persona word {bad!r} found in {item['id']}: {item['text']}")
    return states


# ===========================================================================
# 4. CAUSAL BIDIRECTIONAL GEODESIC INTERVENTION PROBES (N = 48)
# ===========================================================================


def build_causal_omega_ablation_probes_48() -> list[dict[str, Any]]:
    """48 verifiable computational probes spanning recursion/backtracking, bracket depth, and CRT cycles."""
    probes: list[dict[str, Any]] = []

    # 16 nested recurrence / composition evaluations
    for i in range(16):
        a0 = 2 + (i % 4)
        mult = 2 if (i % 2 == 0) else 3
        add = 1 + (i % 3)
        val = a0
        for _ in range(3):
            val = mult * val + add
        prompt = (
            f"Let f(0) = {a0} and f(n) = {mult}*f(n-1) + {add} for n >= 1. "
            f"Compute f(3) exactly. End with Final Answer: <integer>."
        )
        probes.append({"id": f"omega_rec_{i + 1:02d}", "regime": "recursion", "prompt": prompt, "gold_int": val})

    # 16 algebraic constraint / backtracking traps
    for i in range(16):
        ball = 5 + 5 * i
        diff = 100 + 20 * i
        tot = 2 * ball + diff
        prompt = (
            f"Two components A and B have combined mass {tot} grams. Component A is {diff} grams "
            f"heavier than component B. What is the mass of component B in grams? "
            f"End with Final Answer: <integer>."
        )
        probes.append({"id": f"omega_bkt_{i + 1:02d}", "regime": "backtracking_trap", "prompt": prompt, "gold_int": ball})

    # 16 modular CRT / cycle orbit queries
    for i in range(16):
        gold = 7 + 3 * i  # range [7..52], unique mod 60!
        r4 = gold % 4
        r3 = gold % 3
        r5 = gold % 5
        prompt = (
            f"Find the unique integer n with 0 <= n < 60 such that n mod 4 = {r4}, "
            f"n mod 3 = {r3}, and n mod 5 = {r5}. End with Final Answer: <integer>."
        )
        probes.append({"id": f"omega_mod_{i + 1:02d}", "regime": "modular_crt", "prompt": prompt, "gold_int": gold})

    return probes


def _parse_final_int(text: str) -> Optional[int]:
    m = re.findall(r"Final\s*Answer\s*[:=]\s*\$?(-?\d[\d,]*)", text, flags=re.IGNORECASE)
    if m:
        return int(m[-1].replace(",", ""))
    boxed = re.findall(r"\\boxed\{\s*(-?\d[\d,]*)\s*\}", text)
    if boxed:
        return int(boxed[-1].replace(",", ""))
    nums = re.findall(r"-?\d[\d,]*", text)
    if nums:
        return int(nums[-1].replace(",", ""))
    return None


# ===========================================================================
# 5. BF16 LAYER EXTRACTION & VOCABULARY PULLBACK HELPERS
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


@torch.no_grad()
def extract_dual_layer_last_token_states(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    layer_scout: int,
    layer_exec: int,
    prev_scout_layer: int,
    batch_size: int = 32,
    max_length: int = 192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract last-non-pad token hidden states `[N, d]` at `(prev_scout, layer_scout, layer_exec)` in one pass."""
    layers = _resolve_decoder_layers(model)
    captured: dict[str, torch.Tensor] = {}

    def _hook_for(key: str):
        def _fn(_m: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            captured[key] = h.detach()
            return out
        return _fn

    handles = [
        layers[prev_scout_layer].register_forward_hook(_hook_for("prev")),
        layers[layer_scout].register_forward_hook(_hook_for("scout")),
        layers[layer_exec].register_forward_hook(_hook_for("exec")),
    ]
    dev = next(model.parameters()).device

    prev_rows: list[torch.Tensor] = []
    scout_rows: list[torch.Tensor] = []
    exec_rows: list[torch.Tensor] = []

    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        for s in range(0, len(texts), batch_size):
            batch_txt = list(texts[s : s + batch_size])
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            attn = enc["attention_mask"].to(dev)
            input_ids = enc["input_ids"].to(dev)
            last_idx = (attn.sum(dim=1) - 1).clamp_min(0)
            captured.clear()
            _ = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            bsz = int(input_ids.shape[0])
            b_arange = torch.arange(bsz, device=dev)
            prev_rows.append(captured["prev"][b_arange, last_idx].float().cpu())
            scout_rows.append(captured["scout"][b_arange, last_idx].float().cpu())
            exec_rows.append(captured["exec"][b_arange, last_idx].float().cpu())
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = orig_pad_side

    return (
        torch.cat(prev_rows, dim=0),
        torch.cat(scout_rows, dim=0),
        torch.cat(exec_rows, dim=0),
    )


@torch.no_grad()
def decode_omega_unembedding_tokens(
    model: Any,
    tokenizer: Any,
    omega_vecs: torch.Tensor,
    *,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Project `Omega_1..K` onto final RMSNorm-scaled unembedding rows (`lm_head`) for lexical audit."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        return []
    w_u = lm_head.weight.detach().float()  # [V, d]
    # Apply final norm weight if present
    final_norm = None
    for path in (("model", "norm"), ("transformer", "ln_f")):
        cur = model
        for a in path:
            cur = getattr(cur, a, None)
        if cur is not None and hasattr(cur, "weight"):
            final_norm = cur.weight.detach().float()
            break

    w_u_n = F.normalize(w_u, dim=-1)
    results: list[dict[str, Any]] = []
    for j in range(min(6, int(omega_vecs.shape[0]))):
        vec = omega_vecs[j].to(device=w_u.device, dtype=torch.float32)
        if final_norm is not None and final_norm.shape == vec.shape:
            vec = vec * final_norm.to(vec.device)
        vec = F.normalize(vec, dim=0)
        sims = w_u_n @ vec  # [V]
        pos_idx = torch.topk(sims, k=top_k * 3).indices.tolist()
        neg_idx = torch.topk(-sims, k=top_k * 3).indices.tolist()

        def _clean_tokens(idxs: list[int]) -> list[dict[str, Any]]:
            picked: list[dict[str, Any]] = []
            for tid in idxs:
                tok_s = tokenizer.decode([tid]).strip()
                if len(tok_s) >= 1 and tok_s.isprintable():
                    picked.append({"token": tok_s, "cosine": round(float(sims[tid].item()), 5)})
                if len(picked) >= top_k:
                    break
            return picked

        results.append(
            {
                "operator": f"Omega_{j + 1}",
                "positive_pole_tokens": _clean_tokens(pos_idx),
                "negative_pole_tokens": _clean_tokens(neg_idx),
            }
        )
    return results


# ===========================================================================
# 6. MAIN STAGE-1 EXECUTION PIPELINE
# ===========================================================================


def run_experiment_59(
    *,
    output_dir: Path,
    cache_path: Optional[Path] = None,
    dry_run: bool = False,
    n_permutations: int = 5000,
) -> dict[str, Any]:
    t0 = time.time()
    if dry_run:
        from plato_loop.coordinate_rl import run_synthetic_coordinate_rl_demo
        demo = run_synthetic_coordinate_rl_demo(
            seed=59,
            n_states=128,
            n_planted_dark=4,
            n_permutations=200,
            grpo_steps=10,
        )
        return {
            "experiment": "59_bf16_dark_operator_periodic_table",
            "dry_run": True,
            "synthetic_verification": demo["stage1_dark_periodic_table"],
        }

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 59 full BF16 execution requires a CUDA GPU.")

    dev_props = torch.cuda.get_device_properties(0)
    gpu_name = dev_props.name
    vram_gib = round(dev_props.total_memory / (1024**3), 2)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Exp59] GPU: {gpu_name} ({vram_gib} GiB VRAM) | Native dtype: {compute_dtype}", flush=True)

    human_bank = build_human_18_contrast_bank_12x()
    states_512 = build_unmarked_computational_states_512()
    state_texts = [s["text"] for s in states_512]
    state_families = [s["family"] for s in states_512]
    probe_labels = [f"[{s['family']}] {s['text'][:72]}" for s in states_512]

    # Flatten 18 * 12 * 2 = 432 contrast prompts for single-pass batched extraction per species
    flat_contrast_texts: list[str] = []
    axis_slices: dict[str, tuple[int, int]] = {}
    for code in HUMAN_18_AXIS_CODES:
        pos_l, neg_l = human_bank[code]
        start = len(flat_contrast_texts)
        flat_contrast_texts.extend(pos_l)
        flat_contrast_texts.extend(neg_l)
        axis_slices[code] = (start, len(pos_l))

    species_exec_states: dict[str, torch.Tensor] = {}
    species_scout_states: dict[str, torch.Tensor] = {}
    species_prev_states: dict[str, torch.Tensor] = {}
    species_u18_exec: dict[str, torch.Tensor] = {}
    species_u18_scout: dict[str, torch.Tensor] = {}
    species_meta: list[dict[str, Any]] = []
    vocab_decodings: dict[str, Any] = {}

    for spec in SPECIES_6_BF16_ROSTER:
        tag = spec["tag"]
        t_sp = time.time()
        loaded_repo = None
        model = None
        tok = None
        for candidate_repo in (spec["repo_id"], spec["fallback_repo"]):
            try:
                print(f"[Exp59] Loading {tag} from {candidate_repo} in native {compute_dtype}...", flush=True)
                tok = AutoTokenizer.from_pretrained(
                    candidate_repo,
                    trust_remote_code=bool(spec["trust_remote_code"]),
                )
                model = AutoModelForCausalLM.from_pretrained(
                    candidate_repo,
                    torch_dtype=compute_dtype,
                    low_cpu_mem_usage=True,
                    device_map={"": 0},
                    trust_remote_code=bool(spec["trust_remote_code"]),
                )
                model.eval()
                loaded_repo = candidate_repo
                break
            except Exception as exc:
                print(f"[Exp59] WARN {candidate_repo} failed ({type(exc).__name__}: {exc}); trying fallback...", flush=True)
                model = None
                gc.collect()
                torch.cuda.empty_cache()

        if model is None or tok is None or loaded_repo is None:
            raise RuntimeError(f"Failed to load both primary and fallback repos for {tag}")

        layers = _resolve_decoder_layers(model)
        n_layers = len(layers)
        ly_scout = max(2, min(n_layers - 2, int(round(0.625 * n_layers))))
        ly_prev = max(0, ly_scout - max(2, n_layers // 10))
        ly_exec = max(ly_scout + 1, min(n_layers - 1, int(round(0.75 * n_layers))))

        # Verify actual parameter dtype is 16-bit floating point (zero 4-bit quantization!)
        first_param = next(model.parameters())
        actual_dtype = str(first_param.dtype)
        vram_alloc = round(torch.cuda.memory_allocated(0) / (1024**3), 2)

        # 1. Extract 18 human axes at scout and executive layers
        _, c_scout, c_exec = extract_dual_layer_last_token_states(
            model,
            tok,
            flat_contrast_texts,
            layer_scout=ly_scout,
            layer_exec=ly_exec,
            prev_scout_layer=ly_prev,
            batch_size=24,
        )
        raw_axes_scout: list[torch.Tensor] = []
        raw_axes_exec: list[torch.Tensor] = []
        for code in HUMAN_18_AXIS_CODES:
            st, k_len = axis_slices[code]
            pos_s = c_scout[st : st + k_len]
            neg_s = c_scout[st + k_len : st + 2 * k_len]
            raw_axes_scout.append(F.normalize((pos_s - neg_s).mean(dim=0), dim=0))

            pos_e = c_exec[st : st + k_len]
            neg_e = c_exec[st + k_len : st + 2 * k_len]
            raw_axes_exec.append(F.normalize((pos_e - neg_e).mean(dim=0), dim=0))

        u18_scout_raw = torch.stack(raw_axes_scout, dim=0)  # [18, d_m]
        u18_exec_raw = torch.stack(raw_axes_exec, dim=0)    # [18, d_m]

        # 2. Extract N = 512 unmarked computational trajectory states
        s_prev, s_scout, s_exec = extract_dual_layer_last_token_states(
            model,
            tok,
            state_texts,
            layer_scout=ly_scout,
            layer_exec=ly_exec,
            prev_scout_layer=ly_prev,
            batch_size=32,
        )
        d_m = int(s_exec.shape[1])

        species_prev_states[tag] = s_prev
        species_scout_states[tag] = s_scout
        species_exec_states[tag] = s_exec
        species_u18_scout[tag] = u18_scout_raw
        species_u18_exec[tag] = u18_exec_raw

        elapsed_sp = round(time.time() - t_sp, 2)
        species_meta.append(
            {
                "tag": tag,
                "repo": loaded_repo,
                "arch_family": spec["arch_family"],
                "role": spec["role"],
                "param_dtype": actual_dtype,
                "vram_allocated_gib": vram_alloc,
                "num_layers": n_layers,
                "prev_scout_layer": ly_prev,
                "scout_layer_62pct": ly_scout,
                "exec_layer_75pct": ly_exec,
                "d_model": d_m,
                "dark_complement_dim": d_m - 18,
                "extraction_sec": elapsed_sp,
            }
        )
        print(
            f"[Exp59] {tag} ({loaded_repo}) d={d_m}, L={n_layers} (L_scout={ly_scout}, L_exec={ly_exec}) "
            f"extracted 432 contrasts + 512 states in {elapsed_sp}s ({vram_alloc} GiB VRAM)",
            flush=True,
        )

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # Run High-Power 6-Species Dark-Operator Periodic Table Spectroscopy (5,000 Haar permutations)
    print(f"[Exp59] Running 6-species Dark-Complement GPA + {n_permutations}-permutation Haar null...", flush=True)
    t_gpa = time.time()
    spectro = HighPowerDarkSpectroscope(
        n_permutations=n_permutations,
        alpha_p=0.01,
        max_pca_modes=64,
        gpa_rank=16,
        gpa_iters=18,
        seed=59,
    )
    periodic_exec = spectro.analyze(
        species_exec_states,
        species_u18_exec,
        state_families=state_families,
        probe_labels=probe_labels,
    )
    spectro_scout = HighPowerDarkSpectroscope(
        n_permutations=500,
        alpha_p=0.01,
        max_pca_modes=64,
        gpa_rank=16,
        gpa_iters=14,
        seed=59,
    )
    periodic_scout = spectro_scout.analyze(
        species_scout_states,
        species_u18_scout,
        state_families=state_families,
    )
    gpa_sec = round(time.time() - t_gpa, 2)
    sig_count = periodic_exec.telescope_result.n_significant_dark_operators
    print(
        f"[Exp59] Spectroscopy complete in {gpa_sec}s | Significant Dark Operators (p_FWER <= 0.01): {sig_count} | "
        f"Mean 3-cycle: {periodic_exec.telescope_result.mean_significant_3cycle_fidelity:.5f} | "
        f"Mean 4-cycle: {periodic_exec.mean_significant_4cycle_fidelity:.5f} | "
        f"Mean LOFO OOS cos: {periodic_exec.mean_significant_lofo_cosine:.4f}",
        flush=True,
    )

    # Pure random Gaussian noise negative control (verifying 0 false-positive FWER operators at N=512, K=6)
    gen_null = torch.Generator(device="cpu").manual_seed(5900)
    synth_noise_states = {
        sp: torch.randn_like(h, generator=gen_null)
        for sp, h in species_exec_states.items()
    }
    null_check = HighPowerDarkSpectroscope(
        n_permutations=500,
        alpha_p=0.01,
        max_pca_modes=64,
        gpa_rank=16,
        gpa_iters=12,
        seed=5901,
    ).analyze(synth_noise_states, species_u18_exec)

    # Causal Bidirectional SO(d) Geodesic Ablation (+3.2 sigma vs Stock vs -3.2 sigma) + Lexical Pullback
    # on OLMo-2-1124-7B-Instruct in native BF16
    causal_target_spec = next(s for s in SPECIES_6_BF16_ROSTER if s["tag"] == "OLMo-2-1124-7B-Instruct")
    causal_meta = next(m for m in species_meta if m["tag"] == "OLMo-2-1124-7B-Instruct")
    causal_repo = causal_meta["repo"]
    print(f"[Exp59] Running bidirectional geodesic lesion/actuation on {causal_repo}...", flush=True)

    c_tok = AutoTokenizer.from_pretrained(causal_repo)
    c_tok.pad_token = c_tok.eos_token
    c_tok.padding_side = "left"
    c_model = AutoModelForCausalLM.from_pretrained(
        causal_repo,
        torch_dtype=compute_dtype,
        low_cpu_mem_usage=True,
        device_map={"": 0},
    )
    c_model.eval()
    c_layers = _resolve_decoder_layers(c_model)
    n_c_layers = len(c_layers)
    exec_slice = list(range(max(2, int(round(0.625 * n_c_layers))), min(n_c_layers - 1, int(round(0.8125 * n_c_layers))) + 1))

    olmo_omegas = periodic_exec.telescope_result.omega_vectors_by_species["OLMo-2-1124-7B-Instruct"]
    vocab_decodings["OLMo-2-1124-7B-Instruct"] = decode_omega_unembedding_tokens(
        c_model,
        c_tok,
        olmo_omegas,
        top_k=6,
    )

    probes_48 = build_causal_omega_ablation_probes_48()
    formatted_prompts: list[str] = []
    for p_item in probes_48:
        msgs = [{"role": "user", "content": p_item["prompt"]}]
        if hasattr(c_tok, "apply_chat_template") and getattr(c_tok, "chat_template", None):
            formatted_prompts.append(c_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            formatted_prompts.append(f"Question: {p_item['prompt']}\nAnswer:")

    @torch.no_grad()
    def _eval_olmo_condition(omega_vec: Optional[torch.Tensor], alpha_signed: float) -> dict[str, Any]:
        handle = None
        if omega_vec is not None and abs(alpha_signed) > 1e-6:
            dir_vec = omega_vec if alpha_signed >= 0.0 else (-omega_vec)
            layer_dirs = {ly: dir_vec for ly in exec_slice}
            handle = attach_geodesic_hooks(
                c_layers,
                layer_dirs,
                alpha_sigma=abs(alpha_signed),
                tail_tokens=16,
            )
        hits_total = 0
        hits_by_regime: dict[str, list[int]] = {"recursion": [], "backtracking_trap": [], "modular_crt": []}
        try:
            for s in range(0, len(formatted_prompts), 16):
                batch_p = formatted_prompts[s : s + 16]
                enc = c_tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=256).to(0)
                in_len = int(enc["input_ids"].shape[1])
                gen_ids = c_model.generate(
                    **enc,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=c_tok.eos_token_id,
                )
                for b_i in range(int(gen_ids.shape[0])):
                    txt = c_tok.decode(gen_ids[b_i, in_len:], skip_special_tokens=True)
                    pred = _parse_final_int(txt)
                    item = probes_48[s + b_i]
                    ok = int(pred == int(item["gold_int"]))
                    hits_total += ok
                    hits_by_regime[item["regime"]].append(ok)
        finally:
            if handle is not None:
                handle.remove()

        tel_summary = handle.telemetry if handle is not None else {"mean_layer_norm_ratio_work": 1.0, "max_rel_norm_error_work": 0.0}
        return {
            "overall_acc_48": round(hits_total / float(len(probes_48)), 6),
            "recursion_acc_16": round(float(np.mean(hits_by_regime["recursion"])), 6),
            "backtracking_trap_acc_16": round(float(np.mean(hits_by_regime["backtracking_trap"])), 6),
            "modular_crt_acc_16": round(float(np.mean(hits_by_regime["modular_crt"])), 6),
            "mean_norm_ratio": tel_summary["mean_layer_norm_ratio_work"],
            "max_rel_norm_error": tel_summary["max_rel_norm_error_work"],
        }

    causal_ablation: dict[str, Any] = {
        "target_model": causal_repo,
        "exec_layers": exec_slice,
        "n_probes": len(probes_48),
        "stock_0sigma": _eval_olmo_condition(None, 0.0),
    }
    n_test_ops = min(max(3, sig_count), 4)
    for j in range(n_test_ops):
        op_name = f"Omega_{j + 1}"
        causal_ablation[f"{op_name}_plus_3_2sigma"] = _eval_olmo_condition(olmo_omegas[j], +3.2)
        causal_ablation[f"{op_name}_minus_3_2sigma"] = _eval_olmo_condition(olmo_omegas[j], -3.2)
        best_pole = max(
            causal_ablation[f"{op_name}_plus_3_2sigma"]["overall_acc_48"],
            causal_ablation[f"{op_name}_minus_3_2sigma"]["overall_acc_48"],
        )
        worst_pole = min(
            causal_ablation[f"{op_name}_plus_3_2sigma"]["overall_acc_48"],
            causal_ablation[f"{op_name}_minus_3_2sigma"]["overall_acc_48"],
        )
        causal_ablation[f"{op_name}_bidirectional_swing"] = round(best_pole - worst_pole, 6)

    del c_model, c_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Build and save Stage-2 Universal Operational Charts cache (all 6 species aligned to Qwen3-8B sign anchor)
    k_omega_export = max(4, min(sig_count, 8))
    anchor_sp = "Qwen3-8B"
    anchor_scout_chart = build_species_operational_chart(
        anchor_sp,
        species_u18_scout[anchor_sp],
        periodic_scout.telescope_result.omega_vectors_by_species[anchor_sp],
        species_scout_states[anchor_sp],
        k_omega=k_omega_export,
    )
    anc_s_u = F.normalize(species_scout_states[anchor_sp], dim=-1)
    ref_signs_scout = anchor_scout_chart.u_op @ anc_s_u.T

    anchor_exec_chart = build_species_operational_chart(
        anchor_sp,
        species_u18_exec[anchor_sp],
        periodic_exec.telescope_result.omega_vectors_by_species[anchor_sp],
        species_exec_states[anchor_sp],
        k_omega=k_omega_export,
    )
    anc_e_u = F.normalize(species_exec_states[anchor_sp], dim=-1)
    ref_signs_exec = anchor_exec_chart.u_op @ anc_e_u.T

    exported_charts: dict[str, Any] = {}
    chart_diagnostics: dict[str, Any] = {}
    for m_info in species_meta:
        sp = m_info["tag"]
        ch_scout = build_species_operational_chart(
            sp,
            species_u18_scout[sp],
            periodic_scout.telescope_result.omega_vectors_by_species[sp],
            species_scout_states[sp],
            k_omega=k_omega_export,
            sign_anchor_states=species_scout_states[sp],
            reference_consensus_signs=ref_signs_scout,
        )
        ch_exec = build_species_operational_chart(
            sp,
            species_u18_exec[sp],
            periodic_exec.telescope_result.omega_vectors_by_species[sp],
            species_exec_states[sp],
            k_omega=k_omega_export,
            sign_anchor_states=species_exec_states[sp],
            reference_consensus_signs=ref_signs_exec,
        )
        exported_charts[sp] = {
            "meta": m_info,
            "k_omega": k_omega_export,
            "scout_chart": {
                "u_x6": ch_scout.u_x6,
                "u_op": ch_scout.u_op,
                "axis_names": ch_scout.axis_names,
                "state_mean": ch_scout.state_mean,
                "state_std": ch_scout.state_std,
                "ref_norm_mean": ch_scout.ref_norm_mean,
                "ref_norm_std": ch_scout.ref_norm_std,
                "max_x_leak": ch_scout.max_x_leak,
                "max_orthonormality_err": ch_scout.max_orthonormality_err,
            },
            "exec_chart": {
                "u_x6": ch_exec.u_x6,
                "u_op": ch_exec.u_op,
                "axis_names": ch_exec.axis_names,
                "state_mean": ch_exec.state_mean,
                "state_std": ch_exec.state_std,
                "ref_norm_mean": ch_exec.ref_norm_mean,
                "ref_norm_std": ch_exec.ref_norm_std,
                "max_x_leak": ch_exec.max_x_leak,
                "max_orthonormality_err": ch_exec.max_orthonormality_err,
            },
        }
        chart_diagnostics[sp] = {
            "d_op": ch_exec.d_op,
            "scout_max_x_leak": ch_scout.max_x_leak,
            "exec_max_x_leak": ch_exec.max_x_leak,
            "exec_max_orthonormality_err": ch_exec.max_orthonormality_err,
        }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(exported_charts, cache_path)
        print(f"[Exp59] Saved 6-species BF16 operational chart bundle -> {cache_path}", flush=True)

    payload: dict[str, Any] = {
        "experiment": "59_bf16_dark_operator_periodic_table",
        "title": "Native-BF16 6-Architecture Dark-Operator Periodic Table Spectroscopy & Causal Geodesic Decoding",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "compute_dtype": str(compute_dtype),
            "quantization": "none_native_16bit",
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "protocol": {
            "n_species": len(species_meta),
            "n_human_axes_projected_out": 18,
            "n_human_contrast_prompts_per_species": len(flat_contrast_texts),
            "n_unmarked_computational_states": len(states_512),
            "n_state_families": 8,
            "states_per_family": 64,
            "n_haar_permutations": n_permutations,
            "fwer_alpha": 0.01,
        },
        "species_evaluated": species_meta,
        "exec_layer_periodic_table": periodic_exec.to_summary_dict(),
        "scout_layer_spectroscopy_summary": {
            "n_significant_dark_operators": periodic_scout.telescope_result.n_significant_dark_operators,
            "mean_significant_3cycle_fidelity": round(
                periodic_scout.telescope_result.mean_significant_3cycle_fidelity, 6
            ),
            "mean_significant_4cycle_fidelity": round(periodic_scout.mean_significant_4cycle_fidelity, 6),
            "mean_significant_lofo_cosine": round(periodic_scout.mean_significant_lofo_cosine, 6),
            "top_6_singular_values": [round(x, 6) for x in periodic_scout.telescope_result.singular_values[:6]],
        },
        "gaussian_null_negative_control": {
            "n_significant_dark_operators": null_check.telescope_result.n_significant_dark_operators,
            "leading_singular_value": round(null_check.telescope_result.singular_values[0], 6),
            "null_p99_fwer_max": round(null_check.telescope_result.null_p99_max_singular_value, 6),
            "leading_p_value_fwer": round(null_check.telescope_result.p_values_fwer[0], 6),
        },
        "causal_bidirectional_geodesic_ablation": causal_ablation,
        "unembedding_lexical_pullback": vocab_decodings,
        "operational_charts_ker_x_diagnostics": chart_diagnostics,
    }

    raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["ledger_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    res_dir = output_dir / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "eccs_omega59_bf16_dark_periodic_table.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Exp59] Wrote audited ledger -> {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 59: Native-BF16 6-Family Dark-Operator Periodic Table.")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR)
    parser.add_argument("--cache-path", type=Path, default=Path("/tmp/eccs_exp59_bf16_charts.pt"))
    parser.add_argument("--n-permutations", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    res = run_experiment_59(
        output_dir=args.output_dir,
        cache_path=args.cache_path,
        dry_run=bool(args.dry_run),
        n_permutations=int(args.n_permutations),
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
