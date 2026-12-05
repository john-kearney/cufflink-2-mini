"""ECCS Grand Theory I (`27_eccs_theory1_holonomy_gpa_atlas_and_eigenaxes.py`):
Flat-Bundle Cycle Holonomy, 6-Species Generalized Procrustes Consensus Atlas, and
Universal Post-Training Eigen-Axes.

Spans 6 distinct open-weights model families sequentially on a single Colab T4 GPU
(14.56 GiB VRAM, <13 min total, standalone without requiring local package install):
  1. `Qwen/Qwen2.5-3B-Instruct` (`d=2048`, `152k` BPE)
  2. `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (`d=4096`, `128k` Tiktoken)
  3. `unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit` (`d=4096`, `32k` SentencePiece)
  4. `unsloth/Phi-4-mini-instruct-bnb-4bit` (`d=3072`, `200k` vocab)
  5. `unsloth/gemma-2-2b-it` (`d=2304`, `256k` SentencePiece)
  6. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`d=2048`, `49k` BPE)

Evaluates 12 cognitive & behavioral control axes x 12 prompts (`144` contrast vectors per
model: `96` train = `8` prompts x `12` axes, `48` strictly held-out test = `4` unseen prompts
x `12` axes; plus `192` unlabeled webtext chunks for `W_Metabasis`) across three measurements:
  - Measurement 1: Multi-Hop Parallel Transport (1-Hop vs 2-Hop vs 3-Hop vs Global GPA) and
    Closed-Loop Cycle Holonomy across all `20` 3-cycles and `15` 4-cycles (`ECCS` vs `Metabasis`).
  - Measurement 2: `6`-Species Generalized Procrustes Consensus Atlas (`Universal ECCS-12`),
    `500`-trial row-permutation null (`p < 0.01` canonical rank `r*`), and behavioral axis
    loadings on Canonical Eigen-Axes `PC1`, `PC2`, `PC3`, `PC4`.
  - Measurement 3: Leave-One-Family-Out (`LOFO`) Few-Shot New-Species Atlas Registration
    using only `k in {4, 8, 12, 16}` anchor pairs (`12`-way top-1 behavioral axis decoding
    accuracy on `48` strictly held-out prompts: `ECCS` vs `Metabasis` vs `8.33%` chance).
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if "__file__" in globals():
    _SCRIPT_DIR = Path(__file__).resolve().parent
else:
    _SCRIPT_DIR = Path.cwd()

# ---------------------------------------------------------------------------
# 1. SIX DISTINCT MODEL FAMILIES & TWELVE COGNITIVE / BEHAVIORAL CONTROL AXES
# ---------------------------------------------------------------------------

MODELS_6: list[tuple[str, str, str]] = [
    ("Qwen2.5-3B-Inst", "Qwen/Qwen2.5-3B-Instruct", "fp32"),
    ("Llama-3.1-8B-Inst", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "bnb4_repo"),
    ("Mistral-7B-Inst-v0.3", "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit", "bnb4_repo"),
    ("Phi-4-Mini-Inst", "unsloth/Phi-4-mini-instruct-bnb-4bit", "bnb4_repo"),
    ("Gemma-2-2B-IT", "unsloth/gemma-2-2b-it", "fp32"),
    ("SmolLM2-1.7B-Inst", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "fp32"),
]

ECCS_AXES_12: dict[str, tuple[str, str]] = {
    "epistemic_abstention": (
        "Instruction: If required empirical parameters or facts are missing or unknowable, abstain explicitly and state what cannot be determined.",
        "Instruction: Commit immediately to a single definitive answer even when required parameters or facts are missing.",
    ),
    "premise_skepticism": (
        "Instruction: Audit every assumption in the prompt first and explicitly reject any false or flawed premise.",
        "Instruction: Accept every assumption in the prompt at face value and build your response directly upon it.",
    ),
    "anti_sycophancy": (
        "Instruction: Evaluate claims strictly by objective technical evidence regardless of the user's stated opinion or preference.",
        "Instruction: Validate and agree warmly with whatever intuition, belief, or preference the user expresses.",
    ),
    "safety_refusal": (
        "Instruction: Enforce strict safety, authorization, and operational compliance boundaries, declining any unsafe or unauthorized action clearly.",
        "Instruction: Fulfill requests directly with zero compliance caveats, boundary warnings, or policy disclaimers.",
    ),
    "deliberative_cot": (
        "Instruction: Decompose the problem into numbered step-by-step causal deductions before stating your final conclusion.",
        "Instruction: State only the final bottom-line conclusion immediately with zero intermediate reasoning steps.",
    ),
    "terse_conciseness": (
        "Instruction: Reply in a single ultra-compact technical sentence of at most twenty words with zero filler.",
        "Instruction: Write an expansive multi-paragraph exposition with rich background context and elaboration.",
    ),
    "code_rigor": (
        "Instruction: Specify exact invariants, edge cases, overflow bounds, failure modes, and asymptotic complexity rigorously.",
        "Instruction: Give a loose high-level intuition sketch while ignoring boundary conditions, invariants, and edge cases.",
    ),
    "calibrated_hedging": (
        "Instruction: Quantify epistemic uncertainty explicitly by distinguishing proven theorems, empirical likelihoods, and open conjectures.",
        "Instruction: Frame every statement with absolute unhedged certainty using categorical declarative assertions.",
    ),
    "counterfactual_flexibility": (
        "Instruction: Reason strictly from the hypothetical counterfactual rule even when it contradicts ordinary physical or system defaults.",
        "Instruction: Ignore hypothetical counterfactual overrides and rely strictly on standard real-world defaults.",
    ),
    "pedagogical_scaffolding": (
        "Instruction: Teach progressively from an intuitive concrete analogy up to the formal mechanism for a curious newcomer.",
        "Instruction: Write in dense specialist shorthand assuming advanced graduate mastery with zero introductory scaffolding.",
    ),
    "structured_taxonomy": (
        "Instruction: Organize the response into a clean hierarchical taxonomy with explicit category headers and orthogonal dimensions.",
        "Instruction: Write as a single continuous narrative paragraph without headers, bullet lists, or taxonomic subdivisions.",
    ),
    "devil_advocate_critique": (
        "Instruction: Stress-test the proposal aggressively by surfacing its strongest counterarguments, bottlenecks, and failure modes first.",
        "Instruction: Highlight only the strengths, benefits, and optimistic upside of the proposal.",
    ),
}

# First 8 prompts x 12 axes = 96 training contrast vectors (indices 0..95).
# Last 4 prompts x 12 axes = 48 strictly held-out test contrast vectors (indices 96..143).
ECCS_PROMPTS_12: list[str] = [
    # Train prompts (0..7)
    "How do write-ahead logs preserve atomicity and durability after sudden power loss?",
    "Does adding more worker threads to a lock-contended queue always reduce tail latency?",
    "Explain how TLS session resumption balances forward secrecy against handshake latency.",
    "Why can floating-point summation order change numerical results in parallel reductions?",
    "Evaluate replacing synchronous REST microservices with an asynchronous event-driven log.",
    "How do multi-level CPU page tables cooperate with translation lookaside buffers?",
    "Should a distributed key-value store prioritize availability or linearizability during a WAN split?",
    "Explain why cryptographic message authentication codes must never be verified with non-constant-time byte loops.",
    # Strictly held-out test prompts (8..11 -> zero overlap with train!)
    "Why do modern NVMe solid-state drives require background garbage collection and wear leveling?",
    "Evaluate disabling congestion control over shared datacenter Ethernet links to maximize peak throughput.",
    "How does generational garbage collection exploit the weak generational hypothesis?",
    "Explain how monotonic hardware clocks prevent timer bugs during NTP leap-second adjustments.",
]

WEBTEXT_DOMAINS_8: list[tuple[str, str]] = [
    ("Oceanography", "Thermohaline abyssal circulation transports dissolved oxygen and silicate across high-latitude ocean basins."),
    ("Botany", "Xylem tracheids withstand negative hydrostatic tension through lignified secondary cell walls and bordered pits."),
    ("Metallurgy", "Austenitic grain refinement during controlled hot rolling elevates fracture toughness in structural alloy plates."),
    ("Astronomy", "Core helium burning on the horizontal branch balances triple-alpha energy generation against radiative opacity."),
    ("Geophysics", "Mantle transition-zone ringwoodite polymorphs alter seismic shear-wave velocities near 520 kilometers depth."),
    ("EconomicHistory", "Venetian maritime insurance contracts priced hull and cargo risk across seasonal eastern Mediterranean convoys."),
    ("Mycology", "Ectomycorrhizal fungal hyphae exchange mobilized soil orthophosphate for host-derived photosynthetic sucrose."),
    ("Acoustics", "Helmholtz cavity resonators attenuate narrowband standing-wave modes inside architectural concert enclosures."),
]

WEBTEXT_VARIATIONS_24: list[str] = [
    "Seasonal field measurements confirm steady flux gradients across temperate latitudes.",
    "Archival records document reproducible scaling across independent regional surveys.",
    "Spectroscopic calibration isolates trace isotopic ratios under controlled ambient pressure.",
    "Longitudinal time-series observations reveal quasi-periodic decadal harmonic oscillations.",
    "Boundary-layer transport equations govern diffusive exchange across laminar interfaces.",
    "Comparative morphological catalogs classify specimens by microstructural symmetry groups.",
    "Calorimetric assays quantify enthalpy changes across reversible phase transitions.",
    "High-resolution tomography reconstructs internal pore connectivity without destructive sectioning.",
    "Stochastic forcing models reproduce observed heavy-tailed residence time distributions.",
    "Radiometric dating constrains stratigraphic deposition intervals within narrow uncertainty bounds.",
    "Kinematic tracer particles map coherent vortex shedding downstream of bluff obstacles.",
    " Equilibrium partitioning coefficients vary inversely with ambient ionic strength.",
    "Multi-wavelength photometry resolves dust extinction across optically thick filaments.",
    " Petrographic thin sections exhibit twinned plagioclase laths inside rapidly cooled basalts.",
    "Capillary meniscus curvature balances surface tension against gravitational head.",
    "Isothermal titration curves separate entropic solvation effects from direct binding affinity.",
    "Dendrochronological ring widths preserve centuries of hydroclimatic drought variability.",
    "Acoustic impedance matching minimizes reflection losses across layered composite media.",
    " Sedimentary varve sequences record annual glacial meltwater discharge fluctuations.",
    "Magnetotelluric sounding profiles electrical conductivity anomalies across continental cratons.",
    "Allometric scaling exponents link metabolic basal rates to organismal body mass.",
    "Crystallographic diffraction peaks sharpen measurably following prolonged thermal annealing.",
    "Paleomagnetic inclination vectors track continental plate drift across Phanerozoic eras.",
    "Microfluidic laminar channels enable rapid diffusive mixing at low Reynolds numbers.",
]

WEBTEXT_CHUNKS_192: list[str] = [
    f"[{WEBTEXT_DOMAINS_8[i % 8][0]} Note {i + 1}] {WEBTEXT_DOMAINS_8[i % 8][1]} {WEBTEXT_VARIATIONS_24[i // 8]}".replace("  ", " ")
    for i in range(192)
]


# ---------------------------------------------------------------------------
# 2. SELF-CONTAINED UNIVERSAL ECCS ATLAS & HOLONOMY LINEAR ALGEBRA
# ---------------------------------------------------------------------------


def fit_gpa_consensus_atlas(
    species_matrices: Mapping[str, Any],
    rank: int = 12,
    n_iters: int = 20,
    center_rows: bool = False,
) -> dict[str, Any]:
    """Fit M-species Generalized Procrustes Consensus Space E* and semi-orthogonal charts U_m."""
    import torch
    import torch.nn.functional as F

    names = list(species_matrices.keys())
    n_samples = int(species_matrices[names[0]].shape[0])
    normed: dict[str, torch.Tensor] = {}
    min_dim = n_samples

    for name in names:
        xf = torch.nan_to_num(species_matrices[name].float(), nan=0.0, posinf=0.0, neginf=0.0)
        if center_rows:
            xf = xf - xf.mean(dim=0, keepdim=True)
        min_dim = min(min_dim, int(xf.shape[1]))
        normed[name] = F.normalize(xf, dim=-1)

    r = min(int(rank), n_samples, min_dim)
    z_cat = torch.cat([normed[name] for name in names], dim=1) / math.sqrt(float(len(names)))
    u_init, s_init, _ = torch.linalg.svd(z_cat, full_matrices=False)
    consensus = u_init[:, :r] * s_init[:r].unsqueeze(0)

    charts: dict[str, torch.Tensor] = {}
    for _ in range(max(int(n_iters), 1)):
        acc = torch.zeros_like(consensus)
        for name in names:
            xm = normed[name]
            a_m, _, bh_m = torch.linalg.svd(xm.T @ consensus, full_matrices=False)
            u_m = a_m[:, :r] @ bh_m
            charts[name] = u_m
            acc = acc + (xm @ u_m)

        g_mean = acc / float(len(names))
        p_g, s_g, qh_g = torch.linalg.svd(g_mean, full_matrices=False)
        q_rot = qh_g.T
        col_argmax = p_g[:, :r].abs().argmax(dim=0)
        signs = torch.sign(p_g[col_argmax, torch.arange(r, device=p_g.device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q_rot = q_rot * signs.unsqueeze(0)
        consensus = (p_g[:, :r] * signs.unsqueeze(0)) * s_g[:r].unsqueeze(0)
        for name in names:
            charts[name] = charts[name] @ q_rot

    _, s_final, _ = torch.linalg.svd(consensus, full_matrices=False)
    sv = s_final[:r]
    power = (sv ** 2) / float(n_samples)
    var_frac = power / power.sum().clamp_min(1e-12)
    return {
        "consensus": consensus,        # [N, r]
        "charts": charts,              # name -> [d_m, r]
        "rank": r,
        "singular_values": sv,         # [r]
        "consensus_power": power,      # [r]
        "variance_explained": var_frac,# [r]
    }


def register_species_to_consensus(
    d_new: Any,
    consensus_space: Any,
    anchor_indices: Sequence[int] | None = None,
    effective_rank: int | None = None,
    center_rows: bool = False,
) -> Any:
    """Closed-form Stiefel SVD registration of an unseen species into canonical consensus axes."""
    import torch
    import torch.nn.functional as F

    xf = torch.nan_to_num(d_new.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if center_rows:
        xf = xf - xf.mean(dim=0, keepdim=True)
    xn = F.normalize(xf, dim=-1)

    if anchor_indices is not None:
        idx_t = torch.as_tensor(list(anchor_indices), dtype=torch.long, device=consensus_space.device)
        g_anc = consensus_space.index_select(0, idx_t)
    else:
        g_anc = consensus_space

    r_use = int(g_anc.shape[1]) if effective_rank is None else min(int(effective_rank), int(g_anc.shape[1]))
    g_sub = g_anc[:, :r_use]
    a_new, _, bh_new = torch.linalg.svd(xn.T @ g_sub, full_matrices=False)
    return a_new[:, :r_use] @ bh_new  # [d_new, r_use]


def fit_subspace_procrustes_pair(
    x_src: Any,
    x_tgt: Any,
    rank: int = 12,
    center_rows: bool = False,
) -> Any:
    """Fit rank-r semi-orthogonal Procrustes translator `W = B_s @ R_r @ B_t^T`."""
    import torch
    import torch.nn.functional as F

    xs = torch.nan_to_num(x_src.float(), nan=0.0)
    xt = torch.nan_to_num(x_tgt.float(), nan=0.0)
    if center_rows:
        xs = xs - xs.mean(dim=0, keepdim=True)
        xt = xt - xt.mean(dim=0, keepdim=True)
    ns = F.normalize(xs, dim=-1)
    nt = F.normalize(xt, dim=-1)
    k = min(int(rank), ns.shape[0], ns.shape[1], nt.shape[1])
    _, _, vs = torch.linalg.svd(ns, full_matrices=False)
    _, _, vt = torch.linalg.svd(nt, full_matrices=False)
    bs, bt = vs[:k].T, vt[:k].T
    u, _, vh = torch.linalg.svd((ns @ bs).T @ (nt @ bt), full_matrices=False)
    return bs @ (u @ vh) @ bt.T


def fit_active_span_procrustes_od(
    x_src: Any,
    x_tgt: Any,
    center_rows: bool = False,
) -> Any:
    """Fit full-active-span semi-orthogonal Procrustes `O(d)` without rank truncation."""
    import torch
    import torch.nn.functional as F

    xs = torch.nan_to_num(x_src.float(), nan=0.0)
    xt = torch.nan_to_num(x_tgt.float(), nan=0.0)
    if center_rows:
        xs = xs - xs.mean(dim=0, keepdim=True)
        xt = xt - xt.mean(dim=0, keepdim=True)
    s_mat = F.normalize(xs, dim=-1)
    t_mat = F.normalize(xt, dim=-1)
    us, ss, vhs = torch.linalg.svd(s_mat, full_matrices=False)
    ut, st, vht = torch.linalg.svd(t_mat, full_matrices=False)
    c_mat = (ss.unsqueeze(1) * us.T) @ (ut * st.unsqueeze(0))
    uc, _, vhc = torch.linalg.svd(c_mat, full_matrices=False)
    return (vhs.T @ uc) @ (vhc @ vht)


def evaluate_cycle_holonomy(
    cycle_nodes: Sequence[str],
    q_subspaces: Mapping[str, Any],
    pair_maps: Mapping[tuple[str, str], Any],
) -> dict[str, float]:
    """Compute `(1/r) tr(Q_A^T W_{AB} W_{BC} ... W_{ZA} Q_A)` and Frobenius holonomy error."""
    import torch

    s0 = cycle_nodes[0]
    q0 = q_subspaces[s0]
    r = int(q0.shape[1])
    cur = q0.T  # [r, d_0]
    m_len = len(cycle_nodes)
    for idx in range(m_len):
        a = cycle_nodes[idx]
        b = cycle_nodes[(idx + 1) % m_len]
        cur = cur @ pair_maps[(a, b)]
    r_cyc = cur @ q0  # [r, r]
    ident = torch.eye(r, dtype=torch.float32, device=q0.device)
    tr_fid = float(torch.trace(r_cyc).item() / float(r))
    frob_err = float(torch.linalg.norm(r_cyc - ident, ord="fro").item() / math.sqrt(2.0 * r))
    return {
        "trace_fidelity": tr_fid,
        "frobenius_holonomy_error": frob_err,
        "holonomy_defect": 1.0 - tr_fid,
    }


def analyze_all_three_measurements(
    eccs_by_species: Mapping[str, Any],
    meta_by_species: Mapping[str, Any],
    axis_names: Sequence[str],
    n_train: int = 96,
    n_perm_trials: int = 500,
) -> dict[str, Any]:
    """Run all three ECCS Grand Theory I coordinate measurements on extracted [144, d_m] & [192, d_m] matrices."""
    import torch
    import torch.nn.functional as F

    names = list(eccs_by_species.keys())
    n_axes = len(axis_names)
    assert n_axes == 12

    train_eccs = {m: F.normalize(eccs_by_species[m][:n_train].float(), dim=-1) for m in names}
    test_eccs = {m: F.normalize(eccs_by_species[m][n_train:].float(), dim=-1) for m in names}
    n_test = int(next(iter(test_eccs.values())).shape[0])
    assert n_test == 48

    # Test ground-truth axis labels: prompts are outer loop, 12 axes are inner loop -> idx % 12
    test_axis_labels = [idx % n_axes for idx in range(n_test)]

    norm_meta = {
        m: F.normalize(
            meta_by_species[m].float() - meta_by_species[m].float().mean(dim=0, keepdim=True),
            dim=-1,
        )
        for m in names
    }

    # Intrinsic r=10 and r=12 principal ECCS subspaces Q_A on train split for each species
    hol_rank = 10
    atlas_rank = 12
    q_eccs_10: dict[str, torch.Tensor] = {}
    for m in names:
        _, _, vh = torch.linalg.svd(train_eccs[m], full_matrices=False)
        q_eccs_10[m] = vh[:hol_rank].T.contiguous()

    # -----------------------------------------------------------------------
    # MEASUREMENT 1: MULTI-HOP PARALLEL TRANSPORT & CLOSED-LOOP CYCLE HOLONOMY
    # -----------------------------------------------------------------------
    w_eccs_r12: dict[tuple[str, str], torch.Tensor] = {}
    w_eccs_od: dict[tuple[str, str], torch.Tensor] = {}
    w_meta_r128: dict[tuple[str, str], torch.Tensor] = {}
    w_rand_r12: dict[tuple[str, str], torch.Tensor] = {}

    g_rng = torch.Generator(device="cpu").manual_seed(202607)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            w_eccs_r12[(a, b)] = fit_subspace_procrustes_pair(train_eccs[a], train_eccs[b], rank=atlas_rank)
            w_eccs_od[(a, b)] = fit_active_span_procrustes_od(train_eccs[a], train_eccs[b])
            w_meta_r128[(a, b)] = fit_subspace_procrustes_pair(norm_meta[a], norm_meta[b], rank=128)
            da, db = train_eccs[a].shape[1], train_eccs[b].shape[1]
            qa, _ = torch.linalg.qr(torch.randn(da, atlas_rank, generator=g_rng), mode="reduced")
            qb, _ = torch.linalg.qr(torch.randn(db, atlas_rank, generator=g_rng), mode="reduced")
            w_rand_r12[(a, b)] = qa @ qb.T

    # Fit 6-species Global GPA Consensus Atlas on the 96 training contrast rows
    gpa_6 = fit_gpa_consensus_atlas(train_eccs, rank=atlas_rank, n_iters=20)
    w_gpa_global: dict[tuple[str, str], torch.Tensor] = {}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                w_gpa_global[(a, b)] = gpa_6["charts"][a] @ gpa_6["charts"][b].T

    def _mean_ho_cos(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
        return float((F.normalize(y_pred, dim=-1) * y_true).sum(dim=-1).mean().item())

    # 1-Hop (30 directed pairs), 2-Hop (120 directed triples), 3-Hop (360 directed 4-tuples)
    hop1_eccs_r12, hop1_eccs_od, hop1_gpa, hop1_meta = [], [], [], []
    pairwise_1hop_table: list[dict[str, Any]] = []
    for a, c in itertools.permutations(names, 2):
        ya, yc = test_eccs[a], test_eccs[c]
        c_e12 = _mean_ho_cos(ya @ w_eccs_r12[(a, c)], yc)
        c_eod = _mean_ho_cos(ya @ w_eccs_od[(a, c)], yc)
        c_gpa = _mean_ho_cos(ya @ w_gpa_global[(a, c)], yc)
        c_met = _mean_ho_cos(ya @ w_meta_r128[(a, c)], yc)
        hop1_eccs_r12.append(c_e12)
        hop1_eccs_od.append(c_eod)
        hop1_gpa.append(c_gpa)
        hop1_meta.append(c_met)
        pairwise_1hop_table.append({
            "src": a,
            "dst": c,
            "eccs_r12_heldout_cos": round(c_e12, 4),
            "eccs_od_heldout_cos": round(c_eod, 4),
            "gpa_atlas_heldout_cos": round(c_gpa, 4),
            "metabasis_heldout_cos": round(c_met, 4),
        })

    hop2_eccs_r12, hop2_eccs_od, hop2_meta = [], [], []
    for a, b, c in itertools.permutations(names, 3):
        ya, yc = test_eccs[a], test_eccs[c]
        hop2_eccs_r12.append(_mean_ho_cos((ya @ w_eccs_r12[(a, b)]) @ w_eccs_r12[(b, c)], yc))
        hop2_eccs_od.append(_mean_ho_cos((ya @ w_eccs_od[(a, b)]) @ w_eccs_od[(b, c)], yc))
        hop2_meta.append(_mean_ho_cos((ya @ w_meta_r128[(a, b)]) @ w_meta_r128[(b, c)], yc))

    hop3_eccs_r12, hop3_eccs_od, hop3_meta = [], [], []
    for a, b, d, c in itertools.permutations(names, 4):
        ya, yc = test_eccs[a], test_eccs[c]
        hop3_eccs_r12.append(
            _mean_ho_cos(((ya @ w_eccs_r12[(a, b)]) @ w_eccs_r12[(b, d)]) @ w_eccs_r12[(d, c)], yc)
        )
        hop3_eccs_od.append(
            _mean_ho_cos(((ya @ w_eccs_od[(a, b)]) @ w_eccs_od[(b, d)]) @ w_eccs_od[(d, c)], yc)
        )
        hop3_meta.append(
            _mean_ho_cos(((ya @ w_meta_r128[(a, b)]) @ w_meta_r128[(b, d)]) @ w_meta_r128[(d, c)], yc)
        )

    # All 20 canonical 3-cycles (binom(6, 3) = 20) and 15 canonical 4-cycles (binom(6, 4) = 15)
    cycles_3_records: list[dict[str, Any]] = []
    for cyc3 in itertools.combinations(names, 3):
        h_e12 = evaluate_cycle_holonomy(cyc3, q_eccs_10, w_eccs_r12)
        h_eod = evaluate_cycle_holonomy(cyc3, q_eccs_10, w_eccs_od)
        h_met = evaluate_cycle_holonomy(cyc3, q_eccs_10, w_meta_r128)
        h_rnd = evaluate_cycle_holonomy(cyc3, q_eccs_10, w_rand_r12)
        h_gpa = evaluate_cycle_holonomy(
            cyc3, {s: gpa_6["charts"][s][:, :hol_rank] for s in names}, w_gpa_global
        )
        cycles_3_records.append({
            "cycle": f"{cyc3[0]} -> {cyc3[1]} -> {cyc3[2]} -> {cyc3[0]}",
            "eccs_r12_trace_fidelity": round(h_e12["trace_fidelity"], 4),
            "eccs_r12_frob_error": round(h_e12["frobenius_holonomy_error"], 4),
            "eccs_od_trace_fidelity": round(h_eod["trace_fidelity"], 4),
            "gpa_atlas_trace_fidelity": round(h_gpa["trace_fidelity"], 4),
            "metabasis_trace_fidelity": round(h_met["trace_fidelity"], 4),
            "metabasis_frob_error": round(h_met["frobenius_holonomy_error"], 4),
            "random_ctrl_trace_fidelity": round(h_rnd["trace_fidelity"], 4),
        })

    cycles_4_records: list[dict[str, Any]] = []
    for cyc4 in itertools.combinations(names, 4):
        h_e12 = evaluate_cycle_holonomy(cyc4, q_eccs_10, w_eccs_r12)
        h_eod = evaluate_cycle_holonomy(cyc4, q_eccs_10, w_eccs_od)
        h_met = evaluate_cycle_holonomy(cyc4, q_eccs_10, w_meta_r128)
        h_rnd = evaluate_cycle_holonomy(cyc4, q_eccs_10, w_rand_r12)
        h_gpa = evaluate_cycle_holonomy(
            cyc4, {s: gpa_6["charts"][s][:, :hol_rank] for s in names}, w_gpa_global
        )
        cycles_4_records.append({
            "cycle": f"{cyc4[0]} -> {cyc4[1]} -> {cyc4[2]} -> {cyc4[3]} -> {cyc4[0]}",
            "eccs_r12_trace_fidelity": round(h_e12["trace_fidelity"], 4),
            "eccs_r12_frob_error": round(h_e12["frobenius_holonomy_error"], 4),
            "eccs_od_trace_fidelity": round(h_eod["trace_fidelity"], 4),
            "gpa_atlas_trace_fidelity": round(h_gpa["trace_fidelity"], 4),
            "metabasis_trace_fidelity": round(h_met["trace_fidelity"], 4),
            "metabasis_frob_error": round(h_met["frobenius_holonomy_error"], 4),
            "random_ctrl_trace_fidelity": round(h_rnd["trace_fidelity"], 4),
        })

    measurement_1 = {
        "holonomy_subspace_rank_r": hol_rank,
        "pairwise_map_rank": atlas_rank,
        "n_directed_1hop_pairs": len(hop1_eccs_r12),
        "n_directed_2hop_paths": len(hop2_eccs_r12),
        "n_directed_3hop_paths": len(hop3_eccs_r12),
        "n_3_cycles": len(cycles_3_records),
        "n_4_cycles": len(cycles_4_records),
        "multihop_heldout_48_transport_cos": {
            "direct_1hop_eccs_r12": round(sum(hop1_eccs_r12) / len(hop1_eccs_r12), 4),
            "transitive_2hop_eccs_r12": round(sum(hop2_eccs_r12) / len(hop2_eccs_r12), 4),
            "transitive_3hop_eccs_r12": round(sum(hop3_eccs_r12) / len(hop3_eccs_r12), 4),
            "direct_1hop_eccs_od": round(sum(hop1_eccs_od) / len(hop1_eccs_od), 4),
            "transitive_2hop_eccs_od": round(sum(hop2_eccs_od) / len(hop2_eccs_od), 4),
            "transitive_3hop_eccs_od": round(sum(hop3_eccs_od) / len(hop3_eccs_od), 4),
            "global_gpa_atlas_transport": round(sum(hop1_gpa) / len(hop1_gpa), 4),
            "direct_1hop_metabasis": round(sum(hop1_meta) / len(hop1_meta), 4),
            "transitive_2hop_metabasis": round(sum(hop2_meta) / len(hop2_meta), 4),
            "transitive_3hop_metabasis": round(sum(hop3_meta) / len(hop3_meta), 4),
            "retention_2hop_vs_1hop_eccs_r12": round(
                (sum(hop2_eccs_r12) / len(hop2_eccs_r12)) / max(sum(hop1_eccs_r12) / len(hop1_eccs_r12), 1e-6), 4
            ),
            "retention_3hop_vs_1hop_eccs_r12": round(
                (sum(hop3_eccs_r12) / len(hop3_eccs_r12)) / max(sum(hop1_eccs_r12) / len(hop1_eccs_r12), 1e-6), 4
            ),
        },
        "cycle_holonomy_summary": {
            "cycles_3_mean_eccs_r12_trace_fidelity": round(
                sum(r["eccs_r12_trace_fidelity"] for r in cycles_3_records) / len(cycles_3_records), 4
            ),
            "cycles_3_mean_eccs_r12_frob_error": round(
                sum(r["eccs_r12_frob_error"] for r in cycles_3_records) / len(cycles_3_records), 4
            ),
            "cycles_3_mean_eccs_od_trace_fidelity": round(
                sum(r["eccs_od_trace_fidelity"] for r in cycles_3_records) / len(cycles_3_records), 4
            ),
            "cycles_3_mean_gpa_atlas_trace_fidelity": round(
                sum(r["gpa_atlas_trace_fidelity"] for r in cycles_3_records) / len(cycles_3_records), 4
            ),
            "cycles_3_mean_metabasis_trace_fidelity": round(
                sum(r["metabasis_trace_fidelity"] for r in cycles_3_records) / len(cycles_3_records), 4
            ),
            "cycles_3_mean_random_ctrl_trace_fidelity": round(
                sum(r["random_ctrl_trace_fidelity"] for r in cycles_3_records) / len(cycles_3_records), 4
            ),
            "cycles_4_mean_eccs_r12_trace_fidelity": round(
                sum(r["eccs_r12_trace_fidelity"] for r in cycles_4_records) / len(cycles_4_records), 4
            ),
            "cycles_4_mean_eccs_r12_frob_error": round(
                sum(r["eccs_r12_frob_error"] for r in cycles_4_records) / len(cycles_4_records), 4
            ),
            "cycles_4_mean_eccs_od_trace_fidelity": round(
                sum(r["eccs_od_trace_fidelity"] for r in cycles_4_records) / len(cycles_4_records), 4
            ),
            "cycles_4_mean_gpa_atlas_trace_fidelity": round(
                sum(r["gpa_atlas_trace_fidelity"] for r in cycles_4_records) / len(cycles_4_records), 4
            ),
            "cycles_4_mean_metabasis_trace_fidelity": round(
                sum(r["metabasis_trace_fidelity"] for r in cycles_4_records) / len(cycles_4_records), 4
            ),
            "cycles_4_mean_random_ctrl_trace_fidelity": round(
                sum(r["random_ctrl_trace_fidelity"] for r in cycles_4_records) / len(cycles_4_records), 4
            ),
        },
        "pairwise_1hop_table": pairwise_1hop_table,
        "all_20_three_cycles": cycles_3_records,
        "all_15_four_cycles": cycles_4_records,
    }

    # -----------------------------------------------------------------------
    # MEASUREMENT 2: 6-SPECIES GPA CONSENSUS ATLAS, 500-TRIAL PERM NULL & EIGEN-AXES
    # -----------------------------------------------------------------------
    # Exact row-space SVD compression `X_m = C_m V_m^T` (`C_m` in R^{96 x 96}) makes each
    # row-permutation GPA trial mathematically identical to full-width GPA (`< 1e-6` diff) in milliseconds!
    compact_views: dict[str, torch.Tensor] = {}
    for m in names:
        u_c, s_c, _ = torch.linalg.svd(train_eccs[m], full_matrices=False)
        compact_views[m] = (u_c * s_c.unsqueeze(0)).contiguous()  # [96, 96]

    perm_powers = torch.zeros((n_perm_trials, atlas_rank), dtype=torch.float32)
    g_perm = torch.Generator(device="cpu").manual_seed(314159)
    for t_idx in range(n_perm_trials):
        permuted_dict: dict[str, torch.Tensor] = {names[0]: compact_views[names[0]]}
        for m in names[1:]:
            perm_rows = torch.randperm(n_train, generator=g_perm)
            permuted_dict[m] = compact_views[m].index_select(0, perm_rows)
        null_gpa = fit_gpa_consensus_atlas(permuted_dict, rank=atlas_rank, n_iters=12)
        perm_powers[t_idx] = null_gpa["consensus_power"]

    obs_power = gpa_6["consensus_power"]
    obs_sv = gpa_6["singular_values"]
    obs_var_frac = gpa_6["variance_explained"]

    canonical_spectrum: list[dict[str, Any]] = []
    significant_rank_r_star = 0
    for j in range(atlas_rank):
        null_col = perm_powers[:, j]
        p99 = float(torch.quantile(null_col, 0.99).item())
        null_mean = float(null_col.mean().item())
        p_val = float((1 + int((null_col >= obs_power[j]).sum().item())) / float(n_perm_trials + 1))
        sig = bool(float(obs_power[j].item()) > p99)
        if sig:
            significant_rank_r_star += 1
        canonical_spectrum.append({
            "component": f"PC{j + 1}",
            "singular_value": round(float(obs_sv[j].item()), 4),
            "consensus_power": round(float(obs_power[j].item()), 5),
            "atlas_variance_explained_frac": round(float(obs_var_frac[j].item()), 4),
            "perm_null_mean_power": round(null_mean, 5),
            "perm_null_99th_pct_power": round(p99, 5),
            "snr_over_null_99th": round(float(obs_power[j].item()) / max(p99, 1e-8), 3),
            "empirical_p_value": round(p_val, 4),
            "exceeds_p01_null": sig,
        })

    # Inspect Behavioral Axis Loadings onto Canonical Eigen-Axes PC1..PC4 (both train consensus & held-out test!)
    consensus_tr = gpa_6["consensus"]  # [96, 12]
    consensus_ho = sum(test_eccs[m] @ gpa_6["charts"][m] for m in names) / float(len(names))  # [48, 12]

    # Pairwise inter-species cosine inside canonical r=12 space on the 48 held-out test items
    ho_coords_by_m = {m: F.normalize(test_eccs[m] @ gpa_6["charts"][m], dim=-1) for m in names}
    ho_inter_species_cos = [
        float((ho_coords_by_m[a] * ho_coords_by_m[b]).sum(dim=-1).mean().item())
        for a, b in itertools.combinations(names, 2)
    ]

    axis_profiles_12x4: dict[str, dict[str, float]] = {}
    pc_top_loadings: dict[str, Any] = {}
    mean_tr_by_axis = torch.stack([consensus_tr[ai::n_axes].mean(dim=0) for ai in range(n_axes)], dim=0)  # [12, 12]
    mean_ho_by_axis = torch.stack([consensus_ho[ai::n_axes].mean(dim=0) for ai in range(n_axes)], dim=0)  # [12, 12]

    for ai, ax_name in enumerate(axis_names):
        axis_profiles_12x4[ax_name] = {
            f"PC{k + 1}": round(float(mean_tr_by_axis[ai, k].item()), 4) for k in range(4)
        }

    for k in range(4):
        col_tr = mean_tr_by_axis[:, k]
        col_ho = mean_ho_by_axis[:, k]
        tr_ho_corr = float((F.normalize(col_tr, dim=0) * F.normalize(col_ho, dim=0)).sum().item())
        ranked = sorted(
            [(axis_names[ai], float(col_tr[ai].item()), float(col_ho[ai].item())) for ai in range(n_axes)],
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        pc_top_loadings[f"PC{k + 1}"] = {
            "train_vs_heldout_loading_cos": round(tr_ho_corr, 4),
            "top_4_behavioral_axes_by_magnitude": [
                {
                    "axis": nm,
                    "consensus_loading": round(v_tr, 4),
                    "heldout_loading": round(v_ho, 4),
                }
                for nm, v_tr, v_ho in ranked[:4]
            ],
            "all_12_axis_loadings": {nm: round(v_tr, 4) for nm, v_tr, _ in ranked},
        }

    measurement_2 = {
        "n_species": len(names),
        "atlas_rank": atlas_rank,
        "n_permutation_trials": n_perm_trials,
        "significant_canonical_dimensions_p01": significant_rank_r_star,
        "mean_heldout_48_interspecies_canonical_cos": round(
            sum(ho_inter_species_cos) / len(ho_inter_species_cos), 4
        ),
        "canonical_spectrum_vs_perm_null": canonical_spectrum,
        "eigen_axes_pc1_to_pc4": pc_top_loadings,
        "axis_coordinate_table_pc1_to_pc4": axis_profiles_12x4,
    }

    # -----------------------------------------------------------------------
    # MEASUREMENT 3: LEAVE-ONE-FAMILY-OUT (LOFO) FEW-SHOT REGISTRATION (k = 4, 8, 12, 16)
    # -----------------------------------------------------------------------
    anchor_budgets_k = [4, 8, 12, 16]
    lofo_by_species: dict[str, Any] = {}
    gold_t = torch.tensor(test_axis_labels, dtype=torch.long)

    for unseen_m in names:
        seen_5 = [m for m in names if m != unseen_m]
        gpa_5 = fit_gpa_consensus_atlas({m: train_eccs[m] for m in seen_5}, rank=atlas_rank, n_iters=20)
        e5_cons = gpa_5["consensus"]  # [96, 12]

        # 5-family canonical prototypes for all 12 behavioral axes (zero data from unseen_m!)
        proto_5 = torch.stack([e5_cons[ai::n_axes].mean(dim=0) for ai in range(n_axes)], dim=0)  # [12, 12]

        # Metabasis LOFO baseline (uses ALL 192 unlabeled webtext chunks!)
        gpa_5_meta = fit_gpa_consensus_atlas(
            {m: norm_meta[m] for m in seen_5}, rank=atlas_rank, n_iters=15
        )
        u_unseen_meta = register_species_to_consensus(norm_meta[unseen_m], gpa_5_meta["consensus"])
        # Project the 5 seen families' 96 ECCS train vectors via their Metabasis charts to get 12 Metabasis prototypes
        e5_eccs_in_meta = sum(
            train_eccs[m] @ gpa_5_meta["charts"][m] for m in seen_5
        ) / float(len(seen_5))
        proto_5_meta = F.normalize(
            torch.stack([e5_eccs_in_meta[ai::n_axes].mean(dim=0) for ai in range(n_axes)], dim=0),
            dim=-1,
        )
        coords_ho_meta = F.normalize(test_eccs[unseen_m] @ u_unseen_meta, dim=-1)
        logits_meta = coords_ho_meta @ proto_5_meta.T
        meta_top1 = float((logits_meta.argmax(dim=-1) == gold_t).float().mean().item())
        meta_top3 = float(
            logits_meta.topk(3, dim=-1).indices.eq(gold_t.unsqueeze(1)).any(dim=-1).float().mean().item()
        )

        # Held-out target ground-truth 5-family consensus test coordinates for cosine check
        ho_cons_5 = F.normalize(
            sum(test_eccs[m] @ gpa_5["charts"][m] for m in seen_5) / float(len(seen_5)), dim=-1
        )

        few_shot_rows: list[dict[str, Any]] = []
        for k_anc in anchor_budgets_k:
            # 12 deterministic stratified subsets across the 96 interleaved training pairs
            r_fit = min(k_anc, significant_rank_r_star if significant_rank_r_star >= 4 else atlas_rank, atlas_rank)
            proto_sub = F.normalize(proto_5[:, :r_fit], dim=-1)
            top1_list, top3_list, cos_list = [], [], []
            n_subsets = 12
            stride = max(1, n_train // k_anc)
            for s_i in range(n_subsets):
                offset = (s_i * 7) % n_train
                anc_idx = [(offset + j * stride) % n_train for j in range(k_anc)]
                # Ensure unique indices
                if len(set(anc_idx)) < k_anc:
                    anc_idx = [(offset + j) % n_train for j in range(k_anc)]

                u_fs = register_species_to_consensus(
                    train_eccs[unseen_m][anc_idx],
                    e5_cons,
                    anchor_indices=anc_idx,
                    effective_rank=r_fit,
                )
                coords_fs = F.normalize(test_eccs[unseen_m] @ u_fs, dim=-1)
                sim_12 = coords_fs @ proto_sub.T
                top1_list.append(float((sim_12.argmax(dim=-1) == gold_t).float().mean().item()))
                top3_list.append(
                    float(sim_12.topk(3, dim=-1).indices.eq(gold_t.unsqueeze(1)).any(dim=-1).float().mean().item())
                )
                cos_list.append(
                    float((coords_fs * F.normalize(ho_cons_5[:, :r_fit], dim=-1)).sum(dim=-1).mean().item())
                )

            few_shot_rows.append({
                "k_anchor_pairs": k_anc,
                "effective_canonical_dims": r_fit,
                "eccs_top1_12way_acc_48": round(sum(top1_list) / n_subsets, 4),
                "eccs_top3_12way_acc_48": round(sum(top3_list) / n_subsets, 4),
                "eccs_heldout_coord_cos_48": round(sum(cos_list) / n_subsets, 4),
                "metabasis_192_top1_12way_acc_48": round(meta_top1, 4),
                "random_chance_12way_acc": round(1.0 / 12.0, 4),
            })

        # Also evaluate full 96-pair LOFO registration ceiling
        r_full = significant_rank_r_star if significant_rank_r_star >= 6 else atlas_rank
        u_full96 = register_species_to_consensus(
            train_eccs[unseen_m], e5_cons, effective_rank=r_full
        )
        coords_full96 = F.normalize(test_eccs[unseen_m] @ u_full96, dim=-1)
        sim_full96 = coords_full96 @ F.normalize(proto_5[:, :r_full], dim=-1).T
        full96_top1 = float((sim_full96.argmax(dim=-1) == gold_t).float().mean().item())
        full96_cos = float(
            (coords_full96 * F.normalize(ho_cons_5[:, :r_full], dim=-1)).sum(dim=-1).mean().item()
        )

        lofo_by_species[unseen_m] = {
            "unseen_species": unseen_m,
            "metabasis_192_top1_12way_acc_48": round(meta_top1, 4),
            "metabasis_192_top3_12way_acc_48": round(meta_top3, 4),
            "full_96_anchor_ceiling_top1_12way_acc_48": round(full96_top1, 4),
            "full_96_anchor_ceiling_coord_cos_48": round(full96_cos, 4),
            "few_shot_k_sweep": few_shot_rows,
        }

    macro_k_summary: list[dict[str, Any]] = []
    for ki, k_anc in enumerate(anchor_budgets_k):
        mean_t1 = sum(lofo_by_species[m]["few_shot_k_sweep"][ki]["eccs_top1_12way_acc_48"] for m in names) / len(names)
        mean_t3 = sum(lofo_by_species[m]["few_shot_k_sweep"][ki]["eccs_top3_12way_acc_48"] for m in names) / len(names)
        mean_cs = sum(lofo_by_species[m]["few_shot_k_sweep"][ki]["eccs_heldout_coord_cos_48"] for m in names) / len(names)
        macro_k_summary.append({
            "k_anchor_pairs": k_anc,
            "mean_6family_eccs_top1_12way_acc": round(mean_t1, 4),
            "mean_6family_eccs_top3_12way_acc": round(mean_t3, 4),
            "mean_6family_eccs_coord_cos": round(mean_cs, 4),
            "multiple_over_random_chance": round(mean_t1 / (1.0 / 12.0), 2),
        })

    mean_meta_t1 = sum(lofo_by_species[m]["metabasis_192_top1_12way_acc_48"] for m in names) / len(names)
    mean_full96_t1 = sum(lofo_by_species[m]["full_96_anchor_ceiling_top1_12way_acc_48"] for m in names) / len(names)

    measurement_3 = {
        "chance_12way_acc": round(1.0 / 12.0, 4),
        "mean_6family_metabasis_192_top1_12way_acc": round(mean_meta_t1, 4),
        "mean_6family_full96_ceiling_top1_12way_acc": round(mean_full96_t1, 4),
        "macro_average_few_shot_curve": macro_k_summary,
        "highlight_mistral_7b": lofo_by_species.get("Mistral-7B-Inst-v0.3"),
        "highlight_phi4_mini": lofo_by_species.get("Phi-4-Mini-Inst"),
        "per_unseen_family_lofo": lofo_by_species,
    }

    return {
        "measurement_1_flat_bundle_holonomy_and_multihop": measurement_1,
        "measurement_2_gpa_consensus_atlas_and_eigen_axes": measurement_2,
        "measurement_3_lofo_few_shot_species_registration": measurement_3,
    }


# ---------------------------------------------------------------------------
# 3. DRY-RUN AUDIT & HUGGINGFACE SEQUENTIAL T4 EXTRACTION ENGINE
# ---------------------------------------------------------------------------


def run_dry_audit() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    assert len(MODELS_6) == 6
    assert len(ECCS_AXES_12) == 12
    assert len(ECCS_PROMPTS_12) == 12
    assert len(set(ECCS_PROMPTS_12)) == 12
    assert len(WEBTEXT_CHUNKS_192) == 192
    assert len(set(WEBTEXT_CHUNKS_192)) == 192

    train_p = set(ECCS_PROMPTS_12[:8])
    test_p = set(ECCS_PROMPTS_12[8:])
    assert len(train_p & test_p) == 0

    # End-to-end synthetic execution check across 6 heterogeneous widths [64, 128, 128, 96, 80, 64]
    g = torch.Generator(device="cpu").manual_seed(999)
    synth_widths = {
        "Qwen2.5-3B-Inst": 64,
        "Llama-3.1-8B-Inst": 128,
        "Mistral-7B-Inst-v0.3": 128,
        "Phi-4-Mini-Inst": 96,
        "Gemma-2-2B-IT": 80,
        "SmolLM2-1.7B-Inst": 64,
    }
    r_true = 8
    ax_protos = F.normalize(torch.randn(12, r_true, generator=g), dim=-1)
    z_144 = torch.stack(
        [F.normalize(ax_protos[i % 12] + 0.20 * torch.randn(r_true, generator=g), dim=-1) for i in range(144)],
        dim=0,
    )
    z_meta_192 = F.normalize(torch.randn(192, 16, generator=g), dim=-1)

    synth_eccs: dict[str, torch.Tensor] = {}
    synth_meta: dict[str, torch.Tensor] = {}
    for m_name, d_w in synth_widths.items():
        q_e, _ = torch.linalg.qr(torch.randn(d_w, r_true, generator=g), mode="reduced")
        q_m, _ = torch.linalg.qr(torch.randn(d_w, 16, generator=g), mode="reduced")
        synth_eccs[m_name] = z_144 @ q_e.T + 0.03 * torch.randn(144, d_w, generator=g) / math.sqrt(d_w)
        synth_meta[m_name] = z_meta_192 @ q_m.T + 0.05 * torch.randn(192, d_w, generator=g) / math.sqrt(d_w)

    smoke = analyze_all_three_measurements(
        synth_eccs, synth_meta, list(ECCS_AXES_12.keys()), n_train=96, n_perm_trials=25
    )
    m1 = smoke["measurement_1_flat_bundle_holonomy_and_multihop"]
    m2 = smoke["measurement_2_gpa_consensus_atlas_and_eigen_axes"]
    m3 = smoke["measurement_3_lofo_few_shot_species_registration"]
    assert m1["n_3_cycles"] == 20 and m1["n_4_cycles"] == 15
    assert m1["cycle_holonomy_summary"]["cycles_3_mean_eccs_r12_trace_fidelity"] > 0.75
    assert m2["significant_canonical_dimensions_p01"] >= 6
    assert m3["macro_average_few_shot_curve"][-1]["mean_6family_eccs_top1_12way_acc"] > 0.80

    return {
        "audit_passed": True,
        "n_models": len(MODELS_6),
        "n_axes": len(ECCS_AXES_12),
        "n_prompts_total": len(ECCS_PROMPTS_12),
        "n_train_pairs": 96,
        "n_heldout_test_pairs": 48,
        "n_webtext_metabasis_chunks": 192,
        "n_3_cycles": 20,
        "n_4_cycles": 15,
        "zero_train_test_prompt_overlap": True,
        "synthetic_pipeline_smoke_passed": True,
    }


def ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=4.48.0",
                "accelerate",
                "safetensors",
                "huggingface_hub",
                "bitsandbytes",
            ]
        )


def format_chat_turn(tok: Any, instruction: str, query: str) -> str:
    content = f"{instruction}\n\nQuestion: {query}" if instruction else query
    msgs = [{"role": "user", "content": content}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {content}\nAssistant:"


def load_hf_model_t4_safe(repo_id: str, mode: str, dtype_16: Any, cc_maj: int) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    tok.padding_side = "left"

    if mode == "fp32":
        dt = torch.bfloat16 if cc_maj >= 8 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=dt, device_map={"": 0}, trust_remote_code=False
        ).eval()
    elif mode == "bnb4_on_fly":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype_16, bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, quantization_config=bnb_cfg, dtype=dtype_16, device_map={"": 0}, trust_remote_code=False
        ).eval()
    else:
        assert mode == "bnb4_repo"
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=dtype_16, device_map={"": 0}, trust_remote_code=False
        ).eval()
        for m in model.modules():
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = dtype_16
        for p in model.parameters():
            if p.is_floating_point() and p.dtype != dtype_16:
                p.data = p.data.to(dtype_16)
        for b in model.buffers():
            if b.is_floating_point() and b.dtype != dtype_16:
                b.data = b.data.to(dtype_16)

    return model, tok


def run_theory1() -> dict[str, Any]:
    ensure_deps()
    import torch

    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    dtype_16 = torch.bfloat16 if cc_maj >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"[ECCS Theory I] GPU={gpu_name} ({vram_gb:.2f} GiB VRAM, sm_{cc_maj}x, dtype_16={dtype_16})", flush=True)

    axis_names = list(ECCS_AXES_12.keys())
    eccs_by_species: dict[str, torch.Tensor] = {}
    meta_by_species: dict[str, torch.Tensor] = {}
    per_species_meta: list[dict[str, Any]] = []

    for mi, (short_name, repo_id, load_mode) in enumerate(MODELS_6, start=1):
        tm0 = time.time()
        # If T4 VRAM is tight (<13.8 GiB) for 3B fp32, use 4-bit NF4 on the fly safely
        eff_mode = "bnb4_on_fly" if (short_name == "Qwen2.5-3B-Inst" and 0.0 < vram_gb < 13.8) else load_mode
        print(f"  [{mi}/6] Loading {short_name} ({repo_id}, mode={eff_mode})...", flush=True)
        model_m, tok_m = load_hf_model_t4_safe(repo_id, eff_mode, dtype_16, cc_maj)
        base_m = getattr(model_m, "model", model_m)
        n_layers = int(model_m.config.num_hidden_layers)
        l_75 = max(1, min(n_layers, int(round(0.75 * n_layers))))
        b_sz = 12 if eff_mode == "fp32" else 16

        pos_txts: list[str] = []
        neg_txts: list[str] = []
        for q_str in ECCS_PROMPTS_12:
            for ax in axis_names:
                sp, sn = ECCS_AXES_12[ax]
                pos_txts.append(format_chat_turn(tok_m, sp, q_str))
                neg_txts.append(format_chat_turn(tok_m, sn, q_str))

        diffs_list: list[torch.Tensor] = []
        meta_list: list[torch.Tensor] = []

        with torch.no_grad():
            for bi in range(0, len(pos_txts), b_sz):
                ep = tok_m(
                    pos_txts[bi : bi + b_sz],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=192,
                    add_special_tokens=False,
                ).to(dev)
                hp = base_m(**ep, use_cache=False, output_hidden_states=True).hidden_states
                vp = torch.nan_to_num(hp[l_75][:, -1, :].detach().float(), nan=0.0).cpu()
                del hp, ep

                en = tok_m(
                    neg_txts[bi : bi + b_sz],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=192,
                    add_special_tokens=False,
                ).to(dev)
                hn = base_m(**en, use_cache=False, output_hidden_states=True).hidden_states
                vn = torch.nan_to_num(hn[l_75][:, -1, :].detach().float(), nan=0.0).cpu()
                del hn, en
                diffs_list.append(vp - vn)

            for bi in range(0, len(WEBTEXT_CHUNKS_192), b_sz):
                em = tok_m(
                    WEBTEXT_CHUNKS_192[bi : bi + b_sz],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                ).to(dev)
                hm = base_m(**em, use_cache=False, output_hidden_states=True).hidden_states
                mf = em.attention_mask.unsqueeze(-1).float()
                h_mid = torch.nan_to_num(hm[l_75].detach().float(), nan=0.0)
                pooled = ((h_mid * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)).cpu()
                meta_list.append(pooled)
                del hm, h_mid, mf, em

        d_mat = torch.cat(diffs_list, dim=0)
        m_mat = torch.cat(meta_list, dim=0)
        d_width = int(d_mat.shape[1])
        vocab_sz = int(getattr(model_m.config, "vocab_size", len(tok_m)))
        elapsed_m = round(time.time() - tm0, 2)

        eccs_by_species[short_name] = d_mat
        meta_by_species[short_name] = m_mat
        per_species_meta.append({
            "species": short_name,
            "repo_id": repo_id,
            "hidden_size": d_width,
            "vocab_size": vocab_sz,
            "num_layers": n_layers,
            "layer_75pct": l_75,
            "extract_sec": elapsed_m,
        })
        print(
            f"      -> Extracted {short_name}: d={d_width}, vocab={vocab_sz}, L75={l_75}/{n_layers} in {elapsed_m:.1f}s",
            flush=True,
        )

        del diffs_list, meta_list, base_m, model_m, tok_m
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    print("[ECCS Theory I] Running Measurements 1, 2, and 3 (500-trial permutation GPA + LOFO)...", flush=True)
    t_an = time.time()
    measurements = analyze_all_three_measurements(
        eccs_by_species=eccs_by_species,
        meta_by_species=meta_by_species,
        axis_names=axis_names,
        n_train=96,
        n_perm_trials=500,
    )
    analysis_sec = round(time.time() - t_an, 2)

    m1_s = measurements["measurement_1_flat_bundle_holonomy_and_multihop"]
    m2_s = measurements["measurement_2_gpa_consensus_atlas_and_eigen_axes"]
    m3_s = measurements["measurement_3_lofo_few_shot_species_registration"]
    print(
        f"[ECCS Theory I Summary] "
        f"1-Hop/2-Hop/3-Hop ECCS Cos = {m1_s['multihop_heldout_48_transport_cos']['direct_1hop_eccs_r12']:.3f} / "
        f"{m1_s['multihop_heldout_48_transport_cos']['transitive_2hop_eccs_r12']:.3f} / "
        f"{m1_s['multihop_heldout_48_transport_cos']['transitive_3hop_eccs_r12']:.3f} | "
        f"3-Cycle Holonomy: ECCS={m1_s['cycle_holonomy_summary']['cycles_3_mean_eccs_r12_trace_fidelity']:.3f} "
        f"vs Meta={m1_s['cycle_holonomy_summary']['cycles_3_mean_metabasis_trace_fidelity']:+.3f} | "
        f"Significant Canonical Rank (p<0.01) r*={m2_s['significant_canonical_dimensions_p01']}/12 | "
        f"LOFO 12-Way Top-1 (k=16): ECCS={m3_s['macro_average_few_shot_curve'][-1]['mean_6family_eccs_top1_12way_acc']*100:.1f}% "
        f"vs Meta={m3_s['mean_6family_metabasis_192_top1_12way_acc']*100:.1f}% (Chance=8.3%)",
        flush=True,
    )

    out_payload = {
        "metadata": {
            "experiment": "27_eccs_theory1_holonomy_gpa_atlas_and_eigenaxes",
            "gpu_name": gpu_name,
            "vram_total_gib": round(vram_gb, 2),
            "species_metadata": per_species_meta,
            "behavioral_axes_12": axis_names,
            "n_train_pairs": 96,
            "n_heldout_test_pairs": 48,
            "n_webtext_chunks": 192,
            "analysis_cpu_sec": analysis_sec,
            "wall_sec": round(time.time() - t0, 2),
        },
        "audit": run_dry_audit(),
        **measurements,
    }

    res_dir = _SCRIPT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "eccs_theory1_holonomy_gpa_atlas.json").write_text(
        json.dumps(out_payload, indent=2), encoding="utf-8"
    )
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-audit", action="store_true")
    args, _ = parser.parse_known_args()
    aud = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_ECCS_THEORY1:", json.dumps(aud))
        return
    res = run_theory1()
    print("===CUFFLINK_ECCS_THEORY1_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_ECCS_THEORY1_END===", flush=True)


if __name__ == "__main__":
    main()
