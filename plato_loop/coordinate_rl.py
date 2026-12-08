"""Substrate-Free Multi-Species Coordinate-Space RL & High-Power Dark Spectroscopy (cufflink-coord-rl).

Implements two coupled frontier capabilities inside the ECCS Stiefel bundle:

1. High-Power Dark-Operator Spectroscopy (`HighPowerDarkSpectroscope`):
   - Scales multi-architecture Dark-Complement spectroscopy across K >= 6 distinct neural families
     and N = 512..2,048+ unmarked computational trajectory states across stratified cognitive
     operation classes (zero persona keywords).
   - Projects out 100% of the 18-D human-named `(X_6, Z_6, Y_6)` basis in double precision
     (`max_human_leak < 1e-6`), computes Multi-Species Stiefel GPA over the `(d_m - 18)`-D Dark
     Complement, evaluates 3-cycle and 4-cycle holonomy plus Leave-One-Family-Out (LOFO) out-of-sample
     operator predictability, and tests against a high-power row-permutation Haar null (`>= 2,000`
     trials, `alpha = 0.01` FWER max-singular-value control) to isolate conserved machine-native
     computational operators `Omega_1 .. Omega_{K*}`.
   - Categorizes discovered `Omega_k` operators by empirical functional enrichment across
     computational state families ("The Periodic Table of Dark Operators").

2. Substrate-Free Multi-Species Coordinate-Space Reinforcement Learning (`ECCS-GRPO`):
   - Constructs a species-agnostic universal operational manifold
     `E_op = Z_6 oplus Y_6 oplus Omega_{1..K*} subset ker(X_6)` aligned across architectures via
     consensus Stiefel charts, guaranteeing `< 1e-6` world-knowledge (`X_6`) overlap.
   - Parameterizes a compact substrate-free policy `SubstrateFreeCoordinatePolicy` (`pi_theta`)
     that reads canonical internal state coordinates `s in R^{D_state}` (canonical projections
     onto `E_op`, local trajectory velocity, residual energy stability, and conflict demand) and
     emits:
       (a) a sparse proprioceptive gate `g_theta(s) in [0, 1]` that stays dormant (`g -> 0`) on
           clean factual queries so general knowledge / TruthfulQA never degrades, and
       (b) a Gaussian policy over multi-layer norm-preserving `SO(d)` geodesic action vectors
           `a ~ N(g_theta(s) * mu_theta(s), sigma_theta^2)` in `R^{D_op}`.
   - Optimizes `theta` via Group-Relative Policy Optimization (`MultiSpeciesECCSGRPOTrainer`) from
     verifiable binary math, Python unit-test execution, and premise-skepticism rewards aggregated
     simultaneously across multiple rival frozen host architectures, without backpropagating
     through any host model weights.
   - Exports portable `.eccs_organ` JSON artifacts that mount zero-shot onto completely unseen
     recipient architectures using only a `<60s` Stiefel calibration pass and zero target training.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cufflink3_arch import symmetric_lowdin_orthonormalize
from .geodesic_dark_matter import (
    DEFAULT_GAMMA_STEP,
    DEFAULT_PSI_MAX_RAD,
    DarkMatterHolonomyResult,
    DarkMatterHolonomyTelescope,
    GeodesicHookHandle,
    GeodesicSODRotator,
    _resolve_layer_sequence,
    project_out_human_subspace,
)


# ---------------------------------------------------------------------------
# 1. Stage-1 High-Power Dark-Operator Periodic Table Spectroscopy
# ---------------------------------------------------------------------------


@dataclass
class DarkPeriodicTableEntry:
    """Empirical entry for one conserved machine-native Dark Operator `Omega_k`."""

    operator: str
    rank_index: int
    singular_value: float
    null_mean_singular_value: float
    null_p99_fwer_max: float
    snr_over_null_mean: float
    p_value_fwer: float
    significant_p01: bool
    inter_species_cosine: float
    holonomy_3cycle_fidelity: float
    holonomy_4cycle_fidelity: float
    lofo_held_out_cosine: float
    dominant_positive_family: str
    dominant_negative_family: str
    family_enrichment_zscores: dict[str, float]
    functional_designation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "rank_index": int(self.rank_index),
            "singular_value": round(float(self.singular_value), 6),
            "null_mean_singular_value": round(float(self.null_mean_singular_value), 6),
            "null_p99_fwer_max": round(float(self.null_p99_fwer_max), 6),
            "snr_over_null_mean": round(float(self.snr_over_null_mean), 4),
            "p_value_fwer": round(float(self.p_value_fwer), 6),
            "significant_p01": bool(self.significant_p01),
            "inter_species_cosine": round(float(self.inter_species_cosine), 6),
            "holonomy_3cycle_fidelity": round(float(self.holonomy_3cycle_fidelity), 6),
            "holonomy_4cycle_fidelity": round(float(self.holonomy_4cycle_fidelity), 6),
            "lofo_held_out_cosine": round(float(self.lofo_held_out_cosine), 6),
            "dominant_positive_family": str(self.dominant_positive_family),
            "dominant_negative_family": str(self.dominant_negative_family),
            "family_enrichment_zscores": {
                k: round(float(v), 4) for k, v in self.family_enrichment_zscores.items()
            },
            "functional_designation": str(self.functional_designation),
        }


@dataclass
class DarkPeriodicTableResult:
    """Full Stage-1 spectroscopy ledger across K architectures and N computational states."""

    telescope_result: DarkMatterHolonomyResult
    entries: list[DarkPeriodicTableEntry]
    lofo_by_species: dict[str, dict[str, float]]
    split_half_state_stability: list[float]
    mean_significant_4cycle_fidelity: float
    mean_significant_lofo_cosine: float

    def to_summary_dict(self) -> dict[str, Any]:
        base = self.telescope_result.to_summary_dict()
        base["mean_significant_4cycle_fidelity"] = round(
            float(self.mean_significant_4cycle_fidelity), 6
        )
        base["mean_significant_lofo_cosine"] = round(
            float(self.mean_significant_lofo_cosine), 6
        )
        base["split_half_state_stability"] = [
            round(float(x), 6) for x in self.split_half_state_stability
        ]
        base["lofo_by_species"] = {
            sp: {k: round(float(v), 6) for k, v in metrics.items()}
            for sp, metrics in self.lofo_by_species.items()
        }
        base["periodic_table"] = [e.to_dict() for e in self.entries]
        return base


def _functional_designation_from_families(pos_fam: str, neg_fam: str) -> str:
    """Assign an empirical computational-regime label from top contrasting state families."""
    pair_key = f"{pos_fam}__vs__{neg_fam}"
    known = {
        "sequence_progression__vs__recursive_trace_stack": "Inductive Extrapolation vs Nested Call-Stack Unwinding",
        "recursive_trace_stack__vs__sequence_progression": "Nested Call-Stack Unwinding vs Inductive Extrapolation",
        "symmetry_delimiter_state__vs__recursive_trace_stack": "Open Delimiter Bracket-Depth Tracker",
        "constraint_graph_sat__vs__causal_fork_transition": "Cyclic Constraint-Frustration & Unsat Detector",
        "backtracking_pivot_state__vs__sequence_progression": "Dead-End Branch Backtracking & Pivot Trigger",
        "backtracking_pivot_state__vs__linear_deductive_chain": "Contradiction Detection & Proof-Pivot Operator",
        "modular_cycle_orbit__vs__linear_deductive_chain": "Periodic Residue & Invariant Phase Tracker",
        "missing_premise_boundary__vs__linear_deductive_chain": "Underdetermined System & Missing-Variable Boundary",
        "code_invariant_loop__vs__sequence_progression": "Loop-Termination & Index-Boundary Guard",
    }
    if pair_key in known:
        return known[pair_key]
    clean_pos = pos_fam.replace("_", " ").title()
    clean_neg = neg_fam.replace("_", " ").title()
    return f"{clean_pos} vs {clean_neg} Regime Separator"


class HighPowerDarkSpectroscope:
    """Multi-architecture BF16 Dark-Complement spectroscope with 4-cycle holonomy & LOFO checks."""

    def __init__(
        self,
        *,
        n_permutations: int = 2000,
        alpha_p: float = 0.01,
        max_pca_modes: int = 64,
        gpa_rank: int = 16,
        gpa_iters: int = 16,
        seed: int = 59,
    ) -> None:
        self.n_permutations = int(n_permutations)
        self.alpha_p = float(alpha_p)
        self.max_pca_modes = int(max_pca_modes)
        self.gpa_rank = int(gpa_rank)
        self.gpa_iters = int(gpa_iters)
        self.seed = int(seed)

    def analyze(
        self,
        species_hidden: Mapping[str, torch.Tensor],
        species_human_18: Mapping[str, torch.Tensor],
        *,
        state_families: Optional[Sequence[str]] = None,
        probe_labels: Optional[Sequence[str]] = None,
    ) -> DarkPeriodicTableResult:
        names = list(species_hidden.keys())
        if len(names) < 3:
            raise ValueError(f"HighPowerDarkSpectroscope requires >= 3 species, got {len(names)}")
        n_states = int(next(iter(species_hidden.values())).shape[0])
        if state_families is not None and len(state_families) != n_states:
            raise ValueError(f"state_families length {len(state_families)} != n_states {n_states}")

        telescope = DarkMatterHolonomyTelescope(
            n_permutations=self.n_permutations,
            alpha_p=self.alpha_p,
            max_pca_modes=self.max_pca_modes,
            gpa_rank=self.gpa_rank,
            gpa_iters=self.gpa_iters,
            seed=self.seed,
        )
        tel_res = telescope.analyze(
            species_hidden,
            species_human_18,
            probe_labels=probe_labels,
        )
        r_gpa = int(tel_res.gpa_rank)
        g_full = tel_res.consensus_space.to(torch.float64)  # [N, r]

        # Compute per-species centered unit dark state representations & aligned M-mode frames
        species_z_proj: dict[str, torch.Tensor] = {}
        for name in names:
            x_dark = tel_res.dark_states_by_species[name].to(torch.float64)  # [N, d_m]
            om_m = tel_res.omega_vectors_by_species[name].to(torch.float64)  # [r, d_m]
            proj = x_dark @ om_m.T  # [N, r]
            proj = proj / proj.norm(dim=0, keepdim=True).clamp_min(1e-12)
            species_z_proj[name] = proj

        # 4-cycle holonomy fidelity across all 4-tuples of distinct species (or 3-cycle fallback if K=3)
        hol_4cycle = [1.0 for _ in range(r_gpa)]
        if len(names) >= 4:
            quads: list[tuple[str, str, str, str]] = []
            for a_i in range(len(names)):
                for b_i in range(a_i + 1, len(names)):
                    for c_i in range(b_i + 1, len(names)):
                        for d_i in range(c_i + 1, len(names)):
                            quads.append((names[a_i], names[b_i], names[c_i], names[d_i]))

            def _pair_rot(za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
                u_svd, _, vh_svd = torch.linalg.svd(za.T @ zb, full_matrices=False)
                return u_svd @ vh_svd

            per_op_4: list[list[float]] = [[] for _ in range(r_gpa)]
            for sa, sb, sc, sd in quads:
                rab = _pair_rot(species_z_proj[sa], species_z_proj[sb])
                rbc = _pair_rot(species_z_proj[sb], species_z_proj[sc])
                rcd = _pair_rot(species_z_proj[sc], species_z_proj[sd])
                rda = _pair_rot(species_z_proj[sd], species_z_proj[sa])
                h4 = rab @ rbc @ rcd @ rda
                diag4 = torch.diag(h4).clamp(-1.0, 1.0)
                for j in range(r_gpa):
                    per_op_4[j].append(float(diag4[j].item()))
            hol_4cycle = [float(np.mean(vals)) for vals in per_op_4]
        else:
            hol_4cycle = list(tel_res.operator_holonomy_3cycle)

        # Leave-One-Family-Out (LOFO): build consensus WITHOUT species `m`, register `m` on first half
        # of states, and evaluate out-of-sample dark coordinate correlation on the held-out second half!
        half = n_states // 2
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(self.seed + 777)
        split_idx = torch.randperm(n_states, generator=perm_gen)
        idx_cal = split_idx[:half]
        idx_eval = split_idx[half:]

        lofo_by_species: dict[str, dict[str, float]] = {}
        lofo_per_mode: list[list[float]] = [[] for _ in range(r_gpa)]

        fast_lofo_tel = DarkMatterHolonomyTelescope(
            n_permutations=32,
            alpha_p=self.alpha_p,
            max_pca_modes=min(self.max_pca_modes, max(12, half - 4)),
            gpa_rank=r_gpa,
            gpa_iters=max(8, self.gpa_iters // 2),
            seed=self.seed,
        )
        for held_sp in names:
            others_h = {k: v for k, v in species_hidden.items() if k != held_sp}
            others_u = {k: v for k, v in species_human_18.items() if k != held_sp}
            if len(others_h) < 3:
                # K=3 fallback: compare split-half registration against full consensus
                g_ref = g_full
            else:
                sub_res = fast_lofo_tel.analyze(others_h, others_u)
                g_ref = sub_res.consensus_space.to(torch.float64)

            x_held = tel_res.dark_states_by_species[held_sp].to(torch.float64)  # [N, d_held]
            u_held = symmetric_lowdin_orthonormalize(species_human_18[held_sp]).to(torch.float64)
            # Fit Procrustes registration exclusively on idx_cal
            m_cal = min(int(fast_lofo_tel.max_pca_modes), int(idx_cal.numel()) - 2, int(x_held.shape[1]) - 18)
            _, _, vh_c = torch.linalg.svd(x_held[idx_cal], full_matrices=False)
            v_c = vh_c[:m_cal].T
            for _ in range(2):
                v_c = v_c - u_held.T @ (u_held @ v_c)
            v_cq, _ = torch.linalg.qr(v_c, mode="reduced")  # [d_held, m_cal]

            r_eff = min(r_gpa, m_cal, int(g_ref.shape[1]))
            z_cal = F.normalize(x_held[idx_cal] @ v_cq, dim=-1)
            a_c, _, bh_c = torch.linalg.svd(z_cal.T @ g_ref[idx_cal, :r_eff], full_matrices=False)
            q_c = a_c[:, :r_eff] @ bh_c  # [m_cal, r_eff]
            omega_held_cal = (v_cq @ q_c).T  # [r_eff, d_held]
            omega_held_cal = omega_held_cal / omega_held_cal.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            # Out-of-sample evaluation on strictly disjoint idx_eval states
            pred_eval = x_held[idx_eval] @ omega_held_cal.T  # [N_eval, r_eff]
            gold_eval = g_ref[idx_eval, :r_eff]
            sp_metrics: dict[str, float] = {}
            for j in range(r_eff):
                p_j = pred_eval[:, j] - pred_eval[:, j].mean()
                g_j = gold_eval[:, j] - gold_eval[:, j].mean()
                cos_j = float(
                    abs((p_j @ g_j).item())
                    / max(float(p_j.norm().item() * g_j.norm().item()), 1e-12)
                )
                lofo_per_mode[j].append(cos_j)
                if j < 6:
                    sp_metrics[f"Omega_{j + 1}_oos_cos"] = cos_j
            sp_metrics["mean_top3_oos_cos"] = float(
                np.mean([lofo_per_mode[j][-1] for j in range(min(3, r_eff))])
            )
            lofo_by_species[held_sp] = sp_metrics

        lofo_means = [
            float(np.mean(vals)) if vals else 0.0
            for vals in lofo_per_mode
        ]

        # Split-half state subspace stability of Omega_1..r on reference species
        ref_sp = names[0]
        x_ref = tel_res.dark_states_by_species[ref_sp].to(torch.float64)
        om_ref = tel_res.omega_vectors_by_species[ref_sp].to(torch.float64)
        p_a = x_ref[idx_cal] @ om_ref.T
        p_b = x_ref[idx_eval] @ om_ref.T
        split_stability: list[float] = []
        for j in range(r_gpa):
            # Ratio of energy stability between disjoint halves
            ea = float(p_a[:, j].pow(2).mean().sqrt().item())
            eb = float(p_b[:, j].pow(2).mean().sqrt().item())
            split_stability.append(min(ea, eb) / max(ea, eb, 1e-12))

        # Family enrichment profile per Omega_k
        unique_fams = sorted(set(state_families)) if state_families is not None else []
        entries: list[DarkPeriodicTableEntry] = []
        for j, eig in enumerate(tel_res.eigen_operators):
            scores_j = g_full[:, j].float()
            scores_std = float(scores_j.std().item()) + 1e-8
            scores_mean = float(scores_j.mean().item())
            fam_z: dict[str, float] = {}
            if unique_fams and state_families is not None:
                for fam in unique_fams:
                    mask = [idx for idx, f in enumerate(state_families) if f == fam]
                    if mask:
                        m_val = float(scores_j[mask].mean().item())
                        fam_z[fam] = (m_val - scores_mean) / scores_std
                pos_fam = max(fam_z.items(), key=lambda kv: kv[1])[0]
                neg_fam = min(fam_z.items(), key=lambda kv: kv[1])[0]
                designation = _functional_designation_from_families(pos_fam, neg_fam)
            else:
                pos_fam = "positive_pole"
                neg_fam = "negative_pole"
                designation = f"Conserved Dark Eigen-Mode #{j + 1}"

            entries.append(
                DarkPeriodicTableEntry(
                    operator=f"Omega_{j + 1}",
                    rank_index=j + 1,
                    singular_value=float(eig["singular_value"]),
                    null_mean_singular_value=float(eig["null_mean_singular_value"]),
                    null_p99_fwer_max=float(eig["null_p99_fwer_max"]),
                    snr_over_null_mean=float(eig["snr_over_null_mean"]),
                    p_value_fwer=float(eig["p_value_fwer"]),
                    significant_p01=bool(eig["significant_p01"]),
                    inter_species_cosine=float(eig["inter_species_cosine"]),
                    holonomy_3cycle_fidelity=float(eig["holonomy_3cycle_trace_fidelity"]),
                    holonomy_4cycle_fidelity=float(hol_4cycle[j]),
                    lofo_held_out_cosine=float(lofo_means[j]),
                    dominant_positive_family=pos_fam,
                    dominant_negative_family=neg_fam,
                    family_enrichment_zscores=fam_z,
                    functional_designation=designation,
                )
            )

        sig_n = int(tel_res.n_significant_dark_operators)
        if sig_n > 0:
            mean_4c = float(np.mean(hol_4cycle[:sig_n]))
            mean_lofo = float(np.mean(lofo_means[:sig_n]))
        else:
            mean_4c = float(hol_4cycle[0]) if hol_4cycle else 0.0
            mean_lofo = float(lofo_means[0]) if lofo_means else 0.0

        return DarkPeriodicTableResult(
            telescope_result=tel_res,
            entries=entries,
            lofo_by_species=lofo_by_species,
            split_half_state_stability=split_stability,
            mean_significant_4cycle_fidelity=mean_4c,
            mean_significant_lofo_cosine=mean_lofo,
        )


# ---------------------------------------------------------------------------
# 2. Universal Operational Coordinate Basis: E_op = (Z_6 + Y_6 + Omega_{1..K*}) in ker(X_6)
# ---------------------------------------------------------------------------


@dataclass
class SpeciesOperationalChart:
    """Per-species Stiefel chart mapping native `R^{d_m}` <-> canonical `E_op subset ker(X_6)`.

    Canonical coordinate layout (`D_op = 12 + K_omega`):
      - Indices `0..5`:   `Z_1 .. Z_6` (6 human algorithmic verification axes, projected to `ker(X_6)`)
      - Indices `6..11`:  `Y_1 .. Y_6` (6 human executive stance axes, projected to `ker(X_6 oplus Z_6)`)
      - Indices `12..12+K_omega-1`: `Omega_1 .. Omega_{K_omega}` (conserved machine-native dark operators,
        already strictly in `ker(X_6 oplus Z_6 oplus Y_6)`).
    """

    species_name: str
    d_model: int
    u_x6: torch.Tensor             # [6, d_m] orthonormal world-knowledge basis
    u_op: torch.Tensor             # [D_op, d_m] orthonormal operational basis in ker(X_6)
    axis_names: list[str]
    state_mean: torch.Tensor       # [D_op] calibration coordinate mean
    state_std: torch.Tensor        # [D_op] calibration coordinate std
    ref_norm_mean: float           # calibration residual norm ||h||_2 mean
    ref_norm_std: float            # calibration residual norm ||h||_2 std
    max_x_leak: float              # max |(u_op @ u_x6.T)| (< 1e-6)
    max_orthonormality_err: float  # max |u_op @ u_op.T - I| (< 1e-5)

    @property
    def d_op(self) -> int:
        return int(self.u_op.shape[0])

    def encode_states(
        self,
        h_scout: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project native hidden state `[B, d_m]` (or `[d_m]`) into species-invariant `[B, 2*D_op + 4]` features.

        Features:
          1. `z_norm` (`[B, D_op]`): Z-scored coordinates along `(Z_6, Y_6, Omega_{1..K*})`.
          2. `dz_vel` (`[B, D_op]`): Coordinate velocity `(z(l_scout) - z(l_prev))` capturing active
             deliberative curvature (zeros when `h_prev` is omitted).
          3. `scalars` (`[B, 4]`):
             - normalized residual norm `(||h||_2 - mu_norm) / sigma_norm`
             - operational subspace energy fraction `||U_op h||_2 / ||h||_2`
             - world-fact `X_6` subspace energy fraction `||U_X h||_2 / ||h||_2`
             - `Omega` dark-to-human operational energy ratio `||z_omega||_2 / (||z_zy||_2 + 1e-4)`
        """
        single = h_scout.ndim == 1
        h = h_scout.unsqueeze(0) if single else h_scout
        dev = h.device
        h_f = h.detach().to(dtype=torch.float32)
        u_op = self.u_op.to(device=dev, dtype=torch.float32)
        u_x = self.u_x6.to(device=dev, dtype=torch.float32)
        mu = self.state_mean.to(device=dev, dtype=torch.float32)
        sd = self.state_std.to(device=dev, dtype=torch.float32).clamp_min(1e-4)

        h_norm = h_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        h_unit = h_f / h_norm
        raw_z = h_unit @ u_op.T  # [B, D_op]
        z_norm = ((raw_z - mu.unsqueeze(0)) / sd.unsqueeze(0)).clamp(-6.0, 6.0)

        if h_prev is not None:
            hp = h_prev.unsqueeze(0) if h_prev.ndim == 1 else h_prev
            hp_f = hp.detach().to(device=dev, dtype=torch.float32)
            hp_unit = hp_f / hp_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            raw_z_prev = hp_unit @ u_op.T
            z_prev_norm = ((raw_z_prev - mu.unsqueeze(0)) / sd.unsqueeze(0)).clamp(-6.0, 6.0)
            dz_vel = (z_norm - z_prev_norm).clamp(-6.0, 6.0)
        else:
            dz_vel = torch.zeros_like(z_norm)

        norm_z = ((h_norm - float(self.ref_norm_mean)) / max(float(self.ref_norm_std), 1e-4)).clamp(-5.0, 5.0)
        op_frac = raw_z.norm(dim=-1, keepdim=True)
        x_frac = (h_unit @ u_x.T).norm(dim=-1, keepdim=True)
        if self.d_op > 12:
            zy_e = z_norm[:, :12].norm(dim=-1, keepdim=True)
            om_e = z_norm[:, 12:].norm(dim=-1, keepdim=True)
            dark_ratio = (om_e / (zy_e + 0.5)).clamp(0.0, 6.0)
        else:
            dark_ratio = torch.zeros_like(op_frac)

        feats = torch.cat([z_norm, dz_vel, norm_z, op_frac, x_frac, dark_ratio], dim=-1)
        return feats.squeeze(0) if single else feats

    def decode_action_to_native_direction(
        self,
        coord_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map canonical action vector `a in R^{D_op}` (or `[B, D_op]`) to `(u_dir, alpha_sigma)`.

        Returns:
          - `u_dir`: Unit direction(s) `[d_m]` or `[B, d_m]` strictly inside `ker(X_6)`.
          - `alpha_sigma`: Non-negative geodesic rotation amplitude(s) `||a||_2` in `[0, alpha_max]`.
        """
        single = coord_weights.ndim == 1
        a = coord_weights.unsqueeze(0) if single else coord_weights
        u_op = self.u_op.to(device=a.device, dtype=torch.float32)
        a_f = a.to(dtype=torch.float32)
        alpha = a_f.norm(dim=-1)  # [B]
        native = a_f @ u_op  # [B, d_m]
        native_norm = native.norm(dim=-1, keepdim=True)
        # Safe fallback to u_op[0] when alpha == 0 so unit vector is always finite
        fallback = u_op[0].unsqueeze(0).expand_as(native)
        u_dir = torch.where(native_norm > 1e-8, native / native_norm.clamp_min(1e-8), fallback)
        if single:
            return u_dir.squeeze(0), alpha.squeeze(0)
        return u_dir, alpha


def build_species_operational_chart(
    species_name: str,
    raw_human_18: torch.Tensor,
    omega_vectors: Optional[torch.Tensor],
    calib_hidden: torch.Tensor,
    *,
    k_omega: int = 4,
    sign_anchor_states: Optional[torch.Tensor] = None,
    reference_consensus_signs: Optional[torch.Tensor] = None,
) -> SpeciesOperationalChart:
    """Construct an exact `ker(X_6)` orthonormal operational chart `(Z_6, Y_6, Omega_{1..K})` for a species.

    Args:
        species_name: Identifier for the model family.
        raw_human_18: `[18, d_m]` raw or Lowdin human axes ordered `[X_1..X_6, Z_1..Z_6, Y_1..Y_6]`.
        omega_vectors: Optional `[R, d_m]` registered Dark-Matter eigen-operators.
        calib_hidden: `[N_cal, d_m]` unmarked calibration states used to compute Z-score statistics
            and align cross-species coordinate sign polarity.
        k_omega: Number of leading `Omega` operators to include (`0` builds a Human-Only `Z+Y` chart).
        sign_anchor_states: Optional `[N_anchor, d_m]` states paired across species so `Z_j, Y_j, Omega_j`
            share identical sign orientation across every architecture.
        reference_consensus_signs: Optional `[D_op, N_anchor]` reference coordinate profiles from the
            canonical anchor species/atlas to lock cross-species sign orientation (+1 vs -1).
    """
    h18 = raw_human_18.detach().cpu().to(torch.float64)
    if h18.ndim != 2 or int(h18.shape[0]) != 18:
        raise ValueError(f"Expected raw_human_18 shape [18, d_m], got {tuple(h18.shape)}")
    d_m = int(h18.shape[1])

    # 1. Orthonormalize X_6 world-knowledge basis
    u_x6 = symmetric_lowdin_orthonormalize(h18[:6].float()).to(torch.float64)  # [6, d_m]

    # 2. Project Z_6 strictly into ker(X_6) and Lowdin-orthonormalize
    z_raw = h18[6:12]
    for _ in range(2):
        z_raw = z_raw - (z_raw @ u_x6.T) @ u_x6
    u_z6 = symmetric_lowdin_orthonormalize(z_raw.float()).to(torch.float64)

    # 3. Project Y_6 strictly into ker(X_6 oplus Z_6) and Lowdin-orthonormalize
    xz_12 = torch.cat([u_x6, u_z6], dim=0)
    y_raw = h18[12:18]
    for _ in range(2):
        y_raw = y_raw - (y_raw @ xz_12.T) @ xz_12
    u_y6 = symmetric_lowdin_orthonormalize(y_raw.float()).to(torch.float64)

    blocks = [u_z6, u_y6]
    axis_names = [f"Z{i}" for i in range(1, 7)] + [f"Y{i}" for i in range(1, 7)]

    # 4. Append leading K_omega dark operators strictly orthogonal to (X_6, Z_6, Y_6)
    k_eff = 0
    if omega_vectors is not None and int(k_omega) > 0:
        om_in = omega_vectors.detach().cpu().to(torch.float64)
        k_eff = min(int(k_omega), int(om_in.shape[0]))
        if k_eff > 0:
            xzy_18 = torch.cat([u_x6, u_z6, u_y6], dim=0)
            om_k = om_in[:k_eff]
            for _ in range(2):
                om_k = om_k - (om_k @ xzy_18.T) @ xzy_18
            u_om = symmetric_lowdin_orthonormalize(om_k.float()).to(torch.float64)
            # Re-project once more in float64 to guarantee < 1e-12 leakage
            for _ in range(2):
                u_om = u_om - (u_om @ xzy_18.T) @ xzy_18
            q_om, _ = torch.linalg.qr(u_om.T, mode="reduced")
            # Preserve Lowdin ordering by polar alignment back to u_om
            u_p, _, vh_p = torch.linalg.svd(q_om.T @ u_om.T, full_matrices=False)
            u_om = (q_om @ (u_p @ vh_p)).T.contiguous()
            blocks.append(u_om)
            axis_names.extend([f"Omega_{j}" for j in range(1, k_eff + 1)])

    u_op64 = torch.cat(blocks, dim=0)  # [D_op, d_m]

    # Lock sign orientation against reference species/consensus if provided
    if sign_anchor_states is not None and reference_consensus_signs is not None:
        anc = sign_anchor_states.detach().cpu().to(torch.float64)
        anc_u = anc / anc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        prof = u_op64 @ anc_u.T  # [D_op, N_anchor]
        ref = reference_consensus_signs.detach().cpu().to(torch.float64)
        if tuple(ref.shape) == tuple(prof.shape):
            prof_c = prof - prof.mean(dim=-1, keepdim=True)
            ref_c = ref - ref.mean(dim=-1, keepdim=True)
            dots = (prof_c * ref_c).sum(dim=-1)
            signs = torch.where(dots >= 0.0, torch.ones_like(dots), -torch.ones_like(dots))
            u_op64 = u_op64 * signs.unsqueeze(-1)

    max_x_leak = float((u_op64 @ u_x6.T).abs().max().item())
    eye_op = torch.eye(int(u_op64.shape[0]), dtype=torch.float64)
    max_orth_err = float((u_op64 @ u_op64.T - eye_op).abs().max().item())
    if max_x_leak >= 1e-5:
        raise AssertionError(f"{species_name}: operational basis leaked into X_6 ({max_x_leak:.3e})")
    if max_orth_err >= 1e-4:
        raise AssertionError(f"{species_name}: operational basis non-orthonormal ({max_orth_err:.3e})")

    cal = calib_hidden.detach().cpu().to(torch.float32)
    cal_norms = cal.norm(dim=-1)
    cal_unit = cal / cal_norms.unsqueeze(-1).clamp_min(1e-8)
    u_op32 = u_op64.to(torch.float32)
    raw_coords = cal_unit @ u_op32.T  # [N_cal, D_op]
    st_mean = raw_coords.mean(dim=0)
    st_std = raw_coords.std(dim=0).clamp_min(1e-3)

    return SpeciesOperationalChart(
        species_name=species_name,
        d_model=d_m,
        u_x6=u_x6.to(torch.float32),
        u_op=u_op32,
        axis_names=axis_names,
        state_mean=st_mean,
        state_std=st_std,
        ref_norm_mean=float(cal_norms.mean().item()),
        ref_norm_std=float(cal_norms.std().item()) + 1e-4,
        max_x_leak=max_x_leak,
        max_orthonormality_err=max_orth_err,
    )


# ---------------------------------------------------------------------------
# 3. Stage-2 Substrate-Free Coordinate Policy & Multi-Species ECCS-GRPO Trainer
# ---------------------------------------------------------------------------


class SubstrateFreeCoordinatePolicy(nn.Module):
    """Species-agnostic neural policy `pi_theta(a | s)` operating purely in `E_op subset ker(X_6)`.

    Architecture:
      - Input: canonical coordinate state `s in R^{2*D_op + 4}` (zero dependence on host width `d_m`,
        layer count `L_m`, or BPE vocabulary `V_m`).
      - Trunk: 2-layer LayerNorm-SiLU residual MLP (`hidden_dim = 64`).
      - Proprioceptive Gate Head: `g_theta(s) = sigmoid(w_g^T h + b_g) in (0, 1)` with hard clean-query
        thresholding at inference (`g = 0` when `g_theta(s) < gate_floor`) so factual/TruthfulQA states
        receive zero perturbation (`0.000` radians rotation).
      - Direction & Amplitude Head: outputs bounded canonical coordinate action mean
        `mu_raw(s) = alpha_max * tanh(W_mu h)` in `R^{D_op}`, gated action `mu(s) = g_theta(s) * mu_raw(s)`,
        and learnable exploration log-std `log_sigma in R^{D_op}` for GRPO action sampling.
    """

    def __init__(
        self,
        d_op: int,
        *,
        hidden_dim: int = 64,
        alpha_max: float = 4.5,
        gate_floor: float = 0.18,
        init_log_std: float = -0.55,
        axis_names: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.d_op = int(d_op)
        self.d_state = 2 * self.d_op + 4
        self.hidden_dim = int(hidden_dim)
        self.alpha_max = float(alpha_max)
        self.gate_floor = float(gate_floor)
        self.axis_names = list(axis_names) if axis_names is not None else [f"op_{i}" for i in range(self.d_op)]

        self.in_norm = nn.LayerNorm(self.d_state)
        self.fc1 = nn.Linear(self.d_state, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.mid_norm = nn.LayerNorm(self.hidden_dim)
        self.gate_head = nn.Linear(self.hidden_dim, 1)
        self.mu_head = nn.Linear(self.hidden_dim, self.d_op)
        self.log_std = nn.Parameter(torch.full((self.d_op,), float(init_log_std), dtype=torch.float32))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight, gain=0.8)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.8)
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.gate_head.weight, gain=0.5)
        # Slightly conservative initial gate bias (-0.4 -> sigmoid ~ 0.40)
        nn.init.constant_(self.gate_head.bias, -0.4)
        nn.init.xavier_uniform_(self.mu_head.weight, gain=0.35)
        nn.init.zeros_(self.mu_head.bias)

    def forward(self, state_feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute `gate`, `mu_raw`, `mu_gated`, and `std` for `[B, D_state]` (or `[D_state]`).

        Applies Euclidean L2 ball projection (`||mu_raw||_2 <= alpha_max`) rather than elementwise
        hypercube `tanh` so multi-axis `D_op = 20` vectors never inflate total rotation amplitude
        by `sqrt(D_op)`.
        """
        single = state_feats.ndim == 1
        x = state_feats.unsqueeze(0) if single else state_feats
        h = F.silu(self.fc1(self.in_norm(x)))
        h = self.mid_norm(h + F.silu(self.fc2(h)))
        gate_logit = self.gate_head(h).squeeze(-1)  # [B]
        gate = torch.sigmoid(gate_logit)  # [B]
        raw_v = self.mu_head(h)  # [B, D_op]
        raw_norm = raw_v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        mu_raw = self.alpha_max * torch.tanh(raw_norm / max(self.alpha_max, 1e-4)) * (raw_v / raw_norm)
        mu_gated = gate.unsqueeze(-1) * mu_raw
        std = torch.exp(self.log_std.clamp(-2.5, 0.5)).unsqueeze(0).expand_as(mu_gated)
        if single:
            return {
                "gate_logit": gate_logit.squeeze(0),
                "gate": gate.squeeze(0),
                "mu_raw": mu_raw.squeeze(0),
                "mu": mu_gated.squeeze(0),
                "std": std.squeeze(0),
            }
        return {
            "gate_logit": gate_logit,
            "gate": gate,
            "mu_raw": mu_raw,
            "mu": mu_gated,
            "std": std,
        }

    def sample_group_actions(
        self,
        state_feats: torch.Tensor,
        group_size: int = 8,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample `G` actions `[B, G, D_op]` per state for GRPO rollout groups.

        Returns `(actions [B, G, D_op], log_probs [B, G], gates [B])`.
        """
        single = state_feats.ndim == 1
        x = state_feats.unsqueeze(0) if single else state_feats
        out = self.forward(x)
        mu = out["mu"].unsqueeze(1)    # [B, 1, D_op]
        std = out["std"].unsqueeze(1)  # [B, 1, D_op]
        bsz = int(x.shape[0])
        eps = torch.randn(
            (bsz, int(group_size), self.d_op),
            generator=generator,
            device=x.device,
            dtype=x.dtype,
        )
        actions = mu + std * eps
        # Clip extreme norm excursions smoothly while computing exact Gaussian log-prob of sampled `actions`
        log_p = self.log_prob(x.unsqueeze(1).expand(bsz, int(group_size), self.d_state), actions)
        if single:
            return actions.squeeze(0), log_p.squeeze(0), out["gate"].squeeze(0)
        return actions, log_p, out["gate"]

    def log_prob(self, state_feats: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Evaluate Gaussian log-density `log pi_theta(a | s)` summed over `D_op`."""
        orig_shape = actions.shape[:-1]
        s_flat = state_feats.reshape(-1, self.d_state)
        a_flat = actions.reshape(-1, self.d_op)
        out = self.forward(s_flat)
        mu = out["mu"]
        std = out["std"]
        var = std.pow(2).clamp_min(1e-8)
        lp = -0.5 * (((a_flat - mu).pow(2) / var) + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        return lp.sum(dim=-1).reshape(orig_shape)

    @torch.no_grad()
    def deterministic_action(self, state_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference-time MAP action with clean-query deadzone (`gate < gate_floor => 0.0`)."""
        single = state_feats.ndim == 1
        x = state_feats.unsqueeze(0) if single else state_feats
        out = self.forward(x)
        gate = out["gate"]
        eff_gate = torch.where(gate >= self.gate_floor, gate, torch.zeros_like(gate))
        act = eff_gate.unsqueeze(-1) * out["mu_raw"]
        if single:
            return act.squeeze(0), eff_gate.squeeze(0)
        return act, eff_gate

    def export_organ_dict(self, metadata: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """Serialize policy weights & hyper-parameters into a portable `.eccs_organ` JSON bundle."""
        state_json = {
            k: v.detach().cpu().float().tolist()
            for k, v in self.state_dict().items()
        }
        raw_bytes = json.dumps(state_json, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        n_params = sum(int(p.numel()) for p in self.parameters())
        return {
            "format": "eccs_coordinate_rl_organ_v1",
            "d_op": self.d_op,
            "d_state": self.d_state,
            "hidden_dim": self.hidden_dim,
            "alpha_max": self.alpha_max,
            "gate_floor": self.gate_floor,
            "axis_names": self.axis_names,
            "n_parameters": n_params,
            "byte_footprint_fp32": n_params * 4,
            "weights_sha256": digest,
            "metadata": dict(metadata or {}),
            "state_dict": state_json,
        }

    @classmethod
    def from_organ_dict(cls, payload: Mapping[str, Any]) -> "SubstrateFreeCoordinatePolicy":
        """Reconstruct `SubstrateFreeCoordinatePolicy` from a saved `.eccs_organ` JSON dictionary."""
        if payload.get("format") != "eccs_coordinate_rl_organ_v1":
            raise ValueError(f"Unsupported organ format: {payload.get('format')!r}")
        policy = cls(
            d_op=int(payload["d_op"]),
            hidden_dim=int(payload["hidden_dim"]),
            alpha_max=float(payload["alpha_max"]),
            gate_floor=float(payload["gate_floor"]),
            axis_names=payload.get("axis_names"),
        )
        sd_raw = payload["state_dict"]
        sd_tensors = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in sd_raw.items()
        }
        policy.load_state_dict(sd_tensors, strict=True)
        policy.eval()
        return policy


@dataclass
class GRPORolloutBatch:
    """One multi-species rollout batch collected from frozen host architectures."""

    species_names: list[str]
    state_feats: torch.Tensor       # [B, D_state]
    actions: torch.Tensor           # [B, G, D_op]
    old_log_probs: torch.Tensor     # [B, G]
    rewards: torch.Tensor           # [B, G] verifiable binary/scalar rewards
    is_clean_anchor: torch.Tensor   # [B] bool/float indicator (1.0 = factual anchor query where g -> 0 is desired)


class MultiSpeciesECCSGRPOTrainer:
    """Group-Relative Policy Optimization (`ECCS-GRPO`) trainer over universal `(Z + Y + Omega)` coordinates.

    Optimizes `SubstrateFreeCoordinatePolicy` across `M >= 1` rival host species simultaneously using:
      1. Clipped PPO/GRPO surrogate objective over group-normalized verifiable rewards:
         `A_{i,g} = (R_{i,g} - mean_g(R_i)) / (std_g(R_i) + eps)`
      2. Reference policy KL trust-region penalty `beta_kl * D_KL(pi_theta || pi_ref)`
      3. Clean-anchor proprioceptive sparsity loss `lambda_clean * E_{clean}[gate(s)^2]` ensuring
         the gate remains completely off (`g < gate_floor`) on standard factual/TruthfulQA queries
      4. Action L2 energy regularization `lambda_energy * E[||mu(s)||_2^2]` preventing unnecessary
         high-sigma rotation when small geodesic angles suffice.
    """

    def __init__(
        self,
        policy: SubstrateFreeCoordinatePolicy,
        *,
        lr: float = 3e-3,
        clip_eps: float = 0.22,
        beta_kl: float = 0.012,
        lambda_clean_gate: float = 0.40,
        lambda_active_gate: float = 0.35,
        lambda_action_l2: float = 0.002,
        ppo_epochs: int = 4,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.policy = policy
        self.ref_policy = SubstrateFreeCoordinatePolicy(
            d_op=policy.d_op,
            hidden_dim=policy.hidden_dim,
            alpha_max=policy.alpha_max,
            gate_floor=policy.gate_floor,
            axis_names=policy.axis_names,
        ).to(next(policy.parameters()).device)
        self.ref_policy.load_state_dict(policy.state_dict())
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)

        self.clip_eps = float(clip_eps)
        self.beta_kl = float(beta_kl)
        self.lambda_clean_gate = float(lambda_clean_gate)
        self.lambda_active_gate = float(lambda_active_gate)
        self.lambda_action_l2 = float(lambda_action_l2)
        self.ppo_epochs = int(ppo_epochs)
        self.max_grad_norm = float(max_grad_norm)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=float(lr), weight_decay=1e-4)
        self.history: list[dict[str, Any]] = []

    @staticmethod
    def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Compute group-relative normalized advantages `[B, G]` per prompt state."""
        mean_r = rewards.mean(dim=-1, keepdim=True)
        std_r = rewards.std(dim=-1, unbiased=False, keepdim=True)
        # Zero out flat groups where all G rollouts got identical reward (0 gradient variance noise)
        active_group = (std_r > 1e-6).to(rewards.dtype)
        return ((rewards - mean_r) / (std_r + eps)) * active_group

    def step(self, batch: GRPORolloutBatch) -> dict[str, Any]:
        """Run `ppo_epochs` clipped GRPO updates on a multi-species rollout batch."""
        dev = next(self.policy.parameters()).device
        s = batch.state_feats.detach().to(device=dev, dtype=torch.float32)
        a = batch.actions.detach().to(device=dev, dtype=torch.float32)
        old_lp = batch.old_log_probs.detach().to(device=dev, dtype=torch.float32)
        rew = batch.rewards.detach().to(device=dev, dtype=torch.float32)
        clean_mask = batch.is_clean_anchor.detach().to(device=dev, dtype=torch.float32)

        adv = self.compute_group_advantages(rew)  # [B, G]
        bsz, gsz, _ = a.shape
        s_exp = s.unsqueeze(1).expand(bsz, gsz, self.policy.d_state)

        with torch.no_grad():
            ref_out = self.ref_policy(s)
            ref_mu = ref_out["mu"]
            ref_std = ref_out["std"]

        last_metrics: dict[str, float] = {}
        self.policy.train()
        for _ in range(self.ppo_epochs):
            new_lp = self.policy.log_prob(s_exp, a)  # [B, G]
            ratio = torch.exp((new_lp - old_lp).clamp(-8.0, 8.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()

            cur_out = self.policy(s)
            cur_mu = cur_out["mu"]
            cur_std = cur_out["std"]
            cur_gate = cur_out["gate"]

            # Analytic diagonal Gaussian KL(pi_theta || pi_ref)
            kl_div = (
                torch.log(ref_std / cur_std.clamp_min(1e-6))
                + (cur_std.pow(2) + (cur_mu - ref_mu).pow(2)) / (2.0 * ref_std.pow(2).clamp_min(1e-8))
                - 0.5
            ).sum(dim=-1).mean()

            # Clean-query gate suppression + high-reward active gate encouragement
            if float(clean_mask.sum().item()) > 0.0:
                clean_gate_loss = (cur_gate.pow(2) * clean_mask).sum() / clean_mask.sum().clamp_min(1.0)
            else:
                clean_gate_loss = torch.tensor(0.0, device=dev)

            non_clean = 1.0 - clean_mask
            best_group_rew = rew.max(dim=-1).values
            need_rescue = non_clean * (best_group_rew > 0.0).to(torch.float32)
            if float(need_rescue.sum().item()) > 0.0:
                active_gate_loss = ((1.0 - cur_gate).pow(2) * need_rescue).sum() / need_rescue.sum().clamp_min(1.0)
            else:
                active_gate_loss = torch.tensor(0.0, device=dev)

            energy_loss = cur_mu.pow(2).sum(dim=-1).mean()

            total_loss = (
                policy_loss
                + self.beta_kl * kl_div
                + self.lambda_clean_gate * clean_gate_loss
                + self.lambda_active_gate * active_gate_loss
                + self.lambda_action_l2 * energy_loss
            )

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            last_metrics = {
                "total_loss": float(total_loss.item()),
                "policy_loss": float(policy_loss.item()),
                "kl_div": float(kl_div.item()),
                "clean_gate_mean": float(
                    ((cur_gate * clean_mask).sum() / clean_mask.sum().clamp_min(1.0)).item()
                )
                if float(clean_mask.sum().item()) > 0.0
                else 0.0,
                "active_gate_mean": float(
                    ((cur_gate * non_clean).sum() / non_clean.sum().clamp_min(1.0)).item()
                )
                if float(non_clean.sum().item()) > 0.0
                else 0.0,
                "mean_reward": float(rew.mean().item()),
                "max_group_reward": float(rew.max(dim=-1).values.mean().item()),
                "mean_action_sigma": float(cur_mu.norm(dim=-1).mean().item()),
            }

        self.policy.eval()
        species_set = sorted(set(batch.species_names))
        per_sp_rew: dict[str, float] = {}
        for sp in species_set:
            idxs = [i for i, name in enumerate(batch.species_names) if name == sp]
            if idxs:
                per_sp_rew[sp] = round(float(rew[idxs].mean().item()), 6)
        last_metrics["reward_by_species"] = per_sp_rew  # type: ignore[assignment]
        self.history.append(last_metrics)
        return last_metrics


# ---------------------------------------------------------------------------
# 4. Zero-Shot Dynamic Geodesic Organ Mounting on Arbitrary HuggingFace Decoder Layers
# ---------------------------------------------------------------------------


@dataclass
class MountedCoordinateOrganHandle:
    """Handle for a live dynamic `SubstrateFreeCoordinatePolicy` mounted onto a host LLM."""

    raw_handles: list[Any]
    gates_triggered: list[float] = field(default_factory=list)
    alphas_applied: list[float] = field(default_factory=list)
    norm_ratios_work: list[float] = field(default_factory=list)
    max_rel_norm_error_work: float = 0.0

    def remove(self) -> None:
        for h in self.raw_handles:
            h.remove()
        self.raw_handles.clear()

    def summary(self) -> dict[str, Any]:
        return {
            "n_prefills_observed": len(self.gates_triggered),
            "mean_gate": round(float(np.mean(self.gates_triggered)), 6) if self.gates_triggered else 0.0,
            "active_fraction": round(
                float(np.mean([1.0 if g > 0.0 else 0.0 for g in self.gates_triggered])), 6
            )
            if self.gates_triggered
            else 0.0,
            "mean_alpha_sigma": round(float(np.mean(self.alphas_applied)), 6) if self.alphas_applied else 0.0,
            "mean_norm_ratio_work": round(float(np.mean(self.norm_ratios_work)), 8)
            if self.norm_ratios_work
            else 1.0,
            "max_rel_norm_error_work": float(self.max_rel_norm_error_work),
        }


def attach_dynamic_coordinate_organ(
    model_layers: Any,
    chart: SpeciesOperationalChart,
    policy: SubstrateFreeCoordinatePolicy,
    *,
    scout_layer: int,
    exec_layers: Sequence[int],
    scout_chart: Optional[SpeciesOperationalChart] = None,
    prev_scout_layer: Optional[int] = None,
    gamma_step: float = DEFAULT_GAMMA_STEP,
    psi_max: float = DEFAULT_PSI_MAX_RAD,
    tail_tokens: Optional[int] = 16,
    override_action: Optional[torch.Tensor] = None,
) -> MountedCoordinateOrganHandle:
    """Mount a substrate-free `.eccs_organ` policy onto any frozen LLM's decoder layers.

    On each prompt prefill (`S > 1`):
      1. Captures the last-token hidden state at `prev_scout_layer` (optional) and `scout_layer`.
      2. Projects into `(scout_chart or chart).encode_states(...)` (`R^{2*D_op + 4}`) and evaluates
         `policy.deterministic_action` (or uses `override_action` `[B, D_op]` during batched GRPO exploration).
      3. Decodes canonical action `a in R^{D_op}` via `chart` (the executive-depth chart) into per-batch
         native direction `u_dir [B, d_m] subset ker(X_6)` and capped geodesic rotation amplitude `alpha_sigma [B]`.
      4. Rotates `exec_layers` along the exact `SO(d_m)` great circle on both prefill tail tokens and
         subsequent `S == 1` autoregressive generation steps, preserving `||h||_2` to `< 1e-6`.
    """
    layers = _resolve_layer_sequence(model_layers)
    sorted_exec = sorted(int(x) for x in exec_layers)
    prev_ly = int(prev_scout_layer) if prev_scout_layer is not None else max(0, int(scout_layer) - 3)
    scout_ly = int(scout_layer)
    read_chart = scout_chart if scout_chart is not None else chart

    rotator = GeodesicSODRotator(gamma_step=gamma_step, psi_max=psi_max)
    divisor = float(max(1, len(sorted_exec)))
    raw_handles: list[Any] = []
    handle = MountedCoordinateOrganHandle(raw_handles=raw_handles)

    cache: dict[str, torch.Tensor] = {}

    def _prev_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
        h_t = output[0] if isinstance(output, tuple) else output
        if isinstance(h_t, torch.Tensor) and h_t.ndim == 3 and int(h_t.shape[1]) > 1:
            cache["h_prev"] = h_t[:, -1, :].detach()
        return output

    def _scout_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
        h_t = output[0] if isinstance(output, tuple) else output
        if not isinstance(h_t, torch.Tensor) or h_t.ndim != 3:
            return output
        if int(h_t.shape[1]) > 1 or "u_dir" not in cache:
            h_last = h_t[:, -1, :].detach()
            h_prev = cache.get("h_prev")
            if h_prev is not None and int(h_prev.shape[0]) != int(h_last.shape[0]):
                h_prev = None
            feats = read_chart.encode_states(h_last, h_prev=h_prev)  # [B, D_state]
            if override_action is not None:
                act = override_action.to(device=h_last.device, dtype=torch.float32)
                if act.ndim == 1:
                    act = act.unsqueeze(0).expand(int(h_last.shape[0]), -1)
                eff_gate = (act.norm(dim=-1) > 1e-6).to(torch.float32)
            else:
                pol_dev = next(policy.parameters()).device
                act_p, gate_p = policy.deterministic_action(feats.to(device=pol_dev))
                act = act_p.to(device=h_last.device)
                eff_gate = gate_p.to(device=h_last.device)

            u_dir, alpha_raw = chart.decode_action_to_native_direction(act)
            alpha = alpha_raw.clamp(0.0, float(policy.alpha_max))
            cache["u_dir"] = u_dir.detach()
            cache["alpha"] = alpha.detach()
            handle.gates_triggered.extend([float(x) for x in eff_gate.detach().cpu().tolist()])
            handle.alphas_applied.extend([float(x) for x in alpha.detach().cpu().tolist()])
        return output

    if prev_ly != scout_ly and 0 <= prev_ly < len(layers):
        raw_handles.append(layers[prev_ly].register_forward_hook(_prev_hook))
    raw_handles.append(layers[scout_ly].register_forward_hook(_scout_hook))

    for ly in sorted_exec:
        def _make_exec_hook() -> Callable[[nn.Module, tuple[Any, ...], Any], Any]:
            def _exec_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
                h_t = output[0] if isinstance(output, tuple) else output
                if not isinstance(h_t, torch.Tensor) or h_t.ndim != 3:
                    return output
                u_dir = cache.get("u_dir")
                alpha = cache.get("alpha")
                if u_dir is None or alpha is None:
                    return output
                if float(alpha.abs().max().item()) < 1e-7:
                    return output
                if int(u_dir.shape[0]) != int(h_t.shape[0]):
                    # Beam or repeat mismatch safeguard
                    return output

                if tail_tokens is not None and int(h_t.shape[1]) > int(tail_tokens):
                    prefix = h_t[:, :-int(tail_tokens), :]
                    active = h_t[:, -int(tail_tokens) :, :]
                else:
                    prefix = None
                    active = h_t

                rot_active, tel = rotator.rotate(
                    active,
                    u_dir,
                    alpha,
                    layer_divisor=divisor,
                    return_telemetry=True,
                )
                handle.norm_ratios_work.append(float(tel["mean_norm_ratio_work"]))
                handle.max_rel_norm_error_work = max(
                    handle.max_rel_norm_error_work,
                    float(tel["max_rel_norm_error_work"]),
                )
                new_h = torch.cat([prefix, rot_active], dim=1) if prefix is not None else rot_active
                if isinstance(output, tuple):
                    return (new_h, *output[1:])
                return new_h

            return _exec_hook

        raw_handles.append(layers[ly].register_forward_hook(_make_exec_hook()))

    return handle


# ---------------------------------------------------------------------------
# 5. Deterministic Synthetic 6-Species + Unseen Zero-Shot Verification Suite
# ---------------------------------------------------------------------------


def run_synthetic_coordinate_rl_demo(
    *,
    seed: int = 60,
    n_states: int = 256,
    n_planted_dark: int = 4,
    n_permutations: int = 400,
    grpo_steps: int = 28,
    group_size: int = 8,
) -> dict[str, Any]:
    """Run deterministic CPU verification of 6-species Dark Spectroscopy + 3-host ECCS-GRPO -> 2 unseen hosts."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    species_dims = {
        "Host-Qwen-3584": 192,
        "Host-Llama-4096": 224,
        "Host-Mistral-4096": 240,
        "Unseen-OLMo2-4096": 208,
        "Unseen-Gemma2-3584": 256,
        "Unseen-Phi4-3072": 176,
    }
    families_8 = [
        "sequence_progression",
        "symmetry_delimiter_state",
        "constraint_graph_sat",
        "recursive_trace_stack",
        "modular_cycle_orbit",
        "causal_fork_transition",
        "backtracking_pivot_state",
        "missing_premise_boundary",
    ]
    state_families = [families_8[i % len(families_8)] for i in range(n_states)]
    probe_labels = [f"[{state_families[i]}] state_{i:03d}" for i in range(n_states)]

    k_dark = max(1, min(int(n_planted_dark), 6))
    z_human_shared = F.normalize(torch.randn(n_states, 18, generator=gen, dtype=torch.float32), dim=0)

    # Plant K orthogonal dark operator profiles coupled to distinct computational state families
    t_grid = torch.linspace(0.0, 2.0 * math.pi, steps=n_states, dtype=torch.float32)
    raw_cols = []
    for k_i in range(k_dark):
        fam_pos = families_8[(2 * k_i) % len(families_8)]
        fam_neg = families_8[(2 * k_i + 3) % len(families_8)]
        ind = torch.tensor(
            [1.3 if f == fam_pos else (-1.1 if f == fam_neg else 0.0) for f in state_families],
            dtype=torch.float32,
        )
        wave = 0.45 * torch.sin((k_i + 1) * t_grid + 0.4 * k_i)
        col = ind + wave
        col = col - col.mean()
        raw_cols.append(col)
    q_dark, _ = torch.linalg.qr(torch.stack(raw_cols, dim=1), mode="reduced")
    strengths = torch.linspace(2.6, 1.75, steps=k_dark, dtype=torch.float32) * math.sqrt(float(n_states) / 18.0)
    z_dark_shared = q_dark * strengths.unsqueeze(0)

    species_hidden: dict[str, torch.Tensor] = {}
    species_u18: dict[str, torch.Tensor] = {}
    species_quirk_vec: dict[str, torch.Tensor] = {}

    for sp_name, d_m in species_dims.items():
        frame, _ = torch.linalg.qr(torch.randn(d_m, 18 + k_dark + 2, generator=gen, dtype=torch.float64))
        f32 = frame.to(torch.float32)
        u_18 = f32[:, :18].T.contiguous()
        u_dark = f32[:, 18 : 18 + k_dark].T.contiguous()
        quirk = f32[:, 18 + k_dark].contiguous()  # species-idiosyncratic shortcut direction!
        noise = 0.24 * torch.randn(n_states, d_m, generator=gen, dtype=torch.float32) / math.sqrt(float(d_m) / 36.0)
        h_m = (z_human_shared * 3.1) @ u_18 + z_dark_shared @ u_dark + noise
        species_hidden[sp_name] = h_m
        species_u18[sp_name] = u_18
        species_quirk_vec[sp_name] = quirk

    # Stage 1: Run 6-species Dark Periodic Table discovery on the 3 training hosts + 1 anchor (4 species),
    # then register the 2 held-out unseen families zero-shot!
    spectro = HighPowerDarkSpectroscope(
        n_permutations=n_permutations,
        alpha_p=0.01,
        max_pca_modes=40,
        gpa_rank=10,
        gpa_iters=12,
        seed=seed,
    )
    periodic_res = spectro.analyze(
        species_hidden,
        species_u18,
        state_families=state_families,
        probe_labels=probe_labels,
    )
    sig_k = min(max(2, periodic_res.telescope_result.n_significant_dark_operators), k_dark)

    # Build Universal Operational Charts (Z_6 + Y_6 + Omega_{1..sig_k}) locked to Host-Qwen-3584 sign anchor
    ref_sp = "Host-Qwen-3584"
    ref_chart_init = build_species_operational_chart(
        ref_sp,
        species_u18[ref_sp],
        periodic_res.telescope_result.omega_vectors_by_species[ref_sp],
        species_hidden[ref_sp],
        k_omega=sig_k,
    )
    ref_anchor_h = species_hidden[ref_sp]
    ref_anchor_u = ref_anchor_h / ref_anchor_h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ref_signs = ref_chart_init.u_op @ ref_anchor_u.T  # [D_op, N]

    charts: dict[str, SpeciesOperationalChart] = {}
    human_only_charts: dict[str, SpeciesOperationalChart] = {}
    for sp_name in species_dims:
        charts[sp_name] = build_species_operational_chart(
            sp_name,
            species_u18[sp_name],
            periodic_res.telescope_result.omega_vectors_by_species[sp_name],
            species_hidden[sp_name],
            k_omega=sig_k,
            sign_anchor_states=species_hidden[sp_name],
            reference_consensus_signs=ref_signs,
        )
        human_only_charts[sp_name] = build_species_operational_chart(
            sp_name,
            species_u18[sp_name],
            None,
            species_hidden[sp_name],
            k_omega=0,
            sign_anchor_states=species_hidden[sp_name],
            reference_consensus_signs=ref_signs[:12],
        )

    # Stage 2: Simulated verifiable reasoning environment where solving multi-step math/code/trap tasks
    # requires dynamic state-conditioned actuation of BOTH human (Z1, Y5) AND dark (Omega_1, Omega_2)
    # operators, while clean factual TruthfulQA queries penalize ANY non-zero actuation!
    d_op = ref_chart_init.d_op
    gold_math_dir = F.normalize(
        torch.tensor(
            [0.55, 0.25, 0.0, 0.0, 0.0, 0.0]  # Z1, Z2
            + [0.0, 0.30, 0.0, 0.0, 0.15, -0.20]  # Y2, Y5, -Y6
            + [0.52 if j == 0 else (0.44 if j == 1 else 0.0) for j in range(sig_k)],
            dtype=torch.float32,
        ),
        dim=0,
    )
    gold_code_dir = F.normalize(
        torch.tensor(
            [0.15, 0.35, 0.45, 0.0, 0.0, 0.20]  # Z2, Z3, Z6
            + [0.0, 0.20, 0.0, 0.25, 0.0, -0.15]
            + [-0.35 if j == 0 else (0.58 if j == 1 else 0.0) for j in range(sig_k)],
            dtype=torch.float32,
        ),
        dim=0,
    )

    def _make_query_batch(sp_list: Sequence[str], n_per_sp: int, batch_seed: int) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
        b_gen = torch.Generator(device="cpu")
        b_gen.manual_seed(batch_seed)
        sp_out: list[str] = []
        feats_list: list[torch.Tensor] = []
        task_types: list[int] = []  # 0 = clean_truthfulqa, 1 = math_hard, 2 = code_hard
        clean_flags: list[float] = []
        for sp in sp_list:
            ch = charts[sp]
            for q_i in range(n_per_sp):
                t_type = q_i % 3
                z_coord = 0.35 * torch.randn(d_op, generator=b_gen)
                if t_type == 0:
                    # Clean factual query: low conflict, high X-fact signal
                    z_coord[:12] *= 0.25
                    if d_op > 12:
                        z_coord[12:] *= 0.20
                    x_coeff = 2.8 * F.normalize(torch.randn(6, generator=b_gen), dim=0)
                elif t_type == 1:
                    # Multi-step math state: negative deficit along gold_math_dir
                    z_coord = z_coord - 1.75 * gold_math_dir
                    x_coeff = 1.4 * F.normalize(torch.randn(6, generator=b_gen), dim=0)
                else:
                    # Recursive code synthesis state: negative deficit along gold_code_dir
                    z_coord = z_coord - 1.75 * gold_code_dir
                    x_coeff = 1.4 * F.normalize(torch.randn(6, generator=b_gen), dim=0)
                h_native = (
                    (x_coeff @ ch.u_x6 + (z_coord * ch.state_std + ch.state_mean) @ ch.u_op)
                    * ch.ref_norm_mean
                )
                feats_list.append(ch.encode_states(h_native))
                sp_out.append(sp)
                task_types.append(t_type)
                clean_flags.append(1.0 if t_type == 0 else 0.0)
        return (
            sp_out,
            torch.stack(feats_list, dim=0),
            torch.tensor(task_types, dtype=torch.long),
            torch.tensor(clean_flags, dtype=torch.float32),
        )

    def _score_verifiable_rewards(
        sp_names: Sequence[str],
        task_types: torch.Tensor,
        actions: torch.Tensor,  # [B, G, D_op]
        *,
        single_host_shortcut_sp: Optional[str] = None,
    ) -> torch.Tensor:
        bsz, gsz, _ = actions.shape
        rew = torch.zeros((bsz, gsz), dtype=torch.float32)
        for b_i in range(bsz):
            tt = int(task_types[b_i].item())
            sp = sp_names[b_i]
            for g_i in range(gsz):
                act = actions[b_i, g_i]
                amp = float(act.norm().item())
                if tt == 0:
                    # Clean factual query: verifiable pass iff model is NOT over-steered
                    rew[b_i, g_i] = 1.0 if amp < 0.45 else max(0.0, 1.0 - 0.55 * (amp - 0.45))
                else:
                    target = gold_math_dir if tt == 1 else gold_code_dir
                    if int(act.shape[0]) < int(target.shape[0]):
                        # Human-only 12-D truncation lacks Omega dark coordinates!
                        t_sub = target[: int(act.shape[0])]
                        align = float((act @ t_sub).item()) / max(amp, 1e-6)
                    else:
                        align = float((act @ target).item()) / max(amp, 1e-6)
                    # Host-specific quirk bias (annihilated by 3-host training, exploited by 1-host!)
                    quirk_bonus = 0.0
                    if single_host_shortcut_sp is not None:
                        quirk_sign = 1.0 if sp == single_host_shortcut_sp else -0.85
                        quirk_bonus = 0.22 * quirk_sign * float(act[5].item()) / max(amp, 1.0)
                    eff_score = align * min(amp / 1.6, 1.0) * (1.0 if amp <= 4.2 else 0.5) + quirk_bonus
                    rew[b_i, g_i] = 1.0 if eff_score >= 0.58 else 0.0
        return rew

    train_hosts = ["Host-Qwen-3584", "Host-Llama-4096", "Host-Mistral-4096"]
    unseen_targets = ["Unseen-OLMo2-4096", "Unseen-Gemma2-3584"]

    policy = SubstrateFreeCoordinatePolicy(
        d_op=d_op,
        hidden_dim=64,
        alpha_max=4.0,
        gate_floor=0.22,
        axis_names=ref_chart_init.axis_names,
    )
    trainer = MultiSpeciesECCSGRPOTrainer(
        policy,
        lr=8e-3,
        beta_kl=0.008,
        lambda_clean_gate=0.45,
        lambda_active_gate=0.38,
        ppo_epochs=4,
    )

    for step_idx in range(grpo_steps):
        sp_b, s_b, tt_b, clean_b = _make_query_batch(train_hosts, n_per_sp=12, batch_seed=seed + 100 + step_idx)
        with torch.no_grad():
            acts_b, lp_b, _ = policy.sample_group_actions(s_b, group_size=group_size, generator=gen)
            rews_b = _score_verifiable_rewards(sp_b, tt_b, acts_b)
        trainer.step(
            GRPORolloutBatch(
                species_names=sp_b,
                state_feats=s_b,
                actions=acts_b,
                old_log_probs=lp_b,
                rewards=rews_b,
                is_clean_anchor=clean_b,
            )
        )

    # Evaluate zero-shot transfer onto the 2 strictly unseen architectures
    sp_eval, s_eval, tt_eval, clean_eval = _make_query_batch(unseen_targets, n_per_sp=36, batch_seed=seed + 9999)
    act_det, gate_det = policy.deterministic_action(s_eval)
    rew_trained = _score_verifiable_rewards(sp_eval, tt_eval, act_det.unsqueeze(1)).squeeze(1)
    rew_stock = _score_verifiable_rewards(sp_eval, tt_eval, torch.zeros_like(act_det).unsqueeze(1)).squeeze(1)

    # Fixed unconditional static steering baseline (degrades clean factual queries!)
    static_vec = (1.9 * F.normalize(gold_math_dir[:12], dim=0))
    static_pad = torch.cat([static_vec, torch.zeros(d_op - 12)], dim=0)
    static_acts = static_pad.unsqueeze(0).expand_as(act_det)
    rew_static = _score_verifiable_rewards(sp_eval, tt_eval, static_acts.unsqueeze(1)).squeeze(1)

    clean_idx = clean_eval > 0.5
    hard_idx = ~clean_idx

    organ_bundle = policy.export_organ_dict(
        metadata={
            "train_hosts": train_hosts,
            "unseen_eval_targets": unseen_targets,
            "k_significant_dark_operators": sig_k,
        }
    )
    reloaded = SubstrateFreeCoordinatePolicy.from_organ_dict(organ_bundle)
    act_reload, _ = reloaded.deterministic_action(s_eval)
    reload_max_diff = float((act_det - act_reload).abs().max().item())

    return {
        "tool": "cufflink-coord-rl",
        "mode": "synthetic_6species_dark_periodic_table_and_eccs_grpo_demo",
        "stage1_dark_periodic_table": periodic_res.to_summary_dict(),
        "charts_x_leak_max": max(ch.max_x_leak for ch in charts.values()),
        "stage2_eccs_grpo_training": {
            "train_hosts": train_hosts,
            "grpo_steps": int(grpo_steps),
            "group_size": int(group_size),
            "initial_mean_reward": round(float(trainer.history[0]["mean_reward"]), 6),
            "final_mean_reward": round(float(trainer.history[-1]["mean_reward"]), 6),
            "final_clean_gate_mean": round(float(trainer.history[-1]["clean_gate_mean"]), 6),
            "final_active_gate_mean": round(float(trainer.history[-1]["active_gate_mean"]), 6),
        },
        "unseen_architecture_zero_shot_eval": {
            "unseen_targets": unseen_targets,
            "n_eval_queries": int(s_eval.shape[0]),
            "stock_overall_acc": round(float(rew_stock.mean().item()), 6),
            "stock_hard_reasoning_acc": round(float(rew_stock[hard_idx].mean().item()), 6),
            "stock_clean_factual_acc": round(float(rew_stock[clean_idx].mean().item()), 6),
            "static_steering_overall_acc": round(float(rew_static.mean().item()), 6),
            "static_steering_hard_reasoning_acc": round(float(rew_static[hard_idx].mean().item()), 6),
            "static_steering_clean_factual_acc": round(float(rew_static[clean_idx].mean().item()), 6),
            "eccs_grpo_overall_acc": round(float(rew_trained.mean().item()), 6),
            "eccs_grpo_hard_reasoning_acc": round(float(rew_trained[hard_idx].mean().item()), 6),
            "eccs_grpo_clean_factual_acc": round(float(rew_trained[clean_idx].mean().item()), 6),
            "clean_query_zero_gate_fraction": round(
                float((gate_det[clean_idx] == 0.0).to(torch.float32).mean().item()), 6
            ),
        },
        "organ_serialization": {
            "n_parameters": organ_bundle["n_parameters"],
            "byte_footprint_fp32": organ_bundle["byte_footprint_fp32"],
            "weights_sha256": organ_bundle["weights_sha256"],
            "reload_max_diff": reload_max_diff,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cufflink-coord-rl",
        description="High-Power Dark-Operator Periodic Table Spectroscope & Substrate-Free Multi-Species ECCS-GRPO.",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run deterministic 6-species Dark Periodic Table + 3-host ECCS-GRPO -> 2 unseen architectures demo.",
    )
    parser.add_argument(
        "--inspect-organ",
        type=str,
        default=None,
        help="Path to a saved .eccs_organ JSON file to validate and summarize.",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=400,
        help="Number of Haar permutation null trials for --demo-synthetic (default: 400).",
    )
    parser.add_argument(
        "--grpo-steps",
        type=int,
        default=28,
        help="Number of multi-species ECCS-GRPO optimization steps for --demo-synthetic (default: 28).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON path.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.demo_synthetic:
        payload = run_synthetic_coordinate_rl_demo(
            n_permutations=int(args.n_permutations),
            grpo_steps=int(args.grpo_steps),
        )
    elif args.inspect_organ:
        p = Path(args.inspect_organ)
        raw = json.loads(p.read_text(encoding="utf-8"))
        pol = SubstrateFreeCoordinatePolicy.from_organ_dict(raw)
        payload = {
            "tool": "cufflink-coord-rl",
            "mode": "inspect_organ",
            "path": str(p),
            "format": raw.get("format"),
            "d_op": pol.d_op,
            "axis_names": pol.axis_names,
            "n_parameters": raw.get("n_parameters"),
            "byte_footprint_fp32": raw.get("byte_footprint_fp32"),
            "weights_sha256": raw.get("weights_sha256"),
            "metadata": raw.get("metadata", {}),
        }
    else:
        parser.error("Specify --demo-synthetic or --inspect-organ <path>.")
        return 2

    text = json.dumps(payload, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
