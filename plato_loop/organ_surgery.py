"""Cross-Species Nonlinear SwiGLU Organ Surgery (cufflink-transplant).

Extracts complete rank-1 nonlinear SwiGLU neuron triples (w_gate, w_up, w_down) from a donor
transformer of hidden width d_A and intermediate width d_ff_A (for example
DeepSeek-R1-Distill-Qwen-7B with d_A=3584, d_ff_A=18944) and sutures them into dormant MLP
slots of a recipient transformer of incompatible width d_B and d_ff_B (for example
Meta-Llama-3.1-8B-Instruct with d_B=4096, d_ff_B=14336) with zero gradient training, zero
extra parameters, and zero runtime forward hooks.

Core SiLU-Commutation Identity:
  A SwiGLU MLP with pre-MLP normalized state x = post_attention_layernorm(h) decomposes as:
      MLP(x) = sum_{j=1}^{d_ff} w_down[:, j] * [SiLU(w_gate[j, :] @ x) * (w_up[j, :] @ x)]

  Let P_in in R^{d_B x d_A} (with P_in^T P_in = I_{d_A} when d_B >= d_A) align pre-MLP
  normalized states x_B ~ s_in * P_in @ x_A, and let P_out in R^{d_B x d_A} align post-MLP
  (X + Z + Y) residual updates Delta_h_B ~ s_out * P_out @ Delta_h_A. Defining:
      w_gate_B[j] = (1 / s_in) * (P_in @ w_gate_A[j])
      w_up_B[j]   = (1 / s_in) * (P_in @ w_up_A[j])
      w_down_B[j] = beta_graft * s_out * (P_out @ w_down_A[j])
  yields:
      w_gate_B[j]^T x_B = (1 / s_in) w_gate_A[j]^T P_in^T (s_in P_in x_A) = w_gate_A[j]^T x_A
  inside SiLU, transporting the full nonlinear activation gate across incompatible widths.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Subspace Orthonormalization Helpers
# ---------------------------------------------------------------------------


def _as_float32_tensor(arr: np.ndarray | torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    if isinstance(arr, np.ndarray):
        t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(device=device)
    else:
        t = arr.detach().to(device=device, dtype=torch.float32)
    return t


def lowdin_orthonormalize(
    vecs: np.ndarray | torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Symmetric Lowdin S^{-1/2} orthonormalization of row vectors [K, d] via polar SVD (returns float32 [K, d])."""
    t = _as_float32_tensor(vecs, device="cpu").to(torch.float64)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    k_rows, d_dim = int(t.shape[0]), int(t.shape[1])
    if k_rows > d_dim:
        raise ValueError(f"Cannot orthonormalize K={k_rows} rows in d={d_dim} dimensions (K > d)")
    arr = np.nan_to_num(t.numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    t_unit = np.where(norms > max(eps, 1e-12), arr / np.maximum(norms, 1e-12), arr)
    u_svd, _, vt_svd = np.linalg.svd(t_unit, full_matrices=False)
    ortho = u_svd @ vt_svd
    return torch.from_numpy(ortho).to(torch.float32)


def orthogonalize_against(
    target_rows: np.ndarray | torch.Tensor,
    preserve_rows: np.ndarray | torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project `target_rows` [K_t, d] into the orthogonal complement of `preserve_rows` [K_p, d] and Lowdin-normalize."""
    u_pres = lowdin_orthonormalize(preserve_rows, eps=eps).to(torch.float64)
    r = _as_float32_tensor(target_rows, device="cpu").to(torch.float64)
    if r.ndim == 1:
        r = r.unsqueeze(0)
    for _ in range(2):
        r = r - (r @ u_pres.T) @ u_pres
    row_norms = r.norm(dim=-1, keepdim=True)
    if float(row_norms.min().item()) < 1e-9:
        # Degenerate row fallback: replace near-zero rows without crashing
        r = torch.where(row_norms < 1e-9, torch.randn_like(r) * 1e-3, r)
        for _ in range(2):
            r = r - (r @ u_pres.T) @ u_pres
    return lowdin_orthonormalize(r.to(torch.float32), eps=eps)


# ---------------------------------------------------------------------------
# Dataclasses for Bridges, Organ Selection, Dormant Slots, and Suture Packs
# ---------------------------------------------------------------------------


@dataclass
class StiefelBridge:
    """Cross-species Stiefel Procrustes pair (P_in, s_in, P_out, s_out) mapping d_A -> d_B."""

    p_in: torch.Tensor
    s_in: float
    p_out: torch.Tensor
    s_out: float
    d_donor: int
    d_recipient: int
    in_stiefel_orthogonality_err: float
    out_stiefel_orthogonality_err: float
    in_alignment_cosine: float
    out_alignment_cosine: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "d_donor": int(self.d_donor),
            "d_recipient": int(self.d_recipient),
            "s_in": round(float(self.s_in), 6),
            "s_out": round(float(self.s_out), 6),
            "in_stiefel_orthogonality_err": float(f"{self.in_stiefel_orthogonality_err:.3e}"),
            "out_stiefel_orthogonality_err": float(f"{self.out_stiefel_orthogonality_err:.3e}"),
            "in_alignment_cosine": round(float(self.in_alignment_cosine), 6),
            "out_alignment_cosine": round(float(self.out_alignment_cosine), 6),
        }


@dataclass
class DonorOrganSelection:
    """Ranked donor SwiGLU neurons scored by Silent Verification Leverage."""

    selected_indices: torch.Tensor
    leverage_scores: torch.Tensor
    good_proj_norms: torch.Tensor
    verbose_proj_norms: torch.Tensor
    firing_energies: torch.Tensor
    verbose_penalty: float
    mean_selected_good_norm: float
    mean_selected_verbose_norm: float
    mean_selected_good_to_verbose_ratio: float
    mean_population_good_to_verbose_ratio: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "k_selected": int(self.selected_indices.numel()),
            "verbose_penalty": round(float(self.verbose_penalty), 4),
            "mean_selected_leverage": round(
                float(self.leverage_scores[self.selected_indices].mean().item()), 6
            ),
            "mean_population_leverage": round(float(self.leverage_scores.mean().item()), 6),
            "mean_selected_good_norm": round(float(self.mean_selected_good_norm), 6),
            "mean_selected_verbose_norm": round(float(self.mean_selected_verbose_norm), 6),
            "mean_selected_good_to_verbose_ratio": round(
                float(self.mean_selected_good_to_verbose_ratio), 6
            ),
            "mean_population_good_to_verbose_ratio": round(
                float(self.mean_population_good_to_verbose_ratio), 6
            ),
            "top_8_neuron_indices": [int(i) for i in self.selected_indices[:8].tolist()],
        }


@dataclass
class RecipientDormantSlots:
    """Lowest-impact recipient SwiGLU neuron slots selected for zero-extra-param suture."""

    slot_indices: torch.Tensor
    impact_scores: torch.Tensor
    mean_abs_activations: torch.Tensor
    down_col_norms: torch.Tensor
    displaced_energy_fraction: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "k_slots": int(self.slot_indices.numel()),
            "displaced_energy_fraction": round(float(self.displaced_energy_fraction), 6),
            "displaced_energy_pct": round(float(self.displaced_energy_fraction * 100.0), 4),
            "mean_selected_impact": round(
                float(self.impact_scores[self.slot_indices].mean().item()), 6
            ),
            "median_population_impact": round(float(self.impact_scores.median().item()), 6),
            "first_8_slot_indices": [int(i) for i in self.slot_indices[:8].tolist()],
        }


@dataclass
class TransplantedOrganPack:
    """Transformed recipient-space SwiGLU neuron triples ready for in-place or additive suture."""

    w_gate_b: torch.Tensor       # [K, d_B]
    w_up_b: torch.Tensor         # [K, d_B]
    w_down_b: torch.Tensor       # [d_B, K]
    beta_graft: float
    donor_indices: torch.Tensor  # [K]
    recipient_slots: torch.Tensor  # [K]
    mode: str

    def scale_beta(self, new_beta: float) -> "TransplantedOrganPack":
        ratio = float(new_beta) / max(float(self.beta_graft), 1e-12)
        return TransplantedOrganPack(
            w_gate_b=self.w_gate_b.clone(),
            w_up_b=self.w_up_b.clone(),
            w_down_b=(self.w_down_b * ratio).clone(),
            beta_graft=float(new_beta),
            donor_indices=self.donor_indices.clone(),
            recipient_slots=self.recipient_slots.clone(),
            mode=self.mode,
        )


@dataclass
class MLPSlotBackup:
    """Compact CPU backup of K SwiGLU slots for bit-identical restoration between conditions."""

    slot_indices: torch.Tensor  # [K] CPU int64
    gate_rows: torch.Tensor     # [K, d_B] CPU
    up_rows: torch.Tensor       # [K, d_B] CPU
    down_cols: torch.Tensor     # [d_B, K] CPU

    @property
    def nbytes(self) -> int:
        return int(
            self.gate_rows.numel() * self.gate_rows.element_size()
            + self.up_rows.numel() * self.up_rows.element_size()
            + self.down_cols.numel() * self.down_cols.element_size()
        )


@dataclass
class SutureCalibrationResult:
    """Calibrated beta_graft satisfying neutral anchor norm and optional KL bounds."""

    beta_graft: float
    achieved_rel_norm: float
    max_rel_norm_bound: float
    achieved_kl_nats: float
    rmsnorm_attenuation_factor: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "beta_graft": round(float(self.beta_graft), 6),
            "achieved_rel_norm": round(float(self.achieved_rel_norm), 6),
            "max_rel_norm_bound": round(float(self.max_rel_norm_bound), 4),
            "achieved_kl_nats": round(float(self.achieved_kl_nats), 6),
            "rmsnorm_attenuation_factor": round(float(self.rmsnorm_attenuation_factor), 6),
        }


# ---------------------------------------------------------------------------
# Core Selection Functions
# ---------------------------------------------------------------------------


def compute_swiglu_activations(
    x_states: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute SwiGLU hidden activations SiLU(x @ w_gate.T) * (x @ w_up.T) in memory-safe chunks.

    Args:
        x_states: [N, d_model] pre-MLP normalized states.
        w_gate: [d_ff, d_model] gate projection matrix.
        w_up: [d_ff, d_model] up projection matrix.
        chunk_size: Hidden neuron chunk size to bound peak memory.

    Returns:
        Tensor of shape [N, d_ff] in float32 on CPU.
    """
    x_f = x_states.detach().to(dtype=torch.float32)
    d_ff = int(w_gate.shape[0])
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, d_ff, chunk_size):
            e = min(s + chunk_size, d_ff)
            wg = w_gate[s:e].detach().to(device=x_f.device, dtype=torch.float32)
            wu = w_up[s:e].detach().to(device=x_f.device, dtype=torch.float32)
            act = F.silu(x_f @ wg.T) * (x_f @ wu.T)
            chunks.append(act.cpu())
    return torch.cat(chunks, dim=1)


def select_donor_organ_neurons(
    w_gate_a: np.ndarray | torch.Tensor,
    w_up_a: np.ndarray | torch.Tensor,
    w_down_a: np.ndarray | torch.Tensor,
    u_good: np.ndarray | torch.Tensor,
    u_verbose: np.ndarray | torch.Tensor,
    calib_x_a: np.ndarray | torch.Tensor,
    top_k: int = 256,
    verbose_penalty: float = 0.65,
    decouple_verbose_from_good: bool = True,
    signed_target_vec: Optional[np.ndarray | torch.Tensor] = None,
    neutral_x_a: Optional[np.ndarray | torch.Tensor] = None,
    neutral_penalty: float = 0.45,
    chunk_size: int = 4096,
) -> DonorOrganSelection:
    """Rank all d_ff_A donor SwiGLU neurons by Silent Verification Leverage.

    When `signed_target_vec` (oriented +Z_verify + Y_rigor unit vector) is provided, ranks neurons
    by signed differential verification impulse `(E_active[act_j] - E_neut[act_j]) * (u_+ . w_down_j)`
    while penalizing verbose projection bloat and unconditional neutral firing. When omitted, uses
    unsigned subspace projection energy for multi-dimensional synthetic subspace benchmarks.
    """
    wg = _as_float32_tensor(w_gate_a)
    wu = _as_float32_tensor(w_up_a)
    wd = _as_float32_tensor(w_down_a)
    xa = _as_float32_tensor(calib_x_a)
    xn = _as_float32_tensor(neutral_x_a) if neutral_x_a is not None else None

    d_ff_a, d_a = int(wg.shape[0]), int(wg.shape[1])
    if tuple(wu.shape) != (d_ff_a, d_a):
        raise ValueError(f"w_up_a shape {tuple(wu.shape)} must match w_gate_a {(d_ff_a, d_a)}")
    if tuple(wd.shape) != (d_a, d_ff_a):
        raise ValueError(f"w_down_a shape {tuple(wd.shape)} must equal {(d_a, d_ff_a)}")

    k_sel = min(max(1, int(top_k)), d_ff_a)
    u_good_ortho = lowdin_orthonormalize(u_good)
    if decouple_verbose_from_good:
        u_verb_ortho = orthogonalize_against(u_verbose, u_good_ortho)
    else:
        u_verb_ortho = lowdin_orthonormalize(u_verbose)

    with torch.no_grad():
        good_proj = (u_good_ortho @ wd).norm(dim=0)  # [d_ff_A]
        verb_proj = (u_verb_ortho @ wd).norm(dim=0)  # [d_ff_A]
        down_norms = wd.norm(dim=0)                  # [d_ff_A]

        # Compute E_x[|act_j(x)|] and signed E_x[act_j(x)] in chunks
        firing_list: list[torch.Tensor] = []
        signed_act_list: list[torch.Tensor] = []
        neut_signed_list: list[torch.Tensor] = []
        neut_abs_list: list[torch.Tensor] = []
        for s in range(0, d_ff_a, chunk_size):
            e = min(s + chunk_size, d_ff_a)
            act_chunk = F.silu(xa @ wg[s:e].T) * (xa @ wu[s:e].T)
            firing_list.append(act_chunk.abs().mean(dim=0).cpu())
            signed_act_list.append(act_chunk.mean(dim=0).cpu())
            if xn is not None:
                n_chunk = F.silu(xn @ wg[s:e].T) * (xn @ wu[s:e].T)
                neut_signed_list.append(n_chunk.mean(dim=0).cpu())
                neut_abs_list.append(n_chunk.abs().mean(dim=0).cpu())

        firing_energies = torch.cat(firing_list, dim=0).clamp_min(1e-8)
        signed_act_mean = torch.cat(signed_act_list, dim=0)

        if signed_target_vec is not None:
            u_pos = _as_float32_tensor(signed_target_vec, device="cpu").reshape(-1)
            u_pos = u_pos / u_pos.norm().clamp_min(1e-12)
            signed_w_align = (u_pos.unsqueeze(0) @ wd).squeeze(0)  # [d_ff_A]
            active_signed_impulse = signed_act_mean * signed_w_align
            if xn is not None:
                neut_signed_mean = torch.cat(neut_signed_list, dim=0)
                neut_abs_mean = torch.cat(neut_abs_list, dim=0)
                diff_signed_impulse = (signed_act_mean - neut_signed_mean) * signed_w_align
                neut_drag = float(neutral_penalty) * neut_abs_mean * down_norms
            else:
                diff_signed_impulse = active_signed_impulse
                neut_drag = torch.zeros_like(active_signed_impulse)

            verb_drag = float(verbose_penalty) * firing_energies * verb_proj
            raw_lev = 0.55 * diff_signed_impulse + 0.45 * active_signed_impulse - verb_drag - neut_drag
            # Mask out anti-verification neurons whose net active impulse points along -u_pos
            leverage_scores = torch.where(
                active_signed_impulse > 0.0,
                raw_lev,
                raw_lev - 10.0 * active_signed_impulse.abs() - 1.0,
            )
        else:
            directional_gain = good_proj - float(verbose_penalty) * verb_proj
            leverage_scores = firing_energies * directional_gain

        top_idx = torch.topk(leverage_scores, k=k_sel, largest=True, sorted=True).indices.to(torch.int64)

        sel_good = float(good_proj[top_idx].mean().item())
        sel_verb = float(verb_proj[top_idx].mean().item())
        pop_good = float(good_proj.mean().item())
        pop_verb = float(verb_proj.mean().item())

    return DonorOrganSelection(
        selected_indices=top_idx,
        leverage_scores=leverage_scores,
        good_proj_norms=good_proj,
        verbose_proj_norms=verb_proj,
        firing_energies=firing_energies,
        verbose_penalty=float(verbose_penalty),
        mean_selected_good_norm=sel_good,
        mean_selected_verbose_norm=sel_verb,
        mean_selected_good_to_verbose_ratio=sel_good / max(sel_verb, 1e-6),
        mean_population_good_to_verbose_ratio=pop_good / max(pop_verb, 1e-6),
    )


def select_recipient_dormant_slots(
    w_gate_b: np.ndarray | torch.Tensor,
    w_up_b: np.ndarray | torch.Tensor,
    w_down_b: np.ndarray | torch.Tensor,
    calib_x_b: np.ndarray | torch.Tensor,
    num_slots: int = 256,
    chunk_size: int = 4096,
) -> RecipientDormantSlots:
    """Identify the K lowest-impact SwiGLU slots argmin_m E[|act_m|] * ||w_down[:, m]||_2 in recipient."""
    wg = _as_float32_tensor(w_gate_b)
    wu = _as_float32_tensor(w_up_b)
    wd = _as_float32_tensor(w_down_b)
    xb = _as_float32_tensor(calib_x_b)

    d_ff_b, d_b = int(wg.shape[0]), int(wg.shape[1])
    if tuple(wu.shape) != (d_ff_b, d_b):
        raise ValueError(f"w_up_b shape {tuple(wu.shape)} must match w_gate_b {(d_ff_b, d_b)}")
    if tuple(wd.shape) != (d_b, d_ff_b):
        raise ValueError(f"w_down_b shape {tuple(wd.shape)} must equal {(d_b, d_ff_b)}")

    k_slots = min(max(1, int(num_slots)), d_ff_b)
    with torch.no_grad():
        down_norms = wd.norm(dim=0).cpu()
        act_means: list[torch.Tensor] = []
        for s in range(0, d_ff_b, chunk_size):
            e = min(s + chunk_size, d_ff_b)
            act_chunk = F.silu(xb @ wg[s:e].T) * (xb @ wu[s:e].T)
            act_means.append(act_chunk.abs().mean(dim=0).cpu())
        mean_abs_act = torch.cat(act_means, dim=0)
        impact = mean_abs_act * down_norms

        # Smallest impact slots sorted ascending by impact
        slot_idx = torch.topk(impact, k=k_slots, largest=False, sorted=True).indices.to(torch.int64)
        total_impact = max(float(impact.sum().item()), 1e-12)
        displaced_frac = float(impact[slot_idx].sum().item()) / total_impact

    return RecipientDormantSlots(
        slot_indices=slot_idx,
        impact_scores=impact,
        mean_abs_activations=mean_abs_act,
        down_col_norms=down_norms,
        displaced_energy_fraction=displaced_frac,
    )


# ---------------------------------------------------------------------------
# CrossSpeciesOrganSurgeon Engine
# ---------------------------------------------------------------------------


class CrossSpeciesOrganSurgeon:
    """SiLU-commuting cross-species SwiGLU neuron-triple transplant engine."""

    @staticmethod
    def fit_single_stiefel_map(
        states_donor: np.ndarray | torch.Tensor,
        states_recipient: np.ndarray | torch.Tensor,
        donor_axes: Optional[np.ndarray | torch.Tensor] = None,
        recipient_axes: Optional[np.ndarray | torch.Tensor] = None,
        axes_weight: float = 0.35,
        device: Optional[str | torch.device] = None,
    ) -> tuple[torch.Tensor, float, float, float]:
        """Fit Stiefel map P in R^{d_B x d_A} and scale s > 0 such that x_B ~ s * (x_A @ P.T).

        When d_B >= d_A, P^T P = I_{d_A}; when d_B < d_A, P P^T = I_{d_B}.
        Uses float64 SVD for <= 1024 widths and GPU/CPU float32 SVD + Newton-Schulz polish for 7B/8B widths.
        """
        dev = torch.device(device) if device is not None else (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        xa = _as_float32_tensor(states_donor, device=dev)
        xb = _as_float32_tensor(states_recipient, device=dev)
        if xa.shape[0] != xb.shape[0]:
            raise ValueError(
                f"Paired state count mismatch: donor {xa.shape[0]} vs recipient {xb.shape[0]}"
            )
        d_a = int(xa.shape[1])
        d_b = int(xb.shape[1])

        use_f64 = max(d_a, d_b) <= 1024 and dev.type == "cpu"
        work_dtype = torch.float64 if use_f64 else torch.float32
        xa_w = xa.to(work_dtype)
        xb_w = xb.to(work_dtype)

        with torch.no_grad():
            cross_cov = xb_w.T @ xa_w  # [d_B, d_A]
            if donor_axes is not None and recipient_axes is not None and float(axes_weight) > 0.0:
                ua = _as_float32_tensor(donor_axes, device=dev).to(work_dtype)
                ub = _as_float32_tensor(recipient_axes, device=dev).to(work_dtype)
                if ua.ndim == 1:
                    ua = ua.unsqueeze(0)
                if ub.ndim == 1:
                    ub = ub.unsqueeze(0)
                cov_scale = float(cross_cov.norm().item()) / max(float((ub.T @ ua).norm().item()), 1e-12)
                cross_cov = cross_cov + (float(axes_weight) * cov_scale) * (ub.T @ ua)

            u_mat, _s_vals, vh_mat = torch.linalg.svd(cross_cov, full_matrices=False)
            p_mat = u_mat @ vh_mat  # [d_B, d_A]

            # Single Newton-Schulz polish step guarantees tight Stiefel orthogonality even in float32
            if not use_f64:
                if d_b >= d_a:
                    eye_a = torch.eye(d_a, device=dev, dtype=work_dtype)
                    p_mat = 0.5 * p_mat @ (3.0 * eye_a - (p_mat.T @ p_mat))
                else:
                    eye_b = torch.eye(d_b, device=dev, dtype=work_dtype)
                    p_mat = 0.5 * (3.0 * eye_b - (p_mat @ p_mat.T)) @ p_mat

            if d_b >= d_a:
                eye_r = torch.eye(d_a, device=dev, dtype=work_dtype)
                ortho_err = float((p_mat.T @ p_mat - eye_r).norm().item()) / math.sqrt(float(d_a))
            else:
                eye_r = torch.eye(d_b, device=dev, dtype=work_dtype)
                ortho_err = float((p_mat @ p_mat.T - eye_r).norm().item()) / math.sqrt(float(d_b))

            # Scale factor matching projected Frobenius energy: exact s_true when X_B = s_true * X_A @ P^T
            xb_proj = xb_w @ p_mat      # [N, d_A]
            xa_proj = xa_w @ p_mat.T    # [N, d_B]
            num_norm = float(xb_proj.norm().item())
            den_norm = max(float(xa_proj.norm().item()), 1e-12)
            scale_s = max(num_norm / den_norm, 1e-6)

            # Mean cosine similarity between aligned donor states (xa_w @ P^T) and recipient states xb_w
            mapped = xa_w @ p_mat.T
            cos_per_row = F.cosine_similarity(mapped.float(), xb_w.float(), dim=-1)
            mean_cos = float(cos_per_row.mean().item())

        return p_mat.to(device="cpu", dtype=torch.float32), scale_s, ortho_err, mean_cos

    @classmethod
    def fit_stiefel_bridges(
        cls,
        x_in_donor: np.ndarray | torch.Tensor,
        x_in_recipient: np.ndarray | torch.Tensor,
        delta_out_donor: np.ndarray | torch.Tensor,
        delta_out_recipient: np.ndarray | torch.Tensor,
        donor_eccs_axes: Optional[np.ndarray | torch.Tensor] = None,
        recipient_eccs_axes: Optional[np.ndarray | torch.Tensor] = None,
        axes_weight: float = 0.35,
        device: Optional[str | torch.device] = None,
    ) -> StiefelBridge:
        """Fit input pre-MLP bridge (P_in, s_in) and output post-MLP residual bridge (P_out, s_out)."""
        p_in, s_in, err_in, cos_in = cls.fit_single_stiefel_map(
            states_donor=x_in_donor,
            states_recipient=x_in_recipient,
            device=device,
        )
        p_out, s_out, err_out, cos_out = cls.fit_single_stiefel_map(
            states_donor=delta_out_donor,
            states_recipient=delta_out_recipient,
            donor_axes=donor_eccs_axes,
            recipient_axes=recipient_eccs_axes,
            axes_weight=axes_weight,
            device=device,
        )
        return StiefelBridge(
            p_in=p_in,
            s_in=s_in,
            p_out=p_out,
            s_out=s_out,
            d_donor=int(p_in.shape[1]),
            d_recipient=int(p_in.shape[0]),
            in_stiefel_orthogonality_err=err_in,
            out_stiefel_orthogonality_err=err_out,
            in_alignment_cosine=cos_in,
            out_alignment_cosine=cos_out,
        )

    @staticmethod
    def select_donor_organ_neurons(
        w_gate_a: np.ndarray | torch.Tensor,
        w_up_a: np.ndarray | torch.Tensor,
        w_down_a: np.ndarray | torch.Tensor,
        u_good: np.ndarray | torch.Tensor,
        u_verbose: np.ndarray | torch.Tensor,
        calib_x_a: np.ndarray | torch.Tensor,
        top_k: int = 256,
        verbose_penalty: float = 0.65,
        signed_target_vec: Optional[np.ndarray | torch.Tensor] = None,
        neutral_x_a: Optional[np.ndarray | torch.Tensor] = None,
        neutral_penalty: float = 0.45,
    ) -> DonorOrganSelection:
        return select_donor_organ_neurons(
            w_gate_a=w_gate_a,
            w_up_a=w_up_a,
            w_down_a=w_down_a,
            u_good=u_good,
            u_verbose=u_verbose,
            calib_x_a=calib_x_a,
            top_k=top_k,
            verbose_penalty=verbose_penalty,
            signed_target_vec=signed_target_vec,
            neutral_x_a=neutral_x_a,
            neutral_penalty=neutral_penalty,
        )

    @staticmethod
    def select_recipient_dormant_slots(
        w_gate_b: np.ndarray | torch.Tensor,
        w_up_b: np.ndarray | torch.Tensor,
        w_down_b: np.ndarray | torch.Tensor,
        calib_x_b: np.ndarray | torch.Tensor,
        num_slots: int = 256,
    ) -> RecipientDormantSlots:
        return select_recipient_dormant_slots(
            w_gate_b=w_gate_b,
            w_up_b=w_up_b,
            w_down_b=w_down_b,
            calib_x_b=calib_x_b,
            num_slots=num_slots,
        )

    @staticmethod
    def _naive_pad_or_truncate_rows(mat_k_da: torch.Tensor, d_b: int) -> torch.Tensor:
        """Coordinate zero-pad (if d_B > d_A) or prefix-truncate (if d_B < d_A) without Stiefel P."""
        k_rows, d_a = int(mat_k_da.shape[0]), int(mat_k_da.shape[1])
        if d_b == d_a:
            return mat_k_da.clone()
        if d_b > d_a:
            out = torch.zeros((k_rows, d_b), dtype=mat_k_da.dtype, device=mat_k_da.device)
            out[:, :d_a] = mat_k_da
            return out
        return mat_k_da[:, :d_b].clone()

    @classmethod
    def transport_swiglu_triples(
        cls,
        w_gate_a_sel: np.ndarray | torch.Tensor,
        w_up_a_sel: np.ndarray | torch.Tensor,
        w_down_a_sel: np.ndarray | torch.Tensor,
        bridge: StiefelBridge,
        donor_indices: Sequence[int] | torch.Tensor,
        recipient_slots: Sequence[int] | torch.Tensor,
        beta_graft: float = 1.0,
        mode: str = "triple_procrustes",
        recipient_orig_gate_sel: Optional[np.ndarray | torch.Tensor] = None,
        recipient_orig_up_sel: Optional[np.ndarray | torch.Tensor] = None,
    ) -> TransplantedOrganPack:
        """Transport K donor SwiGLU triples (w_gate, w_up, w_down) into recipient space d_B.

        Supported modes:
          - 'triple_procrustes' / 'complementary_additive':
                w_gate_B = (1 / s_in) * (w_gate_A @ P_in.T)
                w_up_B   = (1 / s_in) * (w_up_A @ P_in.T)
                w_down_B = beta_graft * s_out * (P_out @ w_down_A)
          - 'naive_zero_pad':
                Zero-pads/truncates coordinates d_A -> d_B without P_in / P_out.
          - 'w_down_only_unmatched_gates':
                Rotates w_down_A via P_out while keeping recipient's original (w_gate, w_up) rows.
        """
        wg_a = _as_float32_tensor(w_gate_a_sel)  # [K, d_A]
        wu_a = _as_float32_tensor(w_up_a_sel)    # [K, d_A]
        wd_a = _as_float32_tensor(w_down_a_sel)  # [d_A, K]

        k_n = int(wg_a.shape[0])
        d_a = int(wg_a.shape[1])
        if d_a != bridge.d_donor:
            raise ValueError(f"Donor width mismatch: {d_a} vs bridge {bridge.d_donor}")
        if tuple(wu_a.shape) != (k_n, d_a) or tuple(wd_a.shape) != (d_a, k_n):
            raise ValueError("Selected triple shapes must be [K, d_A], [K, d_A], [d_A, K].")

        d_idx = (
            donor_indices.detach().cpu().to(torch.int64)
            if isinstance(donor_indices, torch.Tensor)
            else torch.tensor(list(donor_indices), dtype=torch.int64)
        )
        r_slots = (
            recipient_slots.detach().cpu().to(torch.int64)
            if isinstance(recipient_slots, torch.Tensor)
            else torch.tensor(list(recipient_slots), dtype=torch.int64)
        )

        p_in = bridge.p_in.to(torch.float32)
        p_out = bridge.p_out.to(torch.float32)
        inv_s_in = 1.0 / max(float(bridge.s_in), 1e-8)
        out_gain = float(beta_graft) * float(bridge.s_out)

        with torch.no_grad():
            if mode in ("triple_procrustes", "complementary_additive"):
                wg_b = inv_s_in * (wg_a @ p_in.T)     # [K, d_B]
                wu_b = inv_s_in * (wu_a @ p_in.T)     # [K, d_B]
                wd_b = out_gain * (p_out @ wd_a)      # [d_B, K]
            elif mode == "naive_zero_pad":
                wg_b = inv_s_in * cls._naive_pad_or_truncate_rows(wg_a, bridge.d_recipient)
                wu_b = inv_s_in * cls._naive_pad_or_truncate_rows(wu_a, bridge.d_recipient)
                wd_b = out_gain * cls._naive_pad_or_truncate_rows(wd_a.T, bridge.d_recipient).T
            elif mode == "w_down_only_unmatched_gates":
                if recipient_orig_gate_sel is None or recipient_orig_up_sel is None:
                    raise ValueError(
                        "w_down_only_unmatched_gates requires recipient_orig_gate_sel and recipient_orig_up_sel."
                    )
                wg_b = _as_float32_tensor(recipient_orig_gate_sel).clone()
                wu_b = _as_float32_tensor(recipient_orig_up_sel).clone()
                wd_b = out_gain * (p_out @ wd_a)
            else:
                raise ValueError(f"Unsupported organ transport mode: {mode}")

        return TransplantedOrganPack(
            w_gate_b=wg_b,
            w_up_b=wu_b,
            w_down_b=wd_b,
            beta_graft=float(beta_graft),
            donor_indices=d_idx,
            recipient_slots=r_slots,
            mode=mode,
        )

    @staticmethod
    def verify_silu_commutation(
        w_gate_a_sel: np.ndarray | torch.Tensor,
        w_up_a_sel: np.ndarray | torch.Tensor,
        x_a_heldout: np.ndarray | torch.Tensor,
        organ_pack: TransplantedOrganPack,
        x_b_heldout: np.ndarray | torch.Tensor,
    ) -> dict[str, float]:
        """Measure held-out SiLU gate commutation and full SwiGLU hidden correlation across species."""
        wg_a = _as_float32_tensor(w_gate_a_sel)
        wu_a = _as_float32_tensor(w_up_a_sel)
        xa = _as_float32_tensor(x_a_heldout)
        xb = _as_float32_tensor(x_b_heldout)
        wg_b = organ_pack.w_gate_b.detach().cpu().to(torch.float32)
        wu_b = organ_pack.w_up_b.detach().cpu().to(torch.float32)

        with torch.no_grad():
            pre_a = xa @ wg_a.T
            pre_b = xb @ wg_b.T
            silu_a = F.silu(pre_a)
            silu_b = F.silu(pre_b)
            swiglu_a = silu_a * (xa @ wu_a.T)
            swiglu_b = silu_b * (xb @ wu_b.T)

            def _pearson_flat(u: torch.Tensor, v: torch.Tensor) -> float:
                uf = u.reshape(-1).to(torch.float64)
                vf = v.reshape(-1).to(torch.float64)
                uc = uf - uf.mean()
                vc = vf - vf.mean()
                denom = float((uc.norm() * vc.norm()).item())
                if denom < 1e-12:
                    return 0.0
                return float(torch.dot(uc, vc).item() / denom)

            # Per-neuron correlation across held-out prompts (averaged over valid active neurons)
            a_cent = silu_a.to(torch.float64) - silu_a.to(torch.float64).mean(dim=0, keepdim=True)
            b_cent = silu_b.to(torch.float64) - silu_b.to(torch.float64).mean(dim=0, keepdim=True)
            denom_n = a_cent.norm(dim=0) * b_cent.norm(dim=0)
            valid = denom_n > 1e-10
            if bool(valid.any().item()):
                per_neuron_r = float(((a_cent[:, valid] * b_cent[:, valid]).sum(dim=0) / denom_n[valid]).mean().item())
            else:
                per_neuron_r = 0.0

            rel_silu_err = float((silu_b - silu_a).norm().item() / max(float(silu_a.norm().item()), 1e-12))
            rel_swiglu_err = float(
                (swiglu_b - swiglu_a).norm().item() / max(float(swiglu_a.norm().item()), 1e-12)
            )

        return {
            "silu_gate_pearson_r": round(_pearson_flat(silu_b, silu_a), 6),
            "per_neuron_silu_pearson_r": round(per_neuron_r, 6),
            "swiglu_unit_pearson_r": round(_pearson_flat(swiglu_b, swiglu_a), 6),
            "silu_relative_l2_err": round(rel_silu_err, 6),
            "swiglu_relative_l2_err": round(rel_swiglu_err, 6),
        }

    @staticmethod
    def backup_mlp_slots_cpu(mlp_module: nn.Module, slot_indices: Sequence[int] | torch.Tensor) -> MLPSlotBackup:
        """Save compact CPU backup of K SwiGLU slots from recipient mlp.{gate_proj, up_proj, down_proj}."""
        slots_cpu = (
            slot_indices.detach().cpu().to(torch.int64)
            if isinstance(slot_indices, torch.Tensor)
            else torch.tensor(list(slot_indices), dtype=torch.int64)
        )
        wg = mlp_module.gate_proj.weight.data
        wu = mlp_module.up_proj.weight.data
        wd = mlp_module.down_proj.weight.data
        s_dev = slots_cpu.to(device=wg.device)
        with torch.no_grad():
            gate_rows = wg.index_select(0, s_dev).detach().cpu().clone()
            up_rows = wu.index_select(0, s_dev).detach().cpu().clone()
            down_cols = wd.index_select(1, s_dev).detach().cpu().clone()
        return MLPSlotBackup(
            slot_indices=slots_cpu,
            gate_rows=gate_rows,
            up_rows=up_rows,
            down_cols=down_cols,
        )

    @staticmethod
    def apply_organ_pack_inplace(mlp_module: nn.Module, organ_pack: TransplantedOrganPack) -> None:
        """Overwrite K SwiGLU slots in-place inside recipient mlp.{gate_proj, up_proj, down_proj}."""
        wg = mlp_module.gate_proj.weight
        wu = mlp_module.up_proj.weight
        wd = mlp_module.down_proj.weight
        s_dev = organ_pack.recipient_slots.to(device=wg.device, dtype=torch.int64)
        with torch.no_grad():
            wg.data.index_copy_(0, s_dev, organ_pack.w_gate_b.to(device=wg.device, dtype=wg.dtype))
            wu.data.index_copy_(0, s_dev, organ_pack.w_up_b.to(device=wu.device, dtype=wu.dtype))
            wd.data.index_copy_(1, s_dev, organ_pack.w_down_b.to(device=wd.device, dtype=wd.dtype))

    @staticmethod
    def restore_mlp_slots_inplace(mlp_module: nn.Module, backup: MLPSlotBackup) -> float:
        """Restore recipient SwiGLU slots bit-identically from CPU backup and return max abs drift."""
        wg = mlp_module.gate_proj.weight
        wu = mlp_module.up_proj.weight
        wd = mlp_module.down_proj.weight
        s_dev = backup.slot_indices.to(device=wg.device, dtype=torch.int64)
        with torch.no_grad():
            wg.data.index_copy_(0, s_dev, backup.gate_rows.to(device=wg.device, dtype=wg.dtype))
            wu.data.index_copy_(0, s_dev, backup.up_rows.to(device=wu.device, dtype=wu.dtype))
            wd.data.index_copy_(1, s_dev, backup.down_cols.to(device=wd.device, dtype=wd.dtype))
            err_g = float((wg.data.index_select(0, s_dev).detach().cpu() - backup.gate_rows).abs().max().item())
            err_u = float((wu.data.index_select(0, s_dev).detach().cpu() - backup.up_rows).abs().max().item())
            err_d = float((wd.data.index_select(1, s_dev).detach().cpu() - backup.down_cols).abs().max().item())
        return max(err_g, err_u, err_d)

    @staticmethod
    def evaluate_organ_delta(
        x_b: torch.Tensor,
        organ_pack: TransplantedOrganPack,
    ) -> torch.Tensor:
        """Evaluate standalone organ contribution [N, d_B] for complementary additive or norm calibration."""
        xf = x_b.detach().to(dtype=torch.float32)
        wg = organ_pack.w_gate_b.to(device=xf.device, dtype=torch.float32)
        wu = organ_pack.w_up_b.to(device=xf.device, dtype=torch.float32)
        wd = organ_pack.w_down_b.to(device=xf.device, dtype=torch.float32)
        with torch.no_grad():
            act = F.silu(xf @ wg.T) * (xf @ wu.T)
            return act @ wd.T

    @classmethod
    def calibrate_suture_beta(
        cls,
        unit_organ_packs: Sequence[TransplantedOrganPack],
        neutral_x_by_layer: Sequence[np.ndarray | torch.Tensor],
        neutral_h_by_layer: Sequence[np.ndarray | torch.Tensor],
        target_rel_norm: float = 0.20,
        max_rel_norm: float = 0.28,
        readout_lm_head: Optional[np.ndarray | torch.Tensor] = None,
        max_kl_nats: float = 0.12,
    ) -> SutureCalibrationResult:
        """Calibrate conservative beta_graft so ||Delta h_organ|| / ||h|| <= max_rel_norm (default 0.28)
        and optional neutral-anchor logit KL divergence stays <= max_kl_nats.
        """
        if len(unit_organ_packs) == 0:
            raise ValueError("unit_organ_packs must be non-empty.")

        n_layers = len(unit_organ_packs)
        unit_ratios: list[float] = []
        last_unit_delta: Optional[torch.Tensor] = None
        last_h: Optional[torch.Tensor] = None

        with torch.no_grad():
            for pack_i, x_i, h_i in zip(unit_organ_packs, neutral_x_by_layer, neutral_h_by_layer):
                p1 = pack_i.scale_beta(1.0)
                xb = _as_float32_tensor(x_i)
                hb = _as_float32_tensor(h_i)
                d_unit = cls.evaluate_organ_delta(xb, p1)
                h_norms = hb.norm(dim=-1).clamp_min(1e-6)
                rel = float((d_unit.norm(dim=-1) / h_norms).mean().item())
                unit_ratios.append(rel)
                last_unit_delta = d_unit
                last_h = hb

            # Coherent multi-layer residual accumulation bound
            cum_unit_rel = float(sum(unit_ratios))
            eff_target = min(float(target_rel_norm), float(max_rel_norm))
            if cum_unit_rel < 1e-8:
                beta = 1.0
            else:
                beta = eff_target / cum_unit_rel
            beta = float(max(min(beta, 4.0), 1e-4))

            # Verify hard norm ceiling <= max_rel_norm
            if beta * cum_unit_rel > float(max_rel_norm):
                beta = (float(max_rel_norm) * 0.98) / max(cum_unit_rel, 1e-8)

            achieved_kl = 0.0
            if readout_lm_head is not None and last_unit_delta is not None and last_h is not None:
                w_lm = _as_float32_tensor(readout_lm_head)  # [V, d_B]
                h0 = last_h
                h_normed_0 = h0 * torch.rsqrt(h0.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                logits_0 = h_normed_0 @ w_lm.T
                logp_0 = F.log_softmax(logits_0, dim=-1)
                p_0 = logp_0.exp()

                for _step in range(12):
                    h_g = h0 + (beta * float(n_layers)) * last_unit_delta
                    h_normed_g = h_g * torch.rsqrt(h_g.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    logp_g = F.log_softmax(h_normed_g @ w_lm.T, dim=-1)
                    kl_val = float((p_0 * (logp_0 - logp_g)).sum(dim=-1).mean().item())
                    achieved_kl = max(0.0, kl_val)
                    if achieved_kl <= float(max_kl_nats):
                        break
                    beta *= 0.78

            achieved_rel = min(beta * cum_unit_rel, float(max_rel_norm))
            atten = 1.0 / math.sqrt(1.0 + achieved_rel * achieved_rel)

        return SutureCalibrationResult(
            beta_graft=beta,
            achieved_rel_norm=achieved_rel,
            max_rel_norm_bound=float(max_rel_norm),
            achieved_kl_nats=achieved_kl,
            rmsnorm_attenuation_factor=atten,
        )


# ---------------------------------------------------------------------------
# Synthetic Cross-Species Organ Surgery Demo (CPU < 0.3s & ECCS Wiki v4.0)
# ---------------------------------------------------------------------------


class _SyntheticSwiGLUMLP(nn.Module):
    """Exact Llama/Qwen-shaped SwiGLU MLP for deterministic CPU verification and demos."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def run_synthetic_organ_transplant_demo(
    d_donor: int = 64,
    d_recipient: int = 96,
    d_ff_donor: int = 256,
    d_ff_recipient: int = 192,
    k_transplant: int = 24,
    max_rel_norm: float = 0.28,
    seed: int = 532026,
) -> dict[str, Any]:
    """Run an end-to-end cross-species SwiGLU organ transplant benchmark (d_A -> d_B) on CPU."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # 1. Construct donor orthonormal ECCS subspaces (X_math=8, Z_verify=4, Y_rigor=4, Y_verbose=4)
    q_donor, _ = torch.linalg.qr(torch.randn(d_donor, 24, generator=gen, dtype=torch.float64))
    q_donor = q_donor.to(torch.float32)
    u_x_a = q_donor[:, 0:8].T          # [8, d_A]
    u_z_a = q_donor[:, 8:12].T         # [4, d_A]
    u_rigor_a = q_donor[:, 12:16].T    # [4, d_A]
    u_verb_clean_a = q_donor[:, 16:20].T  # [4, d_A]
    u_neutral_a = q_donor[:, 20:24].T  # [4, d_A]

    # Simulate natural RL verbosity-verification correlation before Lowdin decoupling
    u_good_a = torch.cat([u_z_a, u_rigor_a], dim=0)
    u_verb_raw_a = 0.38 * u_z_a + 0.925 * u_verb_clean_a

    # 2. Ground-truth cross-species Stiefel maps P_in_true, P_out_true in R^{d_B x d_A}
    if d_recipient >= d_donor:
        q_in, _ = torch.linalg.qr(torch.randn(d_recipient, d_donor, generator=gen, dtype=torch.float64))
        q_out, _ = torch.linalg.qr(torch.randn(d_recipient, d_donor, generator=gen, dtype=torch.float64))
        p_in_true = q_in.to(torch.float32)
        p_out_true = q_out.to(torch.float32)
    else:
        q_in, _ = torch.linalg.qr(torch.randn(d_donor, d_recipient, generator=gen, dtype=torch.float64))
        q_out, _ = torch.linalg.qr(torch.randn(d_donor, d_recipient, generator=gen, dtype=torch.float64))
        p_in_true = q_in.T.to(torch.float32)
        p_out_true = q_out.T.to(torch.float32)

    s_in_true = 0.62
    s_out_true = 1.35

    u_good_b_true = u_good_a @ p_out_true.T
    u_verb_b_true = u_verb_clean_a @ p_out_true.T

    # 3. Build Donor SwiGLU MLP (0..K-1 = pure Z_verify+Y_rigor organ; K..2K-1 = Y_verbose bloat; rest = background)
    donor_mlp = _SyntheticSwiGLUMLP(d_donor, d_ff_donor)
    with torch.no_grad():
        donor_mlp.gate_proj.weight.copy_(0.22 * torch.randn(d_ff_donor, d_donor, generator=gen))
        donor_mlp.up_proj.weight.copy_(0.22 * torch.randn(d_ff_donor, d_donor, generator=gen))
        donor_mlp.down_proj.weight.copy_(0.08 * torch.randn(d_donor, d_ff_donor, generator=gen))

        for j in range(k_transplant):
            xm = u_x_a[j % 8]
            xm2 = u_x_a[(j + 3) % 8]
            zv = u_z_a[j % 4]
            yr = u_rigor_a[(j + 1) % 4]
            donor_mlp.gate_proj.weight[j].copy_(1.55 * xm + 0.45 * xm2)
            donor_mlp.up_proj.weight[j].copy_(1.35 * xm - 0.35 * xm2)
            donor_mlp.down_proj.weight[:, j].copy_(0.72 * zv + 0.58 * yr)

        for j in range(k_transplant, min(2 * k_transplant, d_ff_donor)):
            xm = u_x_a[j % 8]
            zv = u_z_a[j % 4]
            yv = u_verb_clean_a[j % 4]
            donor_mlp.gate_proj.weight[j].copy_(1.45 * xm)
            donor_mlp.up_proj.weight[j].copy_(1.25 * xm)
            donor_mlp.down_proj.weight[:, j].copy_(0.30 * zv + 1.15 * yv)

    # 4. Build Recipient SwiGLU MLP (lacks Z_verify organ; contains active prose circuits + 36 dormant slots)
    recipient_mlp = _SyntheticSwiGLUMLP(d_recipient, d_ff_recipient)
    n_dormant_true = min(max(k_transplant + 8, k_transplant), d_ff_recipient // 3)
    dormant_gt_set = set(range(d_ff_recipient - n_dormant_true, d_ff_recipient))
    u_neutral_b = u_neutral_a @ p_in_true.T

    with torch.no_grad():
        recipient_mlp.gate_proj.weight.copy_(0.55 * torch.randn(d_ff_recipient, d_recipient, generator=gen))
        recipient_mlp.up_proj.weight.copy_(0.55 * torch.randn(d_ff_recipient, d_recipient, generator=gen))
        recipient_mlp.down_proj.weight.copy_(0.26 * torch.randn(d_recipient, d_ff_recipient, generator=gen))
        for m in range(d_ff_recipient - n_dormant_true):
            nb = u_neutral_b[m % 4]
            recipient_mlp.gate_proj.weight[m].add_(0.95 * nb)
            recipient_mlp.up_proj.weight[m].add_(0.85 * nb)
        for m in dormant_gt_set:
            recipient_mlp.gate_proj.weight[m].mul_(0.015)
            recipient_mlp.up_proj.weight[m].mul_(0.015)
            recipient_mlp.down_proj.weight[:, m].mul_(0.015)

    # 5. Generate paired anchor states, math/code states, and neutral Wiki/Tech states
    n_anchors = max(160, d_donor * 2)
    z_lat = torch.randn(n_anchors, d_donor, generator=gen)
    x_anchor_a = z_lat / z_lat.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(float(d_donor)) * 0.25
    x_anchor_b = s_in_true * (x_anchor_a @ p_in_true.T)

    delta_anchor_a = torch.randn(n_anchors, d_donor, generator=gen) * 0.35
    delta_anchor_b = s_out_true * (delta_anchor_a @ p_out_true.T)

    # Math/code calibration states (high X_math projection) and held-out math/code test states
    coeff_cal = torch.abs(torch.randn(64, 8, generator=gen)) * 0.85 + 0.35
    x_math_cal_a = coeff_cal @ u_x_a + 0.08 * torch.randn(64, d_donor, generator=gen)
    x_math_cal_b = s_in_true * (x_math_cal_a @ p_in_true.T)

    coeff_test = torch.abs(torch.randn(48, 8, generator=gen)) * 0.90 + 0.40
    x_math_test_a = coeff_test @ u_x_a + 0.08 * torch.randn(48, d_donor, generator=gen)
    x_math_test_b = s_in_true * (x_math_test_a @ p_in_true.T)

    # 16 neutral anchor prompts + 32 held-out neutral Wiki states (orthogonal to X_math)
    coeff_neut = torch.randn(48, 4, generator=gen) * 0.95
    noise_neut = torch.randn(48, d_donor, generator=gen)
    noise_neut = noise_neut - (noise_neut @ u_x_a.T) @ u_x_a
    x_neut_a = coeff_neut @ u_neutral_a + 0.14 * noise_neut
    x_neut_b = s_in_true * (x_neut_a @ p_in_true.T)
    h_base_neut_b = x_neut_b * 3.2 + recipient_mlp(x_neut_b).detach()

    x_neut_cal_b = x_neut_b[:16]
    h_neut_cal_b = h_base_neut_b[:16]
    x_neut_eval_b = x_neut_b[16:]
    h_neut_eval_base_b = x_neut_b[16:] * 3.2

    vocab_size = 128
    w_lm_b = torch.randn(vocab_size, d_recipient, generator=gen) * (1.0 / math.sqrt(float(d_recipient)))
    with torch.no_grad():
        h_stock_neut = h_neut_eval_base_b + recipient_mlp(x_neut_eval_b)
        h_stock_norm = h_stock_neut * torch.rsqrt(h_stock_neut.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        gold_targets = (h_stock_norm @ w_lm_b.T).argmax(dim=-1)

    def _eval_neutral_ppl(mlp_mod: nn.Module) -> float:
        with torch.no_grad():
            h_cur = h_neut_eval_base_b + mlp_mod(x_neut_eval_b)
            h_n = h_cur * torch.rsqrt(h_cur.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            loss = F.cross_entropy(h_n @ w_lm_b.T, gold_targets)
            return float(torch.exp(loss).item())

    def _eval_organ_metrics(mlp_mod: nn.Module, stock_out_math: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            cur_out = mlp_mod(x_math_test_b)
            delta_m = cur_out - stock_out_math
            good_gain = float((delta_m @ u_good_b_true.T).norm(dim=-1).mean().item())
            verb_bloat = float((delta_m @ u_verb_b_true.T).norm(dim=-1).mean().item())
            # Match against ideal transported donor organ output on held-out math/code states
            donor_organ_idx = torch.arange(k_transplant, dtype=torch.int64)
            wg_gt = donor_mlp.gate_proj.weight[donor_organ_idx]
            wu_gt = donor_mlp.up_proj.weight[donor_organ_idx]
            wd_gt = donor_mlp.down_proj.weight[:, donor_organ_idx]
            donor_delta_a = (F.silu(x_math_test_a @ wg_gt.T) * (x_math_test_a @ wu_gt.T)) @ wd_gt.T
            ideal_b = s_out_true * (donor_delta_a @ p_out_true.T)
            cos_ideal = float(F.cosine_similarity(delta_m, ideal_b, dim=-1).mean().item())
            ppl = _eval_neutral_ppl(mlp_mod)
        return {
            "silent_verify_gain": round(good_gain, 6),
            "verbose_bloat_norm": round(verb_bloat, 6),
            "ideal_organ_cosine": round(cos_ideal, 6),
            "neutral_perplexity": round(ppl, 6),
        }

    # 6. Fit Stiefel bridges, select donor organ & recipient dormant slots, and calibrate suture beta
    surgeon = CrossSpeciesOrganSurgeon()
    bridge = surgeon.fit_stiefel_bridges(
        x_in_donor=x_anchor_a,
        x_in_recipient=x_anchor_b,
        delta_out_donor=delta_anchor_a,
        delta_out_recipient=delta_anchor_b,
        donor_eccs_axes=u_good_a,
        recipient_eccs_axes=u_good_b_true,
        axes_weight=0.25,
        device="cpu",
    )

    donor_sel = surgeon.select_donor_organ_neurons(
        w_gate_a=donor_mlp.gate_proj.weight,
        w_up_a=donor_mlp.up_proj.weight,
        w_down_a=donor_mlp.down_proj.weight,
        u_good=u_good_a,
        u_verbose=u_verb_raw_a,
        calib_x_a=x_math_cal_a,
        top_k=k_transplant,
        verbose_penalty=0.65,
    )
    selected_set = set(int(i) for i in donor_sel.selected_indices.tolist())
    organ_precision = len(selected_set & set(range(k_transplant))) / float(k_transplant)
    verbose_contamination = (
        len(selected_set & set(range(k_transplant, 2 * k_transplant))) / float(k_transplant)
    )

    dormant_sel = surgeon.select_recipient_dormant_slots(
        w_gate_b=recipient_mlp.gate_proj.weight,
        w_up_b=recipient_mlp.up_proj.weight,
        w_down_b=recipient_mlp.down_proj.weight,
        calib_x_b=torch.cat([x_neut_cal_b, x_math_cal_b[:16]], dim=0),
        num_slots=k_transplant,
    )

    sel_idx = donor_sel.selected_indices
    slot_idx = dormant_sel.slot_indices
    unit_pack = surgeon.transport_swiglu_triples(
        w_gate_a_sel=donor_mlp.gate_proj.weight[sel_idx],
        w_up_a_sel=donor_mlp.up_proj.weight[sel_idx],
        w_down_a_sel=donor_mlp.down_proj.weight[:, sel_idx],
        bridge=bridge,
        donor_indices=sel_idx,
        recipient_slots=slot_idx,
        beta_graft=1.0,
        mode="triple_procrustes",
    )

    comm_aligned = surgeon.verify_silu_commutation(
        w_gate_a_sel=donor_mlp.gate_proj.weight[sel_idx],
        w_up_a_sel=donor_mlp.up_proj.weight[sel_idx],
        x_a_heldout=x_math_test_a,
        organ_pack=unit_pack,
        x_b_heldout=x_math_test_b,
    )

    suture_cal = surgeon.calibrate_suture_beta(
        unit_organ_packs=[unit_pack],
        neutral_x_by_layer=[x_neut_cal_b],
        neutral_h_by_layer=[h_neut_cal_b],
        target_rel_norm=min(0.22, max_rel_norm),
        max_rel_norm=max_rel_norm,
        readout_lm_head=w_lm_b,
    )
    beta_star = suture_cal.beta_graft
    calibrated_pack = unit_pack.scale_beta(beta_star)

    naive_pack = surgeon.transport_swiglu_triples(
        w_gate_a_sel=donor_mlp.gate_proj.weight[sel_idx],
        w_up_a_sel=donor_mlp.up_proj.weight[sel_idx],
        w_down_a_sel=donor_mlp.down_proj.weight[:, sel_idx],
        bridge=bridge,
        donor_indices=sel_idx,
        recipient_slots=slot_idx,
        beta_graft=beta_star,
        mode="naive_zero_pad",
    )
    comm_naive = surgeon.verify_silu_commutation(
        w_gate_a_sel=donor_mlp.gate_proj.weight[sel_idx],
        w_up_a_sel=donor_mlp.up_proj.weight[sel_idx],
        x_a_heldout=x_math_test_a,
        organ_pack=naive_pack,
        x_b_heldout=x_math_test_b,
    )

    wdown_only_pack = surgeon.transport_swiglu_triples(
        w_gate_a_sel=donor_mlp.gate_proj.weight[sel_idx],
        w_up_a_sel=donor_mlp.up_proj.weight[sel_idx],
        w_down_a_sel=donor_mlp.down_proj.weight[:, sel_idx],
        bridge=bridge,
        donor_indices=sel_idx,
        recipient_slots=slot_idx,
        beta_graft=beta_star,
        mode="w_down_only_unmatched_gates",
        recipient_orig_gate_sel=recipient_mlp.gate_proj.weight[slot_idx],
        recipient_orig_up_sel=recipient_mlp.up_proj.weight[slot_idx],
    )

    bg_pool = torch.arange(2 * k_transplant, d_ff_donor, dtype=torch.int64)
    perm = torch.randperm(int(bg_pool.numel()), generator=gen)[:k_transplant]
    rand_idx = bg_pool[perm]
    rand_pack = surgeon.transport_swiglu_triples(
        w_gate_a_sel=donor_mlp.gate_proj.weight[rand_idx],
        w_up_a_sel=donor_mlp.up_proj.weight[rand_idx],
        w_down_a_sel=donor_mlp.down_proj.weight[:, rand_idx],
        bridge=bridge,
        donor_indices=rand_idx,
        recipient_slots=slot_idx,
        beta_graft=beta_star,
        mode="triple_procrustes",
    )

    # 7. Evaluate all 5 conditions with exact bit-identical CPU slot backup & restore
    backup = surgeon.backup_mlp_slots_cpu(recipient_mlp, slot_idx)
    stock_math_out = recipient_mlp(x_math_test_b).detach()
    stock_ppl = _eval_neutral_ppl(recipient_mlp)

    conditions: dict[str, dict[str, Any]] = {}
    conditions["1_stock_recipient"] = {
        **_eval_organ_metrics(recipient_mlp, stock_math_out),
        "perplexity_delta_pct": 0.0,
    }

    for cond_name, pack in [
        ("2_naive_unaligned_neuron_splice", naive_pack),
        ("3_w_down_only_unmatched_gates", wdown_only_pack),
        ("4_random_triple_graft", rand_pack),
        ("5_cufflink_organ_triple_graft", calibrated_pack),
    ]:
        surgeon.apply_organ_pack_inplace(recipient_mlp, pack)
        assert tuple(recipient_mlp.gate_proj.weight.shape) == (d_ff_recipient, d_recipient)
        assert tuple(recipient_mlp.down_proj.weight.shape) == (d_recipient, d_ff_recipient)
        m = _eval_organ_metrics(recipient_mlp, stock_math_out)
        m["perplexity_delta_pct"] = round(
            ((m["neutral_perplexity"] - stock_ppl) / max(stock_ppl, 1e-8)) * 100.0, 4
        )
        conditions[cond_name] = m
        drift = surgeon.restore_mlp_slots_inplace(recipient_mlp, backup)
        assert drift == 0.0, f"Non-zero slot restore drift: {drift}"

    return {
        "demo": "cufflink_cross_species_swiglu_organ_surgery",
        "dimensions": {
            "d_donor": d_donor,
            "d_ff_donor": d_ff_donor,
            "d_recipient": d_recipient,
            "d_ff_recipient": d_ff_recipient,
            "k_transplanted_neurons": k_transplant,
            "extra_parameters_added": 0,
            "runtime_hooks_added": 0,
        },
        "stiefel_bridge": bridge.to_summary_dict(),
        "donor_organ_selection": {
            **donor_sel.to_summary_dict(),
            "ground_truth_organ_recall": round(organ_precision, 4),
            "verbose_bloat_contamination": round(verbose_contamination, 4),
        },
        "recipient_dormant_slots": dormant_sel.to_summary_dict(),
        "suture_calibration": suture_cal.to_summary_dict(),
        "heldout_silu_commutation": {
            "aligned_triple_procrustes": comm_aligned,
            "naive_zero_pad_unaligned": comm_naive,
        },
        "conditions": conditions,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint (`cufflink-transplant`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cufflink-transplant",
        description=(
            "Cross-Species Nonlinear SwiGLU Organ Surgery CLI: cut (w_gate, w_up, w_down) "
            "verification circuits from a donor model and suture them into a recipient model."
        ),
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run deterministic cross-species (d_A -> d_B) synthetic SwiGLU organ transplant demo.",
    )
    parser.add_argument(
        "--d-donor",
        type=int,
        default=64,
        help="Synthetic donor residual width d_A (default: 64).",
    )
    parser.add_argument(
        "--d-recipient",
        type=int,
        default=96,
        help="Synthetic recipient residual width d_B (default: 96).",
    )
    parser.add_argument(
        "--k-neurons",
        type=int,
        default=24,
        help="Number of SwiGLU neuron triples to transplant in synthetic demo (default: 24).",
    )
    parser.add_argument(
        "--max-rel-norm",
        type=float,
        default=0.28,
        help="Maximum neutral-anchor ||Delta h_organ|| / ||h|| suture bound (default: 0.28).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional JSON output file path.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.demo_synthetic:
        report = run_synthetic_organ_transplant_demo(
            d_donor=int(args.d_donor),
            d_recipient=int(args.d_recipient),
            k_transplant=int(args.k_neurons),
            max_rel_norm=float(args.max_rel_norm),
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    parser.error("Pass --demo-synthetic to run the cross-species SwiGLU organ transplant verifier.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
