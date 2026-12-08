"""Geodesic SO(d) Extreme Steering and the Multi-Species Dark-Matter Holonomy Telescope.

Provides two coupled geometric instruments for Expedition 51:
  1. `GeodesicSODRotator` and `attach_geodesic_hooks`:
     Exact norm-preserving 2D Givens / geodesic rotation on the residual sphere
     S^{d-1}(||h||_2) from current hidden state h toward unit target direction u:
       h = c_par * u + h_perp,  c_par = u^T h,  e_perp = h_perp / max(||h_perp||_2, 1e-8)
       psi_0 = atan2(c_par, ||h_perp||_2) in [-pi/2, pi/2]
       Delta_theta(alpha) = arctan(alpha * gamma_step)
       psi_1 = min(psi_0 + Delta_theta(alpha), psi_max),  psi_max = 1.18 rad
       h_geo(alpha) = ||h||_2 * (sin(psi_1) * u + cos(psi_1) * e_perp)
     Conserves ||h_geo(alpha)||_2 = ||h||_2 to machine precision (< 1e-5 relative error)
     across all alpha in [0, 10 sigma], maintaining analytical RMSNorm gain g_RMS = 1.0000
     where Euclidean additive steering h + r * ||h||_2 * u suffers RMSNorm attenuation
     1 / sqrt(1 + r^2 + 2 * r * sin(psi_0)).

  2. `DarkMatterHolonomyTelescope`:
     Projects out 100% of each model family's 18-D Lowdin-orthonormalized human-named
     (X_6, Z_6, Y_6) subspace (verifying max |H_dark @ U_18^T| < 1e-5) on N >= 64 paired
     unmarked cognitive/structural states, reduces each species via truncated SVD to its top
     M = min(N - 4, 36) principal dark modes, and executes Multi-Species Generalized
     Procrustes Analysis (GPA) + Closed-Loop 3-Cycle Holonomy + a 500-Trial Row-Permutation
     Haar Null strictly inside the Dark Complement to test ECCS Completeness vs unnamed
     Dark-Matter Eigen-Operators (Omega_1, Omega_2, ...).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .cufflink3_arch import symmetric_lowdin_orthonormalize
except ImportError:
    import sys as _sys

    _root = Path(__file__).resolve().parents[1]
    if str(_root) not in _sys.path:
        _sys.path.insert(0, str(_root))
    from plato_loop.cufflink3_arch import symmetric_lowdin_orthonormalize


DEFAULT_GAMMA_STEP: float = 0.14
DEFAULT_PSI_MAX_RAD: float = 1.18


def project_out_human_subspace(
    hidden_states: torch.Tensor,
    u_human_18: torch.Tensor,
    max_tol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Project out 100% of the human-named subspace U_18 from H: H_dark = H (I - U_18^T U_18).

    Args:
        hidden_states: `[N, d]` hidden state matrix for one species.
        u_human_18: `[K_human, d]` (typically `[18, d]`) human-named basis rows.
        max_tol: Maximum permissible leakage `max |H_dark @ U_18^T|`.

    Returns:
        Tuple `(h_dark_fp32, u_orth_fp32, max_abs_leak)` with `max_abs_leak < max_tol`.
    """
    if hidden_states.ndim != 2:
        raise ValueError(f"Expected 2D hidden_states [N, d], got {tuple(hidden_states.shape)}")
    if u_human_18.ndim != 2:
        raise ValueError(f"Expected 2D u_human_18 [K, d], got {tuple(u_human_18.shape)}")
    if int(hidden_states.shape[1]) != int(u_human_18.shape[1]):
        raise ValueError(
            f"Dimension mismatch: hidden_states d={hidden_states.shape[1]} vs u_human_18 d={u_human_18.shape[1]}"
        )

    u_orth = symmetric_lowdin_orthonormalize(u_human_18.to(dtype=torch.float64)).to(dtype=torch.float64)
    h64 = torch.nan_to_num(hidden_states.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Two-pass orthogonal complement projection eliminates floating-point drift below 1e-13 in fp64
    for _ in range(2):
        h64 = h64 - (h64 @ u_orth.T) @ u_orth

    h_dark = h64.to(dtype=torch.float32)
    u_orth_32 = u_orth.to(dtype=torch.float32)
    leak = float((h_dark.to(dtype=torch.float64) @ u_orth.T).abs().max().item())
    if leak >= max_tol:
        raise ValueError(f"Human subspace leakage {leak:.3e} exceeded tolerance {max_tol:.3e}")
    return h_dark, u_orth_32, leak


def _deterministic_orthogonal_fallback(u_hat: torch.Tensor) -> torch.Tensor:
    """Construct a unit vector strictly orthogonal to unit vector(s) `u_hat` (`[..., d]`)."""
    d_dim = int(u_hat.shape[-1])
    if d_dim < 2:
        raise ValueError(f"SO(d) geodesic rotation requires d >= 2, got d={d_dim}")
    min_idx = u_hat.abs().argmin(dim=-1, keepdim=True)
    e_basis = torch.zeros_like(u_hat)
    e_basis.scatter_(-1, min_idx, 1.0)
    proj = (e_basis * u_hat).sum(dim=-1, keepdim=True) * u_hat
    orth = e_basis - proj
    return orth / orth.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class GeodesicSODRotator:
    """Exact norm-preserving 2D Givens / geodesic rotator on S^{d-1}(||h||_2).

    Decomposes `h = c_par * u + h_perp` (`c_par = u^T h`) with initial elevation angle
    `psi_0 = atan2(c_par, ||h_perp||_2)` in `[-pi/2, pi/2]`. Maps steering strength
    `alpha >= 0` smoothly via `Delta_theta(alpha) = arctan(alpha * gamma_step)` and caps
    the target elevation at `psi_1 = min(psi_0 + Delta_theta(alpha), psi_max)`:

        h_geo(alpha) = ||h||_2 * (sin(psi_1) * u + cos(psi_1) * e_perp)

    Because `u` and `e_perp` are strictly orthonormal in R^d, `||h_geo(alpha)||_2 == ||h||_2`
    identically for every `alpha >= 0`, giving analytical RMSNorm gain `g_RMS(alpha) == 1.0000`.
    """

    def __init__(
        self,
        gamma_step: float = DEFAULT_GAMMA_STEP,
        psi_max: float = DEFAULT_PSI_MAX_RAD,
        eps: float = 1e-8,
    ) -> None:
        if gamma_step <= 0.0:
            raise ValueError(f"gamma_step must be positive, got {gamma_step}")
        if not (0.0 < psi_max <= math.pi / 2.0):
            raise ValueError(f"psi_max must lie in (0, pi/2], got {psi_max}")
        self.gamma_step = float(gamma_step)
        self.psi_max = float(psi_max)
        self.eps = float(eps)

    def delta_theta(
        self,
        alpha_sigma: float | torch.Tensor,
        *,
        layer_divisor: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Compute smooth geodesic angular increment `arctan(max(alpha, 0) * gamma_step) / layer_divisor`."""
        a_t = torch.as_tensor(alpha_sigma, dtype=dtype, device=device).clamp_min(0.0)
        div = max(float(layer_divisor), 1.0)
        return torch.atan(a_t * self.gamma_step) / div

    @staticmethod
    def analytical_geodesic_rmsnorm_gain(alpha_sigma: float | torch.Tensor) -> torch.Tensor:
        """Analytical RMSNorm retention factor `||h||_2 / ||h_geo(alpha)||_2 == 1.0` for all alpha."""
        a_t = torch.as_tensor(alpha_sigma, dtype=torch.float64)
        return torch.ones_like(a_t)

    @staticmethod
    def analytical_additive_rmsnorm_gain(
        r_frac: float | torch.Tensor,
        psi0_rad: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        """Analytical RMSNorm attenuation `1 / sqrt(1 + r^2 + 2 * r * sin(psi_0))` for `h + r * ||h|| * u`."""
        r_t = torch.as_tensor(r_frac, dtype=torch.float64)
        p_t = torch.as_tensor(psi0_rad, dtype=torch.float64)
        denom_sq = (1.0 + r_t.pow(2) + 2.0 * r_t * torch.sin(p_t)).clamp_min(1e-12)
        return torch.rsqrt(denom_sq)

    def rotate(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        alpha_sigma: float | torch.Tensor,
        *,
        layer_divisor: float = 1.0,
        return_telemetry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Rotate hidden state(s) `h` (`[..., d]`) on S^{d-1}(||h||_2) toward unit target `u`.

        Args:
            h: Hidden tensor of shape `[..., d]` with `d >= 2`.
            u: Target direction tensor of shape `[d]` or broadcastable `[..., d]`.
            alpha_sigma: Non-negative strength in sigma units (scalar or broadcastable to `h[..., :1]`).
            layer_divisor: Optional divisor `L_exec >= 1` splitting `Delta_theta` across hooked layers.
            return_telemetry: If True, also return dictionary of angle and norm conservation telemetry.
        """
        if h.shape[-1] < 2:
            raise ValueError(f"Expected feature width d >= 2, got shape {tuple(h.shape)}")

        orig_dtype = h.dtype
        work_dtype = torch.float64 if orig_dtype in (torch.float32, torch.float64) else torch.float32

        hw = h.to(dtype=work_dtype)
        uw = u.to(device=h.device, dtype=work_dtype)
        while uw.ndim < hw.ndim:
            if uw.ndim == 2 and hw.ndim == 3 and uw.shape[0] == hw.shape[0]:
                uw = uw.unsqueeze(1)
            else:
                uw = uw.unsqueeze(0)
        uw = uw.expand_as(hw)
        u_hat = uw / uw.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        h_norm = hw.norm(dim=-1, keepdim=True)
        c_par = (hw * u_hat).sum(dim=-1, keepdim=True)
        h_perp = hw - c_par * u_hat
        h_perp_norm = h_perp.norm(dim=-1, keepdim=True)

        # Standard e_perp = h_perp / max(||h_perp||_2, 1e-8), with exact orthogonal fallback
        # when h is numerically collinear with +/- u so ||e_perp||_2 == 1 everywhere on R^d.
        e_perp_std = h_perp / h_perp_norm.clamp_min(self.eps)
        collinear_mask = h_perp_norm <= (1e-7 * h_norm.clamp_min(1e-12))
        if bool(collinear_mask.any().item()):
            e_alt = _deterministic_orthogonal_fallback(u_hat)
            e_perp = torch.where(collinear_mask, e_alt, e_perp_std)
        else:
            e_perp = e_perp_std
        e_perp = e_perp / e_perp.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        psi_0 = torch.atan2(c_par, h_perp_norm)
        d_theta = self.delta_theta(
            alpha_sigma,
            layer_divisor=layer_divisor,
            dtype=work_dtype,
            device=h.device,
        )
        while d_theta.ndim < psi_0.ndim:
            if d_theta.ndim == 1 and psi_0.ndim == 3 and d_theta.shape[0] == psi_0.shape[0]:
                d_theta = d_theta.view(-1, 1, 1)
            else:
                d_theta = d_theta.unsqueeze(-1)

        # Preserve exact identity when psi_0 already exceeds psi_max or alpha == 0
        psi_capped = torch.clamp(psi_0 + d_theta, max=self.psi_max)
        psi_1 = torch.where(psi_0 >= self.psi_max, psi_0, psi_capped)
        psi_1 = torch.where(d_theta <= 0.0, psi_0, psi_1)

        h_geo_work = h_norm * (torch.sin(psi_1) * u_hat + torch.cos(psi_1) * e_perp)
        out = h_geo_work.to(dtype=orig_dtype)

        if not return_telemetry:
            return out

        geo_norm = h_geo_work.norm(dim=-1, keepdim=True)
        nonzero = h_norm > 1e-12
        rel_err = torch.where(
            nonzero,
            (geo_norm - h_norm).abs() / h_norm.clamp_min(1e-12),
            torch.zeros_like(h_norm),
        )
        ratio = torch.where(nonzero, geo_norm / h_norm.clamp_min(1e-12), torch.ones_like(h_norm))
        telemetry = {
            "mean_norm_ratio_work": float(ratio.mean().item()),
            "max_rel_norm_error_work": float(rel_err.max().item()),
            "mean_psi0_rad": float(psi_0.mean().item()),
            "mean_psi1_rad": float(psi_1.mean().item()),
            "mean_delta_theta_rad": float((psi_1 - psi_0).mean().item()),
        }
        return out, telemetry

    @staticmethod
    def additive_steer(
        h: torch.Tensor,
        u: torch.Tensor,
        alpha_sigma: float | torch.Tensor,
        *,
        gamma_add: float = DEFAULT_GAMMA_STEP,
        layer_divisor: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Apply linear Euclidean additive steering `h_add = h + r * ||h||_2 * u` and report norm blowup."""
        orig_dtype = h.dtype
        work_dtype = torch.float64 if orig_dtype in (torch.float32, torch.float64) else torch.float32
        hw = h.to(dtype=work_dtype)
        uw = u.to(device=h.device, dtype=work_dtype)
        while uw.ndim < hw.ndim:
            if uw.ndim == 2 and hw.ndim == 3 and uw.shape[0] == hw.shape[0]:
                uw = uw.unsqueeze(1)
            else:
                uw = uw.unsqueeze(0)
        uw = uw.expand_as(hw)
        u_hat = uw / uw.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        h_norm = hw.norm(dim=-1, keepdim=True)
        c_par = (hw * u_hat).sum(dim=-1, keepdim=True)
        h_perp_norm = (hw - c_par * u_hat).norm(dim=-1, keepdim=True)
        psi_0 = torch.atan2(c_par, h_perp_norm)

        r_val = torch.as_tensor(alpha_sigma, dtype=work_dtype, device=h.device).clamp_min(0.0) * (
            float(gamma_add) / max(float(layer_divisor), 1.0)
        )
        while r_val.ndim < h_norm.ndim:
            if r_val.ndim == 1 and h_norm.ndim == 3 and r_val.shape[0] == h_norm.shape[0]:
                r_val = r_val.view(-1, 1, 1)
            else:
                r_val = r_val.unsqueeze(-1)

        h_add = hw + r_val * h_norm * u_hat
        add_norm = h_add.norm(dim=-1, keepdim=True)
        nonzero = h_norm > 1e-12
        ratio = torch.where(nonzero, add_norm / h_norm.clamp_min(1e-12), torch.ones_like(h_norm))
        g_anal = GeodesicSODRotator.analytical_additive_rmsnorm_gain(r_val, psi_0)
        telemetry = {
            "mean_norm_ratio": float(ratio.mean().item()),
            "empirical_rmsnorm_gain": float((1.0 / ratio.clamp_min(1e-12)).mean().item()),
            "analytical_rmsnorm_gain": float(g_anal.mean().item()),
            "mean_psi0_rad": float(psi_0.mean().item()),
        }
        return h_add.to(dtype=orig_dtype), telemetry

    def verify_norm_conservation(
        self,
        d: int = 4096,
        n_states: int = 64,
        alphas: Sequence[float] = (0.0, 1.0, 2.5, 4.0, 6.0, 8.0, 10.0),
        seed: int = 51,
    ) -> dict[str, Any]:
        """Verify `||h_geo(alpha)||_2 == ||h||_2` (< 1e-5 rel error) across [0, 10 sigma] + edge cases."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        u = F.normalize(torch.randn(d, generator=gen, dtype=torch.float32), dim=-1)
        h_rand = torch.randn(n_states, d, generator=gen, dtype=torch.float32) * 14.5
        # Include collinear (+u, -u) and orthogonal edge states explicitly
        h_rand[0] = 12.0 * u
        h_rand[1] = -9.5 * u
        h_rand[2] = h_rand[2] - (h_rand[2] @ u) * u

        curve: list[dict[str, float]] = []
        overall_max_err = 0.0
        for alpha in alphas:
            h_geo, tel = self.rotate(h_rand, u, float(alpha), return_telemetry=True)
            rel_err_32 = float(
                ((h_geo.norm(dim=-1) - h_rand.norm(dim=-1)).abs() / h_rand.norm(dim=-1).clamp_min(1e-12))
                .max()
                .item()
            )
            overall_max_err = max(overall_max_err, rel_err_32, tel["max_rel_norm_error_work"])
            _, add_tel = self.additive_steer(h_rand, u, float(alpha), gamma_add=self.gamma_step)
            curve.append(
                {
                    "alpha_sigma": float(alpha),
                    "geodesic_norm_ratio": round(float(h_geo.norm(dim=-1).div(h_rand.norm(dim=-1)).mean().item()), 7),
                    "geodesic_max_rel_error": float(rel_err_32),
                    "geodesic_rmsnorm_gain": 1.0,
                    "geodesic_mean_psi1_rad": round(tel["mean_psi1_rad"], 6),
                    "additive_norm_ratio": round(add_tel["mean_norm_ratio"], 6),
                    "additive_rmsnorm_gain": round(add_tel["empirical_rmsnorm_gain"], 6),
                    "additive_analytical_gain": round(add_tel["analytical_rmsnorm_gain"], 6),
                }
            )
        if overall_max_err >= 1e-5:
            raise AssertionError(f"Geodesic norm conservation violated: max_rel_err={overall_max_err:.3e}")
        return {
            "d_model": int(d),
            "n_states_tested": int(n_states),
            "gamma_step": self.gamma_step,
            "psi_max_rad": self.psi_max,
            "max_relative_norm_error": float(overall_max_err),
            "conserves_norm_below_1e5": bool(overall_max_err < 1e-5),
            "sweep": curve,
        }


class GeodesicHookHandle:
    """Context-manager handle for forward hooks installed by `attach_geodesic_hooks` / `attach_additive_hooks`."""

    def __init__(self, handles: list[Any], mode: str) -> None:
        self._handles = handles
        self.mode = mode
        self.norm_ratios_work: list[float] = []
        self.norm_ratios_output: list[float] = []
        self.max_rel_norm_error_work: float = 0.0
        self.psi0_values: list[float] = []
        self.psi1_values: list[float] = []
        self.slice_inflation_ratios: list[float] = []
        self.n_calls: int = 0

    def remove(self) -> None:
        while self._handles:
            h = self._handles.pop()
            h.remove()

    def __enter__(self) -> "GeodesicHookHandle":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove()

    @property
    def telemetry(self) -> dict[str, float]:
        mean_work = float(np.mean(self.norm_ratios_work)) if self.norm_ratios_work else 1.0
        mean_out = float(np.mean(self.norm_ratios_output)) if self.norm_ratios_output else 1.0
        mean_slice = float(np.mean(self.slice_inflation_ratios)) if self.slice_inflation_ratios else mean_out
        return {
            "mode": self.mode,
            "mean_layer_norm_ratio_work": mean_work,
            "mean_layer_norm_ratio_output": mean_out,
            "mean_slice_norm_ratio": mean_slice,
            "effective_rmsnorm_retention": 1.0 / max(mean_slice, 1e-8),
            "max_rel_norm_error_work": float(self.max_rel_norm_error_work),
            "mean_psi0_rad": float(np.mean(self.psi0_values)) if self.psi0_values else 0.0,
            "mean_psi1_rad": float(np.mean(self.psi1_values)) if self.psi1_values else 0.0,
            "n_hook_calls": float(self.n_calls),
        }

    def summary(self) -> dict[str, Any]:
        tel = self.telemetry
        return {
            **tel,
            "mean_norm_ratio_work": tel["mean_layer_norm_ratio_work"],
        }


def _resolve_layer_sequence(model_or_layers: Any) -> Sequence[nn.Module]:
    if isinstance(model_or_layers, (list, tuple, nn.ModuleList)):
        return model_or_layers
    base = getattr(model_or_layers, "model", model_or_layers)
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(base, "h"):
        return base.h
    raise TypeError("Expected decoder layer sequence (ModuleList/list) or CausalLM with .model.layers")


def attach_geodesic_hooks(
    model_layers: Any,
    layer_dirs: Mapping[int, torch.Tensor],
    alpha_sigma: float | torch.Tensor,
    gamma_step: float = DEFAULT_GAMMA_STEP,
    *,
    psi_max: float = DEFAULT_PSI_MAX_RAD,
    distribute_across_layers: bool = True,
    tail_tokens: Optional[int] = None,
) -> GeodesicHookHandle:
    """Attach norm-preserving SO(d) geodesic rotation forward hooks at target executive layers.

    Vectorized across `[B, S, d]` hidden states, supporting both tuple-returning and
    Tensor-returning HuggingFace decoder layers, optional `tail_tokens` scoping on prefill
    (rotating prompt-boundary tokens + all active `S == 1` generation steps), and per-batch
    directions `[B, d]` / strengths `[B]`.
    """
    layers = _resolve_layer_sequence(model_layers)
    sorted_indices = sorted(int(k) for k in layer_dirs.keys())
    if not sorted_indices:
        return GeodesicHookHandle([], mode="geodesic_sod")

    rotator = GeodesicSODRotator(gamma_step=gamma_step, psi_max=psi_max)
    divisor = float(len(sorted_indices)) if distribute_across_layers else 1.0
    raw_handles: list[Any] = []
    record = GeodesicHookHandle(raw_handles, mode="geodesic_sod")
    first_ly = sorted_indices[0]
    last_ly = sorted_indices[-1]
    entry_norms_cache: dict[str, torch.Tensor] = {}

    for ly in sorted_indices:
        u_dir = layer_dirs[ly].detach()

        def _make_hook(layer_idx: int, u_vec: torch.Tensor):
            def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
                h_tensor = output[0] if isinstance(output, tuple) else output
                if not isinstance(h_tensor, torch.Tensor) or h_tensor.ndim < 2:
                    return output

                if tail_tokens is not None and h_tensor.ndim == 3 and int(h_tensor.shape[1]) > int(tail_tokens):
                    prefix = h_tensor[:, :-int(tail_tokens), :]
                    active = h_tensor[:, -int(tail_tokens) :, :]
                else:
                    prefix = None
                    active = h_tensor

                if layer_idx == first_ly:
                    entry_norms_cache["entry"] = active.detach().float().norm(dim=-1)

                rot_active, tel = rotator.rotate(
                    active,
                    u_vec,
                    alpha_sigma,
                    layer_divisor=divisor,
                    return_telemetry=True,
                )
                out_ratio = float(
                    (
                        rot_active.detach().float().norm(dim=-1)
                        / active.detach().float().norm(dim=-1).clamp_min(1e-12)
                    )
                    .mean()
                    .item()
                )
                record.norm_ratios_work.append(tel["mean_norm_ratio_work"])
                record.norm_ratios_output.append(out_ratio)
                record.max_rel_norm_error_work = max(
                    record.max_rel_norm_error_work,
                    tel["max_rel_norm_error_work"],
                )
                record.psi0_values.append(tel["mean_psi0_rad"])
                record.psi1_values.append(tel["mean_psi1_rad"])
                record.n_calls += 1

                if layer_idx == last_ly:
                    record.slice_inflation_ratios.append(out_ratio)

                new_h = torch.cat([prefix, rot_active], dim=1) if prefix is not None else rot_active
                if isinstance(output, tuple):
                    return (new_h, *output[1:])
                return new_h

            return _hook

        raw_handles.append(layers[ly].register_forward_hook(_make_hook(ly, u_dir)))

    return record


def attach_additive_hooks(
    model_layers: Any,
    layer_dirs: Mapping[int, torch.Tensor],
    alpha_sigma: float | torch.Tensor,
    gamma_step: float = 0.18,
    *,
    distribute_across_layers: bool = True,
    tail_tokens: Optional[int] = None,
) -> GeodesicHookHandle:
    """Attach linear Euclidean additive steering hooks `h + r * ||h||_2 * u` for cliff comparison."""
    layers = _resolve_layer_sequence(model_layers)
    sorted_indices = sorted(int(k) for k in layer_dirs.keys())
    if not sorted_indices:
        return GeodesicHookHandle([], mode="additive_linear")

    divisor = float(len(sorted_indices)) if distribute_across_layers else 1.0
    raw_handles: list[Any] = []
    record = GeodesicHookHandle(raw_handles, mode="additive_linear")
    first_ly = sorted_indices[0]
    last_ly = sorted_indices[-1]
    entry_norms: dict[str, torch.Tensor] = {}

    for ly in sorted_indices:
        u_dir = layer_dirs[ly].detach()

        def _make_hook(layer_idx: int, u_vec: torch.Tensor):
            def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
                h_tensor = output[0] if isinstance(output, tuple) else output
                if not isinstance(h_tensor, torch.Tensor) or h_tensor.ndim < 2:
                    return output

                if tail_tokens is not None and h_tensor.ndim == 3 and int(h_tensor.shape[1]) > int(tail_tokens):
                    prefix = h_tensor[:, :-int(tail_tokens), :]
                    active = h_tensor[:, -int(tail_tokens) :, :]
                else:
                    prefix = None
                    active = h_tensor

                if layer_idx == first_ly:
                    entry_norms["h0"] = active.detach().float().norm(dim=-1).clamp_min(1e-8)

                steered, tel = GeodesicSODRotator.additive_steer(
                    active,
                    u_vec,
                    alpha_sigma,
                    gamma_add=gamma_step,
                    layer_divisor=divisor,
                )
                record.norm_ratios_work.append(tel["mean_norm_ratio"])
                record.norm_ratios_output.append(tel["mean_norm_ratio"])
                record.psi0_values.append(tel["mean_psi0_rad"])
                record.n_calls += 1

                if layer_idx == last_ly and "h0" in entry_norms:
                    end_n = steered.detach().float().norm(dim=-1)
                    if end_n.shape == entry_norms["h0"].shape:
                        cum_ratio = float((end_n / entry_norms["h0"]).mean().item())
                    else:
                        cum_ratio = tel["mean_norm_ratio"]
                    record.slice_inflation_ratios.append(cum_ratio)

                new_h = torch.cat([prefix, steered], dim=1) if prefix is not None else steered
                if isinstance(output, tuple):
                    return (new_h, *output[1:])
                return new_h

            return _hook

        raw_handles.append(layers[ly].register_forward_hook(_make_hook(ly, u_dir)))

    return record


def _batched_gpa_singular_values(
    z_batch: torch.Tensor,
    rank: int,
    n_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Multi-Species Stiefel GPA on `[B, K, N, M]` normalized dark PCA matrices.

    Identical algebra is executed for `B = 1` (observed species alignment) and `B = 100`
    (batched Haar row-permutation null trials), ensuring zero estimator discrepancy.

    Returns:
        `(singular_values [B, r], consensus [B, N, r], charts [B, K, M, r])`.
    """
    b_sz, k_spec, n_rows, m_modes = z_batch.shape
    r = min(int(rank), n_rows, m_modes)
    # Order-invariant MAXVAR initialization via horizontal concatenation across species
    z_cat = z_batch.permute(0, 2, 1, 3).reshape(b_sz, n_rows, k_spec * m_modes) / math.sqrt(float(k_spec))
    u_init, s_init, _ = torch.linalg.svd(z_cat, full_matrices=False)
    consensus = u_init[:, :, :r] * s_init[:, :r].unsqueeze(1)

    charts = torch.zeros((b_sz, k_spec, m_modes, r), dtype=z_batch.dtype, device=z_batch.device)
    iters = max(int(n_iters), 1)
    for _ in range(iters):
        acc = torch.zeros_like(consensus)
        for sp_i in range(k_spec):
            x_sp = z_batch[:, sp_i]  # [B, N, M]
            cross = x_sp.transpose(1, 2) @ consensus  # [B, M, r]
            a_sp, _, bh_sp = torch.linalg.svd(cross, full_matrices=False)
            q_sp = a_sp[:, :, :r] @ bh_sp  # [B, M, r]
            charts[:, sp_i] = q_sp
            acc = acc + (x_sp @ q_sp)

        g_mean = acc / float(k_spec)
        p_g, s_g, qh_g = torch.linalg.svd(g_mean, full_matrices=False)
        q_rot = qh_g.transpose(1, 2)  # [B, r, r]
        # Deterministic sign convention per batch/column
        col_argmax = p_g[:, :, :r].abs().argmax(dim=1, keepdim=True)  # [B, 1, r]
        top_vals = torch.gather(p_g[:, :, :r], 1, col_argmax)  # [B, 1, r]
        signs = torch.where(top_vals >= 0.0, torch.ones_like(top_vals), -torch.ones_like(top_vals))
        q_rot = q_rot * signs
        consensus = (p_g[:, :, :r] * signs) * s_g[:, :r].unsqueeze(1)
        charts = charts @ q_rot.unsqueeze(1)

    s_final = torch.linalg.svdvals(consensus)[:, :r]
    return s_final, consensus, charts


@dataclass
class DarkMatterHolonomyResult:
    """Output of `DarkMatterHolonomyTelescope.analyze` inside the (d - 18)-D Dark Complement."""

    species_names: list[str]
    n_states: int
    pca_modes_m: int
    gpa_rank: int
    n_permutations: int
    alpha_p: float
    max_human_leak_by_species: dict[str, float]
    dark_energy_fraction_by_species: dict[str, float]
    consensus_space: torch.Tensor                     # [N, r] Dark Consensus coordinates
    omega_vectors_by_species: dict[str, torch.Tensor]  # species -> [r, d_m] orthonormal dark operators
    dark_states_by_species: dict[str, torch.Tensor]    # species -> [N, d_m] projected dark states
    singular_values: list[float]                      # [r] observed GPA singular values
    null_p99_max_singular_value: float                # 99th-pct FWER max-stat threshold across 500 perms
    null_p99_by_mode: list[float]                     # [r] rank-matched 99th-pct thresholds
    null_mean_by_mode: list[float]                    # [r] mean null singular values
    p_values_fwer: list[float]                        # [r] family-wise permutation p-values vs max null
    p_values_marginal: list[float]                    # [r] rank-matched marginal p-values
    inter_species_cosines: list[float]                # [r] mean pairwise inter-species profile cosines
    operator_holonomy_3cycle: list[float]             # [r] 3-cycle holonomy trace fidelity per Omega_j
    cycle_holonomy_triangles: list[dict[str, Any]]    # per-3-cycle holonomy summaries
    mean_significant_3cycle_fidelity: float
    n_significant_dark_operators: int
    completeness_holds: bool
    eigen_operators: list[dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary dictionary without bulky `[N, d]` tensors."""
        return {
            "species_names": list(self.species_names),
            "n_states": int(self.n_states),
            "pca_modes_m": int(self.pca_modes_m),
            "gpa_rank": int(self.gpa_rank),
            "n_permutations": int(self.n_permutations),
            "alpha_p": float(self.alpha_p),
            "max_human_leak_by_species": dict(self.max_human_leak_by_species),
            "max_human_leak_overall": float(max(self.max_human_leak_by_species.values())),
            "dark_energy_fraction_by_species": dict(self.dark_energy_fraction_by_species),
            "null_p99_max_singular_value": round(self.null_p99_max_singular_value, 6),
            "n_significant_dark_operators": int(self.n_significant_dark_operators),
            "completeness_holds": bool(self.completeness_holds),
            "mean_significant_3cycle_fidelity": round(self.mean_significant_3cycle_fidelity, 6),
            "eigen_operators": list(self.eigen_operators),
            "cycle_holonomy_triangles": list(self.cycle_holonomy_triangles),
        }


class DarkMatterHolonomyTelescope:
    """Multi-species GPA + 3-Cycle Holonomy + 500-Permutation Haar Null in the Dark Complement.

    Given `K >= 3` model families' `75%`-depth hidden matrices `{family: H_all}` (`[N, d_m]`,
    `N >= 64`) on paired unmarked cognitive/structural probes plus each family's Lowdin-
    orthonormalized `18-D` human `(X_6, Z_6, Y_6)` basis `U_human_18` (`[18, d_m]`):
      1. Projects out 100% of `U_human_18` (`max |H_dark @ U_18^T| < 1e-5`).
      2. Reduces each species' centered, row-normalized dark states via SVD to top
         `M = min(N - 4, 36)` principal modes (`V_M^T U_18^T == 0`).
      3. Fits Multi-Species GPA (`rank = min(12, M)`), Closed-Loop 3-Cycle Holonomy across
         independently fitted pairwise Procrustes maps `W_{a->b}`, and a 500-trial
         Row-Permutation Haar Null to detect unnamed Dark-Matter Eigen-Operators `Omega_j`
         exceeding the 99th-percentile null (`p < 0.01`).
    """

    def __init__(
        self,
        n_permutations: int = 500,
        alpha_p: float = 0.01,
        max_pca_modes: int = 36,
        gpa_rank: int = 12,
        gpa_iters: int = 10,
        min_states: int = 64,
        seed: int = 51,
    ) -> None:
        if n_permutations < 20:
            raise ValueError(f"n_permutations must be >= 20, got {n_permutations}")
        self.n_permutations = int(n_permutations)
        self.alpha_p = float(alpha_p)
        self.max_pca_modes = int(max_pca_modes)
        self.gpa_rank = int(gpa_rank)
        self.gpa_iters = int(gpa_iters)
        self.min_states = int(min_states)
        self.seed = int(seed)

    def analyze(
        self,
        species_hidden: Mapping[str, torch.Tensor],
        species_human_18: Mapping[str, torch.Tensor],
        *,
        probe_labels: Optional[Sequence[str]] = None,
    ) -> DarkMatterHolonomyResult:
        """Execute Dark-Matter projection, SVD reduction, GPA, 3-cycle holonomy, and 500-perm null."""
        names = list(species_hidden.keys())
        if len(names) < 3:
            raise ValueError(f"DarkMatterHolonomyTelescope requires K >= 3 model families, got {len(names)}")
        for name in names:
            if name not in species_human_18:
                raise KeyError(f"Missing 18-D human basis U_human_18 for species '{name}'")

        n_states = int(species_hidden[names[0]].shape[0])
        if n_states < self.min_states:
            raise ValueError(f"Expected N >= {self.min_states} paired unmarked states, got N={n_states}")

        m_modes = min(n_states - 4, self.max_pca_modes)
        for name in names:
            h_sp = species_hidden[name]
            u_sp = species_human_18[name]
            if h_sp.ndim != 2 or int(h_sp.shape[0]) != n_states:
                raise ValueError(f"Species '{name}' hidden matrix shape {tuple(h_sp.shape)} != [{n_states}, d]")
            if u_sp.ndim != 2 or int(u_sp.shape[0]) != 18:
                raise ValueError(f"Species '{name}' U_human_18 must have shape [18, d], got {tuple(u_sp.shape)}")
            avail_dark_dim = int(h_sp.shape[1]) - 18
            if avail_dark_dim < 4:
                raise ValueError(f"Species '{name}' width d={h_sp.shape[1]} leaves < 4 dark dimensions")
            m_modes = min(m_modes, avail_dark_dim)

        r_gpa = min(self.gpa_rank, m_modes)
        dark_states: dict[str, torch.Tensor] = {}
        u_orth_map: dict[str, torch.Tensor] = {}
        max_leak_map: dict[str, float] = {}
        dark_energy_frac: dict[str, float] = {}
        v_pca_map: dict[str, torch.Tensor] = {}
        z_reduced_list: list[torch.Tensor] = []

        for name in names:
            h_raw = species_hidden[name].detach().cpu().float()
            u_raw = species_human_18[name].detach().cpu().float()
            h_dark, u_orth, leak = project_out_human_subspace(h_raw, u_raw, max_tol=1e-5)
            dark_states[name] = h_dark
            u_orth_map[name] = u_orth
            max_leak_map[name] = leak

            h_centered_total = h_raw - h_raw.mean(dim=0, keepdim=True)
            h_dark_c = h_dark - h_dark.mean(dim=0, keepdim=True)
            # Re-project centered dark matrix in fp64 for zero mean + < 1e-13 human leakage
            h_dc64 = h_dark_c.to(dtype=torch.float64)
            u64 = u_orth.to(dtype=torch.float64)
            h_dc64 = h_dc64 - (h_dc64 @ u64.T) @ u64
            tot_e = float(h_centered_total.to(dtype=torch.float64).pow(2).sum().clamp_min(1e-12).item())
            drk_e = float(h_dc64.pow(2).sum().item())
            dark_energy_frac[name] = round(min(1.0, drk_e / tot_e), 6)

            # Row-normalize centered dark states and extract top M = min(N - 4, 36) principal dark modes
            x_dark = F.normalize(h_dc64, dim=-1)  # [N, d_m] in fp64
            _, _, vh = torch.linalg.svd(x_dark, full_matrices=False)
            v_m = vh[:m_modes].T  # [d_m, M]
            # Enforce exact orthogonality to U_18 and orthonormalize columns via QR
            for _ in range(2):
                v_m = v_m - u64.T @ (u64 @ v_m)
            v_m_q, _ = torch.linalg.qr(v_m, mode="reduced")  # [d_m, M]
            v_m_leak = float((u64 @ v_m_q).abs().max().item())
            if v_m_leak >= 1e-5:
                raise AssertionError(f"PCA dark basis leaked into U_18 for {name}: {v_m_leak:.3e}")

            z_m = F.normalize((x_dark @ v_m_q).to(dtype=torch.float32), dim=-1)  # [N, M]
            v_pca_map[name] = v_m_q.to(dtype=torch.float32)
            z_reduced_list.append(z_m)

        # Observed Multi-Species GPA on [1, K, N, M]
        z_obs = torch.stack(z_reduced_list, dim=0).unsqueeze(0)  # [1, K, N, M]
        s_obs_t, g_obs_t, q_obs_t = _batched_gpa_singular_values(z_obs, rank=r_gpa, n_iters=self.gpa_iters)
        s_obs = s_obs_t[0]      # [r]
        g_obs = g_obs_t[0]      # [N, r]
        q_obs = q_obs_t[0]      # [K, M, r]

        # Ambient-space Dark-Matter Eigen-Operators Omega^{(m)} = (V_M^{(m)} Q_m)^T in R^{r x d_m}
        omega_by_species: dict[str, torch.Tensor] = {}
        for sp_i, name in enumerate(names):
            om = (v_pca_map[name] @ q_obs[sp_i]).T.contiguous()  # [r, d_m]
            om = F.normalize(om, dim=-1)
            om_leak = float((om.to(dtype=torch.float64) @ u_orth_map[name].to(dtype=torch.float64).T).abs().max().item())
            if om_leak >= 1e-5:
                raise AssertionError(f"Dark operator Omega leaked into U_18 for {name}: {om_leak:.3e}")
            omega_by_species[name] = om

        # Inter-species pairwise profile cosine for each dark operator j = 0 .. r-1
        k_spec = len(names)
        inter_cosines: list[float] = []
        for mode_j in range(r_gpa):
            profiles = [F.normalize(z_reduced_list[sp_i] @ q_obs[sp_i, :, mode_j], dim=0) for sp_i in range(k_spec)]
            pair_vals = [
                float((profiles[a] @ profiles[b]).item())
                for a in range(k_spec)
                for b in range(a + 1, k_spec)
            ]
            inter_cosines.append(float(np.mean(pair_vals)))

        # Closed-Loop 3-Cycle Holonomy across independently fitted pairwise Procrustes maps W_{a->b}
        pair_maps: dict[tuple[int, int], torch.Tensor] = {}
        for a in range(k_spec):
            for b in range(a + 1, k_spec):
                u_ab, _, vh_ab = torch.linalg.svd(z_reduced_list[a].T @ z_reduced_list[b], full_matrices=False)
                w_ab = u_ab @ vh_ab  # [M, M] in O(M)
                pair_maps[(a, b)] = w_ab
                pair_maps[(b, a)] = w_ab.T

        triangles = list(itertools.combinations(range(k_spec), 3))
        op_hol_acc = torch.zeros(r_gpa, dtype=torch.float64)
        triangle_summaries: list[dict[str, Any]] = []
        for a, b, c in triangles:
            qa = q_obs[a]  # [M, r]
            r_cyc = qa.T @ pair_maps[(a, b)] @ pair_maps[(b, c)] @ pair_maps[(c, a)] @ qa  # [r, r]
            diag_vals = torch.diagonal(r_cyc).to(dtype=torch.float64)
            op_hol_acc += diag_vals
            k_top3 = min(3, r_gpa)
            r_top3 = r_cyc[:k_top3, :k_top3]
            tr_top3 = float(torch.trace(r_top3).item() / float(k_top3))
            frob_top3 = float(
                torch.linalg.norm(r_top3 - torch.eye(k_top3), ord="fro").item() / math.sqrt(2.0 * k_top3)
            )
            triangle_summaries.append(
                {
                    "cycle": [names[a], names[b], names[c], names[a]],
                    "top3_trace_fidelity": round(tr_top3, 6),
                    "top3_frobenius_holonomy_error": round(frob_top3, 6),
                    "omega1_cycle_fidelity": round(float(diag_vals[0].item()), 6),
                }
            )
        op_holonomy = (op_hol_acc / float(len(triangles))).tolist()

        # 500-Trial Row-Permutation Haar Null (chunked in batches of 100 for <0.2s CPU execution)
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(self.seed)
        null_sv_chunks: list[torch.Tensor] = []
        z_base = z_obs[0]  # [K, N, M]
        chunk_size = 100
        remaining = self.n_permutations
        while remaining > 0:
            cur_b = min(chunk_size, remaining)
            z_perm = torch.empty((cur_b, k_spec, n_states, m_modes), dtype=torch.float32)
            z_perm[:, 0] = z_base[0].unsqueeze(0).expand(cur_b, -1, -1)
            for sp_i in range(1, k_spec):
                sp_mat = z_base[sp_i]
                for bi in range(cur_b):
                    perm_idx = torch.randperm(n_states, generator=perm_gen)
                    z_perm[bi, sp_i] = sp_mat.index_select(0, perm_idx)
            sv_chunk, _, _ = _batched_gpa_singular_values(z_perm, rank=r_gpa, n_iters=self.gpa_iters)
            null_sv_chunks.append(sv_chunk)
            remaining -= cur_b

        null_sv = torch.cat(null_sv_chunks, dim=0)  # [n_permutations, r]
        null_max_dist = null_sv[:, 0].numpy()
        p99_max = float(np.quantile(null_max_dist, 1.0 - self.alpha_p))
        p99_by_mode = [float(np.quantile(null_sv[:, j].numpy(), 1.0 - self.alpha_p)) for j in range(r_gpa)]
        mean_null_by_mode = [float(null_sv[:, j].mean().item()) for j in range(r_gpa)]

        s_obs_list = [float(x) for x in s_obs.tolist()]
        p_fwer: list[float] = []
        p_marg: list[float] = []
        eigen_ops: list[dict[str, Any]] = []
        sig_count = 0

        for j in range(r_gpa):
            sj = s_obs_list[j]
            pf = float((1 + int((null_sv[:, 0] >= sj).sum().item())) / float(self.n_permutations + 1))
            pm = float((1 + int((null_sv[:, j] >= sj).sum().item())) / float(self.n_permutations + 1))
            # Statistically significant Dark-Matter operator requires beating the 99th-percentile
            # family-wise max-stat Haar permutation threshold (p_fwer < alpha_p and sj > p99_max)
            is_sig = bool(sj > p99_max and pf <= self.alpha_p)
            if is_sig:
                sig_count += 1
            p_fwer.append(pf)
            p_marg.append(pm)

            top_probes_pos: list[dict[str, Any]] = []
            top_probes_neg: list[dict[str, Any]] = []
            if probe_labels is not None and len(probe_labels) == n_states:
                scores_j = g_obs[:, j]
                top_pos_idx = torch.topk(scores_j, k=min(3, n_states)).indices.tolist()
                top_neg_idx = torch.topk(-scores_j, k=min(3, n_states)).indices.tolist()
                top_probes_pos = [
                    {"probe_index": int(idx), "score": round(float(scores_j[idx].item()), 4), "probe": str(probe_labels[idx])}
                    for idx in top_pos_idx
                ]
                top_probes_neg = [
                    {"probe_index": int(idx), "score": round(float(scores_j[idx].item()), 4), "probe": str(probe_labels[idx])}
                    for idx in top_neg_idx
                ]

            eigen_ops.append(
                {
                    "operator": f"Omega_{j + 1}",
                    "rank_index": int(j + 1),
                    "singular_value": round(sj, 6),
                    "null_mean_singular_value": round(mean_null_by_mode[j], 6),
                    "null_p99_marginal": round(p99_by_mode[j], 6),
                    "null_p99_fwer_max": round(p99_max, 6),
                    "snr_over_null_mean": round(sj / max(mean_null_by_mode[j], 1e-8), 4),
                    "p_value_fwer": round(pf, 6),
                    "p_value_marginal": round(pm, 6),
                    "significant_p01": is_sig,
                    "inter_species_cosine": round(inter_cosines[j], 6),
                    "holonomy_3cycle_trace_fidelity": round(float(op_holonomy[j]), 6),
                    "top_positive_probes": top_probes_pos,
                    "top_negative_probes": top_probes_neg,
                }
            )

        if sig_count > 0:
            mean_sig_hol = float(np.mean(op_holonomy[:sig_count]))
        else:
            mean_sig_hol = float(op_holonomy[0]) if op_holonomy else 0.0

        return DarkMatterHolonomyResult(
            species_names=names,
            n_states=n_states,
            pca_modes_m=m_modes,
            gpa_rank=r_gpa,
            n_permutations=self.n_permutations,
            alpha_p=self.alpha_p,
            max_human_leak_by_species=max_leak_map,
            dark_energy_fraction_by_species=dark_energy_frac,
            consensus_space=g_obs,
            omega_vectors_by_species=omega_by_species,
            dark_states_by_species=dark_states,
            singular_values=s_obs_list,
            null_p99_max_singular_value=p99_max,
            null_p99_by_mode=p99_by_mode,
            null_mean_by_mode=mean_null_by_mode,
            p_values_fwer=p_fwer,
            p_values_marginal=p_marg,
            inter_species_cosines=inter_cosines,
            operator_holonomy_3cycle=[float(x) for x in op_holonomy],
            cycle_holonomy_triangles=triangle_summaries,
            mean_significant_3cycle_fidelity=mean_sig_hol,
            n_significant_dark_operators=sig_count,
            completeness_holds=bool(sig_count == 0),
            eigen_operators=eigen_ops,
        )

    @staticmethod
    def register_recipient_dark_operators(
        atlas_result: DarkMatterHolonomyResult,
        recipient_hidden: torch.Tensor,
        recipient_human_18: torch.Tensor,
    ) -> dict[str, Any]:
        """Project out a new recipient model's 18-D human basis and align its Dark Complement to `G_dark`."""
        h_raw = recipient_hidden.detach().cpu().float()
        u_raw = recipient_human_18.detach().cpu().float()
        if int(h_raw.shape[0]) != int(atlas_result.n_states):
            raise ValueError(
                f"Recipient hidden rows {h_raw.shape[0]} != atlas n_states {atlas_result.n_states}"
            )

        h_dark, u_orth, leak = project_out_human_subspace(h_raw, u_raw, max_tol=1e-5)
        h_dc64 = (h_dark - h_dark.mean(dim=0, keepdim=True)).to(dtype=torch.float64)
        u64 = u_orth.to(dtype=torch.float64)
        h_dc64 = h_dc64 - (h_dc64 @ u64.T) @ u64
        x_dark = F.normalize(h_dc64, dim=-1)  # [N, d_rec]

        m_modes = min(atlas_result.pca_modes_m, int(h_raw.shape[1]) - 18)
        _, _, vh = torch.linalg.svd(x_dark, full_matrices=False)
        v_m = vh[:m_modes].T
        for _ in range(2):
            v_m = v_m - u64.T @ (u64 @ v_m)
        v_m_q, _ = torch.linalg.qr(v_m, mode="reduced")  # [d_rec, M]

        z_rec = F.normalize((x_dark @ v_m_q).to(dtype=torch.float64), dim=-1)  # [N, M]
        g_ref = atlas_result.consensus_space.to(dtype=torch.float64)  # [N, r]
        r_gpa = min(int(g_ref.shape[1]), m_modes)
        a_rec, _, bh_rec = torch.linalg.svd(z_rec.T @ g_ref[:, :r_gpa], full_matrices=False)
        q_rec = a_rec[:, :r_gpa] @ bh_rec  # [M, r]

        omega_rec = (v_m_q @ q_rec).T.contiguous()  # [r, d_rec]
        omega_rec = omega_rec / omega_rec.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        om_leak = float((omega_rec @ u64.T).abs().max().item())
        if om_leak >= 1e-5:
            raise AssertionError(f"Recipient Omega leaked into human 18-D subspace: {om_leak:.3e}")

        # Verify consensus alignment cosine on Omega_1
        prof_1 = F.normalize((z_rec @ q_rec[:, 0]).to(dtype=torch.float32), dim=0)
        cons_1 = F.normalize(atlas_result.consensus_space[:, 0].float(), dim=0)
        align_cos_1 = float((prof_1 @ cons_1).item())
        return {
            "omega_vectors": omega_rec.to(dtype=torch.float32),
            "u_human_18_orth": u_orth,
            "max_human_state_leak": leak,
            "max_omega_human_leak": om_leak,
            "omega1_consensus_cosine": align_cos_1,
        }


def decode_dark_modes_with_sae(
    omega_vecs: torch.Tensor | np.ndarray,
    sae_decoder_vecs: torch.Tensor | np.ndarray,
    sae_descriptions: Sequence[str],
    *,
    top_k: int = 5,
    feature_metadata: Optional[Sequence[Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Correlate Dark-Matter Eigen-Operators `Omega_j` against Sparse Autoencoder feature directions.

    Args:
        omega_vecs: `[K_modes, d]` (or `[d]`) Dark-Matter eigen-operator vectors.
        sae_decoder_vecs: `[N_features, d]` SAE decoder directions in the same `d`-D space.
        sae_descriptions: Human feature labels of length `N_features`.
        top_k: Number of top features to return per operator.
        feature_metadata: Optional per-feature metadata dicts (`uid`, `neuronpedia_url`, etc.).
    """
    om_t = torch.as_tensor(omega_vecs, dtype=torch.float32)
    if om_t.ndim == 1:
        om_t = om_t.unsqueeze(0)
    sae_t = torch.as_tensor(sae_decoder_vecs, dtype=torch.float32)
    if sae_t.ndim != 2 or om_t.shape[1] != sae_t.shape[1]:
        raise ValueError(
            f"Shape mismatch: omega_vecs {tuple(om_t.shape)} vs sae_decoder_vecs {tuple(sae_t.shape)}"
        )
    if len(sae_descriptions) != int(sae_t.shape[0]):
        raise ValueError(
            f"Length of sae_descriptions ({len(sae_descriptions)}) != N_features ({sae_t.shape[0]})"
        )

    om_n = F.normalize(om_t, dim=-1)
    sae_n = F.normalize(sae_t, dim=-1)
    cos_mat = om_n @ sae_n.T  # [K_modes, N_features]
    k_eff = min(int(top_k), int(sae_t.shape[0]))

    decoded: list[dict[str, Any]] = []
    for m_idx in range(int(om_n.shape[0])):
        row = cos_mat[m_idx]
        abs_row = row.abs()
        top_abs_idx = torch.topk(abs_row, k=k_eff).indices.tolist()
        top_pos_idx = torch.topk(row, k=k_eff).indices.tolist()

        def _fmt_feat(f_i: int) -> dict[str, Any]:
            c_val = float(row[f_i].item())
            entry: dict[str, Any] = {
                "feature_index": int(f_i),
                "cosine": round(c_val, 6),
                "abs_cosine": round(abs(c_val), 6),
                "polarity": "+" if c_val >= 0.0 else "-",
                "description": str(sae_descriptions[f_i]),
            }
            if feature_metadata is not None and f_i < len(feature_metadata):
                meta = feature_metadata[f_i]
                for key in ("uid", "model_id", "sae_id", "assigned_axis", "neuronpedia_url"):
                    if key in meta:
                        entry[key] = meta[key]
            return entry

        top_abs = [_fmt_feat(i) for i in top_abs_idx]
        top_pos = [_fmt_feat(i) for i in top_pos_idx]
        decoded.append(
            {
                "operator": f"Omega_{m_idx + 1}",
                "max_abs_cosine": round(float(abs_row.max().item()), 6),
                "mean_top_k_abs_cosine": round(float(np.mean([x["abs_cosine"] for x in top_abs])), 6),
                "total_sae_r2_sum": round(float(row.pow(2).sum().item()), 6),
                "top_abs_features": top_abs,
                "top_positive_features": top_pos,
            }
        )
    return decoded


def run_synthetic_dark_matter_demo(
    *,
    seed: int = 51,
    n_states: int = 72,
    n_planted_dark: int = 3,
    n_permutations: int = 500,
) -> dict[str, Any]:
    """Run fast deterministic CPU verification of Dark-Matter Holonomy + 10-sigma Geodesic SO(d) rotation."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    species_dims = {
        "Synthetic-Qwen-2048": 192,
        "Synthetic-SmolLM-2048": 208,
        "Synthetic-Phi4-3072": 240,
        "Synthetic-Mistral-4096": 256,
    }
    planted_names = [
        "latent_open_delimiter_stack_depth",
        "latent_cyclic_constraint_frustration",
        "latent_modular_periodicity_phase",
        "latent_causal_collider_tension",
    ]
    k_dark = max(0, min(int(n_planted_dark), 6))

    # Shared unmarked latent coordinates across N >= 64 states:
    # 18 human coordinates + k_dark unnamed structural coordinates
    z_human_shared = F.normalize(torch.randn(n_states, 18, generator=gen, dtype=torch.float32), dim=0)
    if k_dark > 0:
        t_grid = torch.linspace(0.0, 2.0 * math.pi, steps=n_states, dtype=torch.float32)
        cols = [
            torch.sin(t_grid) + 0.25 * torch.cos(3.0 * t_grid),
            torch.cos(2.0 * t_grid) - 0.20 * torch.sin(t_grid),
            torch.sign(torch.sin(3.0 * t_grid + 0.3)),
            torch.sin(4.0 * t_grid + 0.7),
            torch.cos(5.0 * t_grid - 0.4),
            torch.sin(6.0 * t_grid + 1.1),
        ][:k_dark]
        z_dark_raw = torch.stack(cols, dim=1)
        z_dark_raw = z_dark_raw - z_dark_raw.mean(dim=0, keepdim=True)
        # Orthonormalize shared latent dark profiles across the N states so planted modes are distinct
        q_d, _ = torch.linalg.qr(z_dark_raw, mode="reduced")
        strengths = torch.linspace(2.4, 1.55, steps=k_dark, dtype=torch.float32) * math.sqrt(float(n_states) / 18.0)
        z_dark_shared = q_d * strengths.unsqueeze(0)
    else:
        z_dark_shared = torch.zeros((n_states, 0), dtype=torch.float32)

    species_hidden: dict[str, torch.Tensor] = {}
    species_u18: dict[str, torch.Tensor] = {}
    species_true_dark_dirs: dict[str, torch.Tensor] = {}

    for sp_name, d_m in species_dims.items():
        rand_frame, _ = torch.linalg.qr(torch.randn(d_m, 18 + max(k_dark, 1), generator=gen, dtype=torch.float64))
        frame32 = rand_frame.to(dtype=torch.float32)
        u_18 = frame32[:, :18].T.contiguous()  # [18, d_m]
        u_dark_true = frame32[:, 18 : 18 + k_dark].T.contiguous()  # [k_dark, d_m]
        noise = 0.28 * torch.randn(n_states, d_m, generator=gen, dtype=torch.float32) / math.sqrt(float(d_m) / 36.0)
        h_m = (z_human_shared * 3.2) @ u_18 + noise
        if k_dark > 0:
            h_m = h_m + z_dark_shared @ u_dark_true
        species_hidden[sp_name] = h_m
        species_u18[sp_name] = u_18
        species_true_dark_dirs[sp_name] = u_dark_true

    probe_labels = [
        f"unmarked_structural_probe_{i:02d}_family_{(i % 6) + 1}"
        for i in range(n_states)
    ]
    telescope = DarkMatterHolonomyTelescope(
        n_permutations=n_permutations,
        alpha_p=0.01,
        max_pca_modes=36,
        gpa_rank=10,
        gpa_iters=10,
        seed=seed,
    )
    res_planted = telescope.analyze(species_hidden, species_u18, probe_labels=probe_labels)

    # Pure-noise Dark Complement control (k_dark = 0) verifying zero false positives
    noise_hidden: dict[str, torch.Tensor] = {}
    for sp_name, d_m in species_dims.items():
        u_18 = species_u18[sp_name]
        pure_noise = torch.randn(n_states, d_m, generator=gen, dtype=torch.float32)
        noise_hidden[sp_name] = (z_human_shared * 3.0) @ u_18 + pure_noise
    res_null = telescope.analyze(noise_hidden, species_u18)

    # Build synthetic SAE dictionary on Synthetic-Mistral-4096 (d=256) with planted dark features
    d_ref = species_dims["Synthetic-Mistral-4096"]
    n_sae = 128
    sae_vecs = F.normalize(torch.randn(n_sae, d_ref, generator=gen, dtype=torch.float32), dim=-1)
    sae_descs = [f"background lexical token cluster #{i}" for i in range(n_sae)]
    true_mistral_dark = species_true_dark_dirs["Synthetic-Mistral-4096"]
    for idx in range(k_dark):
        label = planted_names[idx % len(planted_names)]
        sae_vecs[idx] = F.normalize(0.92 * true_mistral_dark[idx] + 0.08 * sae_vecs[idx], dim=-1)
        sae_descs[idx] = f"structural invariant: {label}"

    sae_decoded = decode_dark_modes_with_sae(
        res_planted.omega_vectors_by_species["Synthetic-Mistral-4096"][: max(k_dark, 2)],
        sae_vecs,
        sae_descs,
        top_k=3,
    )

    rotator = GeodesicSODRotator(gamma_step=DEFAULT_GAMMA_STEP, psi_max=DEFAULT_PSI_MAX_RAD)
    geodesic_check = rotator.verify_norm_conservation(
        d=512,
        n_states=64,
        alphas=(0.0, 2.0, 4.0, 6.0, 8.0, 10.0),
        seed=seed,
    )

    return {
        "tool": "cufflink-dark-matter",
        "mode": "synthetic_dark_matter_and_geodesic_10sigma_demo",
        "planted_dark_operators": int(k_dark),
        "planted_telescope_result": res_planted.to_summary_dict(),
        "pure_noise_null_control": {
            "n_significant_dark_operators": int(res_null.n_significant_dark_operators),
            "completeness_holds": bool(res_null.completeness_holds),
            "leading_singular_value": round(res_null.singular_values[0], 6),
            "null_p99_fwer_max": round(res_null.null_p99_max_singular_value, 6),
            "leading_p_value_fwer": round(res_null.p_values_fwer[0], 6),
        },
        "sae_dark_mode_decoding": sae_decoded,
        "geodesic_10sigma_verification": geodesic_check,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cufflink-dark-matter",
        description="Dark-Matter Holonomy Telescope and Norm-Preserving SO(d) Geodesic 10-Sigma Rotator.",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run fast CPU synthetic 4-species Dark-Matter Holonomy + 10-sigma Geodesic verification.",
    )
    parser.add_argument(
        "--verify-geodesic",
        action="store_true",
        help="Run standalone 4,096-D SO(d) geodesic norm conservation sweep across [0, 10 sigma].",
    )
    parser.add_argument(
        "--n-planted",
        type=int,
        default=3,
        help="Number of planted cross-species dark operators for --demo-synthetic (default: 3).",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=500,
        help="Number of row-permutation Haar null trials (default: 500).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON file path.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.demo_synthetic:
        payload = run_synthetic_dark_matter_demo(
            n_planted_dark=int(args.n_planted),
            n_permutations=int(args.n_permutations),
        )
    elif args.verify_geodesic:
        rotator = GeodesicSODRotator()
        payload = {
            "tool": "cufflink-dark-matter",
            "mode": "verify_geodesic_10sigma",
            "geodesic_10sigma_verification": rotator.verify_norm_conservation(d=4096, n_states=64),
        }
    else:
        parser.error("Specify --demo-synthetic or --verify-geodesic.")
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
