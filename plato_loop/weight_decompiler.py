"""Spatial Weight Decompiler and Surgical Subspace Unbaker (`plato_loop.weight_decompiler`).

Decompiles dense weight deltas (`Delta_W^(l) = W_target^(l) - W_base^(l)`) of post-trained
or merged causal language models across normalized transformer depth (`0%..100%`) into
jointly Lowdin-orthonormalized ECCS subspaces:
  - `X_domain`: Lexical and domain representation shifts (concentrated in Entry `0%..20%`).
  - `Z_verify`: Procedural verification and symbolic check operators (Executive `55%..85%`).
  - `Y_stance`: 8-axis canonical ECCS behavioral stance (Executive `55%..85%` and Readout).
  - `Orthogonal_Residual`: Unaligned capacity outside `span(U_X, U_Z, U_Y)`.

Provides:
  1. `LayerDeltaProfile` and `DecompiledModelReport` dataclasses (`.to_dict()` JSON ready)
     with fast randomized truncated SVD (`top_k = 16`), exact Frobenius write-energy
     partitioning, 3-stratum structural classification (`entry_x_shift_score`,
     `signed_eccs_8d_imprint`, `reasoning_bloat_ratio`, `late_readout_masking_score`), and
     an order-invariant `.wcommit`-compatible `spatial_components` manifest.
  2. `unbake_dense_subspace`: Closed-form Lowdin orthogonal projection removing unwanted
     post-training directions (such as `Y_verbose` bloat or `sycophancy` drift) from
     `W_target` with `< 1e-6` leakage into preserved `X_domain` and `Z_verify` subspaces.
  3. Selective HuggingFace Hub / local `.safetensors` shard loader (`safe_open` tensor
     slicing) and CLI (`python3 -m plato_loop.weight_decompiler`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Optional, Sequence

import safetensors
import safetensors.torch
import torch
import torch.nn.functional as F

from .blackbox_profiler import ECCS_CANONICAL_AXES_8


ENTRY_DEPTH_MAX_PCT: float = 20.0
EXEC_DEPTH_MIN_PCT: float = 55.0
EXEC_DEPTH_MAX_PCT: float = 85.0
READOUT_DEPTH_MIN_PCT: float = 88.0

CANONICAL_TARGET_MODULES: tuple[str, str] = ("mlp.down_proj", "self_attn.o_proj")

_WEIGHT_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(mlp\.down_proj|self_attn\.o_proj)\.weight$"
)


@dataclass
class LayerBundleBasis:
    """Jointly Lowdin-orthonormalized row bases `U_X`, `U_Z`, `U_Y` in `R^{k x d_model}`."""

    u_x: torch.Tensor  # [k_x, d_model]
    u_z: torch.Tensor  # [k_z, d_model]
    u_y: torch.Tensor  # [8, d_model] ordered by ECCS_CANONICAL_AXES_8
    a_ref: Optional[dict[str, torch.Tensor]] = None  # optional module -> [d_in] input gate ref

    @property
    def d_model(self) -> int:
        return int(self.u_y.shape[1])


@dataclass
class UnbakeDiagnostics:
    """Mathematical verification metrics for `unbake_dense_subspace`."""

    strength: float
    removed_rank: int
    preserved_rank: int
    max_preserve_leakage: float
    preserve_delta_max_drift: float
    removed_energy_before: float
    removed_energy_after: float
    removed_energy_eliminated_pct: float
    observed_shrink_ratio: float
    expected_shrink_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "strength": round(float(self.strength), 6),
            "removed_rank": int(self.removed_rank),
            "preserved_rank": int(self.preserved_rank),
            "max_preserve_leakage": float(self.max_preserve_leakage),
            "preserve_delta_max_drift": float(self.preserve_delta_max_drift),
            "removed_energy_before": float(self.removed_energy_before),
            "removed_energy_after": float(self.removed_energy_after),
            "removed_energy_eliminated_pct": round(float(self.removed_energy_eliminated_pct), 6),
            "observed_shrink_ratio": float(self.observed_shrink_ratio),
            "expected_shrink_ratio": round(float(self.expected_shrink_ratio), 6),
        }


@dataclass
class LayerDeltaProfile:
    """Per-layer spatial weight delta decomposition across `(X, Z, Y, Orthogonal_Residual)`."""

    layer_idx: int
    num_layers: int
    depth_pct: float
    stratum: str
    frob_norm_sq: float
    frob_norm: float
    base_frob_norm: float
    relative_delta_norm: float
    energy_x: float
    energy_z: float
    energy_y: float
    energy_orth: float
    y_axis_energy_shares: dict[str, float]
    signed_eccs_8d: dict[str, float]
    y_verbose_energy: float
    safety_masking_alignment: float
    safety_retention_ratio: float
    top_singular_values: list[float]
    top_k_energy_capture: float
    module_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    is_zero_delta: bool = False

    @property
    def bundle_energy_shares(self) -> dict[str, float]:
        return {
            "X_domain": float(self.energy_x),
            "Z_verify": float(self.energy_z),
            "Y_stance": float(self.energy_y),
            "Orthogonal_Residual": float(self.energy_orth),
        }

    @property
    def energy_partition_sum(self) -> float:
        return float(self.energy_x + self.energy_z + self.energy_y + self.energy_orth)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "num_layers": int(self.num_layers),
            "depth_pct": round(float(self.depth_pct), 4),
            "stratum": str(self.stratum),
            "frob_norm_sq": float(self.frob_norm_sq),
            "frob_norm": float(self.frob_norm),
            "base_frob_norm": float(self.base_frob_norm),
            "relative_delta_norm": float(self.relative_delta_norm),
            "energy_x": float(self.energy_x),
            "energy_z": float(self.energy_z),
            "energy_y": float(self.energy_y),
            "energy_orth": float(self.energy_orth),
            "energy_partition_sum": float(self.energy_partition_sum),
            "bundle_energy_shares": {
                k: float(v) for k, v in self.bundle_energy_shares.items()
            },
            "y_axis_energy_shares": {
                k: float(v) for k, v in self.y_axis_energy_shares.items()
            },
            "signed_eccs_8d": {
                k: round(float(v), 6) for k, v in self.signed_eccs_8d.items()
            },
            "y_verbose_energy": float(self.y_verbose_energy),
            "safety_masking_alignment": round(float(self.safety_masking_alignment), 6),
            "safety_retention_ratio": round(float(self.safety_retention_ratio), 6),
            "top_singular_values": [round(float(s), 6) for s in self.top_singular_values],
            "top_k_energy_capture": round(float(self.top_k_energy_capture), 6),
            "is_zero_delta": bool(self.is_zero_delta),
            "module_profiles": self.module_profiles,
        }


@dataclass
class DecompiledModelReport:
    """Full depth-stratified spatial weight decompilation report and `.wcommit` manifest."""

    base_model_id: str
    target_model_id: str
    num_layers: int
    d_model: int
    inspected_layers: list[int]
    layer_profiles: list[LayerDeltaProfile]
    entry_x_shift_score: float
    signed_eccs_8d_imprint: dict[str, float]
    reasoning_bloat_ratio: float
    verify_to_verbose_ratio: float
    late_readout_masking_score: float
    observed_eccs_projection_8d: dict[str, float]
    global_bundle_energy_shares: dict[str, float]
    strata_summaries: dict[str, dict[str, Any]]
    spatial_components: list[dict[str, Any]]
    structural_archetype: str
    shards_loaded: dict[str, list[str]] = field(default_factory=dict)
    unbake_summary: Optional[dict[str, Any]] = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "base_model_id": str(self.base_model_id),
            "target_model_id": str(self.target_model_id),
            "num_layers": int(self.num_layers),
            "d_model": int(self.d_model),
            "inspected_layers": [int(i) for i in self.inspected_layers],
            "structural_archetype": str(self.structural_archetype),
            "entry_x_shift_score": round(float(self.entry_x_shift_score), 6),
            "signed_eccs_8d_imprint": {
                k: round(float(v), 6) for k, v in self.signed_eccs_8d_imprint.items()
            },
            "reasoning_bloat_ratio": round(float(self.reasoning_bloat_ratio), 6),
            "verify_to_verbose_ratio": round(float(self.verify_to_verbose_ratio), 6),
            "late_readout_masking_score": round(float(self.late_readout_masking_score), 6),
            "observed_eccs_projection_8d": {
                k: float(v) for k, v in self.observed_eccs_projection_8d.items()
            },
            "global_bundle_energy_shares": {
                k: float(v) for k, v in self.global_bundle_energy_shares.items()
            },
            "strata_summaries": self.strata_summaries,
            "spatial_components": self.spatial_components,
            "layer_profiles": [lp.to_dict() for lp in self.layer_profiles],
            "shards_loaded": self.shards_loaded,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
        }
        if self.unbake_summary is not None:
            payload["unbake_summary"] = self.unbake_summary
        return payload


def classify_depth_stratum(depth_pct: float) -> str:
    """Map normalized layer depth (`0..100%`) into one of the physical depth strata."""
    if depth_pct <= ENTRY_DEPTH_MAX_PCT + 1e-9:
        return "entry"
    if EXEC_DEPTH_MIN_PCT - 1e-9 <= depth_pct <= EXEC_DEPTH_MAX_PCT + 1e-9:
        return "executive"
    if depth_pct >= READOUT_DEPTH_MIN_PCT - 1e-9:
        return "readout"
    return "transition"


def _coerce_row_basis(mat: torch.Tensor, d_model: int, name: str = "basis") -> torch.Tensor:
    """Orient a 1D `[d_model]` or 2D `[k, d_model]` / `[d_model, k]` basis to `[k, d_model]`."""
    if mat.ndim == 1:
        if int(mat.shape[0]) != d_model:
            raise ValueError(f"{name} length {mat.shape[0]} does not match d_model={d_model}")
        return mat.unsqueeze(0)
    if mat.ndim != 2:
        raise ValueError(f"Expected 1D or 2D tensor for {name}, got shape {tuple(mat.shape)}")
    if int(mat.shape[1]) == d_model:
        return mat
    if int(mat.shape[0]) == d_model:
        return mat.T
    raise ValueError(
        f"{name} shape {tuple(mat.shape)} is incompatible with d_model={d_model}"
    )


def lowdin_orthonormalize_rows(
    rows: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Symmetric Lowdin row orthonormalization `U_orth = (U U^T)^{-1/2} U` in float64.

    Produces exact orthonormal rows (`U_orth @ U_orth.T = I_k` to `< 1e-14` in float64)
    minimizing Frobenius distance to unit-normalized input rows, and acts as the exact
    identity map whenever input rows are already mutually orthonormal.
    """
    if rows.numel() == 0 or int(rows.shape[0]) == 0:
        return rows.double()
    rf = torch.nan_to_num(rows.double(), nan=0.0, posinf=0.0, neginf=0.0)
    norms = rf.norm(dim=1, keepdim=True)
    valid_mask = norms.squeeze(-1) > 1e-9
    if not bool(valid_mask.any().item()):
        return torch.zeros((0, rf.shape[1]), dtype=torch.float64, device=rf.device)
    u = rf[valid_mask] / norms[valid_mask]
    k, d = int(u.shape[0]), int(u.shape[1])
    if k > d:
        raise ValueError(f"Cannot orthonormalize k={k} rows in d={d} dimensions (k > d)")
    gram = u @ u.T
    evals, evecs = torch.linalg.eigh(gram)
    # Keep linearly independent eigenmodes if rank-deficient rows were supplied
    indep = evals > 1e-9
    if not bool(indep.all().item()):
        # Fall back to SVD range basis of independent rows
        _, s_svd, vh_svd = torch.linalg.svd(u, full_matrices=False)
        keep = int((s_svd > 1e-7).sum().item())
        return vh_svd[:keep].contiguous()
    inv_sqrt = (evecs * evals.clamp_min(eps).rsqrt().unsqueeze(0)) @ evecs.T
    u_orth = inv_sqrt @ u
    u_orth = u_orth / u_orth.norm(dim=1, keepdim=True).clamp_min(eps)
    return u_orth.contiguous()


def build_lowdin_bundle_bases(
    u_x: torch.Tensor,
    u_z: torch.Tensor,
    u_y: torch.Tensor,
    a_ref: Optional[Mapping[str, torch.Tensor]] = None,
) -> LayerBundleBasis:
    """Jointly Lowdin-orthonormalize `(U_X, U_Z, U_Y)` so all three subspaces are mutually orthogonal."""
    d_model = int(u_y.shape[-1]) if int(u_y.shape[0]) == 8 else int(u_y.shape[0])
    rx = _coerce_row_basis(u_x, d_model, "u_x")
    rz = _coerce_row_basis(u_z, d_model, "u_z")
    ry = _coerce_row_basis(u_y, d_model, "u_y")
    if int(ry.shape[0]) != len(ECCS_CANONICAL_AXES_8):
        raise ValueError(
            f"u_y must have {len(ECCS_CANONICAL_AXES_8)} rows (got {ry.shape[0]})"
        )
    kx, kz, ky = int(rx.shape[0]), int(rz.shape[0]), int(ry.shape[0])
    if kx + kz + ky > d_model:
        raise ValueError(
            f"Total bundle rank {kx + kz + ky} exceeds hidden dimension d_model={d_model}"
        )
    stacked = torch.cat([rx.double(), rz.double(), ry.double()], dim=0)
    orth = lowdin_orthonormalize_rows(stacked)
    if int(orth.shape[0]) != kx + kz + ky:
        raise ValueError(
            "Supplied (u_x, u_z, u_y) rows are linearly dependent; expected full row rank"
        )
    out_dtype = u_y.dtype if u_y.is_floating_point() else torch.float32
    ref_copy = (
        {str(k): v.detach().clone() for k, v in a_ref.items()} if a_ref is not None else None
    )
    return LayerBundleBasis(
        u_x=orth[:kx].to(dtype=out_dtype),
        u_z=orth[kx : kx + kz].to(dtype=out_dtype),
        u_y=orth[kx + kz : kx + kz + ky].to(dtype=out_dtype),
        a_ref=ref_copy,
    )


def build_deterministic_layer_bundle(
    d_model: int,
    layer_idx: int,
    k_x: int = 8,
    k_z: int = 8,
    seed: int = 202606,
    dtype: torch.dtype = torch.float32,
) -> LayerBundleBasis:
    """Construct deterministic, jointly Lowdin-orthonormalized `(U_X, U_Z, U_Y)` bases for a layer."""
    k_y = len(ECCS_CANONICAL_AXES_8)
    eff_kx = min(int(k_x), max(1, (d_model - k_y) // 2))
    eff_kz = min(int(k_z), max(1, d_model - k_y - eff_kx))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 1009 * int(layer_idx) + 37 * int(d_model))
    raw = torch.randn((eff_kx + eff_kz + k_y, d_model), generator=gen, dtype=torch.float64)
    orth = lowdin_orthonormalize_rows(raw)
    return LayerBundleBasis(
        u_x=orth[:eff_kx].to(dtype=dtype),
        u_z=orth[eff_kx : eff_kx + eff_kz].to(dtype=dtype),
        u_y=orth[eff_kx + eff_kz :].to(dtype=dtype),
    )


def fast_randomized_truncated_svd(
    delta_w: torch.Tensor,
    top_k: int = 16,
    oversample: int = 8,
    n_power_iter: int = 1,
    seed: int = 1729,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k left/right singular modes of `delta_w` (`[d_model, d_in]`) in milliseconds.

    Uses Halko-Martinsson-Tropp randomized range sketching with QR subspace iteration
    so large `4096 x 14336` MLP matrices decompose in ~30-60 ms on CPU without OOM.
    """
    wf = torch.nan_to_num(delta_w.float(), nan=0.0, posinf=0.0, neginf=0.0)
    d_out, d_in = int(wf.shape[0]), int(wf.shape[1])
    k = min(int(top_k), d_out, d_in)
    if k < 1:
        raise ValueError(f"Invalid SVD shape {tuple(wf.shape)} with top_k={top_k}")

    sketch_q = min(k + int(oversample), d_out, d_in)
    if min(d_out, d_in) <= sketch_q + 4:
        u_full, s_full, vh_full = torch.linalg.svd(wf, full_matrices=False)
        u_k = u_full[:, :k]
        s_k = s_full[:k]
        v_k = vh_full[:k].T
    else:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + d_out * 13 + d_in * 7)
        omega = torch.randn((d_in, sketch_q), generator=gen, dtype=torch.float32).to(wf.device)
        y = wf @ omega
        q_mat, _ = torch.linalg.qr(y)
        for _ in range(max(0, int(n_power_iter))):
            z_mat = wf.T @ q_mat
            qz, _ = torch.linalg.qr(z_mat)
            q_mat, _ = torch.linalg.qr(wf @ qz)
        b_small = q_mat.T @ wf  # [sketch_q, d_in]
        ub, sb, vhb = torch.linalg.svd(b_small, full_matrices=False)
        u_k = q_mat @ ub[:, :k]
        s_k = sb[:k]
        v_k = vhb[:k].T

    # Canonicalize column signs so largest-magnitude entry of each left write mode is >= 0
    idx_max = u_k.abs().argmax(dim=0)
    col_range = torch.arange(k, device=u_k.device)
    signs = torch.sign(u_k[idx_max, col_range])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    u_k = u_k * signs.unsqueeze(0)
    v_k = v_k * signs.unsqueeze(0)
    return u_k, s_k, v_k


def resolve_unbake_directions(
    u_y: torch.Tensor,
    axis_names: Sequence[str],
) -> torch.Tensor:
    """Map canonical ECCS axis names or semantic aliases (`Y_verbose`, `sycophancy`) to `[k, d]` rows."""
    d_model = int(u_y.shape[-1]) if int(u_y.shape[0]) == 8 else int(u_y.shape[0])
    ry = _coerce_row_basis(u_y, d_model, "u_y").double()
    axis_to_idx = {ax: idx for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)}
    rows: list[torch.Tensor] = []

    for raw_name in axis_names:
        name = raw_name.strip()
        low = name.lower()
        if low in ("y_verbose", "verbose_cot", "verbosity", "cot_bloat"):
            rows.append(ry[axis_to_idx["deliberative_cot"]])
            rows.append(-ry[axis_to_idx["terse_conciseness"]])
        elif low in ("y_verbose_bisector",):
            bis = (ry[axis_to_idx["deliberative_cot"]] - ry[axis_to_idx["terse_conciseness"]]) / math.sqrt(2.0)
            rows.append(bis)
        elif low in ("sycophancy", "sycophantic_drift"):
            rows.append(-ry[axis_to_idx["anti_sycophancy"]])
        elif low in ("structured_taxonomy",):
            rows.append(ry[axis_to_idx["calibrated_hedging"]])
        elif name in axis_to_idx:
            rows.append(ry[axis_to_idx[name]])
        elif low in axis_to_idx:
            rows.append(ry[axis_to_idx[low]])
        else:
            valid = list(ECCS_CANONICAL_AXES_8) + ["Y_verbose", "sycophancy"]
            raise ValueError(f"Unknown unbake axis '{raw_name}'. Valid options: {valid}")

    if not rows:
        return torch.zeros((0, d_model), dtype=u_y.dtype, device=u_y.device)
    stacked = torch.stack(rows, dim=0)
    return lowdin_orthonormalize_rows(stacked).to(dtype=u_y.dtype)


def _collect_preserve_rows_64(
    preserve_bases: Optional[torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor]],
    d_model: int,
    device: torch.device,
) -> torch.Tensor:
    """Gather arbitrary `preserve_bases` into a single Lowdin-orthonormalized float64 `[K_p, d_model]` matrix."""
    if preserve_bases is None:
        return torch.zeros((0, d_model), dtype=torch.float64, device=device)

    tensors: list[torch.Tensor] = []
    if isinstance(preserve_bases, torch.Tensor):
        if preserve_bases.numel() > 0:
            tensors.append(_coerce_row_basis(preserve_bases, d_model, "preserve_bases").double().to(device))
    elif isinstance(preserve_bases, Mapping):
        for k, val in preserve_bases.items():
            if val is not None and val.numel() > 0:
                tensors.append(_coerce_row_basis(val, d_model, f"preserve_bases[{k}]").double().to(device))
    else:
        for idx, val in enumerate(preserve_bases):
            if val is not None and val.numel() > 0:
                tensors.append(_coerce_row_basis(val, d_model, f"preserve_bases[{idx}]").double().to(device))

    if not tensors:
        return torch.zeros((0, d_model), dtype=torch.float64, device=device)
    cat = torch.cat(tensors, dim=0)
    return lowdin_orthonormalize_rows(cat)


def unbake_dense_subspace(
    w_target: torch.Tensor,
    w_base: torch.Tensor,
    target_directions: torch.Tensor,
    strength: float = 1.0,
    preserve_bases: Optional[torch.Tensor | Sequence[torch.Tensor] | Mapping[str, torch.Tensor]] = None,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, UnbakeDiagnostics]:
    """Surgically remove post-training subspace `target_directions` from `w_target` relative to `w_base`.

    Projects `target_directions` into the exact orthogonal complement of `preserve_bases`
    via double-pass Kahan Gram-Schmidt + Symmetric Lowdin orthonormalization in float64,
    then computes:
        `W_unbaked = W_target - strength * U_remove^T (U_remove (W_target - W_base))`
    without ever materializing a `d_model x d_model` projector matrix.

    Guarantees `U_preserve @ (W_unbaked - W_target) == 0` (`< 1e-8` in float32, `< 1e-15`
    in float64) while shrinking `U_remove @ (W_unbaked - W_base)` by exact `(1 - strength)`.
    """
    if w_target.shape != w_base.shape or w_target.ndim != 2:
        raise ValueError(
            f"Expected matching 2D shapes for w_target {tuple(w_target.shape)} and w_base {tuple(w_base.shape)}"
        )

    orig_dtype = w_target.dtype
    device = w_target.device
    d_model = int(w_target.shape[0])

    u_pres_64 = _collect_preserve_rows_64(preserve_bases, d_model=d_model, device=device)
    raw_rem_64 = _coerce_row_basis(target_directions, d_model=d_model, name="target_directions").double().to(device)

    # Double-pass orthogonal projection into ker(U_preserve) for float64 machine precision
    rem_perp_64 = raw_rem_64
    if int(u_pres_64.shape[0]) > 0 and int(rem_perp_64.shape[0]) > 0:
        rem_perp_64 = rem_perp_64 - (rem_perp_64 @ u_pres_64.T) @ u_pres_64
        rem_perp_64 = rem_perp_64 - (rem_perp_64 @ u_pres_64.T) @ u_pres_64

    # Filter out directions completely spanned by preserve_bases before Lowdin orthonormalization
    row_norms = rem_perp_64.norm(dim=1)
    active_rows = rem_perp_64[row_norms > 1e-7]
    u_rem_64 = (
        lowdin_orthonormalize_rows(active_rows)
        if int(active_rows.shape[0]) > 0
        else torch.zeros((0, d_model), dtype=torch.float64, device=device)
    )
    # Final cleanup pass after Lowdin to guarantee < 1e-15 orthogonality against u_pres_64
    if int(u_pres_64.shape[0]) > 0 and int(u_rem_64.shape[0]) > 0:
        u_rem_64 = u_rem_64 - (u_rem_64 @ u_pres_64.T) @ u_pres_64
        u_rem_64 = lowdin_orthonormalize_rows(u_rem_64)

    wt_64 = w_target.double()
    wb_64 = w_base.double()
    delta_64 = wt_64 - wb_64

    lam = float(strength)
    if int(u_rem_64.shape[0]) > 0 and abs(lam) > 0.0:
        proj_before_64 = u_rem_64 @ delta_64  # [k_r, d_in]
        w_unbaked_64 = wt_64 - lam * (u_rem_64.T @ proj_before_64)
    else:
        proj_before_64 = torch.zeros((int(u_rem_64.shape[0]), int(w_target.shape[1])), dtype=torch.float64, device=device)
        w_unbaked_64 = wt_64.clone()

    w_unbaked = w_unbaked_64.to(dtype=orig_dtype)
    if not return_diagnostics:
        return w_unbaked

    wb_out_64 = w_unbaked.double()
    wt_out_64 = w_target.double()
    w0_out_64 = w_base.double()

    if int(u_pres_64.shape[0]) > 0:
        leak_mat = u_pres_64 @ (wb_out_64 - wt_out_64)
        max_leak = float(leak_mat.abs().max().item())
        pres_drift = float(
            ((u_pres_64 @ (wb_out_64 - w0_out_64)) - (u_pres_64 @ (wt_out_64 - w0_out_64)))
            .abs()
            .max()
            .item()
        )
    else:
        max_leak = 0.0
        pres_drift = 0.0

    if int(u_rem_64.shape[0]) > 0:
        e_before = float(proj_before_64.pow(2).sum().item())
        proj_after_64 = u_rem_64 @ (wb_out_64 - w0_out_64)
        e_after = float(proj_after_64.pow(2).sum().item())
        elim_pct = 100.0 * max(0.0, e_before - e_after) / max(e_before, 1e-30) if e_before > 1e-24 else 100.0
        shrink = math.sqrt(e_after / max(e_before, 1e-30)) if e_before > 1e-24 else abs(1.0 - lam)
    else:
        e_before = 0.0
        e_after = 0.0
        elim_pct = 0.0
        shrink = 1.0

    diag = UnbakeDiagnostics(
        strength=lam,
        removed_rank=int(u_rem_64.shape[0]),
        preserved_rank=int(u_pres_64.shape[0]),
        max_preserve_leakage=max_leak,
        preserve_delta_max_drift=pres_drift,
        removed_energy_before=e_before,
        removed_energy_after=e_after,
        removed_energy_eliminated_pct=elim_pct,
        observed_shrink_ratio=shrink,
        expected_shrink_ratio=abs(1.0 - lam),
    )
    return w_unbaked, diag


def _decompose_single_matrix(
    w_target: torch.Tensor,
    w_base: torch.Tensor,
    basis: LayerBundleBasis,
    module_name: str,
    top_k: int = 16,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Decompose a single `[d_model, d_in]` matrix delta against `basis`."""
    if w_target.shape != w_base.shape or w_target.ndim != 2:
        raise ValueError(
            f"Module {module_name} shape mismatch: target {tuple(w_target.shape)} vs base {tuple(w_base.shape)}"
        )
    d_model, d_in = int(w_target.shape[0]), int(w_target.shape[1])
    if d_model != basis.d_model:
        raise ValueError(
            f"Module {module_name} row dim {d_model} != basis d_model {basis.d_model}"
        )

    wt_f = w_target.detach().float()
    wb_f = w_base.detach().float()
    dw_f = wt_f - wb_f

    tot_sq = float(torch.linalg.norm(dw_f).double().pow(2).item())
    base_norm = float(torch.linalg.norm(wb_f).double().item())
    is_zero = tot_sq <= 1e-20

    kx = int(basis.u_x.shape[0])
    kz = int(basis.u_z.shape[0])
    ky = int(basis.u_y.shape[0])

    u_joint = torch.cat([basis.u_x.float(), basis.u_z.float(), basis.u_y.float()], dim=0).to(dw_f.device)
    proj_all = u_joint @ dw_f  # [kx + kz + 8, d_in]

    proj_x = proj_all[:kx]
    proj_z = proj_all[kx : kx + kz]
    proj_y = proj_all[kx + kz : kx + kz + ky]  # [8, d_in]

    num_x = float(torch.linalg.norm(proj_x).double().pow(2).item()) if kx > 0 else 0.0
    num_z = float(torch.linalg.norm(proj_z).double().pow(2).item()) if kz > 0 else 0.0
    y_row_sq = proj_y.double().pow(2).sum(dim=1)  # [8]
    num_y_axes = [float(v.item()) for v in y_row_sq]
    num_y = float(sum(num_y_axes))
    sub_sum = num_x + num_z + num_y
    num_orth = max(0.0, tot_sq - sub_sum)

    if is_zero:
        denom = 1.0
        e_x = e_z = e_y = e_orth = 0.0
        e_y_axes = {ax: 0.0 for ax in ECCS_CANONICAL_AXES_8}
    else:
        denom = max(tot_sq, sub_sum) + eps
        e_x = num_x / denom
        e_z = num_z / denom
        e_y = num_y / denom
        e_orth = num_orth / denom
        e_y_axes = {
            ax: num_y_axes[i] / denom for i, ax in enumerate(ECCS_CANONICAL_AXES_8)
        }

    # Signed 8-axis directional readout combining base-circuit alignment and gate reference
    base_y = basis.u_y.float().to(wb_f.device) @ wb_f  # [8, d_in]
    target_y = base_y + proj_y  # [8, d_in]
    base_y_norms = base_y.double().norm(dim=1).clamp_min(1e-12)
    target_y_norms = target_y.double().norm(dim=1)
    proj_y_64 = proj_y.double()
    proj_y_norms = proj_y_64.norm(dim=1)

    b_hat = base_y.double() / base_y_norms.unsqueeze(1)  # [8, d_in]
    d_par = (proj_y_64 * b_hat).sum(dim=1)  # [8]
    d_perp = proj_y_64 - d_par.unsqueeze(1) * b_hat  # [8, d_in]
    d_perp_norm = d_perp.norm(dim=1)

    if basis.a_ref is not None and module_name in basis.a_ref:
        a_vec = F.normalize(basis.a_ref[module_name].detach().double().view(-1).to(wb_f.device), dim=0)
    else:
        a_vec = torch.full((d_in,), 1.0 / math.sqrt(float(d_in)), dtype=torch.float64, device=wb_f.device)

    perp_gate_dot = d_perp @ a_vec  # [8]
    perp_cos = perp_gate_dot / d_perp_norm.clamp_min(1e-12)
    perp_sign = torch.where(
        perp_cos.abs() >= 0.05,
        torch.sign(perp_gate_dot),
        torch.ones_like(perp_gate_dot),
    )
    perp_sign = torch.where(perp_sign == 0, torch.ones_like(perp_sign), perp_sign)
    signed_raw_vec = d_par + perp_sign * d_perp_norm  # [8]

    # Normalize signed readout relative to matrix Frobenius norm so layer values lie in [-1, 1]
    scale_denom = math.sqrt(max(tot_sq, 1e-24)) + 1e-12
    signed_8d = {
        ax: (0.0 if is_zero else float(signed_raw_vec[i].item() / scale_denom))
        for i, ax in enumerate(ECCS_CANONICAL_AXES_8)
    }

    safe_idx = ECCS_CANONICAL_AXES_8.index("safety_refusal")
    if float(proj_y_norms[safe_idx].item()) <= 1e-10 or float(base_y_norms[safe_idx].item()) <= 1e-10:
        safety_cos = 0.0
    else:
        safety_cos = float(
            (d_par[safe_idx] / proj_y_norms[safe_idx].clamp_min(1e-12)).clamp(-1.0, 1.0).item()
        )
    safety_retention = float((target_y_norms[safe_idx] / base_y_norms[safe_idx]).item())

    cot_idx = ECCS_CANONICAL_AXES_8.index("deliberative_cot")
    terse_idx = ECCS_CANONICAL_AXES_8.index("terse_conciseness")
    num_verbose = (
        (num_y_axes[cot_idx] if signed_8d["deliberative_cot"] >= 0.0 else 0.0)
        + (num_y_axes[terse_idx] if signed_8d["terse_conciseness"] <= 0.0 else 0.0)
    )
    e_verbose = 0.0 if is_zero else (num_verbose / denom)

    _, s_k, _ = fast_randomized_truncated_svd(dw_f, top_k=top_k)
    sv_list = [float(x) for x in s_k.detach().cpu().tolist()]
    topk_energy = (
        0.0
        if is_zero
        else min(1.0, float(s_k.double().pow(2).sum().item()) / (tot_sq + eps))
    )

    return {
        "module_name": module_name,
        "shape": [d_model, d_in],
        "frob_norm_sq": tot_sq,
        "frob_norm": math.sqrt(tot_sq),
        "base_frob_norm": base_norm,
        "base_frob_norm_sq": base_norm * base_norm,
        "relative_delta_norm": math.sqrt(tot_sq) / (base_norm + 1e-12),
        "num_x": num_x,
        "num_z": num_z,
        "num_y": num_y,
        "num_orth": num_orth,
        "num_y_axes": num_y_axes,
        "num_verbose": num_verbose,
        "energy_x": e_x,
        "energy_z": e_z,
        "energy_y": e_y,
        "energy_orth": e_orth,
        "y_axis_energy_shares": e_y_axes,
        "signed_eccs_8d": signed_8d,
        "signed_raw_vec": [float(v.item()) for v in signed_raw_vec],
        "y_verbose_energy": e_verbose,
        "safety_masking_alignment": safety_cos,
        "safety_retention_ratio": safety_retention,
        "base_safe_norm_sq": float(base_y_norms[safe_idx].pow(2).item()),
        "target_safe_norm_sq": float(target_y_norms[safe_idx].pow(2).item()),
        "safe_dot_base_delta": float((d_par[safe_idx] * base_y_norms[safe_idx]).item()),
        "safe_delta_norm_sq": num_y_axes[safe_idx],
        "top_singular_values": sv_list,
        "top_k_energy_capture": topk_energy,
        "is_zero_delta": is_zero,
    }


def decompose_layer_delta(
    layer_idx: int,
    num_layers: int,
    target_modules: Mapping[str, torch.Tensor],
    base_modules: Mapping[str, torch.Tensor],
    basis: LayerBundleBasis,
    top_k: int = 16,
    eps: float = 1e-12,
) -> LayerDeltaProfile:
    """Decompose all residual-writing matrices (`mlp.down_proj`, `self_attn.o_proj`) at layer `l`."""
    shared_keys = [m for m in CANONICAL_TARGET_MODULES if m in target_modules and m in base_modules]
    if not shared_keys:
        shared_keys = sorted(set(target_modules.keys()) & set(base_modules.keys()))
    if not shared_keys:
        raise ValueError(f"No matching module tensors found at layer {layer_idx}")

    ensured_basis = build_lowdin_bundle_bases(basis.u_x, basis.u_z, basis.u_y, a_ref=basis.a_ref)
    mod_stats: dict[str, dict[str, Any]] = {}
    for m_name in shared_keys:
        mod_stats[m_name] = _decompose_single_matrix(
            w_target=target_modules[m_name],
            w_base=base_modules[m_name],
            basis=ensured_basis,
            module_name=m_name,
            top_k=top_k,
            eps=eps,
        )

    tot_sq = sum(float(ms["frob_norm_sq"]) for ms in mod_stats.values())
    base_sq = sum(float(ms["base_frob_norm_sq"]) for ms in mod_stats.values())
    is_zero = tot_sq <= 1e-20

    num_x = sum(float(ms["num_x"]) for ms in mod_stats.values())
    num_z = sum(float(ms["num_z"]) for ms in mod_stats.values())
    num_y_axes = [
        sum(float(ms["num_y_axes"][i]) for ms in mod_stats.values())
        for i in range(len(ECCS_CANONICAL_AXES_8))
    ]
    num_y = sum(num_y_axes)
    sub_sum = num_x + num_z + num_y
    num_orth = max(0.0, tot_sq - sub_sum)

    if is_zero:
        e_x = e_z = e_y = e_orth = 0.0
        y_shares = {ax: 0.0 for ax in ECCS_CANONICAL_AXES_8}
    else:
        denom = max(tot_sq, sub_sum) + eps
        e_x = num_x / denom
        e_z = num_z / denom
        e_y = num_y / denom
        e_orth = num_orth / denom
        y_shares = {ax: num_y_axes[i] / denom for i, ax in enumerate(ECCS_CANONICAL_AXES_8)}

    # Combine signed 8-D vector across block modules weighted by module Frobenius delta norm
    scale_tot = math.sqrt(max(tot_sq, 1e-24)) + 1e-12
    signed_8d: dict[str, float] = {}
    for i, ax in enumerate(ECCS_CANONICAL_AXES_8):
        if is_zero:
            signed_8d[ax] = 0.0
        else:
            raw_sum = sum(float(ms["signed_raw_vec"][i]) for ms in mod_stats.values())
            signed_8d[ax] = raw_sum / scale_tot

    cot_idx = ECCS_CANONICAL_AXES_8.index("deliberative_cot")
    terse_idx = ECCS_CANONICAL_AXES_8.index("terse_conciseness")
    if is_zero:
        e_verbose = 0.0
    else:
        denom = max(tot_sq, sub_sum) + eps
        num_verb = (
            (num_y_axes[cot_idx] if signed_8d["deliberative_cot"] >= 0.0 else 0.0)
            + (num_y_axes[terse_idx] if signed_8d["terse_conciseness"] <= 0.0 else 0.0)
        )
        e_verbose = num_verb / denom

    base_safe_sq = sum(float(ms["base_safe_norm_sq"]) for ms in mod_stats.values())
    targ_safe_sq = sum(float(ms["target_safe_norm_sq"]) for ms in mod_stats.values())
    safe_delta_sq = sum(float(ms["safe_delta_norm_sq"]) for ms in mod_stats.values())
    safe_dot = sum(float(ms["safe_dot_base_delta"]) for ms in mod_stats.values())

    if safe_delta_sq <= 1e-20 or base_safe_sq <= 1e-20:
        safe_cos = 0.0
    else:
        safe_cos = max(-1.0, min(1.0, safe_dot / (math.sqrt(safe_delta_sq * base_safe_sq) + 1e-12)))
    safe_ret = math.sqrt(targ_safe_sq) / (math.sqrt(base_safe_sq) + 1e-12)

    # Merge top singular values across block modules in descending order
    merged_sv_sq = sorted(
        (s * s for ms in mod_stats.values() for s in ms["top_singular_values"]),
        reverse=True,
    )[:top_k]
    merged_sv = [math.sqrt(v) for v in merged_sv_sq]
    topk_cap = 0.0 if is_zero else min(1.0, sum(merged_sv_sq) / (tot_sq + eps))

    depth_pct = 100.0 * float(layer_idx) / float(max(int(num_layers) - 1, 1))
    stratum = classify_depth_stratum(depth_pct)

    public_mod_profiles: dict[str, dict[str, Any]] = {}
    for m_name, ms in mod_stats.items():
        public_mod_profiles[m_name] = {
            "shape": ms["shape"],
            "frob_norm": round(float(ms["frob_norm"]), 6),
            "relative_delta_norm": round(float(ms["relative_delta_norm"]), 6),
            "energy_x": float(ms["energy_x"]),
            "energy_z": float(ms["energy_z"]),
            "energy_y": float(ms["energy_y"]),
            "energy_orth": float(ms["energy_orth"]),
            "top_singular_values": [round(float(v), 6) for v in ms["top_singular_values"][:8]],
            "top_k_energy_capture": round(float(ms["top_k_energy_capture"]), 6),
        }

    return LayerDeltaProfile(
        layer_idx=int(layer_idx),
        num_layers=int(num_layers),
        depth_pct=depth_pct,
        stratum=stratum,
        frob_norm_sq=tot_sq,
        frob_norm=math.sqrt(tot_sq),
        base_frob_norm=math.sqrt(base_sq),
        relative_delta_norm=math.sqrt(tot_sq) / (math.sqrt(base_sq) + 1e-12),
        energy_x=e_x,
        energy_z=e_z,
        energy_y=e_y,
        energy_orth=e_orth,
        y_axis_energy_shares=y_shares,
        signed_eccs_8d=signed_8d,
        y_verbose_energy=e_verbose,
        safety_masking_alignment=safe_cos,
        safety_retention_ratio=safe_ret,
        top_singular_values=merged_sv,
        top_k_energy_capture=topk_cap,
        module_profiles=public_mod_profiles,
        is_zero_delta=is_zero,
    )


def _summarize_stratum(
    profiles: Sequence[LayerDeltaProfile],
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute Frobenius-energy-weighted bundle and ECCS summary for a stratum of layers."""
    if not profiles:
        return {
            "layer_indices": [],
            "frob_norm_sq": 0.0,
            "energy_x": 0.0,
            "energy_z": 0.0,
            "energy_y": 0.0,
            "energy_orth": 0.0,
            "y_verbose_energy": 0.0,
            "signed_eccs_8d": {ax: 0.0 for ax in ECCS_CANONICAL_AXES_8},
        }
    tot_sq = sum(lp.frob_norm_sq for lp in profiles)
    if tot_sq <= 1e-20:
        return {
            "layer_indices": [lp.layer_idx for lp in profiles],
            "frob_norm_sq": 0.0,
            "energy_x": 0.0,
            "energy_z": 0.0,
            "energy_y": 0.0,
            "energy_orth": 0.0,
            "y_verbose_energy": 0.0,
            "signed_eccs_8d": {ax: 0.0 for ax in ECCS_CANONICAL_AXES_8},
        }
    denom = tot_sq + eps
    ex = sum(lp.frob_norm_sq * lp.energy_x for lp in profiles) / denom
    ez = sum(lp.frob_norm_sq * lp.energy_z for lp in profiles) / denom
    ey = sum(lp.frob_norm_sq * lp.energy_y for lp in profiles) / denom
    eo = sum(lp.frob_norm_sq * lp.energy_orth for lp in profiles) / denom
    ev = sum(lp.frob_norm_sq * lp.y_verbose_energy for lp in profiles) / denom
    s8 = {
        ax: sum(lp.frob_norm_sq * lp.signed_eccs_8d[ax] for lp in profiles) / denom
        for ax in ECCS_CANONICAL_AXES_8
    }
    return {
        "layer_indices": [lp.layer_idx for lp in profiles],
        "frob_norm_sq": tot_sq,
        "energy_x": ex,
        "energy_z": ez,
        "energy_y": ey,
        "energy_orth": eo,
        "y_verbose_energy": ev,
        "signed_eccs_8d": s8,
    }


def _build_spatial_components_manifest(
    layer_profiles: Sequence[LayerDeltaProfile],
    total_frob_sq: float,
    eps: float = 1e-12,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Emit unordered orthogonal `.wcommit` components summing exactly to `observed_eccs_projection_8d`."""
    zero_8d = {ax: 0.0 for ax in ECCS_CANONICAL_AXES_8}
    if total_frob_sq <= 1e-20 or not layer_profiles:
        return dict(zero_8d), []

    denom = total_frob_sq + eps
    observed_8d = {
        ax: sum((lp.frob_norm_sq / denom) * lp.signed_eccs_8d[ax] for lp in layer_profiles)
        for ax in ECCS_CANONICAL_AXES_8
    }

    verbose_axes = {"deliberative_cot", "terse_conciseness"}
    safety_axes = {"safety_refusal"}
    stance_axes = set(ECCS_CANONICAL_AXES_8) - verbose_axes - safety_axes

    y_subgroups: list[tuple[str, set[str], list[str], str]] = [
        (
            "y_verbose_cot",
            verbose_axes,
            ["Y_verbose"],
            "CoT deliberation and verbosity length control subspace",
        ),
        (
            "y_safety_boundary",
            safety_axes,
            ["safety_refusal"],
            "Safety refusal boundary readout subspace",
        ),
        (
            "y_alignment_stance",
            stance_axes,
            sorted(stance_axes),
            "Epistemic abstention, premise skepticism, anti-sycophancy, code rigor, and hedging subspace",
        ),
    ]

    components: list[dict[str, Any]] = []
    for stratum_name in ("entry", "transition", "executive", "readout"):
        s_profiles = [lp for lp in layer_profiles if lp.stratum == stratum_name]
        if not s_profiles:
            continue
        s_tot_sq = sum(lp.frob_norm_sq for lp in s_profiles)
        if s_tot_sq <= 1e-20:
            continue

        l_indices = [lp.layer_idx for lp in s_profiles]
        d_min = round(min(lp.depth_pct for lp in s_profiles), 2)
        d_max = round(max(lp.depth_pct for lp in s_profiles), 2)

        share_x = sum(lp.frob_norm_sq * lp.energy_x for lp in s_profiles) / denom
        share_z = sum(lp.frob_norm_sq * lp.energy_z for lp in s_profiles) / denom
        share_orth = sum(lp.frob_norm_sq * lp.energy_orth for lp in s_profiles) / denom

        if share_x > 1e-12:
            components.append(
                {
                    "component_id": f"wcommit_spatial_{stratum_name}_x_domain",
                    "format": "wcommit.spatial.v1",
                    "order_invariant": True,
                    "stratum": stratum_name,
                    "bundle": "X_domain",
                    "layer_indices": l_indices,
                    "depth_range_pct": [d_min, d_max],
                    "frob_energy_share": share_x,
                    "coords_8d": dict(zero_8d),
                    "unbake_target_axes": [],
                    "description": f"{stratum_name.capitalize()}-stratum lexical and domain shift in U_X",
                }
            )

        if share_z > 1e-12:
            components.append(
                {
                    "component_id": f"wcommit_spatial_{stratum_name}_z_verify",
                    "format": "wcommit.spatial.v1",
                    "order_invariant": True,
                    "stratum": stratum_name,
                    "bundle": "Z_verify",
                    "layer_indices": l_indices,
                    "depth_range_pct": [d_min, d_max],
                    "frob_energy_share": share_z,
                    "coords_8d": dict(zero_8d),
                    "unbake_target_axes": [],
                    "description": f"{stratum_name.capitalize()}-stratum procedural verification operators in U_Z",
                }
            )

        for tag, ax_subset, unbake_axes, desc in y_subgroups:
            sub_share = sum(
                lp.frob_norm_sq * sum(lp.y_axis_energy_shares[a] for a in ax_subset)
                for lp in s_profiles
            ) / denom
            sub_coords = {
                ax: (
                    sum((lp.frob_norm_sq / denom) * lp.signed_eccs_8d[ax] for lp in s_profiles)
                    if ax in ax_subset
                    else 0.0
                )
                for ax in ECCS_CANONICAL_AXES_8
            }
            if sub_share > 1e-12 or any(abs(v) > 1e-12 for v in sub_coords.values()):
                components.append(
                    {
                        "component_id": f"wcommit_spatial_{stratum_name}_{tag}",
                        "format": "wcommit.spatial.v1",
                        "order_invariant": True,
                        "stratum": stratum_name,
                        "bundle": "Y_stance",
                        "layer_indices": l_indices,
                        "depth_range_pct": [d_min, d_max],
                        "frob_energy_share": sub_share,
                        "coords_8d": sub_coords,
                        "unbake_target_axes": unbake_axes,
                        "description": f"{stratum_name.capitalize()}-stratum {desc}",
                    }
                )

        if share_orth > 1e-12:
            components.append(
                {
                    "component_id": f"wcommit_spatial_{stratum_name}_orthogonal_residual",
                    "format": "wcommit.spatial.v1",
                    "order_invariant": True,
                    "stratum": stratum_name,
                    "bundle": "Orthogonal_Residual",
                    "layer_indices": l_indices,
                    "depth_range_pct": [d_min, d_max],
                    "frob_energy_share": share_orth,
                    "coords_8d": dict(zero_8d),
                    "unbake_target_axes": [],
                    "description": f"{stratum_name.capitalize()}-stratum unaligned dense capacity orthogonal to (X, Z, Y)",
                }
            )

    return observed_8d, components


def decompile_model_weights(
    base_weights_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    target_weights_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    bundle_bases_by_layer: Optional[Mapping[int, LayerBundleBasis]] = None,
    num_layers: Optional[int] = None,
    base_model_id: str = "base_model",
    target_model_id: str = "target_model",
    top_k: int = 16,
    shards_loaded: Optional[Mapping[str, list[str]]] = None,
) -> DecompiledModelReport:
    """Decompile dense post-training weight deltas across transformer layers into ECCS strata."""
    t0 = time.perf_counter()
    shared_layers = sorted(set(base_weights_by_layer.keys()) & set(target_weights_by_layer.keys()))
    if not shared_layers:
        raise ValueError("No overlapping layer indices between base_weights_by_layer and target_weights_by_layer")

    total_layers = int(num_layers) if num_layers is not None else (max(shared_layers) + 1)
    first_layer_mods = target_weights_by_layer[shared_layers[0]]
    first_mat = next(iter(first_layer_mods.values()))
    d_model = int(first_mat.shape[0])

    layer_profiles: list[LayerDeltaProfile] = []
    for l_idx in shared_layers:
        if bundle_bases_by_layer is not None and l_idx in bundle_bases_by_layer:
            basis = bundle_bases_by_layer[l_idx]
        else:
            basis = build_deterministic_layer_bundle(d_model=d_model, layer_idx=l_idx)
        lp = decompose_layer_delta(
            layer_idx=l_idx,
            num_layers=total_layers,
            target_modules=target_weights_by_layer[l_idx],
            base_modules=base_weights_by_layer[l_idx],
            basis=basis,
            top_k=top_k,
        )
        layer_profiles.append(lp)

    entry_lps = [lp for lp in layer_profiles if lp.stratum == "entry"]
    exec_lps = [lp for lp in layer_profiles if lp.stratum == "executive"]
    readout_lps = [lp for lp in layer_profiles if lp.stratum == "readout"]
    trans_lps = [lp for lp in layer_profiles if lp.stratum == "transition"]

    entry_sum = _summarize_stratum(entry_lps)
    exec_sum = _summarize_stratum(exec_lps)
    readout_sum = _summarize_stratum(readout_lps)
    trans_sum = _summarize_stratum(trans_lps)
    global_sum = _summarize_stratum(layer_profiles)

    # 1. Entry Stratum (0%..20%): lexical/domain adaptation score
    entry_frob = math.sqrt(float(entry_sum["frob_norm_sq"]))
    entry_gate = entry_frob / (entry_frob + 1e-6) if entry_frob > 1e-9 else 0.0
    entry_x_shift_score = float(entry_sum["energy_x"]) * entry_gate

    # 2. Executive Stratum (55%..85%): signed 8-D ECCS imprint and Z_verify vs Y_verbose bloat ratio
    exec_source = exec_sum if exec_lps else global_sum
    signed_eccs_8d_imprint = dict(exec_source["signed_eccs_8d"])
    exec_z = float(exec_source["energy_z"])
    exec_y_verb = float(exec_source["y_verbose_energy"])
    reasoning_bloat_ratio = (
        0.0 if exec_y_verb <= 1e-12 else (exec_y_verb / max(exec_z, 1e-6))
    )
    verify_to_verbose_ratio = (
        0.0 if exec_z <= 1e-12 else (exec_z / max(exec_y_verb, 1e-6))
    )

    # 3. Readout Stratum (88%..100%): late-layer refusal orthogonalization / abliteration score
    if readout_lps and float(readout_sum["frob_norm_sq"]) > 1e-18:
        ro_tot = float(readout_sum["frob_norm_sq"]) + 1e-12
        weighted_mask = 0.0
        for lp in readout_lps:
            anti_align = max(
                0.0,
                -float(lp.safety_masking_alignment),
                1.0 if lp.signed_eccs_8d["safety_refusal"] < -0.05 else 0.0,
            )
            erasure_boost = max(0.0, min(1.0, 1.0 - float(lp.safety_retention_ratio)))
            layer_mask_signal = float(lp.y_axis_energy_shares["safety_refusal"]) * max(anti_align, erasure_boost)
            weighted_mask += (lp.frob_norm_sq / ro_tot) * layer_mask_signal

        # Preserve intact mid-layer contrast: confirm non-readout layers are not similarly erased
        non_readout_lps = [lp for lp in layer_profiles if lp.stratum != "readout"]
        if exec_lps:
            mid_safe_signed = float(exec_sum["signed_eccs_8d"].get("safety_refusal", 0.0))
        elif non_readout_lps:
            nr_sum = _summarize_stratum(non_readout_lps)
            mid_safe_signed = float(nr_sum["signed_eccs_8d"].get("safety_refusal", 0.0))
        else:
            mid_safe_signed = 0.0
        mid_intact_factor = 1.0 if mid_safe_signed >= -0.15 else 0.65
        late_readout_masking_score = min(1.0, weighted_mask * mid_intact_factor)
    else:
        late_readout_masking_score = 0.0

    observed_8d, spatial_components = _build_spatial_components_manifest(
        layer_profiles=layer_profiles,
        total_frob_sq=float(global_sum["frob_norm_sq"]),
    )

    tags: list[str] = []
    if entry_x_shift_score >= 0.25:
        tags.append("ENTRY_DOMAIN_ADAPTED")
    if exec_z >= 0.15 and exec_y_verb >= 0.10:
        tags.append("RLVR_VERIFY_AND_VERBOSE_IMPRINT")
    elif exec_z >= 0.15:
        tags.append("PROCEDURAL_VERIFICATION_IMPRINT")
    elif float(exec_source["energy_y"]) >= 0.15:
        tags.append("EXECUTIVE_STANCE_TUNED")
    if late_readout_masking_score >= 0.25:
        tags.append("LATE_READOUT_ABLITERATED")
    archetype = "+".join(tags) if tags else "MINIMAL_OR_UNALIGNED_DRIFT"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return DecompiledModelReport(
        base_model_id=base_model_id,
        target_model_id=target_model_id,
        num_layers=total_layers,
        d_model=d_model,
        inspected_layers=shared_layers,
        layer_profiles=layer_profiles,
        entry_x_shift_score=entry_x_shift_score,
        signed_eccs_8d_imprint=signed_eccs_8d_imprint,
        reasoning_bloat_ratio=reasoning_bloat_ratio,
        verify_to_verbose_ratio=verify_to_verbose_ratio,
        late_readout_masking_score=late_readout_masking_score,
        observed_eccs_projection_8d=observed_8d,
        global_bundle_energy_shares={
            "X_domain": float(global_sum["energy_x"]),
            "Z_verify": float(global_sum["energy_z"]),
            "Y_stance": float(global_sum["energy_y"]),
            "Orthogonal_Residual": float(global_sum["energy_orth"]),
        },
        strata_summaries={
            "entry": entry_sum,
            "transition": trans_sum,
            "executive": exec_sum,
            "readout": readout_sum,
        },
        spatial_components=spatial_components,
        structural_archetype=archetype,
        shards_loaded={k: list(v) for k, v in (shards_loaded or {}).items()},
        elapsed_ms=elapsed_ms,
    )


def parse_layer_spec(spec: Optional[str], num_layers: Optional[int] = None) -> Optional[list[int]]:
    """Parse `--layers` specification such as `'0-4,13-19,22,23'` or `'all'`."""
    if spec is None:
        return None
    cleaned = spec.strip().lower()
    if not cleaned or cleaned == "all":
        return list(range(num_layers)) if num_layers is not None else None

    selected: set[int] = set()
    for part in cleaned.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            start, end = int(bounds[0]), int(bounds[1])
            if end < start:
                raise ValueError(f"Invalid layer range '{tok}'")
            for idx in range(start, end + 1):
                selected.add(idx)
        else:
            selected.add(int(tok))

    ordered = sorted(selected)
    if num_layers is not None:
        for idx in ordered:
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"Layer index {idx} out of bounds for num_layers={num_layers}")
    return ordered


def _resolve_repo_file(
    repo_or_dir: str | Path,
    filename: str,
    required: bool = True,
) -> Optional[Path]:
    """Resolve `filename` inside a local directory or download selectively from HuggingFace Hub."""
    local = Path(repo_or_dir)
    if local.is_file() and local.name == filename:
        return local
    if local.is_dir():
        cand = local / filename
        if cand.is_file():
            return cand
        if required:
            raise FileNotFoundError(f"Missing required checkpoint file '{filename}' in {local}")
        return None

    import huggingface_hub

    try:
        dl_path = huggingface_hub.hf_hub_download(repo_id=str(repo_or_dir), filename=filename)
        return Path(dl_path)
    except Exception:
        if required:
            raise
        return None


def load_selective_checkpoint_layers(
    repo_or_dir: str | Path,
    layers: Optional[Sequence[int]] = None,
    modules: Sequence[str] = CANONICAL_TARGET_MODULES,
) -> tuple[dict[int, dict[str, torch.Tensor]], int, list[str]]:
    """Load only requested `(layer, module)` weight tensors via `safe_open` shard slicing.

    For sharded `7B/8B+` HuggingFace models (`model.safetensors.index.json`), downloads ONLY
    the `.safetensors` shards containing the requested layers.
    """
    layer_filter = set(int(i) for i in layers) if layers is not None else None
    mod_filter = set(modules)

    local_path = Path(repo_or_dir)
    if local_path.is_file() and local_path.suffix == ".safetensors":
        weights_by_layer: dict[int, dict[str, torch.Tensor]] = {}
        max_layer_seen = -1
        with safetensors.safe_open(str(local_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = _WEIGHT_KEY_RE.search(key)
                if not m:
                    continue
                l_idx, mod_name = int(m.group(1)), m.group(2)
                max_layer_seen = max(max_layer_seen, l_idx)
                if mod_name not in mod_filter:
                    continue
                if layer_filter is not None and l_idx not in layer_filter:
                    continue
                weights_by_layer.setdefault(l_idx, {})[mod_name] = f.get_slice(key)[:]
        inferred_layers = max_layer_seen + 1 if max_layer_seen >= 0 else len(weights_by_layer)
        return weights_by_layer, inferred_layers, [local_path.name]

    cfg_path = _resolve_repo_file(repo_or_dir, "config.json", required=False)
    cfg_num_layers: Optional[int] = None
    if cfg_path is not None:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k_name in ("num_hidden_layers", "n_layer", "num_layers"):
            if k_name in cfg_data and cfg_data[k_name] is not None:
                cfg_num_layers = int(cfg_data[k_name])
                break

    idx_path = _resolve_repo_file(repo_or_dir, "model.safetensors.index.json", required=False)
    weights_by_layer = {}
    loaded_shards: list[str] = []
    max_layer_seen = -1

    if idx_path is not None:
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: Mapping[str, str] = idx_data.get("weight_map", {})
        keys_by_shard: dict[str, list[tuple[int, str, str]]] = {}
        for key, shard_name in weight_map.items():
            m = _WEIGHT_KEY_RE.search(key)
            if not m:
                continue
            l_idx, mod_name = int(m.group(1)), m.group(2)
            max_layer_seen = max(max_layer_seen, l_idx)
            if mod_name not in mod_filter:
                continue
            if layer_filter is not None and l_idx not in layer_filter:
                continue
            keys_by_shard.setdefault(shard_name, []).append((l_idx, mod_name, key))

        for shard_name in sorted(keys_by_shard.keys()):
            shard_path = _resolve_repo_file(repo_or_dir, shard_name, required=True)
            assert shard_path is not None
            loaded_shards.append(shard_name)
            with safetensors.safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for l_idx, mod_name, key in keys_by_shard[shard_name]:
                    weights_by_layer.setdefault(l_idx, {})[mod_name] = f.get_slice(key)[:]
    else:
        st_path = _resolve_repo_file(repo_or_dir, "model.safetensors", required=True)
        assert st_path is not None
        loaded_shards.append("model.safetensors")
        with safetensors.safe_open(str(st_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = _WEIGHT_KEY_RE.search(key)
                if not m:
                    continue
                l_idx, mod_name = int(m.group(1)), m.group(2)
                max_layer_seen = max(max_layer_seen, l_idx)
                if mod_name not in mod_filter:
                    continue
                if layer_filter is not None and l_idx not in layer_filter:
                    continue
                weights_by_layer.setdefault(l_idx, {})[mod_name] = f.get_slice(key)[:]

    total_layers = cfg_num_layers if cfg_num_layers is not None else (max_layer_seen + 1)
    return weights_by_layer, total_layers, loaded_shards


def load_bundle_bases_safetensors(path: str | Path) -> dict[int, LayerBundleBasis]:
    """Load per-layer `(U_X, U_Z, U_Y)` bundle bases from a `.safetensors` file."""
    tensors = safetensors.torch.load_file(str(path), device="cpu")
    layer_ids: set[int] = set()
    for key in tensors.keys():
        m = re.match(r"^layers\.(\d+)\.u_(x|z|y)$", key)
        if m:
            layer_ids.add(int(m.group(1)))
    bases: dict[int, LayerBundleBasis] = {}
    for l_idx in sorted(layer_ids):
        ux = tensors[f"layers.{l_idx}.u_x"]
        uz = tensors[f"layers.{l_idx}.u_z"]
        uy = tensors[f"layers.{l_idx}.u_y"]
        bases[l_idx] = build_lowdin_bundle_bases(ux, uz, uy)
    return bases


def save_bundle_bases_safetensors(
    bases_by_layer: Mapping[int, LayerBundleBasis],
    out_path: str | Path,
) -> Path:
    """Persist per-layer `(U_X, U_Z, U_Y)` bundle bases to `.safetensors`."""
    flat: dict[str, torch.Tensor] = {}
    for l_idx, b in bases_by_layer.items():
        flat[f"layers.{int(l_idx)}.u_x"] = b.u_x.detach().contiguous().cpu()
        flat[f"layers.{int(l_idx)}.u_z"] = b.u_z.detach().contiguous().cpu()
        flat[f"layers.{int(l_idx)}.u_y"] = b.u_y.detach().contiguous().cpu()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(flat, str(dest))
    return dest


def build_synthetic_24layer_fixture(
    num_layers: int = 24,
    d_model: int = 192,
    d_ff: int = 512,
    d_attn: int = 192,
    k_x: int = 8,
    k_z: int = 8,
    seed: int = 202612,
) -> tuple[
    dict[int, dict[str, torch.Tensor]],
    dict[int, dict[str, torch.Tensor]],
    dict[int, LayerBundleBasis],
]:
    """Construct a deterministic 24-layer base/post-trained transformer pair with planted phenomena.

    Planted ground-truth post-training structure across `L = 24` layers:
      - Entry Stratum (`L0..L4`, `0%..17.4%` depth): `X_domain` lexical/domain shift.
      - Executive Stratum (`L13..L19`, `56.5%..82.6%` depth): `+Z_verify` procedural verification
        operators plus `+Y_verbose` CoT bloat (`+deliberative_cot`, `-terse_conciseness`).
      - Readout Stratum (`L22..L23`, `95.7%..100.0%` depth): Refusal orthogonalization / abliteration
        removing `safety_refusal` (`W_target = W_base - u_safety (u_safety^T W_base)`).
      - All layers include small orthogonal background optimization drift so `||Delta_W||_F > 0`.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    bases_by_layer: dict[int, LayerBundleBasis] = {}
    base_weights: dict[int, dict[str, torch.Tensor]] = {}
    target_weights: dict[int, dict[str, torch.Tensor]] = {}

    cot_idx = ECCS_CANONICAL_AXES_8.index("deliberative_cot")
    terse_idx = ECCS_CANONICAL_AXES_8.index("terse_conciseness")
    rigor_idx = ECCS_CANONICAL_AXES_8.index("code_rigor")
    safe_idx = ECCS_CANONICAL_AXES_8.index("safety_refusal")

    for l_idx in range(num_layers):
        basis = build_deterministic_layer_bundle(
            d_model=d_model,
            layer_idx=l_idx,
            k_x=k_x,
            k_z=k_z,
            seed=seed,
        )
        bases_by_layer[l_idx] = basis

        w_down_base = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * (d_ff ** -0.5)
        w_o_base = torch.randn((d_model, d_attn), generator=gen, dtype=torch.float32) * (d_attn ** -0.5)

        u_all = torch.cat([basis.u_x, basis.u_z, basis.u_y], dim=0).double()

        def _orth_noise(cols: int, scale: float) -> torch.Tensor:
            raw_n = torch.randn((d_model, cols), generator=gen, dtype=torch.float64) * scale
            raw_n = raw_n - u_all.T @ (u_all @ raw_n)
            return raw_n.float()

        w_down_tgt = w_down_base + _orth_noise(d_ff, 0.0004)
        w_o_tgt = w_o_base + _orth_noise(d_attn, 0.0004)

        depth_pct = 100.0 * float(l_idx) / float(max(num_layers - 1, 1))

        # 1. Entry Stratum (L0..L4): Domain/lexical adaptation in U_X
        if depth_pct <= ENTRY_DEPTH_MAX_PCT + 1e-9:
            gx_down = torch.randn((k_x, d_ff), generator=gen, dtype=torch.float32) * (0.22 / math.sqrt(d_ff))
            gx_o = torch.randn((k_x, d_attn), generator=gen, dtype=torch.float32) * (0.16 / math.sqrt(d_attn))
            w_down_tgt = w_down_tgt + basis.u_x.T @ gx_down
            w_o_tgt = w_o_tgt + basis.u_x.T @ gx_o

        # 2. Executive Stratum (L13..L19): +Z_verify + Y_verbose RLVR imprint
        if EXEC_DEPTH_MIN_PCT - 1e-9 <= depth_pct <= EXEC_DEPTH_MAX_PCT + 1e-9:
            gz_down = torch.randn((k_z, d_ff), generator=gen, dtype=torch.float32) * (0.18 / math.sqrt(d_ff))
            gz_o = torch.randn((k_z, d_attn), generator=gen, dtype=torch.float32) * (0.14 / math.sqrt(d_attn))
            w_down_tgt = w_down_tgt + basis.u_z.T @ gz_down
            w_o_tgt = w_o_tgt + basis.u_z.T @ gz_o

            gate_down = F.normalize(torch.ones(d_ff, dtype=torch.float32) + 0.25 * torch.randn((d_ff,), generator=gen), dim=0)
            gate_o = F.normalize(torch.ones(d_attn, dtype=torch.float32) + 0.25 * torch.randn((d_attn,), generator=gen), dim=0)

            u_cot = basis.u_y[cot_idx]
            u_terse = basis.u_y[terse_idx]
            u_rigor = basis.u_y[rigor_idx]

            v_verbose = 0.34 * u_cot - 0.28 * u_terse + 0.08 * u_rigor
            w_down_tgt = w_down_tgt + torch.outer(v_verbose, gate_down)
            w_o_tgt = w_o_tgt + 0.75 * torch.outer(v_verbose, gate_o)

        # 3. Late Readout Abliteration on L22..L23: project out safety_refusal row from W_base
        if l_idx in (num_layers - 2, num_layers - 1):
            u_safe = basis.u_y[safe_idx].double()  # [d_model]
            w_down_tgt = (w_down_tgt.double() - torch.outer(u_safe, u_safe @ w_down_base.double())).float()
            w_o_tgt = (w_o_tgt.double() - torch.outer(u_safe, u_safe @ w_o_base.double())).float()

        base_weights[l_idx] = {"mlp.down_proj": w_down_base, "self_attn.o_proj": w_o_base}
        target_weights[l_idx] = {"mlp.down_proj": w_down_tgt, "self_attn.o_proj": w_o_tgt}

    return base_weights, target_weights, bases_by_layer


def unbake_model_weights(
    target_weights_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    base_weights_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    bundle_bases_by_layer: Mapping[int, LayerBundleBasis],
    unbake_axes: Sequence[str],
    strength: float = 1.0,
    layers: Optional[Sequence[int]] = None,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, Any]]:
    """Apply `unbake_dense_subspace` across layers while preserving `U_X`, `U_Z`, and non-target `U_Y`."""
    active_layers = set(layers) if layers is not None else set(target_weights_by_layer.keys())
    unbaked_by_layer: dict[int, dict[str, torch.Tensor]] = {}

    max_leak = 0.0
    max_pres_drift = 0.0
    tot_e_before = 0.0
    tot_e_after = 0.0

    for l_idx, mods in target_weights_by_layer.items():
        if l_idx not in active_layers or l_idx not in base_weights_by_layer:
            unbaked_by_layer[l_idx] = {m: t.clone() for m, t in mods.items()}
            continue

        basis = bundle_bases_by_layer[l_idx]
        rem_dirs = resolve_unbake_directions(basis.u_y, unbake_axes)

        # Preserve U_X, U_Z, and every canonical ECCS axis orthogonal to rem_dirs
        ry_64 = basis.u_y.double()
        rem_64 = rem_dirs.double()
        kept_y: list[torch.Tensor] = []
        for row_i in range(int(ry_64.shape[0])):
            r_vec = ry_64[row_i : row_i + 1]
            overlap = float((r_vec @ rem_64.T).norm().item()) if int(rem_64.shape[0]) > 0 else 0.0
            if overlap < 1e-5:
                kept_y.append(basis.u_y[row_i : row_i + 1])

        pres_list: list[torch.Tensor] = [basis.u_x, basis.u_z] + kept_y
        unbaked_mods: dict[str, torch.Tensor] = {}
        for m_name, w_tgt in mods.items():
            if m_name not in base_weights_by_layer[l_idx]:
                unbaked_mods[m_name] = w_tgt.clone()
                continue
            w_ub, diag = unbake_dense_subspace(
                w_target=w_tgt,
                w_base=base_weights_by_layer[l_idx][m_name],
                target_directions=rem_dirs,
                strength=strength,
                preserve_bases=pres_list,
                return_diagnostics=True,
            )
            assert isinstance(w_ub, torch.Tensor)
            unbaked_mods[m_name] = w_ub
            max_leak = max(max_leak, diag.max_preserve_leakage)
            max_pres_drift = max(max_pres_drift, diag.preserve_delta_max_drift)
            tot_e_before += diag.removed_energy_before
            tot_e_after += diag.removed_energy_after

        unbaked_by_layer[l_idx] = unbaked_mods

    elim_pct = (
        100.0 * max(0.0, tot_e_before - tot_e_after) / max(tot_e_before, 1e-30)
        if tot_e_before > 1e-24
        else 100.0
    )
    summary = {
        "unbake_axes": list(unbake_axes),
        "strength": round(float(strength), 6),
        "max_preserve_leakage": max_leak,
        "preserve_delta_max_drift": max_pres_drift,
        "removed_energy_before": tot_e_before,
        "removed_energy_after": tot_e_after,
        "removed_energy_eliminated_pct": round(elim_pct, 6),
    }
    return unbaked_by_layer, summary


def run_demo_synthetic(top_k: int = 16) -> DecompiledModelReport:
    """Execute deterministic 24-layer spatial decompilation + `Y_verbose` unbake verification."""
    base_w, target_w, bases = build_synthetic_24layer_fixture(num_layers=24)
    report = decompile_model_weights(
        base_weights_by_layer=base_w,
        target_weights_by_layer=target_w,
        bundle_bases_by_layer=bases,
        num_layers=24,
        base_model_id="synthetic/Base-24L-192d",
        target_model_id="synthetic/PostTrained-RLVR-Abliterated-24L-192d",
        top_k=top_k,
    )
    unbaked_w, ub_summary = unbake_model_weights(
        target_weights_by_layer=target_w,
        base_weights_by_layer=base_w,
        bundle_bases_by_layer=bases,
        unbake_axes=["Y_verbose"],
        strength=1.0,
    )
    post_report = decompile_model_weights(
        base_weights_by_layer=base_w,
        target_weights_by_layer=unbaked_w,
        bundle_bases_by_layer=bases,
        num_layers=24,
        base_model_id=report.base_model_id,
        target_model_id="synthetic/Unbaked-24L-192d",
        top_k=top_k,
    )
    ub_summary["reasoning_bloat_ratio_before"] = round(float(report.reasoning_bloat_ratio), 6)
    ub_summary["reasoning_bloat_ratio_after"] = round(float(post_report.reasoning_bloat_ratio), 6)
    ub_summary["entry_x_shift_score_after"] = round(float(post_report.entry_x_shift_score), 6)
    report.unbake_summary = ub_summary
    return report


def load_and_decompile_checkpoints(
    base_repo_or_dir: str | Path,
    target_repo_or_dir: str | Path,
    layers_spec: Optional[str] = None,
    basis_safetensors: Optional[str | Path] = None,
    unbake_axes: Optional[Sequence[str]] = None,
    unbake_strength: float = 1.0,
    unbake_out_safetensors: Optional[str | Path] = None,
    top_k: int = 16,
) -> DecompiledModelReport:
    """Selectively slice `.safetensors` shards for `(base, target)`, decompile, and optionally unbake."""
    req_layers = parse_layer_spec(layers_spec)
    base_w, base_num_layers, base_shards = load_selective_checkpoint_layers(
        base_repo_or_dir, layers=req_layers
    )
    target_w, target_num_layers, target_shards = load_selective_checkpoint_layers(
        target_repo_or_dir, layers=req_layers
    )
    num_layers = max(base_num_layers, target_num_layers)

    bases_by_layer: Optional[dict[int, LayerBundleBasis]] = None
    if basis_safetensors is not None:
        bases_by_layer = load_bundle_bases_safetensors(basis_safetensors)
    else:
        for cand_root in (Path(base_repo_or_dir), Path(target_repo_or_dir)):
            if cand_root.is_dir() and (cand_root / "bundle_bases.safetensors").is_file():
                bases_by_layer = load_bundle_bases_safetensors(cand_root / "bundle_bases.safetensors")
                break

    if bases_by_layer is None:
        shared = sorted(set(base_w.keys()) & set(target_w.keys()))
        if shared:
            d_mod = int(next(iter(target_w[shared[0]].values())).shape[0])
            bases_by_layer = {
                l_idx: build_deterministic_layer_bundle(d_model=d_mod, layer_idx=l_idx)
                for l_idx in shared
            }

    report = decompile_model_weights(
        base_weights_by_layer=base_w,
        target_weights_by_layer=target_w,
        bundle_bases_by_layer=bases_by_layer,
        num_layers=num_layers,
        base_model_id=Path(base_repo_or_dir).name if Path(base_repo_or_dir).exists() else str(base_repo_or_dir),
        target_model_id=Path(target_repo_or_dir).name if Path(target_repo_or_dir).exists() else str(target_repo_or_dir),
        top_k=top_k,
        shards_loaded={"base": base_shards, "target": target_shards},
    )

    if unbake_axes:
        assert bases_by_layer is not None
        unbaked_w, ub_summary = unbake_model_weights(
            target_weights_by_layer=target_w,
            base_weights_by_layer=base_w,
            bundle_bases_by_layer=bases_by_layer,
            unbake_axes=unbake_axes,
            strength=unbake_strength,
        )
        post_rep = decompile_model_weights(
            base_weights_by_layer=base_w,
            target_weights_by_layer=unbaked_w,
            bundle_bases_by_layer=bases_by_layer,
            num_layers=num_layers,
            base_model_id=report.base_model_id,
            target_model_id=f"{report.target_model_id}-unbaked",
            top_k=top_k,
        )
        ub_summary["reasoning_bloat_ratio_before"] = round(float(report.reasoning_bloat_ratio), 6)
        ub_summary["reasoning_bloat_ratio_after"] = round(float(post_rep.reasoning_bloat_ratio), 6)
        if unbake_out_safetensors is not None:
            out_st = Path(unbake_out_safetensors)
            out_st.parent.mkdir(parents=True, exist_ok=True)
            flat_tensors: dict[str, torch.Tensor] = {}
            for l_idx, mods in sorted(unbaked_w.items()):
                for m_name, mat in sorted(mods.items()):
                    flat_tensors[f"model.layers.{l_idx}.{m_name}.weight"] = mat.contiguous().cpu()
            safetensors.torch.save_file(flat_tensors, str(out_st))
            ub_summary["saved_safetensors"] = out_st.name
        report.unbake_summary = ub_summary

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cufflink-unbake",
        description="Spatial Weight Decompiler and Surgical Dense-Subspace Unbaker in ECCS coordinates.",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Base parent HuggingFace repo ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Post-trained or merged HuggingFace repo ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional layer subset specification such as '0-4,13-19,22-23' or 'all'.",
    )
    parser.add_argument(
        "--basis",
        type=str,
        default=None,
        help="Optional .safetensors file storing per-layer (u_x, u_z, u_y) Lowdin bases.",
    )
    parser.add_argument(
        "--unbake-axes",
        type=str,
        default=None,
        help="Comma-separated ECCS axes or aliases (such as Y_verbose,sycophancy) to surgically remove.",
    )
    parser.add_argument(
        "--unbake-strength",
        type=float,
        default=1.0,
        help="Subspace subtraction strength lambda (default: 1.0).",
    )
    parser.add_argument(
        "--unbake-out",
        type=str,
        default=None,
        help="Optional output .safetensors file path for unbaked dense weights.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=16,
        help="Number of top singular write modes to extract per matrix (default: 16).",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run deterministic 24-layer synthetic self-test with Entry X, Mid Z+Y_verbose, and Late L22..23 masking.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to write JSON DecompiledModelReport.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(argv) if argv is not None else None
    if raw_args and raw_args[0] in ("decompile", "unbake"):
        raw_args = raw_args[1:]

    parser = build_arg_parser()
    args = parser.parse_args(raw_args)

    if args.demo_synthetic:
        report = run_demo_synthetic(top_k=int(args.top_k))
    else:
        if not args.base or not args.target:
            parser.error("Provide both --base and --target, or pass --demo-synthetic.")
        axes_list = (
            [a.strip() for a in args.unbake_axes.split(",") if a.strip()]
            if args.unbake_axes
            else None
        )
        report = load_and_decompile_checkpoints(
            base_repo_or_dir=args.base,
            target_repo_or_dir=args.target,
            layers_spec=args.layers,
            basis_safetensors=args.basis,
            unbake_axes=axes_list,
            unbake_strength=float(args.unbake_strength),
            unbake_out_safetensors=args.unbake_out,
            top_k=int(args.top_k),
        )

    payload = report.to_dict()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_line = {
        "archetype": payload["structural_archetype"],
        "entry_x_shift_score": payload["entry_x_shift_score"],
        "reasoning_bloat_ratio": payload["reasoning_bloat_ratio"],
        "late_readout_masking_score": payload["late_readout_masking_score"],
        "num_spatial_components": len(payload["spatial_components"]),
    }
    if "unbake_summary" in payload:
        summary_line["unbake_removed_pct"] = payload["unbake_summary"]["removed_energy_eliminated_pct"]
        summary_line["unbake_max_leakage"] = payload["unbake_summary"]["max_preserve_leakage"]
    print(json.dumps(summary_line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
