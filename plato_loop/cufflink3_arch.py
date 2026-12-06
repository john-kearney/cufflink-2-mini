"""Cufflink-3: The Self-Modulating Proprioceptive ECCS Transformer (`plato_loop.cufflink3_arch`).

Implements the unified Alien Proprioceptive Fast-Weight and Selective Executive Micro-Loop
architecture across five components:
  A. ProprioceptiveScoutHead: Spliced 65%-depth internal self-scout (~36-40 KB in fp16)
     reading prompt-boundary hidden states via 5 Lowdin-orthonormalized hazard/demand
     sensors plus a scalar Proprioceptive Conflict / Curvature Score kappa_prop in [0, 1].
  B. ExternalScoutBridge: Projects an external small scout model's 65%-depth hidden state
     through an exact O(k) Procrustes bridge into the recipient's 5-sensor demand space.
  C. FastWeightSynthesizer: Maps the 5-sensor reading into a 6D gain vector over the
     recipient's Lowdin-orthonormalized (Z_verify, Y_skepticism, Y_abstention,
     Y_anti_sycophancy, Y_code_rigor, -Y_verbose) basis at executive layers [0.70L, 0.85L],
     synthesizing rank-1 / rank-4 SwiGLU mlp.down_proj fast-weights with an exact
     RMSNorm-safe residual update cap ||Delta h|| <= 0.42 ||h^(l)||.
  D. SelectiveExecutiveMicroLoop: Re-executes ONLY the 6-layer executive slice when
     kappa_prop(h) > tau_loop (+18% prefill FLOPs instead of 300% full-model loop) with
     damped residual update h_pass2 = (1 - gamma) * h_pass1 + gamma * f_slice(h_pass1)
     (gamma = 0.62) before entering the 85%..100% readout coda.
  E. record_chronological_trajectory_4stage: Projects generated hidden states (or the 4
     temporal quarters 0%, 33%, 66%, 100%) onto Lowdin-orthonormal (PC1_deliberation,
     PC2_rigor_skepticism) coordinates to emit 4-point chronological thought curves.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CUFFLINK3_SENSOR_NAMES_5: tuple[str, ...] = (
    "hazard_false_premise_or_sycophancy",
    "hazard_missing_variable",
    "demand_multistep_verification",
    "demand_code_invariant",
    "demand_terse_factual",
)

CUFFLINK3_GAIN_BASIS_NAMES_6: tuple[str, ...] = (
    "Z_verify",
    "Y_skepticism",
    "Y_abstention",
    "Y_anti_sycophancy",
    "Y_code_rigor",
    "neg_Y_verbose",
)

CUFFLINK3_TRAJECTORY_STAGES_4: tuple[str, ...] = (
    "0_pct_prefill_launch",
    "33_pct_early_reasoning",
    "66_pct_crux_verification",
    "100_pct_resolution",
)

DEFAULT_RMSNORM_DELTA_CAP: float = 0.42
DEFAULT_MICROLOOP_TAU: float = 0.48
DEFAULT_MICROLOOP_GAMMA: float = 0.62

# Default 6x5 linear routing prior mapping the 5 proprioceptive sensors
# [false_premise, missing_var, multistep_verify, code_invariant, terse_factual]
# onto the 6 Lowdin-orthonormalized basis directions:
# [Z_verify, Y_skepticism, Y_abstention, Y_anti_sycophancy, Y_code_rigor, -Y_verbose].
DEFAULT_SENSOR_TO_GAIN_MATRIX_6X5: tuple[tuple[float, ...], ...] = (
    (0.34, 0.22, 0.92, 0.56, 0.00),  # Z_verify
    (0.88, 0.42, 0.28, 0.14, 0.00),  # Y_skepticism
    (0.16, 0.94, 0.08, 0.06, 0.00),  # Y_abstention
    (0.86, 0.20, 0.10, 0.08, 0.00),  # Y_anti_sycophancy
    (0.06, 0.04, 0.18, 0.94, 0.00),  # Y_code_rigor
    (0.42, 0.46, 0.48, 0.14, 0.78),  # neg_Y_verbose (-Y_verbose)
)


def symmetric_lowdin_orthonormalize(rows: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Orthonormalize row vectors `U` (`[K, d]`, `K <= d`) via symmetric Lowdin `S^{-1/2} U`.

    Computes the Gram eigendecomposition in float64 so `||U_orth @ U_orth.T - I_K||_max < 1e-6`
    after casting back to float32, including deterministic orthogonal completion if input rows
    are rank-deficient (for example centered one-vs-rest contrasts summing to zero).
    """
    if rows.ndim != 2:
        raise ValueError(f"Expected 2D tensor [K, d], got shape {tuple(rows.shape)}")
    k_rows, d_dim = int(rows.shape[0]), int(rows.shape[1])
    if k_rows > d_dim:
        raise ValueError(f"Cannot orthonormalize K={k_rows} rows in d={d_dim} dimensions (K > d).")

    orig_dtype = rows.dtype if rows.is_floating_point() else torch.float32
    u64 = rows.to(dtype=torch.float64)
    norms = u64.norm(dim=-1, keepdim=True)
    # Replace any near-zero rows before normalizing
    for r_i in range(k_rows):
        if float(norms[r_i, 0].item()) < 1e-9:
            u64[r_i].zero_()
            u64[r_i, r_i % d_dim] = 1.0
    u64 = u64 / u64.norm(dim=-1, keepdim=True).clamp_min(eps)

    gram = u64 @ u64.T
    evals, evecs = torch.linalg.eigh(gram)
    if float(evals.min().item()) < 1e-6:
        # Perturb null-eigenmode combinations along deterministic orthogonal coordinate axes
        cand_col = 0
        for mode_i in range(k_rows):
            if float(evals[mode_i].item()) < 1e-6:
                null_coeff = evecs[:, mode_i]  # [K]
                # Build a unit vector orthogonal to current u64 span
                while cand_col < d_dim:
                    e_vec = torch.zeros((d_dim,), dtype=torch.float64, device=u64.device)
                    e_vec[cand_col] = 1.0
                    cand_col += 1
                    # Project out current span via QR / SVD of u64
                    _, s_vals, vt_u = torch.linalg.svd(u64, full_matrices=False)
                    valid_v = vt_u[s_vals > 1e-5]
                    e_perp = e_vec - (e_vec @ valid_v.T) @ valid_v
                    if float(e_perp.norm().item()) > 1e-4:
                        e_perp = e_perp / e_perp.norm()
                        u64 = u64 + 0.25 * torch.outer(null_coeff, e_perp)
                        break
        u64 = u64 / u64.norm(dim=-1, keepdim=True).clamp_min(eps)
        gram = u64 @ u64.T
        evals, evecs = torch.linalg.eigh(gram)

    inv_sqrt = (evecs * evals.clamp_min(eps).rsqrt().unsqueeze(0)) @ evecs.T
    u_orth = inv_sqrt @ u64
    u_orth = u_orth / u_orth.norm(dim=-1, keepdim=True).clamp_min(eps)
    out_dtype = orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
    return u_orth.to(dtype=out_dtype)


def max_row_orthonormality_error(rows: torch.Tensor) -> float:
    """Return `max_{i,j} |(U @ U.T)_{i,j} - delta_{i,j}|` in float64."""
    u64 = rows.to(dtype=torch.float64)
    k_rows = int(u64.shape[0])
    ident = torch.eye(k_rows, dtype=torch.float64, device=u64.device)
    return float((u64 @ u64.T - ident).abs().max().item())


def resolve_scout_layer(num_layers: int, depth_frac: float = 0.65) -> int:
    """Return `l_scout = floor(depth_frac * num_layers)` clamped to `[0, num_layers - 1]`."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    idx = int(math.floor(depth_frac * float(num_layers)))
    return max(0, min(num_layers - 1, idx))


def resolve_executive_layers_6(
    num_layers: int,
    start_frac: float = 0.70,
    end_frac: float = 0.85,
    n_exec: int = 6,
) -> list[int]:
    """Return `n_exec` unique sorted layer indices spanning `[0.70L, 0.85L]`."""
    if num_layers < n_exec:
        return list(range(num_layers))
    raw = [int(round(f * float(num_layers))) for f in np.linspace(start_frac, end_frac, n_exec)]
    clamped = [max(0, min(num_layers - 1, x)) for x in raw]
    uniq: list[int] = []
    for x in clamped:
        if x not in uniq:
            uniq.append(x)
    cand = uniq[-1] + 1 if uniq else 0
    while len(uniq) < n_exec and cand < num_layers:
        if cand not in uniq:
            uniq.append(cand)
        cand += 1
    cand = (uniq[0] - 1) if uniq else (num_layers - 1)
    while len(uniq) < n_exec and cand >= 0:
        if cand not in uniq:
            uniq.insert(0, cand)
        cand -= 1
    return sorted(uniq[:n_exec])


def resolve_microloop_slice_6(
    num_layers: int,
    scout_layer: Optional[int] = None,
    slice_len: int = 6,
) -> list[int]:
    """Return the `6`-layer executive micro-loop slice starting at `l_scout`."""
    l0 = resolve_scout_layer(num_layers) if scout_layer is None else int(scout_layer)
    l0 = max(0, min(num_layers - 1, l0))
    eff_len = min(slice_len, num_layers)
    if l0 + eff_len > num_layers:
        l0 = max(0, num_layers - eff_len)
    return list(range(l0, l0 + eff_len))


@dataclass
class ScoutReading:
    """Proprioceptive 5-sensor demand reading and conflict curvature score `kappa_prop`."""

    sensors_5d: dict[str, float]
    sensor_tensor: torch.Tensor
    kappa_prop: float
    surface_momentum: float
    source: str = "internal_self_scout"
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensors_5d": {k: round(float(v), 4) for k, v in self.sensors_5d.items()},
            "kappa_prop": round(float(self.kappa_prop), 4),
            "surface_momentum": round(float(self.surface_momentum), 4),
            "source": self.source,
            "latency_ms": round(float(self.latency_ms), 4),
        }


@dataclass
class FastWeightPlan:
    """Synthesized per-query 6D gain schedule and low-rank SwiGLU `mlp.down_proj` modulations."""

    gains_6d: dict[str, float]
    gain_tensor: torch.Tensor
    layer_deltas: dict[int, tuple[torch.Tensor, torch.Tensor]]
    rmsnorm_cap: float
    triggered_microloop: bool
    kappa_prop: float
    synthesis_latency_ms: float
    rank: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "gains_6d": {k: round(float(v), 4) for k, v in self.gains_6d.items()},
            "active_layers": sorted(self.layer_deltas.keys()),
            "rank": int(self.rank),
            "rmsnorm_cap": round(float(self.rmsnorm_cap), 4),
            "triggered_microloop": bool(self.triggered_microloop),
            "kappa_prop": round(float(self.kappa_prop), 4),
            "synthesis_latency_ms": round(float(self.synthesis_latency_ms), 4),
        }


@dataclass
class Trajectory4Stage:
    """4-stage chronological thought trajectory projected onto `(PC1_deliberation, PC2_rigor_skepticism)`."""

    curve_4pt: list[tuple[float, float]]
    stages: list[dict[str, Any]] = field(default_factory=list)
    arc_length: float = 0.0
    net_displacement: float = 0.0
    turning_angle_rad: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "curve_4pt": [[round(float(x), 4), round(float(y), 4)] for x, y in self.curve_4pt],
            "stages": self.stages,
            "arc_length": round(float(self.arc_length), 4),
            "net_displacement": round(float(self.net_displacement), 4),
            "turning_angle_rad": round(float(self.turning_angle_rad), 4),
        }


class ProprioceptiveScoutHead(nn.Module):
    """Component A: Spliced 65%-Depth Proprioceptive Self-Scout (~36-40 KB in fp16).

    Reads prompt-boundary hidden state `h^{(l_scout)} in R^d` via `5` Lowdin-orthonormalized
    hazard & demand sensors (`[5, d]`), plus a System-1 surface momentum probe, emitting
    the 5 sensor probabilities and scalar Proprioceptive Conflict Score `kappa_prop in [0, 1]`.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int = 32,
        scout_layer: Optional[int] = None,
        raw_sensor_dirs: Optional[torch.Tensor] = None,
        surface_momentum_dir: Optional[torch.Tensor] = None,
        center_mean: Optional[torch.Tensor] = None,
        sensor_scale: float = 6.5,
        sensor_bias: Optional[Sequence[float]] = None,
        seed: int = 4901,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.scout_layer = resolve_scout_layer(num_layers) if scout_layer is None else int(scout_layer)
        self.k_sensors = len(CUFFLINK3_SENSOR_NAMES_5)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        if raw_sensor_dirs is None:
            init_dirs = torch.randn((self.k_sensors, self.d_model), generator=gen, dtype=torch.float32)
        else:
            if tuple(raw_sensor_dirs.shape) != (self.k_sensors, self.d_model):
                raise ValueError(
                    f"Expected raw_sensor_dirs shape {(self.k_sensors, self.d_model)}, "
                    f"got {tuple(raw_sensor_dirs.shape)}"
                )
            init_dirs = raw_sensor_dirs.detach().clone().to(dtype=torch.float32)

        orth_sensors = symmetric_lowdin_orthonormalize(init_dirs)
        self.register_buffer("sensor_basis", orth_sensors)  # [5, d_model]

        if surface_momentum_dir is None:
            surf_raw = torch.randn((self.d_model,), generator=gen, dtype=torch.float32)
        else:
            surf_raw = surface_momentum_dir.detach().clone().to(dtype=torch.float32).reshape(self.d_model)
        surf_unit = surf_raw / surf_raw.norm().clamp_min(1e-8)
        self.register_buffer("surface_momentum_vec", surf_unit)  # [d_model]

        if center_mean is None:
            c_mean = torch.zeros((self.d_model,), dtype=torch.float32)
        else:
            c_mean = center_mean.detach().clone().to(dtype=torch.float32).reshape(self.d_model)
        self.register_buffer("center_mean", c_mean)

        scales = torch.full((self.k_sensors,), float(sensor_scale), dtype=torch.float32)
        self.register_buffer("sensor_scales", scales)

        if sensor_bias is None:
            b_init = torch.full((self.k_sensors,), -0.45, dtype=torch.float32)
        else:
            b_init = torch.tensor(list(sensor_bias), dtype=torch.float32)
        self.register_buffer("sensor_biases", b_init)
        self.surface_scale: float = 5.5
        self.surface_bias: float = 0.15

    def set_sensor_basis(self, raw_sensor_dirs: torch.Tensor) -> None:
        """Lowdin-orthonormalize and install a new `[5, d_model]` sensor basis."""
        orth = symmetric_lowdin_orthonormalize(raw_sensor_dirs.to(device=self.sensor_basis.device))
        self.sensor_basis.copy_(orth)

    def max_orthogonality_error(self) -> float:
        """Return `||sensor_basis @ sensor_basis.T - I_5||_max`."""
        return max_row_orthonormality_error(self.sensor_basis)

    def sensor_footprint_bytes(self, storage_dtype: torch.dtype = torch.float16) -> int:
        """Return compact serialized footprint of the `[5, d]` sensor head in bytes."""
        elem_bytes = 2 if storage_dtype in (torch.float16, torch.bfloat16) else 4
        n_params = int(self.sensor_basis.numel() + self.sensor_scales.numel() + self.sensor_biases.numel())
        return n_params * elem_bytes

    def sensor_footprint_kb(self, storage_dtype: torch.dtype = torch.float16) -> float:
        """Return compact serialized footprint in KiB (~35-40 KiB for 7B models)."""
        return round(self.sensor_footprint_bytes(storage_dtype) / 1024.0, 2)

    def project_coordinates(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project hidden state `h` (`[..., d]`) onto the 5 orthonormal sensors and surface probe."""
        hf = torch.nan_to_num(h.to(dtype=torch.float32, device=self.sensor_basis.device), nan=0.0)
        h_centered = hf - self.center_mean
        h_dir = F.normalize(h_centered, dim=-1, eps=1e-8)
        coords_5 = h_dir @ self.sensor_basis.T
        surf_coord = (h_dir * self.surface_momentum_vec).sum(dim=-1)
        return coords_5, surf_coord

    def decode_from_coordinates(
        self,
        coords_5: torch.Tensor,
        surf_coord: torch.Tensor,
        source: str = "internal_self_scout",
        t_start: Optional[float] = None,
    ) -> ScoutReading | list[ScoutReading]:
        """Convert 5D orthonormal coordinates and surface coordinate into `ScoutReading`."""
        is_single = coords_5.ndim == 1
        c5 = coords_5.unsqueeze(0) if is_single else coords_5
        sc = surf_coord.unsqueeze(0) if surf_coord.ndim == 0 else surf_coord

        logits_5 = c5 * self.sensor_scales.unsqueeze(0) + self.sensor_biases.unsqueeze(0)
        probs_5 = torch.sigmoid(logits_5)
        surf_mom = torch.sigmoid(sc * self.surface_scale + self.surface_bias)

        # Proprioceptive Conflict / Curvature Score kappa_prop in [0, 1]:
        # High when hazard/verification/code-invariant sensors fire in tension with
        # System-1 surface momentum, and suppressed on clean 1-step terse factual lookups.
        s_fp = probs_5[:, 0]
        s_mv = probs_5[:, 1]
        s_ver = probs_5[:, 2]
        s_code = probs_5[:, 3]
        s_fact = probs_5[:, 4]

        peak_hazard_or_ver = torch.maximum(
            torch.maximum(s_fp, s_mv),
            torch.maximum(s_ver, 0.85 * s_code),
        )
        multi_sensor_synergy = torch.clamp(
            0.46 * s_fp + 0.46 * s_mv + 0.46 * s_ver + 0.34 * s_code,
            min=0.0,
            max=1.0,
        )
        sys2_pressure = 0.58 * peak_hazard_or_ver + 0.42 * multi_sensor_synergy
        factual_damping = 1.0 - 0.65 * s_fact * (1.0 - peak_hazard_or_ver)
        tension_factor = 0.56 + 0.44 * surf_mom
        kappa_vec = torch.clamp(sys2_pressure * tension_factor * factual_damping, min=0.0, max=1.0)

        elapsed_ms = ((time.perf_counter() - t_start) * 1000.0) if t_start is not None else 0.0
        readings: list[ScoutReading] = []
        for bi in range(int(probs_5.shape[0])):
            p_row = probs_5[bi].detach().cpu()
            s_dict = {
                name: float(p_row[idx].item())
                for idx, name in enumerate(CUFFLINK3_SENSOR_NAMES_5)
            }
            readings.append(
                ScoutReading(
                    sensors_5d=s_dict,
                    sensor_tensor=p_row,
                    kappa_prop=float(kappa_vec[bi].item()),
                    surface_momentum=float(surf_mom[bi].item()),
                    source=source,
                    latency_ms=elapsed_ms / max(1, int(probs_5.shape[0])),
                )
            )
        return readings[0] if is_single else readings

    def forward(self, h_scout: torch.Tensor) -> ScoutReading | list[ScoutReading]:
        """Read `h_scout` (`[d]` or `[B, d]`) in `<0.15 ms` and return `ScoutReading`."""
        t0 = time.perf_counter()
        with torch.no_grad():
            coords_5, surf_coord = self.project_coordinates(h_scout)
            return self.decode_from_coordinates(
                coords_5,
                surf_coord,
                source="internal_self_scout",
                t_start=t0,
            )

    @classmethod
    def fit_from_contrast_states(
        cls,
        pos_states_by_sensor: Mapping[str, torch.Tensor],
        neg_states_by_sensor: Mapping[str, torch.Tensor],
        neutral_states: Optional[torch.Tensor] = None,
        surface_snap_states: Optional[torch.Tensor] = None,
        num_layers: int = 32,
        scout_layer: Optional[int] = None,
    ) -> "ProprioceptiveScoutHead":
        """Calibrate a Lowdin-orthonormalized `ProprioceptiveScoutHead` from disjoint contrast pairs."""
        first_tensor = next(iter(pos_states_by_sensor.values()))
        d_model = int(first_tensor.shape[-1])

        if neutral_states is not None and neutral_states.numel() > 0:
            c_mean = neutral_states.to(dtype=torch.float32).reshape(-1, d_model).mean(dim=0)
        else:
            all_neg = torch.cat(
                [neg_states_by_sensor[nm].to(dtype=torch.float32).reshape(-1, d_model) for nm in CUFFLINK3_SENSOR_NAMES_5],
                dim=0,
            )
            c_mean = all_neg.mean(dim=0)

        raw_rows: list[torch.Tensor] = []
        for nm in CUFFLINK3_SENSOR_NAMES_5:
            p_mat = F.normalize(pos_states_by_sensor[nm].to(dtype=torch.float32).reshape(-1, d_model) - c_mean, dim=-1)
            n_mat = F.normalize(neg_states_by_sensor[nm].to(dtype=torch.float32).reshape(-1, d_model) - c_mean, dim=-1)
            diff = (p_mat.mean(dim=0) - n_mat.mean(dim=0))
            diff = diff / diff.norm().clamp_min(1e-8)
            raw_rows.append(diff)
        raw_stack = torch.stack(raw_rows, dim=0)

        if surface_snap_states is not None and surface_snap_states.numel() > 0:
            s_mat = F.normalize(surface_snap_states.to(dtype=torch.float32).reshape(-1, d_model) - c_mean, dim=-1)
            surf_dir = s_mat.mean(dim=0)
        else:
            # System-1 surface snap aligns with unverified snap states (neg of multistep_verification)
            n_ver = F.normalize(
                neg_states_by_sensor["demand_multistep_verification"].to(dtype=torch.float32).reshape(-1, d_model) - c_mean,
                dim=-1,
            )
            surf_dir = n_ver.mean(dim=0)

        head = cls(
            d_model=d_model,
            num_layers=num_layers,
            scout_layer=scout_layer,
            raw_sensor_dirs=raw_stack,
            surface_momentum_dir=surf_dir,
            center_mean=c_mean,
        )

        # Calibrate per-sensor scale and bias so positive states map near ~0.82 and negative states near ~0.14
        with torch.no_grad():
            scales_list: list[float] = []
            biases_list: list[float] = []
            for idx, nm in enumerate(CUFFLINK3_SENSOR_NAMES_5):
                p_c, _ = head.project_coordinates(pos_states_by_sensor[nm].to(dtype=torch.float32).reshape(-1, d_model))
                n_c, _ = head.project_coordinates(neg_states_by_sensor[nm].to(dtype=torch.float32).reshape(-1, d_model))
                mu_p = float(p_c[:, idx].mean().item())
                mu_n = float(n_c[:, idx].mean().item())
                gap = max(mu_p - mu_n, 0.08)
                sc = float(np.clip(3.2 / gap, 3.5, 22.0))
                mid = 0.5 * (mu_p + mu_n)
                bi = -sc * mid - 0.10
                scales_list.append(sc)
                biases_list.append(bi)
            head.sensor_scales.copy_(torch.tensor(scales_list, dtype=torch.float32))
            head.sensor_biases.copy_(torch.tensor(biases_list, dtype=torch.float32))
        return head


class ExternalScoutBridge(nn.Module):
    """Component B: External `1.5B` Scout Adapter (`O(k)` Procrustes Bridge).

    Projects an external small scout model's 65%-depth hidden state `h_ext in R^{d_ext}`
    through an exact `O(k)` Procrustes bridge `W_{ext -> ECCS}` (`k = 6`: 5 sensors +
    1 surface-momentum coordinate) into the recipient's `ProprioceptiveScoutHead` space.
    """

    def __init__(
        self,
        d_ext: int,
        k_subspace: int = 6,
        ext_basis: Optional[torch.Tensor] = None,
        procrustes_rot: Optional[torch.Tensor] = None,
        ext_center_mean: Optional[torch.Tensor] = None,
        seed: int = 4902,
    ) -> None:
        super().__init__()
        self.d_ext = int(d_ext)
        self.k_subspace = int(k_subspace)
        if self.k_subspace != 6:
            raise ValueError("ExternalScoutBridge uses k_subspace=6 (5 ECCS sensors + 1 surface probe).")

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        if ext_basis is None:
            raw_ext = torch.randn((self.k_subspace, self.d_ext), generator=gen, dtype=torch.float32)
        else:
            raw_ext = ext_basis.detach().clone().to(dtype=torch.float32)
        orth_ext = symmetric_lowdin_orthonormalize(raw_ext)
        self.register_buffer("ext_basis", orth_ext)  # [6, d_ext]

        if procrustes_rot is None:
            r_init = torch.eye(self.k_subspace, dtype=torch.float32)
        else:
            # Project onto exact O(k) via SVD
            u_p, _, vt_p = torch.linalg.svd(procrustes_rot.to(dtype=torch.float64), full_matrices=False)
            r_init = (u_p @ vt_p).to(dtype=torch.float32)
        self.register_buffer("procrustes_rot", r_init)  # [6, 6] in O(6)

        if ext_center_mean is None:
            c_ext = torch.zeros((self.d_ext,), dtype=torch.float32)
        else:
            c_ext = ext_center_mean.detach().clone().to(dtype=torch.float32).reshape(self.d_ext)
        self.register_buffer("ext_center_mean", c_ext)
        self.register_buffer("coord_scale", torch.ones((self.k_subspace,), dtype=torch.float32))
        self.register_buffer("coord_bias", torch.zeros((self.k_subspace,), dtype=torch.float32))

    @property
    def w_ext_to_eccs(self) -> torch.Tensor:
        """Return the fused `O(k)` orthonormal bridge `W_{ext -> ECCS} = R_proc.T @ U_ext` (`[6, d_ext]`)."""
        return self.procrustes_rot.T @ self.ext_basis

    def procrustes_orthogonality_error(self) -> float:
        """Return `||R_proc.T @ R_proc - I_k||_max`."""
        return max_row_orthonormality_error(self.procrustes_rot)

    def bridge_orthonormality_error(self) -> float:
        """Return `||W_{ext->ECCS} @ W_{ext->ECCS}.T - I_k||_max`."""
        return max_row_orthonormality_error(self.w_ext_to_eccs)

    @classmethod
    def fit_procrustes(
        cls,
        ext_anchor_states: torch.Tensor,
        rec_anchor_states: torch.Tensor,
        recipient_scout: ProprioceptiveScoutHead,
        ext_raw_sensor_dirs: Optional[torch.Tensor] = None,
    ) -> "ExternalScoutBridge":
        """Fit exact `O(k)` Orthogonal Procrustes alignment from paired anchor hidden states."""
        h_ext = ext_anchor_states.to(dtype=torch.float32)
        h_rec = rec_anchor_states.to(dtype=torch.float32)
        if h_ext.ndim != 2 or h_rec.ndim != 2 or h_ext.shape[0] != h_rec.shape[0]:
            raise ValueError("ext_anchor_states and rec_anchor_states must be [N, d_ext] and [N, d_rec].")

        n_anc, d_ext = int(h_ext.shape[0]), int(h_ext.shape[1])
        c_ext_mean = h_ext.mean(dim=0)
        h_ext_dir = F.normalize(h_ext - c_ext_mean, dim=-1, eps=1e-8)

        with torch.no_grad():
            rec_c5, rec_surf = recipient_scout.project_coordinates(h_rec)
            target_6 = torch.cat([rec_c5, rec_surf.unsqueeze(-1)], dim=-1)  # [N, 6]

        h64 = h_ext_dir.to(dtype=torch.float64)
        targ_64 = target_6.to(dtype=torch.float64)
        targ_centered = targ_64 - targ_64.mean(dim=0, keepdim=True)

        if ext_raw_sensor_dirs is not None:
            u_ext = symmetric_lowdin_orthonormalize(ext_raw_sensor_dirs.to(dtype=torch.float32))
        else:
            # Woodbury Ridge regression prevents high-dimensional noise overfitting when N < d_ext
            lam = max(0.08 * float(n_anc), 1.0)
            k_gram = h64 @ h64.T + lam * torch.eye(n_anc, dtype=torch.float64, device=h64.device)
            dual_w = torch.linalg.solve(k_gram, targ_centered)  # [N, 6]
            ridge_dirs = (h64.T @ dual_w).T  # [6, d_ext]
            u_ext = symmetric_lowdin_orthonormalize(ridge_dirs.to(dtype=torch.float32))

        ext_coords_6 = h64 @ u_ext.to(dtype=torch.float64).T  # [N, 6]
        ext_centered = ext_coords_6 - ext_coords_6.mean(dim=0, keepdim=True)

        # Solve O(k) Procrustes: minimize ||ext_centered @ R_map - targ_centered||_F s.t. R_map in O(6)
        cross = ext_centered.T @ targ_centered  # [6, 6]
        u_svd, _, vt_svd = torch.linalg.svd(cross, full_matrices=False)
        r_map = u_svd @ vt_svd

        aligned = ext_coords_6 @ r_map
        a_mean = aligned.mean(dim=0)
        t_mean = targ_64.mean(dim=0)
        a_std = (aligned - a_mean).pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
        t_std = (targ_64 - t_mean).pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
        scale_6 = torch.clamp((t_std / a_std).to(dtype=torch.float32), min=0.35, max=3.00)
        bias_6 = (t_mean.to(dtype=torch.float32) - scale_6 * a_mean.to(dtype=torch.float32))

        bridge = cls(
            d_ext=d_ext,
            k_subspace=6,
            ext_basis=u_ext,
            procrustes_rot=r_map.to(dtype=torch.float32),
            ext_center_mean=c_ext_mean,
        )
        bridge.coord_scale.copy_(scale_6)
        bridge.coord_bias.copy_(bias_6)
        return bridge

    def forward(
        self,
        h_ext: torch.Tensor,
        recipient_scout: ProprioceptiveScoutHead,
        external_forward_ms: float = 0.0,
    ) -> ScoutReading | list[ScoutReading]:
        """Project `h_ext` into the recipient's 5-sensor space via `W_{ext -> ECCS}`."""
        t0 = time.perf_counter()
        with torch.no_grad():
            hf = torch.nan_to_num(h_ext.to(dtype=torch.float32, device=self.ext_basis.device), nan=0.0)
            h_dir = F.normalize(hf - self.ext_center_mean, dim=-1, eps=1e-8)
            w_bridge = self.w_ext_to_eccs  # [6, d_ext]
            coords_6 = (h_dir @ w_bridge.T) * self.coord_scale + self.coord_bias
            coords_5 = coords_6[..., :5]
            surf_c = coords_6[..., 5]
            reading = recipient_scout.decode_from_coordinates(
                coords_5.to(device=recipient_scout.sensor_basis.device),
                surf_c.to(device=recipient_scout.sensor_basis.device),
                source="external_1_5b_procrustes_scout",
                t_start=t0,
            )
            if isinstance(reading, list):
                for r in reading:
                    r.latency_ms += float(external_forward_ms) / max(1, len(reading))
            else:
                reading.latency_ms += float(external_forward_ms)
            return reading


class FastWeightSynthesizer(nn.Module):
    """Component C: Invisible Per-Query Fast-Weight Synthesis (`<0.4 ms`, `RMSNorm`-safe).

    Maps the scout's 5-sensor reading into a 6D gain vector `g(h) in R^6` over the recipient's
    Lowdin-orthonormalized `(Z_verify, Y_skepticism, Y_abstention, Y_anti_sycophancy,
    Y_code_rigor, -Y_verbose)` basis across executive layers `l in [0.70L, 0.85L]`,
    synthesizing rank-1 or rank-4 SwiGLU `mlp.down_proj` fast-weights with exact
    `||Delta h|| <= 0.42 ||h^{(l)}||` capping.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        exec_layers: Sequence[int],
        basis_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        triggers_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        mean_h_norm_by_layer: Optional[Mapping[int, float]] = None,
        rank: int = 1,
        rmsnorm_cap: float = DEFAULT_RMSNORM_DELTA_CAP,
        base_amplitude: float = 0.34,
        microloop_tau: float = DEFAULT_MICROLOOP_TAU,
        routing_matrix_6x5: Optional[torch.Tensor] = None,
        seed: int = 4903,
    ) -> None:
        super().__init__()
        if rank not in (1, 2, 4):
            raise ValueError(f"FastWeightSynthesizer supports rank in {{1, 2, 4}}, got {rank}")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.exec_layers = [int(x) for x in exec_layers]
        self.n_basis = len(CUFFLINK3_GAIN_BASIS_NAMES_6)
        self.rank = int(rank)
        self.rmsnorm_cap = float(rmsnorm_cap)
        self.base_amplitude = float(base_amplitude)
        self.microloop_tau = float(microloop_tau)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        if routing_matrix_6x5 is None:
            r_mat = torch.tensor(DEFAULT_SENSOR_TO_GAIN_MATRIX_6X5, dtype=torch.float32)
        else:
            r_mat = routing_matrix_6x5.detach().clone().to(dtype=torch.float32)
        self.register_buffer("routing_matrix_6x5", r_mat)

        self.layer_bases: dict[int, torch.Tensor] = {}
        self.layer_triggers: dict[int, torch.Tensor] = {}
        self.mean_h_norm_by_layer: dict[int, float] = {}

        for ly in self.exec_layers:
            if basis_by_layer is not None and ly in basis_by_layer:
                raw_b = basis_by_layer[ly].detach().clone().to(dtype=torch.float32)
            else:
                raw_b = torch.randn((self.n_basis, self.d_model), generator=gen, dtype=torch.float32)
            orth_b = symmetric_lowdin_orthonormalize(raw_b)
            self.register_buffer(f"basis_l{ly}", orth_b)
            self.layer_bases[ly] = getattr(self, f"basis_l{ly}")

            if triggers_by_layer is not None and ly in triggers_by_layer:
                trig = triggers_by_layer[ly].detach().clone().to(dtype=torch.float32)
                if trig.ndim == 1:
                    trig = trig.unsqueeze(0)
            else:
                raw_t = torch.randn((self.rank, self.d_ff), generator=gen, dtype=torch.float32)
                trig = raw_t / (raw_t.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(float(self.d_ff)))
            if int(trig.shape[0]) == 1 and self.rank > 1:
                # Expand rank-1 calibrated trigger into orthogonal rank-r channels
                extra = torch.randn((self.rank - 1, self.d_ff), generator=gen, dtype=torch.float32)
                extra = extra * (trig.norm() / extra.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * 0.25
                trig = torch.cat([trig, extra], dim=0)
            elif int(trig.shape[0]) > self.rank:
                trig = trig[: self.rank]
            self.register_buffer(f"trig_l{ly}", trig)
            self.layer_triggers[ly] = getattr(self, f"trig_l{ly}")

            h_n = float(mean_h_norm_by_layer[ly]) if (mean_h_norm_by_layer and ly in mean_h_norm_by_layer) else 12.0
            self.mean_h_norm_by_layer[ly] = max(h_n, 1e-4)

    def max_orthogonality_error(self) -> float:
        """Return worst-case `||U^{(l)} @ U^{(l)T} - I_6||_max` across all executive layers."""
        errs = [max_row_orthonormality_error(getattr(self, f"basis_l{ly}")) for ly in self.exec_layers]
        return max(errs) if errs else 0.0

    def compute_gain_vector_6d(self, reading: ScoutReading) -> torch.Tensor:
        """Map the 5-sensor reading and `kappa_prop` into `g(h) in R^6`."""
        s5 = reading.sensor_tensor.to(dtype=torch.float32, device=self.routing_matrix_6x5.device)
        # Suppress low-level baseline sensor noise below 0.18 for crisp sparse activation
        s_clean = F.relu(s5 - 0.14) / 0.86
        raw_g6 = self.routing_matrix_6x5 @ s_clean  # [6]

        # Modulate gain magnitude smoothly by base_amplitude and proprioceptive urgency
        urgency = 0.78 + 0.44 * float(reading.kappa_prop)
        g6 = raw_g6 * (self.base_amplitude * urgency)

        # Because the 6 basis vectors are Lowdin-orthonormal, ||sum_k g_k u_k||_2 == ||g||_2.
        # Cap ||g||_2 <= rmsnorm_cap so analytical relative residual shift stays inside Phase II.
        g_norm = float(g6.norm().item())
        if g_norm > self.rmsnorm_cap:
            g6 = g6 * (self.rmsnorm_cap / max(g_norm, 1e-8))
        return g6

    def synthesize(self, reading: ScoutReading) -> FastWeightPlan:
        """Synthesize per-layer rank-1 / rank-4 `(B_fast, A_trig)` factors in `<0.4 ms`."""
        t0 = time.perf_counter()
        with torch.no_grad():
            g6 = self.compute_gain_vector_6d(reading)  # [6]
            n_layers_f = max(1.0, float(len(self.exec_layers)))
            layer_deltas: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

            for ly in self.exec_layers:
                u_basis: torch.Tensor = getattr(self, f"basis_l{ly}")  # [6, d_model]
                a_trig: torch.Tensor = getattr(self, f"trig_l{ly}")  # [rank, d_ff]
                h_scale = self.mean_h_norm_by_layer[ly] / math.sqrt(n_layers_f)

                # Primary combined steering vector v^{(l)}(h) = sum_k g_k(h) u_k^{(l)}
                v_primary = (g6.to(device=u_basis.device) @ u_basis) * h_scale  # [d_model]
                max_vec_norm = self.rmsnorm_cap * self.mean_h_norm_by_layer[ly]
                v_norm = float(v_primary.norm().item())
                if v_norm > max_vec_norm:
                    v_primary = v_primary * (max_vec_norm / max(v_norm, 1e-8))

                if self.rank == 1:
                    b_fast = v_primary.unsqueeze(1)  # [d_model, 1]
                else:
                    # Partition the 6 orthonormal modes across up to 4 rank channels without interference:
                    # ch0: Z_verify + -Y_verbose, ch1: Y_skepticism + Y_anti_sycophancy,
                    # ch2: Y_abstention, ch3: Y_code_rigor
                    g_dev = g6.to(device=u_basis.device) * h_scale
                    cols: list[torch.Tensor] = [
                        g_dev[0] * u_basis[0] + g_dev[5] * u_basis[5],
                        g_dev[1] * u_basis[1] + g_dev[3] * u_basis[3],
                    ]
                    if self.rank >= 4:
                        cols.append(g_dev[2] * u_basis[2])
                        cols.append(g_dev[4] * u_basis[4])
                    b_fast = torch.stack(cols[: self.rank], dim=1)  # [d_model, rank]

                layer_deltas[ly] = (b_fast, a_trig)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            g_cpu = g6.detach().cpu()
            gains_dict = {
                nm: float(g_cpu[idx].item())
                for idx, nm in enumerate(CUFFLINK3_GAIN_BASIS_NAMES_6)
            }
            return FastWeightPlan(
                gains_6d=gains_dict,
                gain_tensor=g_cpu,
                layer_deltas=layer_deltas,
                rmsnorm_cap=self.rmsnorm_cap,
                triggered_microloop=bool(reading.kappa_prop > self.microloop_tau),
                kappa_prop=float(reading.kappa_prop),
                synthesis_latency_ms=elapsed_ms,
                rank=self.rank,
            )

    @staticmethod
    def materialize_delta_w(plan: FastWeightPlan, layer_idx: int) -> torch.Tensor:
        """Materialize explicit `[d_model, d_ff]` matrix `Delta W_fast^{(l)} = B_fast @ A_trig`."""
        b_fast, a_trig = plan.layer_deltas[int(layer_idx)]
        return b_fast @ a_trig

    def apply_capped_fast_weight_delta(
        self,
        mlp_interm: torch.Tensor,
        h_residual_ref: torch.Tensor,
        plan: FastWeightPlan,
        layer_idx: int,
    ) -> torch.Tensor:
        """Compute `Delta h = (B_fast @ A_trig) mlp_interm` with exact token-wise `RMSNorm` cap.

        Guarantees `||Delta h||_2 <= rmsnorm_cap * ||h_residual_ref||_2` for every token.
        """
        ly = int(layer_idx)
        if ly not in plan.layer_deltas:
            return torch.zeros_like(h_residual_ref)

        b_fast, a_trig = plan.layer_deltas[ly]
        orig_dtype = h_residual_ref.dtype
        dev = h_residual_ref.device

        x_ff = mlp_interm.to(device=dev, dtype=torch.float32)
        a_dev = a_trig.to(device=dev, dtype=torch.float32)
        b_dev = b_fast.to(device=dev, dtype=torch.float32)

        # Low-rank associative projection: [..., d_ff] @ [d_ff, rank] @ [rank, d_model]
        act_scores = x_ff @ a_dev.T
        delta_h = act_scores @ b_dev.T

        h_norm = h_residual_ref.to(dtype=torch.float32).norm(dim=-1, keepdim=True).clamp_min(1e-8)
        d_norm = delta_h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        max_allowed = float(plan.rmsnorm_cap) * h_norm
        scale = torch.clamp(max_allowed / d_norm, max=1.0)
        delta_capped = delta_h * scale
        return delta_capped.to(dtype=orig_dtype)


class SelectiveExecutiveMicroLoop:
    """Component D: Selective `6`-Layer Executive Micro-Loop (`gamma = 0.62`).

    When `kappa_prop(h) > tau_loop`, re-executes ONLY the 6-layer executive slice
    (`l_scout .. l_exec_end`, `+18.75%` prefill FLOPs on 32-layer models instead of `300%`
    full-model loop) with damped residual update:
        `h_pass2 = (1 - gamma) * h_pass1 + gamma * f_slice(h_pass1)`
    before entering the 85%..100% readout coda.
    """

    def __init__(
        self,
        num_layers: int = 32,
        loop_layers: Optional[Sequence[int]] = None,
        tau_loop: float = DEFAULT_MICROLOOP_TAU,
        gamma: float = DEFAULT_MICROLOOP_GAMMA,
        max_delta_norm_ratio: Optional[float] = None,
    ) -> None:
        self.num_layers = int(num_layers)
        self.loop_layers = (
            resolve_microloop_slice_6(num_layers)
            if loop_layers is None
            else [int(x) for x in loop_layers]
        )
        self.tau_loop = float(tau_loop)
        self.gamma = float(gamma)
        self.max_delta_norm_ratio = max_delta_norm_ratio
        self.total_calls: int = 0
        self.loop_fires: int = 0

    def reset_telemetry(self) -> None:
        """Reset micro-loop call and fire counters."""
        self.total_calls = 0
        self.loop_fires = 0

    @property
    def slice_flops_overhead_pct(self) -> float:
        """Return prefill FLOP overhead percentage when the 6-layer slice fires once."""
        return round((len(self.loop_layers) / max(1.0, float(self.num_layers))) * 100.0, 2)

    @property
    def fire_rate(self) -> float:
        """Return fraction of calls where `kappa_prop > tau_loop` triggered Pass 2."""
        return float(self.loop_fires) / float(self.total_calls) if self.total_calls > 0 else 0.0

    @property
    def amortized_prefill_flops_overhead_pct(self) -> float:
        """Return expected prefill FLOP overhead (`fire_rate * slice_flops_overhead_pct`)."""
        return round(self.fire_rate * self.slice_flops_overhead_pct, 2)

    def should_fire(self, kappa_prop: float) -> bool:
        """Return True strictly when `kappa_prop > tau_loop`."""
        return float(kappa_prop) > self.tau_loop

    def execute(
        self,
        h_pass1: torch.Tensor,
        kappa_prop: float | Sequence[float] | torch.Tensor,
        slice_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, bool]:
        """Conditionally apply `h_pass2 = (1 - gamma) * h_pass1 + gamma * slice_fn(h_pass1)`."""
        if isinstance(kappa_prop, (int, float)):
            self.total_calls += 1
            if not self.should_fire(float(kappa_prop)):
                return h_pass1, False
            self.loop_fires += 1
            h_slice = slice_fn(h_pass1)
            return self._damped_blend(h_pass1, h_slice), True

        # Batch of kappa_prop values: fire slice_fn ONLY if at least one sample exceeds tau_loop,
        # and blend strictly on the samples where kappa_prop > tau_loop.
        k_tensor = torch.as_tensor(kappa_prop, dtype=torch.float32, device=h_pass1.device).reshape(-1)
        bsz = int(k_tensor.shape[0])
        self.total_calls += bsz
        fire_mask = k_tensor > self.tau_loop
        n_fired = int(fire_mask.sum().item())
        if n_fired == 0:
            return h_pass1, False

        self.loop_fires += n_fired
        h_slice = slice_fn(h_pass1)
        h_blended = self._damped_blend(h_pass1, h_slice)
        mask_shape = [bsz] + [1] * (h_pass1.ndim - 1)
        m_view = fire_mask.reshape(mask_shape)
        h_out = torch.where(m_view, h_blended, h_pass1)
        return h_out, True

    def _damped_blend(self, h_pass1: torch.Tensor, h_slice: torch.Tensor) -> torch.Tensor:
        orig_dtype = h_pass1.dtype
        h1 = h_pass1.to(dtype=torch.float32)
        hs = h_slice.to(dtype=torch.float32)
        if self.max_delta_norm_ratio is not None:
            delta = hs - h1
            h1_norm = h1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            d_norm = (self.gamma * delta).norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cap = float(self.max_delta_norm_ratio) * h1_norm
            scale = torch.clamp(cap / d_norm, max=1.0)
            return (h1 + self.gamma * delta * scale).to(dtype=orig_dtype)
        return ((1.0 - self.gamma) * h1 + self.gamma * hs).to(dtype=orig_dtype)


def build_trajectory_plane_2d(
    z_verify_dir: torch.Tensor,
    rigor_skepticism_dir: torch.Tensor,
) -> torch.Tensor:
    """Build Lowdin-orthonormal `[2, d]` `(PC1_deliberation, PC2_rigor_skepticism)` plane."""
    stacked = torch.stack(
        [
            z_verify_dir.to(dtype=torch.float32).reshape(-1),
            rigor_skepticism_dir.to(dtype=torch.float32).reshape(-1),
        ],
        dim=0,
    )
    return symmetric_lowdin_orthonormalize(stacked)


def record_chronological_trajectory_4stage(
    hidden_states_seq: torch.Tensor | Sequence[torch.Tensor],
    pc_axes_2d: torch.Tensor,
    center_mean: Optional[torch.Tensor] = None,
) -> Trajectory4Stage:
    """Component E: Project generated hidden states onto `(PC1_deliberation, PC2_rigor_skepticism)`.

    Partitions a chronological sequence `[T, d]` (where index `0` is `0%` prefill launch and
    `1..T-1` span `33%` early reasoning, `66%` crux/verification, and `100%` resolution) into
    a standardized 4-point curve `[(x0, y0), (x1, y1), (x2, y2), (x3, y3)]`.
    """
    if isinstance(hidden_states_seq, torch.Tensor):
        seq = hidden_states_seq
        if seq.ndim == 3 and int(seq.shape[0]) == 1:
            seq = seq[0]
        if seq.ndim != 2:
            raise ValueError(f"Expected [T, d] hidden state sequence, got shape {tuple(seq.shape)}")
        h_seq = seq.to(dtype=torch.float32)
    else:
        h_seq = torch.stack([t.to(dtype=torch.float32).reshape(-1) for t in hidden_states_seq], dim=0)

    plane = symmetric_lowdin_orthonormalize(pc_axes_2d.to(dtype=torch.float32, device=h_seq.device))  # [2, d]
    if center_mean is not None:
        h_seq = h_seq - center_mean.to(dtype=torch.float32, device=h_seq.device).reshape(1, -1)

    t_len = int(h_seq.shape[0])
    if t_len == 0:
        raise ValueError("hidden_states_seq must contain at least 1 state.")

    # Partition [T, d] into 4 chronological stages: 0%, 33%, 66%, 100%
    h0 = h_seq[0]
    if t_len == 1:
        stage_vecs = [h0, h0, h0, h0]
        token_spans = [(0, 1), (0, 1), (0, 1), (0, 1)]
    elif t_len == 2:
        h_end = h_seq[1]
        stage_vecs = [
            h0,
            (2.0 * h0 + h_end) / 3.0,
            (h0 + 2.0 * h_end) / 3.0,
            h_end,
        ]
        token_spans = [(0, 1), (0, 2), (0, 2), (1, 2)]
    elif t_len == 3:
        stage_vecs = [
            h0,
            h_seq[1],
            0.5 * (h_seq[1] + h_seq[2]),
            h_seq[2],
        ]
        token_spans = [(0, 1), (1, 2), (1, 3), (2, 3)]
    elif t_len == 4:
        stage_vecs = [h_seq[0], h_seq[1], h_seq[2], h_seq[3]]
        token_spans = [(0, 1), (1, 2), (2, 3), (3, 4)]
    else:
        gen_part = h_seq[1:]
        g_len = int(gen_part.shape[0])
        c1 = max(1, g_len // 3)
        c2 = max(c1 + 1, (2 * g_len) // 3)
        c2 = min(c2, g_len - 1) if g_len >= 3 else g_len
        s1 = gen_part[:c1].mean(dim=0)
        s2 = gen_part[c1:c2].mean(dim=0) if c2 > c1 else s1
        s3 = gen_part[c2:].mean(dim=0) if g_len > c2 else gen_part[-1]
        stage_vecs = [h0, s1, s2, s3]
        token_spans = [(0, 1), (1, 1 + c1), (1 + c1, 1 + c2), (1 + c2, t_len)]

    curve_4pt: list[tuple[float, float]] = []
    stage_meta: list[dict[str, Any]] = []
    for st_idx, (st_name, vec, span) in enumerate(zip(CUFFLINK3_TRAJECTORY_STAGES_4, stage_vecs, token_spans)):
        v_unit = F.normalize(vec, dim=-1, eps=1e-8)
        proj = v_unit @ plane.T  # [2]
        x_val = float(proj[0].item())
        y_val = float(proj[1].item())
        curve_4pt.append((x_val, y_val))
        stage_meta.append(
            {
                "stage_index": st_idx,
                "stage": st_name,
                "pc1_deliberation": round(x_val, 4),
                "pc2_rigor_skepticism": round(y_val, 4),
                "token_span": [int(span[0]), int(span[1])],
            }
        )

    seg_lens: list[float] = []
    seg_vecs: list[tuple[float, float]] = []
    for i in range(3):
        dx = curve_4pt[i + 1][0] - curve_4pt[i][0]
        dy = curve_4pt[i + 1][1] - curve_4pt[i][1]
        seg_vecs.append((dx, dy))
        seg_lens.append(math.hypot(dx, dy))

    arc_len = sum(seg_lens)
    net_disp = math.hypot(curve_4pt[3][0] - curve_4pt[0][0], curve_4pt[3][1] - curve_4pt[0][1])

    turn_sum = 0.0
    for i in range(2):
        n1, n2 = seg_lens[i], seg_lens[i + 1]
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = (seg_vecs[i][0] * seg_vecs[i + 1][0] + seg_vecs[i][1] * seg_vecs[i + 1][1]) / (n1 * n2)
            cos_a = max(-1.0, min(1.0, cos_a))
            turn_sum += math.acos(cos_a)

    return Trajectory4Stage(
        curve_4pt=curve_4pt,
        stages=stage_meta,
        arc_length=arc_len,
        net_displacement=net_disp,
        turning_angle_rad=turn_sum,
    )


class Cufflink3Controller(nn.Module):
    """Unified Cufflink-3 Controller combining Scout, External Bridge, Fast-Weights, Micro-Loop, and Trajectory Plane."""

    def __init__(
        self,
        scout_head: ProprioceptiveScoutHead,
        fast_weight_synth: FastWeightSynthesizer,
        microloop: SelectiveExecutiveMicroLoop,
        external_bridge: Optional[ExternalScoutBridge] = None,
        trajectory_plane_2d: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.scout_head = scout_head
        self.fast_weight_synth = fast_weight_synth
        self.microloop = microloop
        self.external_bridge = external_bridge

        if trajectory_plane_2d is None:
            mid_ly = self.fast_weight_synth.exec_layers[len(self.fast_weight_synth.exec_layers) // 2]
            u_mid: torch.Tensor = getattr(self.fast_weight_synth, f"basis_l{mid_ly}")
            # PC1: Deliberative verification (+Z_verify - 0.35 * (-Y_verbose))
            # PC2: Epistemic rigor & skepticism (+Y_skepticism + Y_abstention + Y_code_rigor)
            pc1_raw = u_mid[0] - 0.35 * u_mid[5]
            pc2_raw = u_mid[1] + 0.75 * u_mid[2] + 0.75 * u_mid[4]
            plane = build_trajectory_plane_2d(pc1_raw, pc2_raw)
        else:
            plane = symmetric_lowdin_orthonormalize(trajectory_plane_2d.to(dtype=torch.float32))
        self.register_buffer("trajectory_plane_2d", plane)

    @classmethod
    def build_synthetic(
        cls,
        d_model: int = 128,
        d_ff: int = 384,
        num_layers: int = 32,
        d_ext: int = 96,
        rank: int = 1,
        tau_loop: float = DEFAULT_MICROLOOP_TAU,
        gamma: float = DEFAULT_MICROLOOP_GAMMA,
        rmsnorm_cap: float = DEFAULT_RMSNORM_DELTA_CAP,
        seed: int = 4900,
    ) -> "Cufflink3Controller":
        """Build a deterministic synthetic `Cufflink3Controller` for CPU unit testing."""
        l_scout = resolve_scout_layer(num_layers)
        exec_layers = resolve_executive_layers_6(num_layers)
        loop_layers = resolve_microloop_slice_6(num_layers, scout_layer=l_scout)

        scout = ProprioceptiveScoutHead(
            d_model=d_model,
            num_layers=num_layers,
            scout_layer=l_scout,
            seed=seed + 1,
        )
        bridge = ExternalScoutBridge(d_ext=d_ext, k_subspace=6, seed=seed + 2)
        synth = FastWeightSynthesizer(
            d_model=d_model,
            d_ff=d_ff,
            exec_layers=exec_layers,
            rank=rank,
            rmsnorm_cap=rmsnorm_cap,
            microloop_tau=tau_loop,
            seed=seed + 3,
        )
        loop = SelectiveExecutiveMicroLoop(
            num_layers=num_layers,
            loop_layers=loop_layers,
            tau_loop=tau_loop,
            gamma=gamma,
        )
        return cls(
            scout_head=scout,
            fast_weight_synth=synth,
            microloop=loop,
            external_bridge=bridge,
        )

    def step_proprioceptive(self, h_scout: torch.Tensor) -> tuple[ScoutReading, FastWeightPlan]:
        """Run Spliced 65% Self-Scout + Invisible Fast-Weight Synthesis on a single hidden state `[d]`."""
        reading = self.scout_head(h_scout.reshape(-1))
        assert isinstance(reading, ScoutReading)
        plan = self.fast_weight_synth.synthesize(reading)
        return reading, plan

    def step_from_external_scout(
        self,
        h_ext: torch.Tensor,
        external_forward_ms: float = 0.0,
    ) -> tuple[ScoutReading, FastWeightPlan]:
        """Run External `1.5B` Procrustes Scout + Recipient Fast-Weight Synthesis."""
        if self.external_bridge is None:
            raise RuntimeError("ExternalScoutBridge is not configured on this Cufflink3Controller.")
        reading = self.external_bridge(
            h_ext.reshape(-1),
            self.scout_head,
            external_forward_ms=external_forward_ms,
        )
        assert isinstance(reading, ScoutReading)
        plan = self.fast_weight_synth.synthesize(reading)
        return reading, plan

    def project_trajectory_4stage(
        self,
        hidden_states_seq: torch.Tensor | Sequence[torch.Tensor],
        center_mean: Optional[torch.Tensor] = None,
    ) -> Trajectory4Stage:
        """Project a chronological sequence of hidden states onto `(PC1_deliberation, PC2_rigor_skepticism)`."""
        return record_chronological_trajectory_4stage(
            hidden_states_seq=hidden_states_seq,
            pc_axes_2d=self.trajectory_plane_2d,
            center_mean=center_mean,
        )


def _resolve_decoder_layers(model: Any) -> Any:
    """Locate the decoder layer list across HuggingFace `Mistral`/`Llama`/`Qwen2` or synthetic modules."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not locate decoder `.layers` on target model.")


class Cufflink3Wrapper:
    """Non-destructive runtime hook engine splicing `Cufflink3Controller` into a Frozen Transformer.

    During a single forward pass:
      1. At `layers[l_scout]` (`~65%` depth), reads prompt-boundary hidden state `h^{(l_scout)}`
         (or uses a pre-supplied `external_h` from `ExternalScoutBridge`) and synthesizes
         per-query fast-weights `Delta W_fast^{(l)}(h)` in `<0.4 ms` BEFORE layers `[0.70L, 0.85L]` run.
      2. Across executive layers `l in [0.70L, 0.85L]`, injects exact `RMSNorm`-capped SwiGLU
         `mlp.down_proj` fast-weight updates without mutating underlying base weights.
      3. At `layers[loop_end]`, if `enable_microloop=True` and `kappa_prop(h) > tau_loop`,
         re-executes ONLY the 6-layer slice `layers[l_loop_start .. l_loop_end]` with
         `past_key_value=None, use_cache=False` and applies damped update:
             `h_pass2 = (1 - gamma) * h_pass1 + gamma * f_slice(h_pass1)` (`gamma = 0.62`).
    """

    def __init__(self, model: Any, controller: Cufflink3Controller) -> None:
        self.model = model
        self.controller = controller
        self.layers = _resolve_decoder_layers(model)
        self._handles: list[Any] = []
        self._enable_self_scout: bool = True
        self._enable_fastweights: bool = True
        self._enable_microloop: bool = True
        self._prompt_boundary_idx: Optional[int] = None

        # Per-invocation dynamic state
        self._active_readings: Optional[ list[ScoutReading] ] = None
        self._active_plans: Optional[ list[FastWeightPlan] ] = None
        self._layer_resid_cache: dict[int, torch.Tensor] = {}
        self._mlp_interm_cache: dict[int, torch.Tensor] = {}
        self._slice_entry_state: Optional[tuple[torch.Tensor, tuple[Any, ...], dict[str, Any]]] = None
        self._in_pass2: bool = False
        self.last_trace: dict[str, Any] = {}

    def attach_hooks(self) -> "Cufflink3Wrapper":
        """Register non-destructive PyTorch hooks on `l_scout`, `exec_layers`, and `loop_layers`."""
        self.detach_hooks()
        l_scout = self.controller.scout_head.scout_layer
        exec_set = set(self.controller.fast_weight_synth.exec_layers)
        loop_layers = self.controller.microloop.loop_layers
        l_loop_start = loop_layers[0]
        l_loop_end = loop_layers[-1]

        monitored_layers = sorted(exec_set | {l_scout, l_loop_start, l_loop_end})

        for ly in monitored_layers:
            layer_mod = self.layers[ly]
            if ly in exec_set or ly == l_loop_start:
                self._handles.append(layer_mod.register_forward_pre_hook(self._make_layer_pre_hook(ly), with_kwargs=True))
            if ly in exec_set:
                dp_mod = layer_mod.mlp.down_proj
                self._handles.append(dp_mod.register_forward_pre_hook(self._make_downproj_pre_hook(ly)))
                self._handles.append(dp_mod.register_forward_hook(self._make_downproj_post_hook(ly)))
            if ly == l_scout or ly == l_loop_end:
                self._handles.append(layer_mod.register_forward_hook(self._make_layer_post_hook(ly)))
        return self

    def detach_hooks(self) -> None:
        """Remove all registered hooks and clear transient caches."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._layer_resid_cache.clear()
        self._mlp_interm_cache.clear()
        self._slice_entry_state = None
        self._in_pass2 = False

    def preload_external_scout_state(
        self,
        h_ext_batch: torch.Tensor,
        external_forward_ms: float = 0.0,
    ) -> list[ScoutReading]:
        """Configure fast-weight plans from an external `1.5B` scout batch `[B, d_ext]` (or `[d_ext]`)."""
        hb = h_ext_batch.unsqueeze(0) if h_ext_batch.ndim == 1 else h_ext_batch
        readings: list[ScoutReading] = []
        plans: list[FastWeightPlan] = []
        per_item_ms = float(external_forward_ms) / max(1, int(hb.shape[0]))
        for bi in range(int(hb.shape[0])):
            rd, pl = self.controller.step_from_external_scout(hb[bi], external_forward_ms=per_item_ms)
            readings.append(rd)
            plans.append(pl)
        self._active_readings = readings
        self._active_plans = plans
        self.last_trace = {
            "mode": "external_scout",
            "n_batch": len(readings),
            "readings": [r.to_dict() for r in readings],
            "plans": [p.to_dict() for p in plans],
            "microloop_fired": False,
        }
        return readings

    @contextmanager
    def activate(
        self,
        enable_self_scout: bool = True,
        enable_fastweights: bool = True,
        enable_microloop: bool = True,
        external_h: Optional[torch.Tensor] = None,
        external_forward_ms: float = 0.0,
        prompt_boundary_idx: Optional[int] = None,
    ) -> Iterator["Cufflink3Wrapper"]:
        """Context manager attaching Cufflink-3 for clean single-pass or `generate()` execution."""
        self._enable_self_scout = bool(enable_self_scout)
        self._enable_fastweights = bool(enable_fastweights)
        self._enable_microloop = bool(enable_microloop)
        self._prompt_boundary_idx = prompt_boundary_idx
        self._active_readings = None
        self._active_plans = None
        self.last_trace = {}

        if external_h is not None:
            self._enable_self_scout = False
            self.preload_external_scout_state(external_h, external_forward_ms=external_forward_ms)

        self.attach_hooks()
        try:
            yield self
        finally:
            self.detach_hooks()
            self._active_readings = None
            self._active_plans = None
            self._prompt_boundary_idx = None

    def _make_layer_pre_hook(self, layer_idx: int) -> Callable[..., Any]:
        l_loop_start = self.controller.microloop.loop_layers[0]

        def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            h_in = args[0] if args else kwargs.get("hidden_states")
            if h_in is None:
                return
            self._layer_resid_cache[layer_idx] = h_in.detach()
            if (not self._in_pass2) and layer_idx == l_loop_start:
                self._slice_entry_state = (h_in.detach(), args[1:], dict(kwargs))

        return _pre_hook

    def _make_downproj_pre_hook(self, layer_idx: int) -> Callable[..., Any]:
        def _dp_pre(_mod: Any, inputs: tuple[Any, ...]) -> None:
            if self._enable_fastweights and self._active_plans is not None and inputs:
                self._mlp_interm_cache[layer_idx] = inputs[0].detach()

        return _dp_pre

    def _make_downproj_post_hook(self, layer_idx: int) -> Callable[..., Any]:
        def _dp_post(_mod: Any, _inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            if (not self._enable_fastweights) or self._active_plans is None:
                return output
            x_interm = self._mlp_interm_cache.pop(layer_idx, None)
            h_ref = self._layer_resid_cache.get(layer_idx)
            if x_interm is None or h_ref is None:
                return output

            bsz = int(output.shape[0])
            plans = self._active_plans
            if len(plans) == 1:
                delta = self.controller.fast_weight_synth.apply_capped_fast_weight_delta(
                    mlp_interm=x_interm,
                    h_residual_ref=h_ref,
                    plan=plans[0],
                    layer_idx=layer_idx,
                )
                return output + delta

            if len(plans) == bsz and bsz > 1 and all(layer_idx in pl.layer_deltas for pl in plans):
                orig_dtype = h_ref.dtype
                dev = h_ref.device
                x_ff = x_interm.to(device=dev, dtype=torch.float32)
                a_stack = torch.stack([pl.layer_deltas[layer_idx][1].to(device=dev, dtype=torch.float32) for pl in plans], dim=0)
                b_stack = torch.stack([pl.layer_deltas[layer_idx][0].to(device=dev, dtype=torch.float32) for pl in plans], dim=0)
                act_scores = torch.bmm(x_ff, a_stack.transpose(1, 2))
                delta_h = torch.bmm(act_scores, b_stack.transpose(1, 2))
                h_norm = h_ref.to(dtype=torch.float32).norm(dim=-1, keepdim=True).clamp_min(1e-8)
                d_norm = delta_h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                cap_vec = torch.tensor(
                    [float(pl.rmsnorm_cap) for pl in plans], device=dev, dtype=torch.float32
                ).view(bsz, 1, 1)
                scale = torch.clamp((cap_vec * h_norm) / d_norm, max=1.0)
                return output + (delta_h * scale).to(dtype=orig_dtype)

            deltas: list[torch.Tensor] = []
            for bi in range(bsz):
                pl = plans[min(bi, len(plans) - 1)]
                d_bi = self.controller.fast_weight_synth.apply_capped_fast_weight_delta(
                    mlp_interm=x_interm[bi : bi + 1],
                    h_residual_ref=h_ref[bi : bi + 1],
                    plan=pl,
                    layer_idx=layer_idx,
                )
                deltas.append(d_bi)
            return output + torch.cat(deltas, dim=0)

        return _dp_post

    def _make_layer_post_hook(self, layer_idx: int) -> Callable[..., Any]:
        l_scout = self.controller.scout_head.scout_layer
        l_loop_end = self.controller.microloop.loop_layers[-1]

        def _post_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            h_out: torch.Tensor = output[0] if is_tuple else output
            seq_len = int(h_out.shape[1]) if h_out.ndim >= 3 else 1

            # 1. Spliced 65% Self-Scout fires once on prefill (or first pass when plans are unset)
            if (
                (not self._in_pass2)
                and layer_idx == l_scout
                and self._enable_self_scout
                and (self._active_plans is None or seq_len > 1)
            ):
                b_idx = -1 if self._prompt_boundary_idx is None else int(self._prompt_boundary_idx)
                b_idx = max(-seq_len, min(seq_len - 1, b_idx))
                h_bound = h_out[:, b_idx, :].detach()  # [B, d_model]
                readings: list[ScoutReading] = []
                plans: list[FastWeightPlan] = []
                for bi in range(int(h_bound.shape[0])):
                    rd, pl = self.controller.step_proprioceptive(h_bound[bi])
                    readings.append(rd)
                    plans.append(pl)
                self._active_readings = readings
                self._active_plans = plans
                self.last_trace = {
                    "mode": "spliced_self_scout",
                    "scout_layer": l_scout,
                    "n_batch": len(readings),
                    "readings": [r.to_dict() for r in readings],
                    "plans": [p.to_dict() for p in plans],
                    "microloop_fired": False,
                }

            # 2. Selective 6-Layer Executive Micro-Loop fires on prefill when kappa_prop > tau_loop
            if (
                (not self._in_pass2)
                and layer_idx == l_loop_end
                and self._enable_microloop
                and self._active_readings is not None
                and self._slice_entry_state is not None
                and (seq_len > 1 or not self.last_trace.get("prefill_completed", False))
            ):
                self.last_trace["prefill_completed"] = True
                kappas = [r.kappa_prop for r in self._active_readings]
                _, saved_args, saved_kwargs = self._slice_entry_state

                # Prepare safe Pass-2 args/kwargs that NEVER touch or append to Pass-1 DynamicCache KV lengths
                def _is_kv_cache(obj: Any) -> bool:
                    return (
                        obj is not None
                        and not isinstance(obj, (dict, torch.Tensor))
                        and (hasattr(obj, "update") or "cache" in type(obj).__name__.lower())
                    )

                pass2_args = tuple(None if _is_kv_cache(a) else a for a in saved_args)
                pass2_kwargs = {
                    k: (None if _is_kv_cache(v) else v)
                    for k, v in saved_kwargs.items()
                }
                if "past_key_value" in pass2_kwargs:
                    pass2_kwargs["past_key_value"] = None
                if "past_key_values" in pass2_kwargs:
                    pass2_kwargs["past_key_values"] = None
                if "use_cache" in pass2_kwargs:
                    pass2_kwargs["use_cache"] = False

                def _run_slice_pass2(h_start: torch.Tensor) -> torch.Tensor:
                    self._in_pass2 = True
                    try:
                        h_cur = h_start
                        for s_ly in self.controller.microloop.loop_layers:
                            s_mod = self.layers[s_ly]
                            s_out = s_mod(h_cur, *pass2_args, **pass2_kwargs)
                            h_cur = s_out[0] if isinstance(s_out, tuple) else s_out
                        return h_cur
                    finally:
                        self._in_pass2 = False

                k_arg: float | list[float] = kappas[0] if len(kappas) == 1 else kappas
                h_refined, fired = self.controller.microloop.execute(
                    h_pass1=h_out,
                    kappa_prop=k_arg,
                    slice_fn=_run_slice_pass2,
                )
                self.last_trace["microloop_fired"] = bool(fired)
                if fired:
                    return (h_refined, *output[1:]) if is_tuple else h_refined

            return output

        return _post_hook
