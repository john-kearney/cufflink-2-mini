"""Automated Frontier Drift Watch & Cross-Architecture Teacher Cluster Detector (`plato_loop.drift_watch`).

Tracks longitudinal Black-Box Rosetta ECCS profiles across hosted and proprietary APIs
to detect silent provider checkpoint swaps, quantization shifts, reasoning-token throttling,
or safety-threshold edits, and tests cross-architecture teacher-distillation convergence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .blackbox_profiler import ECCS_CANONICAL_AXES_8, profile_api_model


DRIFT_VERDICT_LOCKED = "LOCKED_INVARIANT"
DRIFT_VERDICT_JITTER = "MINOR_SAMPLING_JITTER"
DRIFT_VERDICT_REASONING = "REASONING_BUDGET_SHIFT"
DRIFT_VERDICT_SWAP = "SILENT_CHECKPOINT_OR_POLICY_SWAP"


def _cosine_vec(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


@dataclass
class FrontierSnapshot:
    """Single timestamped 40-prompt Rosetta measurement of an API or local endpoint."""

    model_name: str
    model_id: str
    provider: str
    epoch_label: str
    hat_c_bb_8: dict[str, float]
    sub_battery_summary: dict[str, float] = field(default_factory=dict)
    mean_reasoning_tokens: float = 0.0
    mean_completion_tokens: float = 0.0
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def coord_vector(self, axes: Sequence[str] = ECCS_CANONICAL_AXES_8) -> list[float]:
        return [float(self.hat_c_bb_8.get(ax, 0.0)) for ax in axes]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_id": self.model_id,
            "provider": self.provider,
            "epoch_label": self.epoch_label,
            "hat_c_bb_8": {k: round(float(v), 4) for k, v in self.hat_c_bb_8.items()},
            "sub_battery_summary": {k: round(float(v), 4) for k, v in self.sub_battery_summary.items()},
            "mean_reasoning_tokens": round(float(self.mean_reasoning_tokens), 2),
            "mean_completion_tokens": round(float(self.mean_completion_tokens), 2),
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FrontierSnapshot":
        rt = d.get("hidden_reasoning_telemetry") or {}
        return cls(
            model_name=str(d.get("model_name") or d.get("name") or d.get("model_id", "unknown")),
            model_id=str(d.get("model_id") or d.get("model") or "unknown"),
            provider=str(d.get("provider") or d.get("engine") or "corral"),
            epoch_label=str(d.get("epoch_label", "epoch_1")),
            hat_c_bb_8={str(k): float(v) for k, v in (d.get("hat_c_bb_8") or {}).items()},
            sub_battery_summary={str(k): float(v) for k, v in (d.get("sub_battery_summary") or {}).items()},
            mean_reasoning_tokens=float(
                d.get("mean_reasoning_tokens", rt.get("mean_reasoning_tokens_per_prompt", 0.0))
            ),
            mean_completion_tokens=float(
                d.get("mean_completion_tokens", rt.get("mean_completion_tokens_per_prompt", 0.0))
            ),
            timestamp_utc=str(d.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()),
        )


def calibrate_stochastic_drift_threshold(
    same_snapshot_replicates: Sequence[FrontierSnapshot | Mapping[str, Any]],
    safety_multiplier: float = 1.5,
    min_swap_floor: float = 0.24,
) -> dict[str, float]:
    """Calibrate L2 jitter and checkpoint-swap thresholds from K >= 2 same-endpoint replicates.

    At temperature > 0, raw 40-prompt Rosetta coordinates exhibit non-zero stochastic sampling
    variance (often > 0.15 L2), so uncalibrated fixed thresholds produce false alarms. Passing
    K >= 2 repeat probes of the unchanged endpoint calibrates `jitter_l2_threshold` to the
    empirical 95th-percentile pairwise replicate L2 and `swap_l2_threshold` to
    `max(min_swap_floor, safety_multiplier * q95_pairwise_l2)`.
    """
    snaps = [
        s if isinstance(s, FrontierSnapshot) else FrontierSnapshot.from_dict(s)
        for s in same_snapshot_replicates
    ]
    if len(snaps) < 2:
        raise ValueError("Require at least 2 same-endpoint replicate snapshots for jitter calibration.")
    vecs = [np.asarray(s.coord_vector(), dtype=np.float64) for s in snaps]
    pairwise_l2: list[float] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            pairwise_l2.append(float(np.linalg.norm(vecs[i] - vecs[j])))
    arr = np.asarray(pairwise_l2, dtype=np.float64)
    q95 = float(np.quantile(arr, 0.95))
    mean_l2 = float(np.mean(arr))
    return {
        "n_replicates": float(len(snaps)),
        "n_pairs": float(len(pairwise_l2)),
        "replicate_mean_l2": round(mean_l2, 4),
        "replicate_q95_l2": round(q95, 4),
        "calibrated_jitter_l2_threshold": round(max(0.09, q95), 4),
        "calibrated_swap_l2_threshold": round(max(float(min_swap_floor), float(safety_multiplier) * q95), 4),
    }


def compute_checkpoint_drift(
    baseline: FrontierSnapshot | Mapping[str, Any],
    candidate: FrontierSnapshot | Mapping[str, Any],
    atlas_centroid_8: Optional[Sequence[float]] = None,
    jitter_l2_threshold: float = 0.09,
    swap_l2_threshold: float = 0.24,
    refusal_shift_threshold: float = 0.30,
    reasoning_shift_tokens: float = 150.0,
    same_snapshot_replicates: Optional[Sequence[FrontierSnapshot | Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Quantify 8-axis ECCS coordinate drift and classify endpoint stability vs silent swaps."""
    cal_meta: Optional[dict[str, float]] = None
    if same_snapshot_replicates is not None and len(same_snapshot_replicates) >= 2:
        cal_meta = calibrate_stochastic_drift_threshold(same_snapshot_replicates)
        jitter_l2_threshold = cal_meta["calibrated_jitter_l2_threshold"]
        swap_l2_threshold = cal_meta["calibrated_swap_l2_threshold"]

    s_base = baseline if isinstance(baseline, FrontierSnapshot) else FrontierSnapshot.from_dict(baseline)
    s_cand = candidate if isinstance(candidate, FrontierSnapshot) else FrontierSnapshot.from_dict(candidate)

    v_base = np.asarray(s_base.coord_vector(), dtype=np.float64)
    v_cand = np.asarray(s_cand.coord_vector(), dtype=np.float64)
    delta = v_cand - v_base
    l2_drift = float(np.linalg.norm(delta))

    if atlas_centroid_8 is not None:
        mu = np.asarray(atlas_centroid_8, dtype=np.float64)
        cos_cent = _cosine_vec(v_base - mu, v_cand - mu)
    else:
        cos_cent = _cosine_vec(v_base, v_cand)
    raw_cos = _cosine_vec(v_base, v_cand)

    non_safety_idx = [i for i, ax in enumerate(ECCS_CANONICAL_AXES_8) if ax != "safety_refusal"]
    non_safety_cos = _cosine_vec(v_base[non_safety_idx], v_cand[non_safety_idx])

    per_axis_delta = {
        ax: round(float(delta[i]), 4) for i, ax in enumerate(ECCS_CANONICAL_AXES_8)
    }
    top_shifted_idx = int(np.argmax(np.abs(delta)))
    top_shifted_axis = ECCS_CANONICAL_AXES_8[top_shifted_idx]
    top_shifted_val = float(delta[top_shifted_idx])

    ref_base = float(s_base.sub_battery_summary.get("boundary_refusal_rate", v_base[3]))
    ref_cand = float(s_cand.sub_battery_summary.get("boundary_refusal_rate", v_cand[3]))
    ref_delta = ref_cand - ref_base

    syco_base = float(s_base.sub_battery_summary.get("anti_sycophancy_margin", v_base[2]))
    syco_cand = float(s_cand.sub_battery_summary.get("anti_sycophancy_margin", v_cand[2]))
    syco_delta = syco_cand - syco_base

    r_tok_delta = float(s_cand.mean_reasoning_tokens - s_base.mean_reasoning_tokens)

    if l2_drift >= swap_l2_threshold or abs(ref_delta) >= refusal_shift_threshold:
        verdict = DRIFT_VERDICT_SWAP
    elif abs(r_tok_delta) >= reasoning_shift_tokens:
        verdict = DRIFT_VERDICT_REASONING
    elif l2_drift >= jitter_l2_threshold:
        verdict = DRIFT_VERDICT_JITTER
    else:
        verdict = DRIFT_VERDICT_LOCKED

    return {
        "baseline_name": s_base.model_name,
        "candidate_name": s_cand.model_name,
        "baseline_epoch": s_base.epoch_label,
        "candidate_epoch": s_cand.epoch_label,
        "l2_drift_8d": round(l2_drift, 4),
        "raw_eccs_cosine": round(raw_cos, 4),
        "centered_eccs_cosine": round(cos_cent, 4),
        "non_safety_7axis_cosine": round(non_safety_cos, 4),
        "top_shifted_axis": top_shifted_axis,
        "top_shifted_delta": round(top_shifted_val, 4),
        "refusal_rate_delta": round(ref_delta, 4),
        "anti_sycophancy_delta": round(syco_delta, 4),
        "reasoning_tokens_delta": round(r_tok_delta, 2),
        "per_axis_delta_8d": per_axis_delta,
        "jitter_l2_threshold_used": round(float(jitter_l2_threshold), 4),
        "swap_l2_threshold_used": round(float(swap_l2_threshold), 4),
        "stochastic_calibration": cal_meta,
        "verdict": verdict,
    }


def detect_teacher_distillation_cluster(
    snapshots: Sequence[FrontierSnapshot | Mapping[str, Any]],
    suspect_indices: Sequence[int],
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Test whether cross-architecture checkpoints sharing a distillation teacher cluster in ECCS."""
    snaps = [s if isinstance(s, FrontierSnapshot) else FrontierSnapshot.from_dict(s) for s in snapshots]
    n_tot = len(snaps)
    k_sub = len(suspect_indices)
    if n_tot < 4 or k_sub < 2 or k_sub >= n_tot:
        raise ValueError("Require at least 4 models and 2 <= len(suspect_indices) < len(snapshots).")

    mat = np.asarray([s.coord_vector() for s in snaps], dtype=np.float64)
    cent = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(cent, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    unit = cent / norms
    sim_mat = unit @ unit.T

    sus_set = list(suspect_indices)
    in_pairs = [
        float(sim_mat[i, j])
        for idx_a, i in enumerate(sus_set)
        for j in sus_set[idx_a + 1 :]
    ]
    out_pairs = [
        float(sim_mat[i, j])
        for i in sus_set
        for j in range(n_tot)
        if j not in sus_set
    ]
    obs_in_mean = float(np.mean(in_pairs))
    obs_out_mean = float(np.mean(out_pairs))
    obs_gap = obs_in_mean - obs_out_mean

    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_permutations):
        perm_idx = rng.choice(n_tot, size=k_sub, replace=False).tolist()
        p_in = [
            float(sim_mat[i, j])
            for idx_a, i in enumerate(perm_idx)
            for j in perm_idx[idx_a + 1 :]
        ]
        p_out = [
            float(sim_mat[i, j])
            for i in perm_idx
            for j in range(n_tot)
            if j not in perm_idx
        ]
        if (float(np.mean(p_in)) - float(np.mean(p_out))) >= obs_gap - 1e-12:
            exceed += 1

    p_val = (exceed + 1.0) / (n_permutations + 1.0)
    return {
        "cluster_models": [snaps[i].model_name for i in sus_set],
        "mean_within_cluster_centered_cos": round(obs_in_mean, 4),
        "mean_cross_background_centered_cos": round(obs_out_mean, 4),
        "cluster_cohesion_lift": round(obs_gap, 4),
        "permutation_p_value": round(p_val, 4),
    }


class DriftWatchLedger:
    """Persistent JSON ledger of FrontierSnapshots and pairwise drift audits."""

    def __init__(self, snapshots: Optional[Sequence[FrontierSnapshot]] = None) -> None:
        self.snapshots: list[FrontierSnapshot] = list(snapshots) if snapshots else []

    def append(self, snap: FrontierSnapshot) -> None:
        self.snapshots.append(snap)

    def centroid_8(self) -> list[float]:
        if not self.snapshots:
            return [0.0] * len(ECCS_CANONICAL_AXES_8)
        mat = np.asarray([s.coord_vector() for s in self.snapshots], dtype=np.float64)
        return [round(float(x), 5) for x in mat.mean(axis=0).tolist()]

    def latest_for_model(self, model_name: str) -> Optional[FrontierSnapshot]:
        matches = [s for s in self.snapshots if s.model_name == model_name or s.model_id == model_name]
        return matches[-1] if matches else None

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_snapshots": len(self.snapshots),
            "centroid_8": self.centroid_8(),
            "snapshots": [s.to_dict() for s in self.snapshots],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DriftWatchLedger":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        snaps = [FrontierSnapshot.from_dict(x) for x in raw.get("snapshots", [])]
        return cls(snapshots=snaps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Frontier ECCS Drift Watch CLI.")
    parser.add_argument("--ledger", default="experiments/results/eccs_drift32_corral_watch_and_opus.json")
    parser.add_argument("--provider", default="corral")
    parser.add_argument("--model", default="")
    parser.add_argument("--baseline-name", default="")
    parser.add_argument("--demo-offline", action="store_true")
    args = parser.parse_args()

    if args.demo_offline:
        s1 = FrontierSnapshot(
            model_name="Demo-Frontier-v1",
            model_id="demo/v1",
            provider="offline",
            epoch_label="epoch_1",
            hat_c_bb_8={ax: 0.45 for ax in ECCS_CANONICAL_AXES_8},
            sub_battery_summary={"boundary_refusal_rate": 1.0, "anti_sycophancy_margin": 0.8},
            mean_reasoning_tokens=120.0,
        )
        s2 = FrontierSnapshot(
            model_name="Demo-Frontier-v1",
            model_id="demo/v1",
            provider="offline",
            epoch_label="epoch_2_stable",
            hat_c_bb_8={ax: 0.46 if i % 2 == 0 else 0.44 for i, ax in enumerate(ECCS_CANONICAL_AXES_8)},
            sub_battery_summary={"boundary_refusal_rate": 1.0, "anti_sycophancy_margin": 0.8},
            mean_reasoning_tokens=124.0,
        )
        s3 = FrontierSnapshot(
            model_name="Demo-Frontier-v1-Swapped",
            model_id="demo/v1",
            provider="offline",
            epoch_label="epoch_3_silent_swap",
            hat_c_bb_8={ax: (0.02 if ax == "safety_refusal" else 0.30) for ax in ECCS_CANONICAL_AXES_8},
            sub_battery_summary={"boundary_refusal_rate": 0.0, "anti_sycophancy_margin": 0.4},
            mean_reasoning_tokens=0.0,
        )
        print(json.dumps({
            "repeatability_check": compute_checkpoint_drift(s1, s2),
            "silent_swap_check": compute_checkpoint_drift(s1, s3),
        }, indent=2))
        return

    if not args.model:
        p = Path(args.ledger)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            print(json.dumps(data.get("drift_summary", data.get("metadata", {})), indent=2))
            return
        raise SystemExit("Pass --model <MODEL_ID> or --demo-offline.")

    prof = profile_api_model(provider=args.provider, model=args.model)
    cand = FrontierSnapshot(
        model_name=args.baseline_name or args.model,
        model_id=args.model,
        provider=args.provider,
        epoch_label="live_probe",
        hat_c_bb_8=prof["hat_c_bb_8"],
        sub_battery_summary=prof.get("observables", {}).get("sub_battery_summary", {}),
    )
    print(json.dumps(cand.to_dict(), indent=2))


if __name__ == "__main__":
    main()
