"""Closed-form Lexical & Workspace Procrustes Keys + Multi-Axis Euclidean Bisector Law."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F


def bisector_critical_scale(cos_alignment: float, safety_margin: float = 1.35) -> float:
    """Compute Euclidean Bisector scale factor alpha = safety_margin / (2 * cos_theta).

    Why naive cross-model offset addition (alpha=1) fails:
    When a unit donor offset u_d is rotated into target space via R*, cross-model noise
    attenuates its projection onto the true target offset u_t by c = cos(R* u_d, u_t).
    To cross the perpendicular bisector between h_- and h_+ = h_- + delta_t, the scaled
    offset must satisfy ||alpha * delta_hat|| * c > 0.5 * ||delta_t||, giving
    alpha_crit = 1 / (2 * c) when norms are RMS-matched.
    """
    c_clamped = max(float(cos_alignment), 0.08)
    return float(safety_margin / (2.0 * c_clamped))


@dataclass
class PlatonicKey:
    """Closed-form semi-orthogonal Procrustes translator between two frozen or active subspaces.

    Supports rectangular dimensions (d_src != d_tgt) via rank-k SVD basis:
      x_mapped = ((x - mean_src) / rms_src) @ W * rms_tgt + mean_tgt
    where W = U_src[:, :k] @ R @ U_tgt[:, :k].T has exact singular values = 1 on rank k.
    """

    W: torch.Tensor          # [d_src, d_tgt] semi-orthogonal projection (singular values = 1)
    mean_src: torch.Tensor   # [d_src]
    mean_tgt: torch.Tensor   # [d_tgt]
    rms_src: float
    rms_tgt: float
    rank: int
    key_kind: str = "workspace"  # "lexical" or "workspace"
    heldout_cos: float = 0.0

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "PlatonicKey":
        return PlatonicKey(
            W=self.W.to(device=device, dtype=dtype),
            mean_src=self.mean_src.to(device=device, dtype=dtype),
            mean_tgt=self.mean_tgt.to(device=device, dtype=dtype),
            rms_src=self.rms_src,
            rms_tgt=self.rms_tgt,
            rank=self.rank,
            key_kind=self.key_kind,
            heldout_cos=self.heldout_cos,
        )

    def translate_state(self, x_src: torch.Tensor, target_query_mean: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Translate hidden states [..., d_src] -> [..., d_tgt], optionally query-decoupled."""
        orig_dtype = x_src.dtype
        xf = x_src.to(self.W.dtype)
        centered = (xf - self.mean_src) / max(self.rms_src, 1e-6)
        rotated = (centered @ self.W) * self.rms_tgt
        anchor = target_query_mean.to(self.W.dtype) if target_query_mean is not None else self.mean_tgt
        return (rotated + anchor).to(orig_dtype)

    def translate_direction(self, delta_src: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """Translate a pure difference / trait vector without adding mean bias."""
        orig_dtype = delta_src.dtype
        df = delta_src.to(self.W.dtype)
        mapped = (df / max(self.rms_src, 1e-6)) @ self.W * (self.rms_tgt * scale)
        return mapped.to(orig_dtype)

    def make_random_control(self, seed: int = 42) -> "PlatonicKey":
        """Construct a matched random semi-orthogonal matrix with identical rank & norms."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        d_src, d_tgt = self.W.shape
        k = min(self.rank, d_src, d_tgt)
        q_src, _ = torch.linalg.qr(torch.randn(d_src, k, generator=g), mode="reduced")
        q_tgt, _ = torch.linalg.qr(torch.randn(d_tgt, k, generator=g), mode="reduced")
        w_rand = (q_src @ q_tgt.T).to(device=self.W.device, dtype=self.W.dtype)
        return PlatonicKey(
            W=w_rand,
            mean_src=self.mean_src.clone(),
            mean_tgt=self.mean_tgt.clone(),
            rms_src=self.rms_src,
            rms_tgt=self.rms_tgt,
            rank=k,
            key_kind=f"{self.key_kind}_random_ctrl",
            heldout_cos=0.0,
        )

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "W": self.W.cpu(),
                "mean_src": self.mean_src.cpu(),
                "mean_tgt": self.mean_tgt.cpu(),
                "rms_src": self.rms_src,
                "rms_tgt": self.rms_tgt,
                "rank": self.rank,
                "key_kind": self.key_kind,
                "heldout_cos": self.heldout_cos,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "PlatonicKey":
        d = torch.load(path, map_location=map_location, weights_only=True)
        return cls(**d)


def fit_procrustes_key(
    X_src: torch.Tensor,
    X_tgt: torch.Tensor,
    rank: Optional[int] = None,
    key_kind: str = "workspace",
    unit_normalize_rows: bool = True,
) -> PlatonicKey:
    """Fit closed-form rank-k Orthogonal Procrustes Key from paired [N, d_src] -> [N, d_tgt]."""
    if X_src.ndim != 2 or X_tgt.ndim != 2 or X_src.shape[0] != X_tgt.shape[0]:
        raise ValueError(f"Expected matching 2D [N, d] tensors, got {X_src.shape} vs {X_tgt.shape}")

    Xs = X_src.float()
    Xt = X_tgt.float()
    mean_src = Xs.mean(dim=0)
    mean_tgt = Xt.mean(dim=0)

    Cs = Xs - mean_src
    Ct = Xt - mean_tgt
    rms_src = float(Cs.pow(2).mean().sqrt().clamp_min(1e-6).item())
    rms_tgt = float(Ct.pow(2).mean().sqrt().clamp_min(1e-6).item())

    Ns = F.normalize(Cs, dim=-1) if unit_normalize_rows else (Cs / rms_src)
    Nt = F.normalize(Ct, dim=-1) if unit_normalize_rows else (Ct / rms_tgt)

    d_src, d_tgt = Xs.shape[1], Xt.shape[1]
    k_max = min(Xs.shape[0] - 1, d_src, d_tgt)
    k = min(rank, k_max) if rank is not None else k_max

    if d_src == d_tgt and rank is None:
        U, _, Vt = torch.linalg.svd(Ns.T @ Nt, full_matrices=False)
        W = U @ Vt
    else:
        # Project onto top-k principal subspaces of each model, then align orthogonally
        _, _, Vs = torch.linalg.svd(Ns, full_matrices=False)
        _, _, Vt_pca = torch.linalg.svd(Nt, full_matrices=False)
        Bs = Vs[:k].T  # [d_src, k]
        Bt = Vt_pca[:k].T  # [d_tgt, k]
        Zp_s = Ns @ Bs
        Zp_t = Nt @ Bt
        U, _, Vh = torch.linalg.svd(Zp_s.T @ Zp_t, full_matrices=False)
        R_k = U @ Vh  # [k, k] exact orthogonal
        W = Bs @ R_k @ Bt.T  # [d_src, d_tgt] semi-orthogonal

    in_cos = float((F.normalize(Ns @ W, dim=-1) * F.normalize(Nt, dim=-1)).sum(-1).mean().item())
    return PlatonicKey(
        W=W,
        mean_src=mean_src,
        mean_tgt=mean_tgt,
        rms_src=rms_src,
        rms_tgt=rms_tgt,
        rank=k,
        key_kind=key_kind,
        heldout_cos=in_cos,
    )
