"""Universal Executive Control Coordinate System (ECCS) Atlas & Flat Fiber Bundle Geometry.

Elevates pairwise Procrustes alignment into a universal, multi-species coordinate system
on a flat Riemannian vector bundle:
  - `fit_generalized_procrustes_atlas`: Solves multi-species Generalized Procrustes Analysis (GPA)
    across M >= 3 models of heterogeneous hidden widths d_m into a canonical r-dimensional
    Universal ECCS Consensus Space E* in R^{N x r}, storing semi-orthogonal charts
    U_m in St(d_m, r) (U_m^T U_m = I_r) ordered by canonical inter-species variance.
  - `register_new_species`: Closed-form Stiefel SVD registration of a brand-new model family
    into canonical ECCS coordinates against E* (supporting full or few-shot anchor subsets).
  - `parallel_transport`: Exact zero-curvature fiber transport v_dst = v_src @ U_src @ U_dst^T.
  - `compute_cycle_holonomy`: Closed-loop parallel transport fidelity and Frobenius holonomy
    error across arbitrary k-cycles (e.g. A -> B -> C -> A or A -> B -> C -> D -> A) for either
    global atlas sections or independently fitted pairwise maps W_{(a, b)}.
  - `encode_coordinates` / `decode_coordinates`: Chart projection and inverse reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch
import torch.nn.functional as F


@dataclass
class UniversalECCSAtlas:
    """Universal r-dimensional coordinate atlas across M heterogeneous model families."""

    consensus_space: torch.Tensor                  # [N, r] canonical consensus coordinates E*
    charts: dict[str, torch.Tensor]                # species -> U_m in R^{d_m x r} with U_m^T U_m = I_r
    rank: int                                      # canonical intrinsic rank r
    singular_values: torch.Tensor                  # [r] canonical singular values of consensus G
    variance_explained: torch.Tensor               # [r] fraction of captured consensus variance per axis
    species_rms: dict[str, float] = field(default_factory=dict)
    species_means: dict[str, torch.Tensor] = field(default_factory=dict)
    center_rows: bool = False
    n_iters: int = 15

    @property
    def species_names(self) -> list[str]:
        return list(self.charts.keys())

    @classmethod
    def fit_generalized_procrustes_atlas(
        cls,
        species_matrices: Mapping[str, torch.Tensor],
        rank: int = 10,
        n_iters: int = 15,
        center_rows: bool = False,
        unit_normalize_rows: bool = True,
    ) -> "UniversalECCSAtlas":
        """Fit a canonical rank-r Universal ECCS Consensus Space across M >= 3 heterogeneous models.

        Args:
            species_matrices: Mapping from species name to `[N, d_m]` contrast matrix.
            rank: Intrinsic canonical rank `r` (`1 <= r <= min(N, min_m d_m)`).
            n_iters: Number of alternating Stiefel Generalized Procrustes iterations.
            center_rows: Whether to subtract column mean per species prior to row normalization.
            unit_normalize_rows: Whether to L2-normalize each contrast row (`[N, d_m]`).
        """
        if len(species_matrices) < 3:
            raise ValueError(
                f"Generalized Procrustes Atlas expects M >= 3 species, got {len(species_matrices)}"
            )

        names = list(species_matrices.keys())
        first_mat = species_matrices[names[0]]
        if first_mat.ndim != 2:
            raise ValueError(f"Expected 2D [N, d_m] matrix for {names[0]}, got {first_mat.shape}")
        n_samples = int(first_mat.shape[0])
        if n_samples < 2:
            raise ValueError(f"Expected at least 2 anchor rows, got N={n_samples}")

        normed: dict[str, torch.Tensor] = {}
        species_rms: dict[str, float] = {}
        species_means: dict[str, torch.Tensor] = {}
        min_dim = n_samples

        for name, mat in species_matrices.items():
            if mat.ndim != 2 or int(mat.shape[0]) != n_samples:
                raise ValueError(
                    f"Species {name} has shape {tuple(mat.shape)}, expected [{n_samples}, d_m]"
                )
            d_m = int(mat.shape[1])
            min_dim = min(min_dim, d_m)
            xf = torch.nan_to_num(mat.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if center_rows:
                mu = xf.mean(dim=0)
                xc = xf - mu.unsqueeze(0)
            else:
                mu = torch.zeros(d_m, dtype=torch.float32, device=xf.device)
                xc = xf

            rms = float(xc.pow(2).mean().sqrt().clamp_min(1e-6).item())
            xn = F.normalize(xc, dim=-1) if unit_normalize_rows else (xc / rms)
            normed[name] = xn
            species_rms[name] = rms
            species_means[name] = mu

        r = min(int(rank), n_samples, min_dim)
        if r < 1:
            raise ValueError(f"Invalid effective rank r={r}")

        # Order-invariant MAXVAR initialization via SVD of horizontally concatenated normalized views
        z_cat = torch.cat([normed[name] for name in names], dim=1) / math.sqrt(float(len(names)))
        u_init, s_init, _ = torch.linalg.svd(z_cat, full_matrices=False)
        consensus = u_init[:, :r] * s_init[:r].unsqueeze(0)  # [N, r]

        charts: dict[str, torch.Tensor] = {}
        total_iters = max(int(n_iters), 1)
        for _ in range(total_iters):
            acc = torch.zeros_like(consensus)
            for name in names:
                xm = normed[name]
                # Maximize tr(U_m^T X_m^T G) subject to U_m^T U_m = I_r
                a_m, _, bh_m = torch.linalg.svd(xm.T @ consensus, full_matrices=False)
                u_m = a_m[:, :r] @ bh_m  # [d_m, r], exact semi-orthogonal
                charts[name] = u_m
                acc = acc + (xm @ u_m)

            g_mean = acc / float(len(names))
            # Rotate consensus and all charts into canonical principal eigen-axes (PC1..PCr)
            p_g, s_g, qh_g = torch.linalg.svd(g_mean, full_matrices=False)
            q_rot = qh_g.T  # [r, r] orthogonal
            # Deterministic sign convention: largest-magnitude entry of each consensus column is >= 0
            col_argmax = p_g[:, :r].abs().argmax(dim=0)
            signs = torch.sign(p_g[col_argmax, torch.arange(r, device=p_g.device)])
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            q_rot = q_rot * signs.unsqueeze(0)
            consensus = (p_g[:, :r] * signs.unsqueeze(0)) * s_g[:r].unsqueeze(0)
            for name in names:
                charts[name] = charts[name] @ q_rot

        _, s_final, _ = torch.linalg.svd(consensus, full_matrices=False)
        sv = s_final[:r]
        var_power = sv.pow(2)
        var_explained = var_power / var_power.sum().clamp_min(1e-12)

        return cls(
            consensus_space=consensus,
            charts=charts,
            rank=r,
            singular_values=sv,
            variance_explained=var_explained,
            species_rms=species_rms,
            species_means=species_means,
            center_rows=center_rows,
            n_iters=total_iters,
        )

    def register_new_species(
        self,
        name: str,
        D_new: torch.Tensor,
        anchor_indices: Optional[Sequence[int]] = None,
        unit_normalize_rows: bool = True,
    ) -> torch.Tensor:
        """Register a brand-new species into canonical ECCS coordinates in closed form via SVD.

        Solves `arg max_{U_new^T U_new = I_r} tr(U_new^T X_new^T E*_anc)` and stores `charts[name]`.
        """
        if D_new.ndim != 2:
            raise ValueError(f"Expected 2D [N_anc, d_new] tensor, got {tuple(D_new.shape)}")
        d_new = int(D_new.shape[1])
        if d_new < self.rank:
            raise ValueError(f"New species width d_new={d_new} must be >= atlas rank r={self.rank}")

        dev = self.consensus_space.device
        xf = torch.nan_to_num(D_new.to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.center_rows:
            mu = xf.mean(dim=0)
            xc = xf - mu.unsqueeze(0)
        else:
            mu = torch.zeros(d_new, dtype=torch.float32, device=dev)
            xc = xf

        rms = float(xc.pow(2).mean().sqrt().clamp_min(1e-6).item())
        xn = F.normalize(xc, dim=-1) if unit_normalize_rows else (xc / rms)

        if anchor_indices is not None:
            idx_t = torch.as_tensor(list(anchor_indices), dtype=torch.long, device=dev)
            g_anc = self.consensus_space.index_select(0, idx_t)
        else:
            if int(xn.shape[0]) != int(self.consensus_space.shape[0]):
                raise ValueError(
                    f"Expected {self.consensus_space.shape[0]} rows when anchor_indices is None, "
                    f"got {xn.shape[0]}"
                )
            g_anc = self.consensus_space

        a_new, _, bh_new = torch.linalg.svd(xn.T @ g_anc, full_matrices=False)
        u_new = a_new[:, : self.rank] @ bh_new  # [d_new, r] with U_new^T U_new = I_r
        self.charts[name] = u_new
        self.species_rms[name] = rms
        self.species_means[name] = mu
        return u_new

    def encode_coordinates(
        self,
        h_diff_or_centered: torch.Tensor,
        species: str,
        unit_normalize: bool = False,
    ) -> torch.Tensor:
        """Encode species vector(s) `[..., d_m]` into canonical r-D ECCS coordinates `[..., r]`."""
        if species not in self.charts:
            raise KeyError(f"Unknown species '{species}'. Registered: {list(self.charts.keys())}")
        u_m = self.charts[species]
        orig_dtype = h_diff_or_centered.dtype
        orig_dev = h_diff_or_centered.device
        xf = h_diff_or_centered.to(device=u_m.device, dtype=torch.float32)
        if self.center_rows:
            xf = xf - self.species_means[species]
        if unit_normalize:
            xf = F.normalize(xf, dim=-1)
        coords = xf @ u_m
        return coords.to(device=orig_dev, dtype=orig_dtype)

    def decode_coordinates(
        self,
        coords: torch.Tensor,
        species: str,
    ) -> torch.Tensor:
        """Decode canonical r-D ECCS coordinates `[..., r]` into species space `[..., d_m]`."""
        if species not in self.charts:
            raise KeyError(f"Unknown species '{species}'. Registered: {list(self.charts.keys())}")
        u_m = self.charts[species]
        orig_dtype = coords.dtype
        orig_dev = coords.device
        cf = coords.to(device=u_m.device, dtype=torch.float32)
        recon = cf @ u_m.T
        if self.center_rows:
            recon = recon + self.species_means[species]
        return recon.to(device=orig_dev, dtype=orig_dtype)

    def parallel_transport(
        self,
        vec: torch.Tensor,
        src: str,
        dst: str,
        preserve_rms: bool = False,
    ) -> torch.Tensor:
        """Transport vector(s) from `src` fiber into `dst` fiber: `v_dst = v_src @ U_src @ U_dst^T`."""
        if src not in self.charts:
            raise KeyError(f"Unknown source species '{src}'")
        if dst not in self.charts:
            raise KeyError(f"Unknown destination species '{dst}'")
        u_src = self.charts[src]
        u_dst = self.charts[dst]
        orig_dtype = vec.dtype
        orig_dev = vec.device
        vf = vec.to(device=u_src.device, dtype=torch.float32)
        if self.center_rows:
            vf = vf - self.species_means[src]
        transported = (vf @ u_src) @ u_dst.T
        if preserve_rms:
            scale = self.species_rms.get(dst, 1.0) / max(self.species_rms.get(src, 1.0), 1e-6)
            transported = transported * scale
        if self.center_rows:
            transported = transported + self.species_means[dst]
        return transported.to(device=orig_dev, dtype=orig_dtype)

    def compute_cycle_holonomy(
        self,
        cycle_species: Sequence[str],
        pair_maps: Optional[Mapping[tuple[str, str], torch.Tensor]] = None,
    ) -> dict[str, float]:
        """Compute parallel-transport cycle consistency / holonomy across a closed loop.

        Accepts either `["A", "B", "C"]` or explicitly closed `["A", "B", "C", "A"]`.
        Evaluates `R_cycle = U_0^T W_{0->1} W_{1->2} ... W_{k-1->0} U_0` on the r-D intrinsic
        subspace of `s_0`, returning:
          - `trace_fidelity`: `(1 / r) * tr(R_cycle)` in `[-1, 1]`
          - `frobenius_holonomy_error`: `||R_cycle - I_r||_F / sqrt(2 * r)`
          - `holonomy_defect`: `1 - (1 / r) * tr(R_cycle)`
          - `mean_singular_value`: mean singular value of `R_cycle`
          - `n_hops`: number of edges in the closed cycle
        """
        seq = list(cycle_species)
        if len(seq) >= 4 and seq[-1] == seq[0]:
            nodes = seq[:-1]
        else:
            nodes = seq
        if len(nodes) < 3:
            raise ValueError(f"Cycle holonomy requires at least 3 species in loop, got {seq}")

        for s in nodes:
            if s not in self.charts:
                raise KeyError(f"Species '{s}' not registered in atlas")

        s0 = nodes[0]
        u0 = self.charts[s0]
        dev = u0.device
        r = self.rank

        # Propagate row-space basis U_0^T in R^{r x d_0} around all k directed edges back to d_0
        cur = u0.T  # [r, d_0]
        n_hops = len(nodes)
        for idx in range(n_hops):
            a = nodes[idx]
            b = nodes[(idx + 1) % n_hops]
            if pair_maps is None:
                cur = (cur @ self.charts[a]) @ self.charts[b].T
            else:
                if (a, b) in pair_maps:
                    w_ab = pair_maps[(a, b)].to(device=dev, dtype=torch.float32)
                elif (b, a) in pair_maps:
                    w_ab = pair_maps[(b, a)].to(device=dev, dtype=torch.float32).T
                else:
                    raise KeyError(f"Missing pairwise map for directed edge ({a!r}, {b!r})")
                cur = cur @ w_ab

        r_cycle = cur @ u0  # [r, r]
        ident = torch.eye(r, device=dev, dtype=torch.float32)
        tr_fid = float(torch.trace(r_cycle).item() / float(r))
        frob_err = float(torch.linalg.norm(r_cycle - ident, ord="fro").item() / math.sqrt(2.0 * r))
        svals = torch.linalg.svdvals(r_cycle)

        return {
            "trace_fidelity": tr_fid,
            "frobenius_holonomy_error": frob_err,
            "holonomy_defect": 1.0 - tr_fid,
            "mean_singular_value": float(svals.mean().item()),
            "n_hops": float(n_hops),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "consensus_space": self.consensus_space.cpu(),
                "charts": {k: v.cpu() for k, v in self.charts.items()},
                "rank": self.rank,
                "singular_values": self.singular_values.cpu(),
                "variance_explained": self.variance_explained.cpu(),
                "species_rms": dict(self.species_rms),
                "species_means": {k: v.cpu() for k, v in self.species_means.items()},
                "center_rows": self.center_rows,
                "n_iters": self.n_iters,
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "UniversalECCSAtlas":
        d = torch.load(path, map_location=map_location, weights_only=True)
        return cls(**d)
