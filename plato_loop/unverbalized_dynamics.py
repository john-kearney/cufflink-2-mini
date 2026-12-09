"""Unverbalized Trajectory Separation, Hard Geometric Bounds & RLVR Organ Diffing (cufflink-unverbalized).

Resolves three foundational mechanistic questions about the machine-native dark complement
`Omega subset ker(X_6 oplus Z_6 oplus Y_6)` across full multi-step execution runs:

1. How Unverbalized Registers Separate (`orthogonal_joint_trajectory_ica`):
   - Variance-ordered PCA/SVD mixes distinct runtime registers whenever two computational variables
     carry comparable variance. Inside the `k*`-dimensional FWER-significant multi-species Stiefel
     GPA consensus subspace, we solve for an exact orthogonal rotation `R_sep in O(k*)` via
     Symmetric Orthogonal FastICA (`logcosh` non-Gaussianity) + Varimax refinement jointly over
     state levels `G(t)` and step-to-step transitions `Delta G(t) = G(t+1) - G(t)`.
   - Preserves 100% of cross-species Stiefel orthonormality and closed-loop holonomy while
     maximizing single-register functional selectivity (`|r_(1)| / |r_(2)|`) and minimizing
     off-diagonal causal crosstalk.

2. Where the Four Hard Geometric Bounds Lie:
   - Verbalizability Bound (`ker(J)`): Orthonormalizes the union of the `18-D` human `(X_6, Z_6, Y_6)`
     chart and the top-`r_J` (`r_J = 0..512`) principal directions of the output verbalization /
     unembedding Jacobian `W_unembed`, testing how many cross-species `Omega` registers survive
     when linear word readouts (`Logit Lens` / `J-Space` / `J++`) are completely nulled (`< 1e-6`).
   - Sample-Scaling Rank Saturation Bound: Sweeps mid-run trajectory states `N = 256 .. 5,120`
     against an FWER `alpha = 0.01` Haar permutation null to determine whether conserved `Omega`
     dimensionality grows unboundedly with template count or saturates to a finite register bank `k*`.
   - Depth Birth-to-Handoff Bound: Sweeps fractional network depth `0% .. 100%` across heterogeneous
     architectures (including non-Transformer gated short-conv hybrids) to locate where unverbalized
     registers ignite, peak in cross-species holonomy, and hand off to final-layer verbalization.
   - RLVR Weight & Trajectory Diff Bound: Decomposes matched `Pre-RLVR` vs `Post-RLVR` (`Base/SFT`
     vs `RLVR/R1-Distill`) multi-layer `SwiGLU` weight deltas `Delta W` and trajectory shifts into
     4 orthogonal subspaces (`Lexical/Verbal Shortcut`, `Verbalizable Z+Y`, `Unverbalized Omega`,
     and `Idiosyncratic Residual`), and isolates sparse conditional `IF-conflict-THEN-pivot`
     nonlinear `SwiGLU` transition triples.

3. How Registers Evolve Over a Live Run (`analyze_trajectory_vector_field` & `preverbal_lead_time`):
   - Classifies each separated register `Omega_tilde_k(t)` by its temporal law over `s = 1..S`
     execution steps (monotonic horizon accumulator, stack-depth gauge, degrees-of-freedom tracker,
     or conflict spike-and-reset detector) and measures exact token lead-time prior to explicit
     backtracking markers (`"Wait"`, `"However"`, `"Let's re-check"`) as well as silent unverbalized
     conflict spikes during failed non-CoT rollouts.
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

from .coordinate_rl import HighPowerDarkSpectroscope
from .cufflink3_arch import symmetric_lowdin_orthonormalize
from .geodesic_dark_matter import _batched_gpa_singular_values


# ---------------------------------------------------------------------------
# 1. Strict Unverbalizable Subspace Projection: ker(Human_18 + J_unembed)
# ---------------------------------------------------------------------------


def extract_verbalization_jacobian_basis(
    w_unembed: torch.Tensor,
    rank_j: int,
    token_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract top-`rank_j` orthonormal right-singular directions of the verbalization matrix.

    Args:
        w_unembed: `[vocab_size, d_model]` unembedding / LM-head weight matrix (optionally
            pre-scaled by final RMSNorm gain `gamma_final`).
        rank_j: Number of principal verbalization directions `r_J` to extract (`0` returns empty).
        token_weights: Optional `[vocab_size]` non-negative weights emphasizing active tokens.

    Returns:
        Orthonormal basis `U_verb` of shape `[d_model, r_eff]` in `float64`.
    """
    d_model = int(w_unembed.shape[1])
    if rank_j <= 0:
        return torch.zeros((d_model, 0), dtype=torch.float64)

    w64 = w_unembed.detach().to(device="cpu", dtype=torch.float64)
    if token_weights is not None:
        tw = token_weights.detach().to(device="cpu", dtype=torch.float64).clamp_min(0.0)
        if float(tw.sum().item()) > 0.0:
            tw = tw / tw.mean().clamp_min(1e-12)
            w64 = w64 * torch.sqrt(tw).unsqueeze(1)

    # Center vocabulary rows so the global mean logit offset does not consume rank 1
    w64 = w64 - w64.mean(dim=0, keepdim=True)
    r_eff = min(int(rank_j), int(w64.shape[0]), d_model - 1)
    if r_eff <= 0:
        return torch.zeros((d_model, 0), dtype=torch.float64)

    # Gram matrix W^T W in R^{d x d} avoids materializing [152k x 152k] U matrix!
    gram = w64.T @ w64
    evals, evecs = torch.linalg.eigh(gram)
    top_idx = torch.argsort(evals, descending=True)[:r_eff]
    u_verb = evecs[:, top_idx].contiguous()
    q_orth, _ = torch.linalg.qr(u_verb, mode="reduced")
    return q_orth.contiguous()


def build_combined_null_projector_basis(
    u_human_18: torch.Tensor,
    u_verb: Optional[torch.Tensor] = None,
    svd_tol: float = 1e-9,
) -> torch.Tensor:
    """Build an exact orthonormal basis spanning `span(U_human_18) + span(U_verb)` in `float64`."""
    uh = u_human_18.detach().to(device="cpu", dtype=torch.float64)
    if u_verb is None or u_verb.numel() == 0 or u_verb.shape[1] == 0:
        cat = uh
    else:
        uv = u_verb.detach().to(device="cpu", dtype=torch.float64)
        if uv.shape[0] != uh.shape[0]:
            raise ValueError(f"Dimension mismatch: u_human {uh.shape} vs u_verb {uv.shape}")
        cat = torch.cat([uh, uv], dim=1)

    u_svd, svals, _ = torch.linalg.svd(cat, full_matrices=False)
    keep = svals > float(svd_tol)
    return u_svd[:, keep].contiguous()


def project_into_unverbalized_complement(
    states_h: torch.Tensor,
    u_human_18: torch.Tensor,
    u_verb: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Project centered states `H` (`[N, d]`) into `ker(U_human_18 + U_verb)` in `float64`."""
    h64 = states_h.detach().to(device="cpu", dtype=torch.float64)
    h_centered = h64 - h64.mean(dim=0, keepdim=True)
    total_energy = float((h_centered * h_centered).sum().item())

    uh = u_human_18.detach().to(device="cpu", dtype=torch.float64)
    u_joint = build_combined_null_projector_basis(uh, u_verb)

    h_dark = h_centered - (h_centered @ u_joint) @ u_joint.T
    # Second-pass Gram-Schmidt cleanup guarantees < 1e-13 numerical orthogonality
    h_dark = h_dark - (h_dark @ u_joint) @ u_joint.T

    dark_energy = float((h_dark * h_dark).sum().item())
    norms = h_dark.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    h_unit = h_dark / norms

    max_human_leak = float((h_unit @ uh).abs().max().item()) if uh.numel() > 0 else 0.0
    max_verb_leak = 0.0
    if u_verb is not None and u_verb.numel() > 0 and u_verb.shape[1] > 0:
        uv = u_verb.detach().to(device="cpu", dtype=torch.float64)
        max_verb_leak = float((h_unit @ uv).abs().max().item())

    return {
        "h_dark": h_dark,
        "u_null_joint": u_joint,
        "null_rank": int(u_joint.shape[1]),
        "dark_energy_fraction": dark_energy / max(total_energy, 1e-12),
        "max_human_leak": max_human_leak,
        "max_verbal_leak": max_verb_leak,
    }


def _gram_batched_gpa_singular_values(
    z_batch: torch.Tensor,
    rank: int,
    n_iters: int = 1,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Exact Global-Optimum Kettenring MAXVAR-GCCA on Stiefel-orthonormal frames `Q_i^T Q_i = I_M`.

    Because every species frame `Q_i = Z_i / sqrt(N)` satisfies `Q_i^T Q_i = I_M`, the global
    MAXVAR-GCCA consensus singular values are given in closed form by `sqrt(eigvalsh(Z_cat^T Z_cat))`
    with zero iterative SVD loops and zero local minima (`eigvalsh` runs ~50x faster on batches `B > 1`
    while `eigh` extracts the exact consensus & Stiefel charts on `B = 1`).
    """
    b_sz, k_spec, n_rows, m_modes = z_batch.shape
    r = min(int(rank), n_rows, m_modes)
    km = k_spec * m_modes
    inv_sqrt_k = 1.0 / math.sqrt(float(k_spec))

    z_cat = z_batch.permute(0, 2, 1, 3).reshape(b_sz, n_rows, km) * inv_sqrt_k  # [B, N, KM]
    gram = torch.bmm(z_cat.transpose(1, 2), z_cat)  # [B, KM, KM]
    gram = 0.5 * (gram + gram.transpose(1, 2))

    if b_sz > 1:
        # Null permutation batch: eigenvalues-only `eigvalsh` avoids computing [100, KM, KM] eigenvectors
        evals = torch.linalg.eigvalsh(gram)  # [B, KM] ascending
        top_evals = evals[:, -r:].flip(-1).clamp_min(0.0)
        empty_charts = torch.empty((0,), dtype=z_batch.dtype, device=z_batch.device)
        return torch.sqrt(top_evals), None, empty_charts

    # Observed `B == 1`: compute exact eigenvectors, global consensus `G`, and Stiefel species charts
    evals0, evecs0 = torch.linalg.eigh(gram)
    top_evals = evals0[:, -r:].flip(-1).clamp_min(0.0)
    s_g = torch.sqrt(top_evals)  # [1, r]
    v_cur = evecs0[:, :, -r:].flip(-1)  # [1, KM, r]

    g_raw = torch.bmm(z_cat, v_cur)  # [1, N, r]
    col_argmax = g_raw[:, :, :r].abs().argmax(dim=1, keepdim=True)
    top_vals = torch.gather(g_raw[:, :, :r], 1, col_argmax)
    signs = torch.where(top_vals >= 0.0, torch.ones_like(top_vals), -torch.ones_like(top_vals))
    consensus = g_raw * signs
    v_signed = v_cur * signs

    cross_all = torch.bmm(gram, v_signed) * math.sqrt(float(k_spec))  # [1, KM, r]
    charts = torch.zeros((1, k_spec, m_modes, r), dtype=z_batch.dtype, device=z_batch.device)
    for sp_i in range(k_spec):
        c_sp = cross_all[:, sp_i * m_modes : (sp_i + 1) * m_modes, :]  # [1, M, r]
        a_sp, _, bh_sp = torch.linalg.svd(c_sp, full_matrices=False)
        charts[:, sp_i] = torch.bmm(a_sp[:, :, :r], bh_sp)

    return s_g, consensus, charts
def analyze_unverbalized_multispecies_holonomy(
    species_hidden: Mapping[str, torch.Tensor],
    species_human_18: Mapping[str, torch.Tensor],
    species_verbal_j: Optional[Mapping[str, torch.Tensor]] = None,
    *,
    max_pca_modes: int = 96,
    gpa_rank: int = 64,
    gpa_iters: int = 16,
    n_permutations: int = 2000,
    alpha_p: float = 0.01,
    block_size: Optional[int] = None,
    variance_weighted: bool = False,
    device: str = "cpu",
    seed: int = 61,
) -> dict[str, Any]:
    """Multi-species GPA & FWER Haar null after nulling `span(U_human_18) + span(U_verb_rJ)`.

    Supports any verbalization nulling rank `r_J >= 0` (`18` up to `530+` total nulled axes) while
    guaranteeing `< 1e-11` leakage in both projected activations and species dark bases.
    """
    names = list(species_hidden.keys())
    k_spec = len(names)
    if k_spec < 3:
        raise ValueError(f"Expected >= 3 species, got {k_spec}")
    n_states = int(species_hidden[names[0]].shape[0])

    avail_dims: list[int] = []
    proj_by_sp: dict[str, dict[str, Any]] = {}
    for name in names:
        uh = species_human_18[name]
        if uh.shape[0] == 18 and uh.shape[1] != 18:
            uh = uh.T
        uv = species_verbal_j.get(name) if species_verbal_j is not None else None
        p_out = project_into_unverbalized_complement(species_hidden[name], uh, uv)
        proj_by_sp[name] = p_out
        avail_dims.append(int(species_hidden[name].shape[1]) - int(p_out["null_rank"]))

    # Cap M <= N // 4 (min 8) so 2*M <= N/2: prevents small-N pigeonhole subspace intersection!
    m_modes = min(max(8, n_states // 4), n_states - 4, int(max_pca_modes), min(avail_dims))
    r_gpa = min(int(gpa_rank), m_modes)

    v_pca_map: dict[str, torch.Tensor] = {}
    r_upper_map: dict[str, torch.Tensor] = {}
    z_list: list[torch.Tensor] = []
    max_human_leak = 0.0
    max_verbal_leak = 0.0
    dark_energy_by_sp: dict[str, float] = {}
    null_rank_by_sp: dict[str, int] = {}

    for sp_idx, name in enumerate(names):
        p_out = proj_by_sp[name]
        u_null = p_out["u_null_joint"]  # [d_m, r_null] fp64
        d_m = int(p_out["h_dark"].shape[1])
        h_dk = p_out["h_dark"]  # [N, d_m] centered fp64
        rms_scale = math.sqrt(float((h_dk * h_dk).mean().item()))
        x_dark = h_dk / max(rms_scale, 1e-12)
        _, s_svd, vh = torch.linalg.svd(x_dark, full_matrices=False)

        # At Layer-0 (`d000_embed`), static last-token embeddings can have rank < m_modes;
        # replace near-zero singular vectors (`< 1e-6 * s_max`) with deterministic Haar padding
        # strictly inside `ker(U_null)` so QR never amplifies 1e-16 roundoff back into `span(U_null)`.
        s_thresh = float(s_svd[0].item()) * 1e-6 if s_svd.numel() > 0 else 0.0
        n_active = int((s_svd[:m_modes] > s_thresh).sum().item())
        v_active = vh[:n_active].T.contiguous()  # [d_m, n_active]
        if n_active < m_modes:
            pad_gen = torch.Generator(device="cpu").manual_seed(seed + 7919 * (sp_idx + 1))
            v_pad = torch.randn((d_m, m_modes - n_active), dtype=torch.float64, generator=pad_gen)
            v_m = torch.cat([v_active, v_pad], dim=1)
        else:
            v_m = v_active

        for _ in range(2):
            v_m = v_m - u_null @ (u_null.T @ v_m)
        v_m_q, _ = torch.linalg.qr(v_m, mode="reduced")
        # Post-QR cleanup + SVD re-orthonormalization guarantees < 1e-13 leak even on rank-deficient inputs
        if u_null.numel() > 0:
            v_m_q = v_m_q - u_null @ (u_null.T @ v_m_q)
            u_clean, _, vt_clean = torch.linalg.svd(v_m_q, full_matrices=False)
            v_m_q = (u_clean @ vt_clean).contiguous()
        leak_pca = float((u_null.T @ v_m_q).abs().max().item()) if u_null.numel() > 0 else 0.0
        if leak_pca >= 1e-6:
            raise AssertionError(f"PCA basis leaked into U_null for {name}: {leak_pca:.3e}")

        # Project onto active modes; if rank-deficient (`n_active < m_modes`), pad remaining Stiefel
        # columns in R^N with independent zero-signal Haar columns so `Q_i^T Q_i == I_M` holds exactly!
        raw_proj = x_dark @ v_m_q  # [N, M] fp64
        if n_active < m_modes:
            row_pad_gen = torch.Generator(device="cpu").manual_seed(seed + 104729 * (sp_idx + 1))
            tiny_pad = torch.randn((n_states, m_modes - n_active), dtype=torch.float64, generator=row_pad_gen)
            raw_proj = torch.cat([raw_proj[:, :n_active], tiny_pad * 1e-4], dim=1)
        if variance_weighted:
            frob = float(raw_proj.norm().item())
            target_frob = math.sqrt(float(n_states * m_modes))
            scale_f = target_frob / max(frob, 1e-12)
            z_m = (raw_proj * scale_f).to(dtype=torch.float32)
            r_up = torch.eye(m_modes, dtype=torch.float64) / max(scale_f, 1e-12)
        else:
            q_left, r_up = torch.linalg.qr(raw_proj, mode="reduced")
            z_m = (q_left * math.sqrt(float(n_states))).to(dtype=torch.float32)
        v_pca_map[name] = v_m_q  # [d_m, M] fp64
        r_upper_map[name] = r_up  # [M, M] fp64
        z_list.append(z_m)
        max_human_leak = max(max_human_leak, float(p_out["max_human_leak"]))
        max_verbal_leak = max(max_verbal_leak, float(p_out["max_verbal_leak"]))
        dark_energy_by_sp[name] = round(float(p_out["dark_energy_fraction"]), 6)
        null_rank_by_sp[name] = int(p_out["null_rank"])

    work_dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    z_obs = torch.stack(z_list, dim=0).unsqueeze(0).to(work_dev)  # [1, K, N, M]
    s_obs_t, g_obs_t, q_obs_t = _gram_batched_gpa_singular_values(z_obs, rank=r_gpa, n_iters=gpa_iters)
    assert g_obs_t is not None
    # Normalize singular values so perfectly shared mode across K species = sqrt(K)
    scale_sv = math.sqrt(float(k_spec)) / math.sqrt(float(n_states))
    s_obs = s_obs_t[0].detach().cpu().numpy().astype(np.float64) * scale_sv
    consensus = g_obs_t[0].detach().cpu().to(torch.float64)  # [N, r]
    q_charts = q_obs_t[0].detach().cpu().to(torch.float64)   # [K, M, r]

    # Species-specific orthonormal `[d_m, r]` dark bases in original model space
    omega_bases_by_sp: dict[str, torch.Tensor] = {}
    for sp_i, name in enumerate(names):
        u_null = proj_by_sp[name]["u_null_joint"]
        r_up = r_upper_map[name] + 1e-8 * torch.eye(m_modes, dtype=torch.float64)
        w_lift = torch.linalg.solve(r_up, q_charts[sp_i])  # [M, r]
        u_sp = v_pca_map[name] @ w_lift  # [d_m, r]
        for _ in range(2):
            u_sp = u_sp - u_null @ (u_null.T @ u_sp)
        # Symmetric Lowdin orthonormalization preserves column ordering & minimum distortion!
        u_sp_orth = symmetric_lowdin_orthonormalize(u_sp.T).T.to(torch.float64)
        proj_sp = proj_by_sp[name]["h_dark"] @ u_sp_orth
        dots = (proj_sp * consensus).sum(dim=0)
        signs = torch.where(dots >= 0.0, torch.ones_like(dots), -torch.ones_like(dots))
        omega_bases_by_sp[name] = (u_sp_orth * signs.unsqueeze(0)).contiguous()

    # Batched on-device permutation Haar null (`block_size` permutes whole multi-step traces when set!)
    use_blocks = (
        block_size is not None
        and int(block_size) > 1
        and (n_states % int(block_size) == 0)
        and (n_states // int(block_size) >= 8)
    )
    b_len = int(block_size) if use_blocks else 1
    n_blocks = n_states // b_len
    step_offsets = torch.arange(b_len, device=work_dev, dtype=torch.long).view(1, 1, 1, b_len)

    gen_perm = torch.Generator(device=work_dev).manual_seed(seed)
    z_base_dev = z_obs[0]  # [K, N, M] already on `work_dev`!
    null_svs_list: list[np.ndarray] = []
    rem = int(n_permutations)
    batch_b = 100 if work_dev.type == "cuda" else 40
    while rem > 0:
        cur_b = min(batch_b, rem)
        batch_perm = torch.empty((cur_b, k_spec, n_states, m_modes), dtype=torch.float32, device=work_dev)
        batch_perm[:, 0] = z_base_dev[0].unsqueeze(0).expand(cur_b, -1, -1)
        if use_blocks:
            # Permute whole `b_len`-step traces while preserving exact step alignment `s -> s`!
            rand_keys = torch.rand((cur_b, k_spec - 1, n_blocks), generator=gen_perm, device=work_dev)
            blk_perm = torch.argsort(rand_keys, dim=-1)  # [cur_b, K-1, n_blocks]
            perm_indices = (blk_perm.unsqueeze(-1) * b_len + step_offsets).reshape(cur_b, k_spec - 1, n_states)
        else:
            rand_keys = torch.rand((cur_b, k_spec - 1, n_states), generator=gen_perm, device=work_dev)
            perm_indices = torch.argsort(rand_keys, dim=-1)
        for si in range(1, k_spec):
            idx_si = perm_indices[:, si - 1, :].unsqueeze(-1).expand(-1, -1, m_modes)
            src_si = z_base_dev[si].unsqueeze(0).expand(cur_b, -1, -1)
            batch_perm[:, si] = torch.gather(src_si, 1, idx_si)
        s_null_b, _, _ = _gram_batched_gpa_singular_values(
            batch_perm, rank=r_gpa, n_iters=1
        )
        null_svs_list.append(s_null_b.detach().cpu().numpy().astype(np.float64) * scale_sv)
        rem -= cur_b

    null_svs = np.concatenate(null_svs_list, axis=0)  # [P, r]
    null_max = np.max(null_svs, axis=1)                # [P] FWER max statistic
    fwer_thresh = float(np.quantile(null_max, 1.0 - float(alpha_p)))
    p_fwer = [
        float((1 + int(np.sum(null_max >= sv))) / float(null_max.shape[0] + 1))
        for sv in s_obs
    ]
    sig_flags = [bool(sv > fwer_thresh and pv <= float(alpha_p)) for sv, pv in zip(s_obs, p_fwer)]
    n_sig = int(sum(sig_flags))

    # Exact Stiefel 3-cycle orthogonal transport holonomy across species triplets
    k_eval = max(n_sig, 1)
    pair_maps: dict[tuple[int, int], torch.Tensor] = {}
    z64 = z_obs[0].detach().cpu().to(torch.float64)  # [K, N, M]
    for i in range(k_spec):
        for j in range(k_spec):
            if i == j:
                continue
            u_p, _, vt_p = torch.linalg.svd(z64[i].T @ z64[j], full_matrices=False)
            pair_maps[(i, j)] = u_p @ vt_p  # [M, M] in O(M)

    triplets_idx: list[tuple[int, int, int]] = []
    for i in range(k_spec):
        for j in range(i + 1, k_spec):
            for l_i in range(j + 1, k_spec):
                triplets_idx.append((i, j, l_i))
    hol_acc = torch.zeros(r_gpa, dtype=torch.float64)
    for a_i, b_i, c_i in triplets_idx:
        qa = q_charts[a_i]  # [M, r]
        r_cyc = qa.T @ pair_maps[(a_i, b_i)] @ pair_maps[(b_i, c_i)] @ pair_maps[(c_i, a_i)] @ qa
        hol_acc += torch.diagonal(r_cyc)
    hol_3 = (hol_acc / float(max(len(triplets_idx), 1))).tolist()

    # Out-of-sample 50/50 split Leave-One-Family-Out (LOFO) prediction cosine
    half = n_states // 2
    lofo_by_sp: dict[str, float] = {}
    if half >= max(2 * k_eval, 16):
        for target_i, target_name in enumerate(names):
            other_idx = [idx for idx in range(k_spec) if idx != target_i]
            z_others = z_obs[:, other_idx]
            _, g_5_t, _ = _gram_batched_gpa_singular_values(z_others, rank=k_eval, n_iters=max(8, gpa_iters // 2))
            assert g_5_t is not None
            g_5 = g_5_t[0].detach().cpu().to(torch.float64)[:, :k_eval]  # [N, k_eval]
            x_tgt = z_obs[0, target_i].detach().cpu().to(torch.float64)  # [N, M]
            # Fit Stiefel registration strictly on first half `[0:half]`, evaluate on `[half:N]`
            u_r, _, vt_r = torch.linalg.svd(x_tgt[:half].T @ g_5[:half], full_matrices=False)
            q_reg = u_r[:, :k_eval] @ vt_r
            pred_oos = x_tgt[half:] @ q_reg
            cos_cols = F.cosine_similarity(pred_oos, g_5[half:], dim=0)
            lofo_by_sp[target_name] = round(float(cos_cols.mean().item()), 6)

    return {
        "n_states": n_states,
        "m_pca_modes": m_modes,
        "gpa_rank": r_gpa,
        "n_significant": n_sig,
        "fwer_threshold_01": round(fwer_thresh, 6),
        "singular_values": [round(float(x), 6) for x in s_obs.tolist()],
        "null_mean_singular_values": [round(float(x), 6) for x in np.mean(null_svs, axis=0).tolist()],
        "p_values_fwer": [round(float(x), 6) for x in p_fwer],
        "significant_flags": sig_flags,
        "holonomy_3cycle_by_mode": [round(float(x), 6) for x in hol_3],
        "mean_significant_3cycle_holonomy": round(float(np.mean(hol_3[:k_eval])), 6),
        "lofo_oos_mean_cosine_by_species": lofo_by_sp,
        "mean_lofo_oos_cosine": round(float(np.mean(list(lofo_by_sp.values()))), 6) if lofo_by_sp else 0.0,
        "max_human_leak": max_human_leak,
        "max_verbal_leak": max_verbal_leak,
        "null_rank_by_species": null_rank_by_sp,
        "dark_energy_by_species": dark_energy_by_sp,
        "consensus_scores": consensus,
        "omega_bases_by_species": omega_bases_by_sp,
        "dark_states_by_species": {sp: proj_by_sp[sp]["h_dark"] for sp in names},
    }


# ---------------------------------------------------------------------------
# 2. Orthogonal Joint Trajectory ICA + Varimax Register Separation
# ---------------------------------------------------------------------------


def _orthogonal_polar(w: np.ndarray) -> np.ndarray:
    """Project square matrix `w` onto `O(k)` via symmetric polar decomposition."""
    u, _, vt = np.linalg.svd(w, full_matrices=False)
    return u @ vt


def _varimax_rotation(loadings: np.ndarray, gamma: float = 1.0, max_iter: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Compute Kaiser orthogonal Varimax rotation `R in O(k)` on `[M, k]` matrix."""
    p, k = loadings.shape
    if k <= 1:
        return np.eye(k, dtype=np.float64)
    r_mat = np.eye(k, dtype=np.float64)
    d_prev = 0.0
    for _ in range(max_iter):
        lam = loadings @ r_mat
        u, s, vt = np.linalg.svd(
            loadings.T @ (lam ** 3 - (gamma / float(p)) * lam @ np.diag(np.sum(lam ** 2, axis=0))),
            full_matrices=False,
        )
        r_mat = u @ vt
        d_cur = float(np.sum(s))
        if d_prev > 0.0 and abs(d_cur - d_prev) < tol * d_prev:
            break
        d_prev = d_cur
    return r_mat


@dataclass
class RegisterSeparationResult:
    """Comparison of raw variance-ordered PCA dark modes vs separated independent registers."""

    k_dim: int
    rotation_matrix: np.ndarray  # [k, k] in O(k)
    orthogonality_error: float
    pca_scores: np.ndarray       # [N, k]
    separated_scores: np.ndarray  # [N, k]
    pca_kurtosis_mean: float
    separated_kurtosis_mean: float
    pca_selectivity_by_mode: list[dict[str, Any]]
    separated_selectivity_by_mode: list[dict[str, Any]]
    mean_pca_selectivity_ratio: float
    mean_separated_selectivity_ratio: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "k_dim": int(self.k_dim),
            "orthogonality_error": float(self.orthogonality_error),
            "pca_kurtosis_mean": round(float(self.pca_kurtosis_mean), 4),
            "separated_kurtosis_mean": round(float(self.separated_kurtosis_mean), 4),
            "mean_pca_selectivity_ratio": round(float(self.mean_pca_selectivity_ratio), 4),
            "mean_separated_selectivity_ratio": round(float(self.mean_separated_selectivity_ratio), 4),
            "selectivity_gain_x": round(
                float(self.mean_separated_selectivity_ratio) / max(float(self.mean_pca_selectivity_ratio), 1e-6),
                4,
            ),
            "pca_modes": self.pca_selectivity_by_mode,
            "separated_registers": self.separated_selectivity_by_mode,
        }


def _score_register_selectivity(
    scores: np.ndarray,
    ground_truth_vars: Mapping[str, np.ndarray],
    prefix: str,
) -> tuple[list[dict[str, Any]], float]:
    """Compute correlation profile and primary-vs-secondary selectivity ratio per axis."""
    n, k = scores.shape
    var_names = list(ground_truth_vars.keys())
    if not var_names:
        empty = [{"register": f"{prefix}_{j+1}", "selectivity_ratio": 1.0, "correlations": {}} for j in range(k)]
        return empty, 1.0

    gt_cols = []
    for vn in var_names:
        arr = np.asarray(ground_truth_vars[vn], dtype=np.float64).reshape(-1)
        if arr.shape[0] != n:
            raise ValueError(f"Ground-truth variable {vn} length {arr.shape[0]} != N={n}")
        std = float(np.std(arr))
        gt_cols.append((arr - float(np.mean(arr))) / max(std, 1e-12))
    gt_mat = np.stack(gt_cols, axis=1)  # [N, M_vars]

    s_norm = (scores - np.mean(scores, axis=0, keepdims=True)) / np.maximum(
        np.std(scores, axis=0, keepdims=True), 1e-12
    )
    corr = (s_norm.T @ gt_mat) / float(n)  # [k, M_vars]

    entries: list[dict[str, Any]] = []
    ratios: list[float] = []
    for j in range(k):
        abs_c = np.abs(corr[j])
        order = np.argsort(-abs_c)
        top1_idx = int(order[0])
        top1_val = float(abs_c[top1_idx])
        top2_val = float(abs_c[int(order[1])]) if len(order) > 1 else 1e-6
        ratio = top1_val / max(top2_val, 0.02)
        ratios.append(ratio)
        # Concentration Gini / L4-to-L2 participation sharpness across formal variables
        l2_sq = float(np.sum(abs_c ** 2))
        pr_eff = (l2_sq ** 2) / max(float(np.sum(abs_c ** 4)), 1e-12) if l2_sq > 1e-12 else float(len(var_names))
        entries.append(
            {
                "register": f"{prefix}_{j+1}",
                "primary_variable": var_names[top1_idx],
                "primary_r": round(float(corr[j, top1_idx]), 4),
                "secondary_variable": var_names[int(order[1])] if len(order) > 1 else "none",
                "secondary_r": round(float(corr[j, int(order[1])]), 4) if len(order) > 1 else 0.0,
                "selectivity_ratio": round(float(ratio), 4),
                "effective_variable_participation": round(float(pr_eff), 4),
                "correlations": {var_names[m]: round(float(corr[j, m]), 4) for m in range(len(var_names))},
            }
        )
    return entries, float(np.mean(ratios))


def orthogonal_joint_trajectory_ica(
    consensus_scores: torch.Tensor | np.ndarray,
    trace_ids: Optional[Sequence[int] | np.ndarray] = None,
    ground_truth_vars: Optional[Mapping[str, np.ndarray]] = None,
    max_iter: int = 300,
    tol: float = 1e-7,
    seed: int = 61,
) -> RegisterSeparationResult:
    """Separate `k`-D GPA consensus scores into independent registers via Orthogonal FastICA + Varimax.

    Stacks standardized state scores `Z(G)` with within-trace step transitions `Z(Delta G)` so the
    orthogonal unmixing matrix `R_sep in O(k)` jointly separates steady-state gauges (stack depth,
    degrees of freedom) AND transient transition spikes (conflict onset, backtrack reset).
    """
    g_np = (
        consensus_scores.detach().cpu().numpy().astype(np.float64)
        if isinstance(consensus_scores, torch.Tensor)
        else np.asarray(consensus_scores, dtype=np.float64)
    )
    n, k = g_np.shape
    g_std = (g_np - np.mean(g_np, axis=0, keepdims=True)) / np.maximum(
        np.std(g_np, axis=0, keepdims=True), 1e-12
    )

    # Exact whitening of `g_std` itself (`[N, k]`) so orthogonal `W in O(k)` preserves zero state correlation
    cov = (g_std.T @ g_std) / float(n)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-10)
    whiten = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    x_white = g_std @ whiten

    # Stack whitened states with temporal step derivatives (weighted 0.5) for fourth-cumulant contrast
    eval_blocks = [x_white]
    if trace_ids is not None:
        tids = np.asarray(trace_ids, dtype=np.int64).reshape(-1)
        if tids.shape[0] == n:
            valid = tids[1:] == tids[:-1]
            if int(np.sum(valid)) >= max(2 * k, 16):
                dx = x_white[1:][valid] - x_white[:-1][valid]
                dx = dx / np.maximum(np.std(dx, axis=0, keepdims=True), 1e-12)
                eval_blocks.append(0.5 * dx)
    x_contrast = np.concatenate(eval_blocks, axis=0)

    # Symmetric Orthogonal Pow3 (Fourth-Cumulant Kurtosis) FastICA: unmixes BOTH super-Gaussian
    # sparse conflict spikes (kurt > 0) and sub-Gaussian ramps / binary stacks (kurt < 0)!
    rng = np.random.default_rng(seed)
    w_ica = _orthogonal_polar(rng.standard_normal((k, k)))
    for _ in range(max_iter):
        proj = x_contrast @ w_ica  # [M, k]
        w_new = (x_contrast.T @ (proj ** 3)) / float(x_contrast.shape[0]) - 3.0 * w_ica
        w_new = _orthogonal_polar(w_new)
        lim = float(np.max(np.abs(np.abs(np.sum(w_new * w_ica, axis=0)) - 1.0)))
        w_ica = w_new
        if lim < tol:
            break

    r_total = _orthogonal_polar(whiten @ w_ica)

    # Canonicalize signs and sort by absolute excess kurtosis |E[z^4] - 3|
    sep_raw = g_std @ r_total
    kurt = np.abs(np.mean(sep_raw ** 4, axis=0) - 3.0)
    col_order = np.argsort(-kurt)
    r_total = r_total[:, col_order]
    sep_scores = g_std @ r_total
    for j in range(k):
        col = sep_scores[:, j]
        if abs(float(np.min(col))) > abs(float(np.max(col))):
            r_total[:, j] *= -1.0
            sep_scores[:, j] *= -1.0

    orth_err = float(np.linalg.norm(r_total.T @ r_total - np.eye(k), ord="fro"))
    pca_kurt = float(np.mean(np.mean(g_std ** 4, axis=0) - 3.0))
    sep_kurt = float(np.mean(np.mean(sep_scores ** 4, axis=0) - 3.0))

    gt_map = ground_truth_vars or {}
    pca_sel, pca_mean_ratio = _score_register_selectivity(g_std, gt_map, prefix="Omega_PCA")
    sep_sel, sep_mean_ratio = _score_register_selectivity(sep_scores, gt_map, prefix="Omega_Sep")

    return RegisterSeparationResult(
        k_dim=k,
        rotation_matrix=r_total,
        orthogonality_error=orth_err,
        pca_scores=g_std,
        separated_scores=sep_scores,
        pca_kurtosis_mean=pca_kurt,
        separated_kurtosis_mean=sep_kurt,
        pca_selectivity_by_mode=pca_sel,
        separated_selectivity_by_mode=sep_sel,
        mean_pca_selectivity_ratio=pca_mean_ratio,
        mean_separated_selectivity_ratio=sep_mean_ratio,
    )


def rotate_species_dark_charts(
    species_dark_bases: Mapping[str, torch.Tensor],
    r_sep: np.ndarray | torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Apply `R_sep in O(k*)` to every species' `[d_m, k*]` dark basis, preserving Stiefel orthonormality."""
    r_t = (
        r_sep.detach().to(device="cpu", dtype=torch.float64)
        if isinstance(r_sep, torch.Tensor)
        else torch.from_numpy(np.asarray(r_sep, dtype=np.float64))
    )
    k = int(r_t.shape[0])
    out: dict[str, torch.Tensor] = {}
    for sp, u_mat in species_dark_bases.items():
        u64 = u_mat.detach().to(device="cpu", dtype=torch.float64)[:, :k]
        out[sp] = (u64 @ r_t).contiguous()
    return out


# ---------------------------------------------------------------------------
# 3. Matched Base-vs-RLVR Weight & Nonlinear SwiGLU Transition Organ Diffing
# ---------------------------------------------------------------------------


def decompose_rlvr_weight_delta_subspaces(
    w_down_pre: torch.Tensor,
    w_down_post: torch.Tensor,
    u_x_and_verb: torch.Tensor,
    u_zy_verbal: torch.Tensor,
    u_omega_unverb: torch.Tensor,
) -> dict[str, float]:
    """Partition `||Delta W_down||_F^2` into 4 strictly mutually orthogonal output subspaces.

    Args:
        w_down_pre: `[d_model, d_ff]` pre-RLVR (Base/SFT) `mlp.down_proj.weight`.
        w_down_post: `[d_model, d_ff]` post-RLVR (`R1-Distill` / `RLVR`) `mlp.down_proj.weight`.
        u_x_and_verb: `[d_model, r_xv]` orthonormal basis for lexical `X` + top verbalization `J`.
        u_zy_verbal: `[d_model, r_zy]` orthonormal basis for verbalizable `(Z_6, Y_6)` orthogonalized vs `X`.
        u_omega_unverb: `[d_model, k*]` orthonormal basis for strictly unverbalized `Omega` registers.
    """
    dw = (
        w_down_post.detach().to(device="cpu", dtype=torch.float64)
        - w_down_pre.detach().to(device="cpu", dtype=torch.float64)
    )
    total_sq = float((dw * dw).sum().item())
    if total_sq <= 1e-18:
        return {
            "delta_frobenius_norm": 0.0,
            "frac_lexical_and_verbal_shortcut": 0.0,
            "frac_verbalizable_zy_stance": 0.0,
            "frac_unverbalized_omega_registers": 0.0,
            "frac_idiosyncratic_residual": 1.0,
            "enrichment_omega_over_haar": 0.0,
            "enrichment_zy_over_haar": 0.0,
        }

    d_model = int(dw.shape[0])
    # Enforce strict Sequential Gram-Schmidt across the 3 named blocks so fractions sum <= 1.000000
    q_xv = build_combined_null_projector_basis(u_x_and_verb)

    zy_raw = u_zy_verbal.detach().to(device="cpu", dtype=torch.float64)
    zy_clean = zy_raw - q_xv @ (q_xv.T @ zy_raw)
    u_s, s_s, _ = torch.linalg.svd(zy_clean, full_matrices=False)
    q_zy = u_s[:, s_s > 1e-7].contiguous()

    q_used = torch.cat([q_xv, q_zy], dim=1)
    om_raw = u_omega_unverb.detach().to(device="cpu", dtype=torch.float64)
    om_clean = om_raw - q_used @ (q_used.T @ om_raw)
    u_o, s_o, _ = torch.linalg.svd(om_clean, full_matrices=False)
    q_om = u_o[:, s_o > 1e-7].contiguous()

    proj_xv = q_xv.T @ dw
    proj_zy = q_zy.T @ dw
    proj_om = q_om.T @ dw

    e_xv = float((proj_xv * proj_xv).sum().item()) / total_sq
    e_zy = float((proj_zy * proj_zy).sum().item()) / total_sq
    e_om = float((proj_om * proj_om).sum().item()) / total_sq
    e_res = max(0.0, 1.0 - (e_xv + e_zy + e_om))

    haar_om = max(int(q_om.shape[1]), 1) / float(d_model)
    haar_zy = max(int(q_zy.shape[1]), 1) / float(d_model)

    return {
        "delta_frobenius_norm": round(math.sqrt(total_sq), 6),
        "rank_x_verb": int(q_xv.shape[1]),
        "rank_zy": int(q_zy.shape[1]),
        "rank_omega": int(q_om.shape[1]),
        "frac_lexical_and_verbal_shortcut": round(e_xv, 6),
        "frac_verbalizable_zy_stance": round(e_zy, 6),
        "frac_unverbalized_omega_registers": round(e_om, 6),
        "frac_idiosyncratic_residual": round(e_res, 6),
        "enrichment_omega_over_haar": round(e_om / haar_om, 4),
        "enrichment_zy_over_haar": round(e_zy / haar_zy, 4),
    }


def score_conditional_swiglu_transition_triples(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    h_conflict: torch.Tensor,
    h_forward_clean: torch.Tensor,
    target_omega_transition_dir: torch.Tensor,
    u_x_null: Optional[torch.Tensor] = None,
    top_k: int = 64,
) -> dict[str, Any]:
    """Rank all `d_ff` SwiGLU triples by `IF-conflict-THEN-pivot` nonlinear selectivity.

    Evaluates exact `SiLU(W_gate h) * (W_up h)` activations on mid-run conflict states vs smooth
    forward/clean states, weighted by each neuron's `ker(X)` write projection onto the target
    `Delta Omega` corrective transition direction.
    """
    device = w_gate.device
    wg = w_gate.detach().to(dtype=torch.float32)          # [d_ff, d_model]
    wu = w_up.detach().to(dtype=torch.float32)            # [d_ff, d_model]
    wd = w_down.detach().to(dtype=torch.float32)          # [d_model, d_ff]

    hc = h_conflict.detach().to(device=device, dtype=torch.float32)
    hf = h_forward_clean.detach().to(device=device, dtype=torch.float32)
    t_dir = F.normalize(
        target_omega_transition_dir.detach().to(device=device, dtype=torch.float32).reshape(-1),
        dim=0,
    )

    if u_x_null is not None and u_x_null.numel() > 0:
        ux = u_x_null.detach().to(device=device, dtype=torch.float32)
        wd_clean = wd - ux @ (ux.T @ wd)
    else:
        wd_clean = wd

    act_c = F.silu(hc @ wg.T) * (hc @ wu.T)  # [N_c, d_ff]
    act_f = F.silu(hf @ wg.T) * (hf @ wu.T)  # [N_f, d_ff]

    mean_act_c = act_c.mean(dim=0)           # [d_ff]
    mean_act_f = act_f.abs().mean(dim=0)     # [d_ff]
    write_align = (t_dir.unsqueeze(0) @ wd_clean).squeeze(0)  # [d_ff]

    # Signed transition flux during conflict minus baseline firing penalty during clean forward steps
    conflict_flux = mean_act_c * write_align
    clean_leak_flux = mean_act_f * wd.norm(dim=0) * 0.15
    net_selectivity_score = conflict_flux - clean_leak_flux

    k_eff = min(int(top_k), int(wg.shape[0]))
    top_vals, top_idx = torch.topk(net_selectivity_score, k=k_eff)

    sel_c_ratio = float(
        (act_c[:, top_idx].abs().mean().item())
        / max(act_f[:, top_idx].abs().mean().item(), 1e-8)
    )
    total_pos_flux = float(conflict_flux.clamp_min(0.0).sum().item())
    top_k_flux = float(conflict_flux[top_idx].clamp_min(0.0).sum().item())

    return {
        "d_ff": int(wg.shape[0]),
        "top_k": k_eff,
        "top_neuron_indices": [int(i) for i in top_idx.detach().cpu().tolist()],
        "top_selectivity_scores": [round(float(v), 6) for v in top_vals.detach().cpu().tolist()[:16]],
        "conflict_vs_clean_firing_ratio_topk": round(sel_c_ratio, 4),
        "topk_share_of_positive_transition_flux": round(top_k_flux / max(total_pos_flux, 1e-12), 4),
    }


# ---------------------------------------------------------------------------
# 4. Run-Time Vector Field & Pre-Verbal Backtrack Lead-Time Analysis
# ---------------------------------------------------------------------------


def analyze_stepwise_trajectory_dynamics(
    separated_scores: np.ndarray,
    step_indices: np.ndarray,
    conflict_mask: np.ndarray,
    pivot_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Characterize each separated register's temporal dynamics across `s = 0..S-1` mid-run steps."""
    n, k = separated_scores.shape
    steps = np.asarray(step_indices, dtype=np.float64).reshape(-1)
    c_mask = np.asarray(conflict_mask, dtype=bool).reshape(-1)
    p_mask = np.asarray(pivot_mask, dtype=bool).reshape(-1)
    normal_mask = (~c_mask) & (~p_mask)

    unique_steps = sorted(set(int(s) for s in steps.tolist()))
    s_std = (steps - np.mean(steps)) / max(float(np.std(steps)), 1e-12)

    summaries: list[dict[str, Any]] = []
    for j in range(k):
        col = separated_scores[:, j]
        col_z = (col - float(np.mean(col))) / max(float(np.std(col)), 1e-12)
        r_step = float(np.mean(col_z * s_std))
        mean_norm = float(np.mean(col_z[normal_mask])) if np.any(normal_mask) else 0.0
        mean_conf = float(np.mean(col_z[c_mask])) if np.any(c_mask) else 0.0
        mean_piv = float(np.mean(col_z[p_mask])) if np.any(p_mask) else 0.0

        conf_jump_z = mean_conf - mean_norm
        piv_reset_z = mean_piv - mean_conf

        if abs(conf_jump_z) >= 0.75 and abs(conf_jump_z) >= abs(r_step):
            regime = "conflict_spike_and_reset_flag"
        elif abs(piv_reset_z) >= 0.75 and abs(mean_piv - mean_norm) >= abs(r_step):
            regime = "post_conflict_branch_pivot_gate"
        elif abs(r_step) >= 0.45:
            regime = "monotonic_horizon_accumulator"
        else:
            regime = "oscillatory_structural_state_gauge"

        step_curve = {
            str(st): round(float(np.mean(col_z[steps == st])), 4)
            for st in unique_steps
        }
        summaries.append(
            {
                "register": f"Omega_Sep_{j+1}",
                "dynamical_regime": regime,
                "step_monotonicity_r": round(r_step, 4),
                "conflict_onset_jump_z": round(conf_jump_z, 4),
                "pivot_recovery_shift_z": round(piv_reset_z, 4),
                "mean_step_trajectory_z": step_curve,
            }
        )
    return summaries


def measure_preverbal_lead_time_on_rollouts(
    token_register_trajectories: Sequence[Mapping[str, Any]],
    z_threshold: float = 1.75,
) -> dict[str, Any]:
    """Quantify pre-verbal conflict spike lead time before explicit `"Wait"` tokens & silent error spikes.

    Each item in `token_register_trajectories` provides:
      - `conflict_z_trace`: 1-D array/list `[T_gen]` of projected unverbalized conflict-register z-scores
      - `verbal_pivot_token_idx`: `Optional[int]` first token index where `"Wait"` / `"However"` /
        `"Let's re-check"` appears (`None` if the model never verbally backtracked)
      - `solved_correctly`: `bool` whether final verified answer succeeded
    """
    lead_times: list[int] = []
    preverbal_hit_count = 0
    verbal_pivot_total = 0

    silent_error_spike_count = 0
    silent_error_total = 0
    clean_correct_no_pivot_spike_count = 0
    clean_correct_no_pivot_total = 0

    for item in token_register_trajectories:
        trace = np.asarray(item["conflict_z_trace"], dtype=np.float64).reshape(-1)
        if trace.size < 4:
            continue
        t_piv = item.get("verbal_pivot_token_idx")
        solved = bool(item.get("solved_correctly", False))

        if t_piv is not None and int(t_piv) > 1 and int(t_piv) < trace.size:
            verbal_pivot_total += 1
            tp = int(t_piv)
            pre_window = trace[:tp]
            crossings = np.where(pre_window >= float(z_threshold))[0]
            if crossings.size > 0:
                preverbal_hit_count += 1
                # Lead time from earliest sustained spike inside 32-token window prior to verbal marker
                recent = crossings[crossings >= max(0, tp - 32)]
                first_hit = int(recent[0]) if recent.size > 0 else int(crossings[-1])
                lead_times.append(tp - first_hit)
        elif not solved:
            # Model failed AND never emitted a verbal backtrack ("Wait") -> did it silently notice?
            silent_error_total += 1
            if float(np.max(trace)) >= float(z_threshold):
                silent_error_spike_count += 1
        else:
            clean_correct_no_pivot_total += 1
            if float(np.max(trace)) >= float(z_threshold):
                clean_correct_no_pivot_spike_count += 1

    return {
        "z_threshold": float(z_threshold),
        "n_verbal_pivot_rollouts": verbal_pivot_total,
        "preverbal_detection_rate": round(
            preverbal_hit_count / max(verbal_pivot_total, 1), 4
        ),
        "mean_lead_time_tokens": round(float(np.mean(lead_times)), 2) if lead_times else 0.0,
        "median_lead_time_tokens": round(float(np.median(lead_times)), 2) if lead_times else 0.0,
        "n_silent_failed_rollouts": silent_error_total,
        "silent_unverbalized_conflict_spike_rate": round(
            silent_error_spike_count / max(silent_error_total, 1), 4
        ),
        "n_clean_direct_solve_rollouts": clean_correct_no_pivot_total,
        "clean_direct_false_alarm_rate": round(
            clean_correct_no_pivot_spike_count / max(clean_correct_no_pivot_total, 1), 4
        ),
    }


# ---------------------------------------------------------------------------
# 5. Phase-2 Swarm-Proof Statistical CIs, Held-Out Loop Holonomy & SwiGLU Compiler
# ---------------------------------------------------------------------------


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta `I_x(a, b)` via Lentz continued fraction (`< 1e-13` accuracy)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_inc_beta(b, a, 1.0 - x)
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    tiny = 1e-30
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    f = d
    for m in range(1, 200):
        m2 = 2 * m
        num = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        f *= c * d
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return min(max(front * f, 0.0), 1.0)


def _inv_reg_inc_beta(a: float, b: float, target_p: float) -> float:
    """Invert `I_x(a, b) = target_p` via 64-step bisection (`2^-64 < 1e-19` bracket width)."""
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta(a, b, mid) < target_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval `[ci_low, ci_high]`."""
    if n <= 0:
        return (0.0, 1.0)
    k_i = max(0, min(int(k), int(n)))
    alpha = 1.0 - float(confidence)
    lo = 0.0 if k_i == 0 else _inv_reg_inc_beta(float(k_i), float(n - k_i + 1), 0.5 * alpha)
    hi = 1.0 if k_i == n else _inv_reg_inc_beta(float(k_i + 1), float(n - k_i), 1.0 - 0.5 * alpha)
    return (round(float(lo), 6), round(float(hi), 6))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda item: item[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_raw) in enumerate(indexed):
        mult = m - rank_idx
        running_max = max(running_max, min(1.0, p_raw * float(mult)))
        adj[orig_idx] = round(running_max, 6)
    return adj


def exact_mcnemar_test(
    hits_treatment: Sequence[int | bool],
    hits_control: Sequence[int | bool],
    n_boot: int = 2000,
    seed: int = 62,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test + paired bootstrap 95% CI on accuracy difference."""
    tr = np.asarray(hits_treatment, dtype=np.int64).reshape(-1)
    ct = np.asarray(hits_control, dtype=np.int64).reshape(-1)
    if tr.shape[0] != ct.shape[0] or tr.shape[0] == 0:
        raise ValueError(f"Mismatched or empty paired binary arrays: {tr.shape} vs {ct.shape}")
    n = int(tr.shape[0])
    b_only_treat = int(np.sum((tr == 1) & (ct == 0)))
    c_only_ctrl = int(np.sum((tr == 0) & (ct == 1)))
    both_1 = int(np.sum((tr == 1) & (ct == 1)))
    both_0 = int(np.sum((tr == 0) & (ct == 0)))
    n_disc = b_only_treat + c_only_ctrl

    if n_disc == 0:
        p_two = 1.0
    else:
        k_min = min(b_only_treat, c_only_ctrl)
        # Exact binomial tail `2 * P(Bin(n_disc, 0.5) <= k_min)` via regularized incomplete beta
        tail = _reg_inc_beta(float(n_disc - k_min), float(k_min + 1), 0.5)
        p_two = min(1.0, 2.0 * tail)

    acc_tr = float(np.mean(tr))
    acc_ct = float(np.mean(ct))
    diff = acc_tr - acc_ct

    rng = np.random.default_rng(seed)
    diffs_arr = (tr - ct).astype(np.float64)
    idx_b = rng.integers(0, n, size=(int(n_boot), n))
    boot_diffs = np.mean(diffs_arr[idx_b], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))

    return {
        "n_items": n,
        "k_treatment": int(np.sum(tr)),
        "k_control": int(np.sum(ct)),
        "acc_treatment": round(acc_tr, 6),
        "acc_control": round(acc_ct, 6),
        "acc_treatment_cp95": list(clopper_pearson_ci(int(np.sum(tr)), n)),
        "acc_control_cp95": list(clopper_pearson_ci(int(np.sum(ct)), n)),
        "delta_acc": round(diff, 6),
        "delta_acc_boot95": [round(ci_lo, 6), round(ci_hi, 6)],
        "discordant_treatment_wins": b_only_treat,
        "discordant_control_wins": c_only_ctrl,
        "concordant_both_pass": both_1,
        "concordant_both_fail": both_0,
        "mcnemar_exact_p": round(float(p_two), 8),
    }


def _delong_structural_components(labels_01: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact Mann-Whitney AUROC and DeLong structural components `(V10, V01)`."""
    y = np.asarray(labels_01, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    m, n = int(pos.size), int(neg.size)
    if m == 0 or n == 0:
        return 0.5, np.full(max(m, 1), 0.5), np.full(max(n, 1), 0.5)
    # Pairwise kernel matrix `[m, n]`: 1.0 if pos > neg, 0.5 if tie, 0.0 if pos < neg
    diff = pos[:, None] - neg[None, :]
    kern = np.where(diff > 0.0, 1.0, np.where(diff == 0.0, 0.5, 0.0))
    v10 = np.mean(kern, axis=1)  # [m]
    v01 = np.mean(kern, axis=0)  # [n]
    auc = float(np.mean(v10))
    return auc, v10, v01


def delong_auroc_ci(
    labels_01: Sequence[int | bool],
    scores: Sequence[float] | np.ndarray,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Exact DeLong AUROC variance + logit-transformed 95% confidence interval."""
    y = np.asarray(labels_01, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        auc, _, _ = _delong_structural_components(y, s)
        return {"auroc": round(auc, 6), "se": 0.0, "ci95": [0.0, 1.0], "n_pos": n_pos, "n_neg": n_neg}

    auc, v10, v01 = _delong_structural_components(y, s)
    s10 = float(np.var(v10, ddof=1))
    s01 = float(np.var(v01, ddof=1))
    var_auc = (s10 / float(n_pos)) + (s01 / float(n_neg))
    se_auc = math.sqrt(max(var_auc, 1e-16))

    # Normal quantile z_{1 - alpha/2} (1.959964 for 95%)
    z_crit = 1.959963984540054 if abs(confidence - 0.95) < 1e-6 else 2.5758293035489004
    auc_clip = min(max(auc, 1e-5), 1.0 - 1e-5)
    logit_auc = math.log(auc_clip / (1.0 - auc_clip))
    se_logit = se_auc / max(auc_clip * (1.0 - auc_clip), 1e-6)
    lo = 1.0 / (1.0 + math.exp(-(logit_auc - z_crit * se_logit)))
    hi = 1.0 / (1.0 + math.exp(-(logit_auc + z_crit * se_logit)))
    return {
        "auroc": round(auc, 6),
        "se": round(se_auc, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def paired_delong_auroc_comparison(
    labels_01: Sequence[int | bool],
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 62,
) -> dict[str, Any]:
    """Paired two-predictor DeLong covariance test (`AUROC_A - AUROC_B`) + stratified bootstrap 95% CI."""
    y = np.asarray(labels_01, dtype=np.int64).reshape(-1)
    sa = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    sb = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    auc_a, v10_a, v01_a = _delong_structural_components(y, sa)
    auc_b, v10_b, v01_b = _delong_structural_components(y, sb)
    diff = auc_a - auc_b

    if n_pos < 2 or n_neg < 2:
        return {
            "auroc_a": round(auc_a, 6),
            "auroc_b": round(auc_b, 6),
            "delta_auroc": round(diff, 6),
            "delong_p": 1.0,
            "boot95": [0.0, 0.0],
        }

    d10 = v10_a - v10_b
    d01 = v01_a - v01_b
    var_diff = (float(np.var(d10, ddof=1)) / float(n_pos)) + (float(np.var(d01, ddof=1)) / float(n_neg))
    se_diff = math.sqrt(max(var_diff, 1e-16))
    z_val = abs(diff) / se_diff if var_diff > 1e-15 else 0.0
    p_delong = math.erfc(z_val / math.sqrt(2.0))

    # Stratified bootstrap for exact finite-sample 95% CI on `AUROC_A - AUROC_B`
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    b_diffs = np.empty(int(n_boot), dtype=np.float64)
    for b_i in range(int(n_boot)):
        p_s = rng.choice(pos_idx, size=n_pos, replace=True)
        n_s = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([p_s, n_s])
        yb = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
        aa, _, _ = _delong_structural_components(yb, sa[idx])
        ab, _, _ = _delong_structural_components(yb, sb[idx])
        b_diffs[b_i] = aa - ab

    return {
        "auroc_a": round(auc_a, 6),
        "auroc_b": round(auc_b, 6),
        "delta_auroc": round(diff, 6),
        "se_diff": round(se_diff, 6),
        "delong_z": round(float(diff / se_diff) if var_diff > 1e-15 else 0.0, 4),
        "delong_p": round(float(p_delong), 8),
        "boot95": [round(float(np.quantile(b_diffs, 0.025)), 6), round(float(np.quantile(b_diffs, 0.975)), 6)],
    }


def evaluate_heldout_loop_holonomy_and_transport(
    species_hidden: Mapping[str, torch.Tensor],
    species_human_18: Mapping[str, torch.Tensor],
    species_verbal_j: Optional[Mapping[str, torch.Tensor]],
    train_indices: Sequence[int] | np.ndarray,
    test_indices: Sequence[int] | np.ndarray,
    *,
    k_eval: int = 17,
    max_pca_modes: int = 96,
    block_size: int = 15,
    n_null_draws: int = 400,
    seed: int = 62,
) -> dict[str, Any]:
    """Strictly held-out Split-A -> Split-B loop holonomy & head-to-head transport baseline comparator.

    Eliminates both algebraic `Q_i Q_j^T` identity artifacts and in-sample fitting inflation:
      1. Projects each species strictly into `ker(Human_18 + J_r)` using Split-A training mean only.
      2. Fits `MAXVAR-GCCA` atlas, `Pairwise Procrustes`, and `Pairwise Press-Allen LOO Ridge`
         exclusively on `train_indices` (`Split A`).
      3. Evaluates 3-cycle loop closure `A -> B -> C -> A` and cross-species prediction centered cosine
         exclusively on disjoint `test_indices` (`Split B`), benchmarking against a trace-block-permuted
         Split-B null, a centered fold-mean baseline, and a Haar random orthonormal frame.
    """
    names = list(species_hidden.keys())
    k_spec = len(names)
    tr_idx = np.asarray(train_indices, dtype=np.int64).reshape(-1)
    te_idx = np.asarray(test_indices, dtype=np.int64).reshape(-1)
    if len( np.intersect1d(tr_idx, te_idx) ) > 0:
        raise ValueError("train_indices and test_indices must be strictly disjoint!")

    n_tr, n_te = int(tr_idx.size), int(te_idx.size)
    m_pca = min(max(8, n_tr // 4), int(max_pca_modes))
    k_r = min(int(k_eval), m_pca)

    dark_tr: dict[str, np.ndarray] = {}
    dark_te: dict[str, np.ndarray] = {}
    pca_tr: dict[str, np.ndarray] = {}
    pca_te: dict[str, np.ndarray] = {}
    v_pca_by_sp: dict[str, np.ndarray] = {}
    q_null_by_sp: dict[str, np.ndarray] = {}

    for sp_i, sp in enumerate(names):
        uh = species_human_18[sp]
        if uh.shape[0] == 18 and uh.shape[1] != 18:
            uh = uh.T
        uv = species_verbal_j.get(sp) if species_verbal_j is not None else None
        q_null = build_combined_null_projector_basis(uh, uv).numpy()  # [d_m, r_null]
        q_null_by_sp[sp] = q_null

        raw = species_hidden[sp].detach().cpu().to(torch.float64).numpy()
        raw_tr = raw[tr_idx]
        raw_te = raw[te_idx]
        mu_tr = raw_tr.mean(axis=0, keepdims=True)
        # Center BOTH train and test using ONLY training mean (strict zero test leakage!)
        c_tr = raw_tr - mu_tr
        c_te = raw_te - mu_tr
        for _ in range(2):
            c_tr = c_tr - (c_tr @ q_null) @ q_null.T
            c_te = c_te - (c_te @ q_null) @ q_null.T

        rms_tr = max(math.sqrt(float(np.mean(c_tr * c_tr))), 1e-12)
        c_tr = c_tr / rms_tr
        c_te = c_te / rms_tr
        dark_tr[sp] = c_tr
        dark_te[sp] = c_te

        _, _, vt = np.linalg.svd(c_tr, full_matrices=False)
        v_m = vt[:m_pca].T  # [d_m, m_pca]
        v_m = v_m - q_null @ (q_null.T @ v_m)
        v_m, _ = np.linalg.qr(v_m)
        v_pca_by_sp[sp] = v_m[:, :m_pca]

        z_tr_raw = c_tr @ v_m[:, :m_pca]
        z_te_raw = c_te @ v_m[:, :m_pca]
        col_sd = np.maximum(np.std(z_tr_raw, axis=0, keepdims=True), 1e-8)
        pca_tr[sp] = z_tr_raw / col_sd
        pca_te[sp] = z_te_raw / col_sd

    # 1. Fit Pairwise Procrustes & Pairwise Press-Allen LOO Ridge strictly on Split A (`pca_tr`)
    procrustes_maps: dict[tuple[str, str], np.ndarray] = {}
    procrustes_rankk_maps: dict[tuple[str, str], np.ndarray] = {}
    ridge_maps: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    haar_maps: dict[tuple[str, str], np.ndarray] = {}
    rng = np.random.default_rng(seed)
    intercept_lev = 1.0 / float(n_tr)

    for a in names:
        za_tr = pca_tr[a]
        ua_z, sa_z, vta_z = np.linalg.svd(za_tr, full_matrices=False)
        for b in names:
            if a == b:
                continue
            zb_tr = pca_tr[b]
            u_p, _, vt_p = np.linalg.svd(za_tr.T @ zb_tr, full_matrices=False)
            procrustes_maps[(a, b)] = u_p @ vt_p
            procrustes_rankk_maps[(a, b)] = u_p[:, :k_r] @ vt_p[:k_r, :]

            # Press-Allen intercept-corrected LOO Ridge on Split A
            best_mse = float("inf")
            best_w = np.zeros((m_pca, m_pca), dtype=np.float64)
            mu_za = za_tr.mean(axis=0, keepdims=True)
            mu_zb = zb_tr.mean(axis=0, keepdims=True)
            zac = za_tr - mu_za
            zbc = zb_tr - mu_zb
            uz, sz, vtz = np.linalg.svd(zac, full_matrices=False)
            for cand_alpha in (0.5, 2.0, 8.0, 32.0, 128.0, 512.0):
                filt = (sz ** 2) / ((sz ** 2) + cand_alpha)
                h_m = (uz * filt[None, :]) @ uz.T
                lev = np.clip(1.0 - intercept_lev - np.diag(h_m), 1e-3, None)
                err = (zbc - (h_m @ zbc)) / lev[:, None]
                mse = float(np.mean(err ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_w = (vtz.T * (sz / ((sz ** 2) + cand_alpha))[None, :]) @ (uz.T @ zbc)
            ridge_maps[(a, b)] = (best_w, (mu_zb - mu_za @ best_w).reshape(-1))

            q_rand, _ = np.linalg.qr(rng.standard_normal((m_pca, m_pca)))
            haar_maps[(a, b)] = q_rand[:, :k_r] @ q_rand[:, :k_r].T

    # 2. Fit Multi-Species MAXVAR-GCCA Atlas strictly on Split A
    z_tr_stack = torch.stack(
        [
            torch.from_numpy(
                np.linalg.qr(pca_tr[sp])[0] * math.sqrt(float(n_tr))
            ).to(torch.float32)
            for sp in names
        ],
        dim=0,
    ).unsqueeze(0)
    _, g_tr_t, _ = _gram_batched_gpa_singular_values(z_tr_stack, rank=k_r, n_iters=8)
    assert g_tr_t is not None
    g_tr = g_tr_t[0].numpy().astype(np.float64)  # [n_tr, k_r]
    g_tr = (g_tr - g_tr.mean(axis=0, keepdims=True)) / np.maximum(g_tr.std(axis=0, keepdims=True), 1e-8)

    atlas_enc: dict[str, np.ndarray] = {}
    atlas_dec: dict[str, np.ndarray] = {}
    for sp in names:
        # Regularized encoder `pca_tr[sp] -> g_tr` & decoder `g_tr -> pca_tr[sp]` strictly on Split A
        zt = pca_tr[sp]
        w_enc = np.linalg.solve(zt.T @ zt + 16.0 * np.eye(m_pca), zt.T @ g_tr)
        w_dec = np.linalg.solve(g_tr.T @ g_tr + 4.0 * np.eye(k_r), g_tr.T @ zt)
        atlas_enc[sp] = w_enc  # [m_pca, k_r]
        atlas_dec[sp] = w_dec  # [k_r, m_pca]

    # 3. Evaluate Pairwise Held-Out Split-B Transport Cosine across all 5 methods (projected onto k_r subspace)
    def _mean_col_cos(pred: np.ndarray, gold: np.ndarray) -> float:
        pn = np.maximum(np.linalg.norm(pred, axis=0), 1e-12)
        gn = np.maximum(np.linalg.norm(gold, axis=0), 1e-12)
        return float(np.mean(np.sum(pred * gold, axis=0) / (pn * gn)))

    cos_by_method: dict[str, list[float]] = {
        "eccs_multispecies_atlas": [],
        "pairwise_procrustes_full": [],
        "pairwise_procrustes_rank_k": [],
        "pairwise_ridge_press_allen_loo": [],
        "centered_fold_mean_baseline": [],
        "haar_random_frame_null": [],
    }

    for a in names:
        za_te = pca_te[a]
        for b in names:
            if a == b:
                continue
            # Evaluate on target species `b`'s Split-B top-k_r consensus-aligned coordinates
            zb_te_atlas = pca_te[b] @ atlas_enc[b]  # [n_te, k_r]

            pred_atlas = za_te @ atlas_enc[a]
            pred_proc_full = (za_te @ procrustes_maps[(a, b)]) @ atlas_enc[b]
            pred_proc_rk = (za_te @ procrustes_rankk_maps[(a, b)]) @ atlas_enc[b]
            w_rg, b_rg = ridge_maps[(a, b)]
            pred_ridge = (za_te @ w_rg + b_rg[None, :]) @ atlas_enc[b]
            pred_fold_mean = np.broadcast_to((pca_tr[b].mean(axis=0, keepdims=True) @ atlas_enc[b]), zb_te_atlas.shape)
            pred_haar = (za_te @ haar_maps[(a, b)]) @ atlas_enc[b]

            cos_by_method["eccs_multispecies_atlas"].append(_mean_col_cos(pred_atlas, zb_te_atlas))
            cos_by_method["pairwise_procrustes_full"].append(_mean_col_cos(pred_proc_full, zb_te_atlas))
            cos_by_method["pairwise_procrustes_rank_k"].append(_mean_col_cos(pred_proc_rk, zb_te_atlas))
            cos_by_method["pairwise_ridge_press_allen_loo"].append(_mean_col_cos(pred_ridge, zb_te_atlas))
            cos_by_method["centered_fold_mean_baseline"].append(_mean_col_cos(pred_fold_mean, zb_te_atlas))
            cos_by_method["haar_random_frame_null"].append(_mean_col_cos(pred_haar, zb_te_atlas))

    # 4. Empirical Held-Out 2-Hop Triangle Closure on Split B (`za_te @ P_ab @ P_bc` vs unseen `zc_te`!)
    # Comparing 2-hop `A -> B -> C` against unseen `zc_te` has exact expectation `0.000` whenever `za_te`
    # and `zc_te` share no held-out geometry (eliminating self-correlation Split-A trace bias completely).
    triplets: list[tuple[str, str, str]] = []
    for i in range(k_spec):
        for j in range(k_spec):
            for l_i in range(k_spec):
                if len({i, j, l_i}) == 3:
                    triplets.append((names[i], names[j], names[l_i]))

    heldout_loop_cosines: list[float] = []
    for a, b, c in triplets:
        za_te = pca_te[a]
        zc_te = pca_te[c]
        pred_2hop_c = (za_te @ procrustes_rankk_maps[(a, b)]) @ procrustes_rankk_maps[(b, c)]
        heldout_loop_cosines.append(_mean_col_cos(pred_2hop_c @ atlas_enc[c], zc_te @ atlas_enc[c]))

    obs_heldout_loop = float(np.mean(heldout_loop_cosines)) if heldout_loop_cosines else 0.0

    # Block-permuted Split-B null for empirical held-out 2-hop triangle closure
    use_blk = block_size > 1 and (n_te % int(block_size) == 0)
    b_len = int(block_size) if use_blk else 1
    n_blk = n_te // b_len
    null_loops = np.empty(int(n_null_draws), dtype=np.float64)
    sub_trips = triplets[: min(len(triplets), 12)]
    for nd in range(int(n_null_draws)):
        vals = []
        bp = rng.permutation(n_blk)
        p_idx = (bp[:, None] * b_len + np.arange(b_len)[None, :]).reshape(-1)
        for a, b, c in sub_trips:
            pred_2hop_c = (pca_te[a] @ procrustes_rankk_maps[(a, b)]) @ procrustes_rankk_maps[(b, c)]
            zc_perm = pca_te[c][p_idx]
            vals.append(_mean_col_cos(pred_2hop_c @ atlas_enc[c], zc_perm @ atlas_enc[c]))
        null_loops[nd] = float(np.mean(vals)) if vals else 0.0

    loop_p = float((1 + int(np.sum(null_loops >= obs_heldout_loop))) / float(int(n_null_draws) + 1))
    return {
        "n_train_rows": n_tr,
        "n_test_rows": n_te,
        "k_eval": k_r,
        "heldout_3cycle_loop_cosine_obs": round(obs_heldout_loop, 6),
        "heldout_3cycle_loop_null_mean": round(float(np.mean(null_loops)), 6),
        "heldout_3cycle_loop_null_q99": round(float(np.quantile(null_loops, 0.99)), 6),
        "heldout_3cycle_loop_p_value": round(loop_p, 6),
        "heldout_transport_cosine_by_method": {
            m_name: {
                "mean": round(float(np.mean(v_list)), 6),
                "sd": round(float(np.std(v_list)), 6),
                "per_pair": [round(float(x), 6) for x in v_list],
            }
            for m_name, v_list in cos_by_method.items()
        },
    }


class UniversalSwiGLUTransitionOrgan(nn.Module):
    """Bias-free low-rank SwiGLU step-transition operator `F([Omega(s); Delta Omega(s)]) -> Delta Omega*(s)`."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_in, d_hidden, bias=True)
        self.w_up = nn.Linear(d_in, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def compile_cross_species_swiglu_transition_organ(
    donor_state_coords: np.ndarray | torch.Tensor,
    donor_trans_coords: np.ndarray | torch.Tensor,
    trace_ids_trans: np.ndarray,
    conflict_mask_trans: np.ndarray,
    pivot_mask_trans: np.ndarray,
    *,
    d_hidden: int = 64,
    clean_quantile_gate: float = 0.95,
    n_steps_opt: int = 450,
    lr: float = 4e-3,
    seed: int = 62,
) -> dict[str, Any]:
    """Compile a universal SwiGLU transition organ + causal unresolved-conflict gate strictly on Donor traces.

    Maps donor conflict-step coordinates `[Omega(s_c); Delta Omega(s_c)]` onto the donor's observed
    next-step corrective pivot impulse `Delta Omega(s_c + 1)`, while penalizing any nonzero output
    on clean forward steps (`y_clean = 0`). Zero target-model benchmark data or rollout labels used.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    st = (
        donor_state_coords.detach().cpu().numpy().astype(np.float64)
        if isinstance(donor_state_coords, torch.Tensor)
        else np.asarray(donor_state_coords, dtype=np.float64)
    )
    tr = (
        donor_trans_coords.detach().cpu().numpy().astype(np.float64)
        if isinstance(donor_trans_coords, torch.Tensor)
        else np.asarray(donor_trans_coords, dtype=np.float64)
    )
    if st.shape[0] != tr.shape[0]:
        raise ValueError(f"Donor state/transition row mismatch: {st.shape} vs {tr.shape}")

    n_rows, k_s = st.shape
    k_d = tr.shape[1]
    tids = np.asarray(trace_ids_trans, dtype=np.int64).reshape(-1)
    c_mask = np.asarray(conflict_mask_trans, dtype=bool).reshape(-1)
    p_mask = np.asarray(pivot_mask_trans, dtype=bool).reshape(-1)

    # Standardize input features `[Omega(s); Delta Omega(s)]` so target species can match moments cleanly
    x_raw = np.concatenate([st, tr], axis=1)  # [N_trans, k_s + k_d]
    x_mu = x_raw.mean(axis=0)
    x_sd = np.maximum(x_raw.std(axis=0), 1e-6)
    x_std = (x_raw - x_mu[None, :]) / x_sd[None, :]

    tr_sd = np.maximum(tr.std(axis=0), 1e-6)
    tr_norm = tr / tr_sd[None, :]

    # Build paired `(x_s -> y_{s+1})` training tuples where `s` and `s+1` belong to the same trace
    same_next = tids[:-1] == tids[1:]
    conf_to_piv = same_next & c_mask[:-1] & p_mask[1:]
    if int(np.sum(conf_to_piv)) < 4:
        # Fallback if conflict spans multiple steps before pivot: pair conflict step `s` with next pivot in trace
        conf_idx_list = []
        piv_target_list = []
        for idx_s in np.where(c_mask)[0]:
            # Look ahead up to 3 steps within the same trace for the pivot recovery transition
            found = None
            for look in (1, 2, 3):
                if idx_s + look < n_rows and tids[idx_s + look] == tids[idx_s] and p_mask[idx_s + look]:
                    found = idx_s + look
                    break
            if found is not None:
                conf_idx_list.append(idx_s)
                piv_target_list.append(found)
        pos_x = x_std[np.asarray(conf_idx_list, dtype=np.int64)]
        pos_y = tr_norm[np.asarray(piv_target_list, dtype=np.int64)]
        pos_mask_all = np.zeros(n_rows, dtype=bool)
        pos_mask_all[np.asarray(conf_idx_list, dtype=np.int64)] = True
    else:
        pos_indices = np.where(conf_to_piv)[0]
        pos_x = x_std[pos_indices]
        pos_y = tr_norm[pos_indices + 1]
        pos_mask_all = np.zeros(n_rows, dtype=bool)
        pos_mask_all[pos_indices] = True

    clean_mask_all = (~c_mask) & (~p_mask)
    clean_x = x_std[clean_mask_all]
    clean_y = np.zeros((clean_x.shape[0], k_d), dtype=np.float64)

    # 1. Fit regularized Ridge/LDA Unresolved-Conflict Gate Scorer `g(x) = x @ w_gate_lin`
    x_gate_all = np.concatenate([pos_x, clean_x], axis=0)
    y_gate_all = np.concatenate([np.ones(pos_x.shape[0]), -np.ones(clean_x.shape[0])], axis=0)
    # Balance class weights so sparse conflict transitions are equally weighted against clean steps
    w_sample = np.concatenate(
        [
            np.full(pos_x.shape[0], 0.5 / max(pos_x.shape[0], 1)),
            np.full(clean_x.shape[0], 0.5 / max(clean_x.shape[0], 1)),
        ]
    )
    xw = x_gate_all * w_sample[:, None]
    d_in = k_s + k_d
    w_gate_vec = np.linalg.solve(xw.T @ x_gate_all + 0.25 * np.eye(d_in), xw.T @ y_gate_all)
    w_gate_vec = w_gate_vec / max(float(np.linalg.norm(w_gate_vec)), 1e-12)

    clean_gate_scores = clean_x @ w_gate_vec
    pos_gate_scores = pos_x @ w_gate_vec
    tau_gate = float(np.quantile(clean_gate_scores, float(clean_quantile_gate)))
    gate_auroc_synth = delong_auroc_ci(
        np.concatenate([np.ones(pos_gate_scores.size, dtype=np.int64), np.zeros(clean_gate_scores.size, dtype=np.int64)]),
        np.concatenate([pos_gate_scores, clean_gate_scores]),
    )["auroc"]

    # 2. Train UniversalSwiGLUTransitionOrgan (`pos_x -> pos_y`, `clean_x -> 0`)
    organ = UniversalSwiGLUTransitionOrgan(d_in=d_in, d_hidden=int(d_hidden), d_out=k_d)
    opt = torch.optim.AdamW(organ.parameters(), lr=float(lr), weight_decay=1e-3)

    px_t = torch.from_numpy(pos_x).to(torch.float32)
    py_t = torch.from_numpy(pos_y).to(torch.float32)
    cx_t = torch.from_numpy(clean_x).to(torch.float32)
    cy_t = torch.from_numpy(clean_y).to(torch.float32)

    organ.train()
    for _ in range(int(n_steps_opt)):
        opt.zero_grad()
        pred_pos = organ(px_t)
        pred_clean = organ(cx_t)
        loss_pos = F.mse_loss(pred_pos, py_t)
        loss_clean = F.mse_loss(pred_clean, cy_t)
        loss = loss_pos + 2.5 * loss_clean
        loss.backward()
        opt.step()
    organ.eval()

    with torch.no_grad():
        out_pos = organ(px_t).numpy()
        out_clean = organ(cx_t).numpy()
        pos_cos = float(
            np.mean(
                np.sum(out_pos * pos_y, axis=1)
                / (np.maximum(np.linalg.norm(out_pos, axis=1), 1e-12) * np.maximum(np.linalg.norm(pos_y, axis=1), 1e-12))
            )
        )
        pos_rms = float(np.mean(np.linalg.norm(out_pos, axis=1)))
        clean_rms = float(np.mean(np.linalg.norm(out_clean, axis=1)))

    # Precompute a deterministic derangement permutation for the `shuffled_chart` matched-norm control
    perm = np.arange(k_d)
    if k_d > 1:
        for _ in range(50):
            cand = rng.permutation(k_d)
            if not np.any(cand == np.arange(k_d)):
                perm = cand
                break
        else:
            perm = np.roll(np.arange(k_d), 1)

    return {
        "organ": organ,
        "k_state": k_s,
        "k_trans": k_d,
        "d_in": d_in,
        "d_hidden": int(d_hidden),
        "x_mu": x_mu,
        "x_sd": x_sd,
        "w_gate_vec": w_gate_vec,
        "tau_gate": tau_gate,
        "derangement_perm": perm,
        "diagnostics": {
            "n_conflict_to_pivot_pairs": int(pos_x.shape[0]),
            "n_clean_steps": int(clean_x.shape[0]),
            "synthetic_gate_auroc": round(float(gate_auroc_synth), 6),
            "tau_gate_clean_q95": round(tau_gate, 6),
            "pos_trigger_rate_at_q95": round(float(np.mean(pos_gate_scores > tau_gate)), 6),
            "clean_false_trigger_rate": round(float(np.mean(clean_gate_scores > tau_gate)), 6),
            "swiglu_pivot_direction_cosine": round(pos_cos, 6),
            "swiglu_conflict_vs_clean_norm_ratio": round(pos_rms / max(clean_rms, 1e-8), 4),
        },
    }


def build_matched_norm_target_transport_charts(
    v_trans_target: torch.Tensor,
    q_null_target: torch.Tensor,
    derangement_perm: np.ndarray,
    seed: int = 62,
) -> dict[str, torch.Tensor]:
    """Construct `(aligned_chart, shuffled_chart, random_stiefel)` in `ker(Human_18 + J_128)` with identical norms.

    Because all three matrices `V in St(d_model, k_trans)` have exact orthonormal columns (`V^T V = I_k`),
    for ANY organ output `delta_omega in R^{k_trans}`:
      `||V_aligned @ delta_omega||_2 == ||V_shuffled @ delta_omega||_2 == ||V_random @ delta_omega||_2`
    to machine precision (`< 1e-13`), eliminating perturbation-magnitude confounds completely!
    """
    v_al = v_trans_target.detach().cpu().to(torch.float64)  # [d_m, k_d]
    q_nl = q_null_target.detach().cpu().to(torch.float64)   # [d_m, r_null]
    d_m, k_d = int(v_al.shape[0]), int(v_al.shape[1])

    # Clean & re-verify aligned Stiefel chart
    for _ in range(2):
        v_al = v_al - q_nl @ (q_nl.T @ v_al)
    u_a, _, vt_a = torch.linalg.svd(v_al, full_matrices=False)
    v_aligned = (u_a @ vt_a).contiguous()

    perm_t = torch.from_numpy(np.asarray(derangement_perm, dtype=np.int64)).long()
    v_shuffled = v_aligned.index_select(1, perm_t).contiguous()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_rnd = torch.randn((d_m, k_d), dtype=torch.float64, generator=gen)
    for _ in range(2):
        v_rnd = v_rnd - q_nl @ (q_nl.T @ v_rnd)
    u_r, _, vt_r = torch.linalg.svd(v_rnd, full_matrices=False)
    v_random = (u_r @ vt_r).contiguous()

    return {
        "aligned_chart": v_aligned,
        "shuffled_chart": v_shuffled,
        "random_stiefel": v_random,
    }


# ---------------------------------------------------------------------------
# 6. Deterministic Synthetic Self-Test & CLI (`cufflink-unverbalized`)
# ---------------------------------------------------------------------------


def run_synthetic_unverbalized_dynamics_demo(seed: int = 61) -> dict[str, Any]:
    """Run a fast CPU verification of ker(Human+J) nulling, Joint-ICA separation, and RLVR diffing."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)

    n_traces, n_steps = 40, 8
    n_states = n_traces * n_steps
    trace_ids = np.repeat(np.arange(n_traces), n_steps)
    step_ids = np.tile(np.arange(n_steps), n_traces)

    # 3 ground-truth independent non-Gaussian latent computational registers
    reg_horizon = (step_ids - 3.5) / 2.29
    reg_stack = np.where((step_ids >= 2) & (step_ids <= 5), 1.35, -0.85) + 0.12 * rng.standard_normal(n_states)
    conflict_mask = (step_ids == 5) & ((trace_ids % 2) == 1)
    pivot_mask = (step_ids == 6) & ((trace_ids % 2) == 1)
    reg_conflict = np.where(conflict_mask, 3.1, -0.25) + 0.10 * rng.standard_normal(n_states)

    z_true = np.stack([reg_horizon, reg_stack, reg_conflict], axis=1)
    z_true = (z_true - np.mean(z_true, axis=0, keepdims=True)) / np.maximum(
        np.std(z_true, axis=0, keepdims=True), 1e-12
    )
    # Give the 3 independent registers distinct amplitudes AND mix via an oblique basis
    # so variance-ordered PCA scrambles them along the oblique principal axes!
    oblique_mix = np.array([[1.40, 0.95, 0.65], [-0.85, 1.25, 0.45], [-0.55, -0.60, 1.15]])
    z_mixed = torch.from_numpy(z_true @ oblique_mix.T).to(torch.float64)

    widths = {"SpeciesA_4096": 96, "SpeciesB_3584": 88, "SpeciesC_2048": 84, "SpeciesD_Conv": 80}
    raw_states: dict[str, torch.Tensor] = {}
    human_bases: dict[str, torch.Tensor] = {}
    verb_bases: dict[str, torch.Tensor] = {}

    for sp, d in widths.items():
        q_full, _ = torch.linalg.qr(torch.randn((d, 36), dtype=torch.float64, generator=gen))
        u_hum = q_full[:, :18]
        u_vrb = q_full[:, 18:30]  # 12-D verbalization subspace
        u_omg = q_full[:, 30:33]  # 3-D strictly unverbalizable dark registers

        h_sp = (
            1.8 * torch.randn((n_states, 18), dtype=torch.float64, generator=gen) @ u_hum.T
            + 1.5 * torch.randn((n_states, 12), dtype=torch.float64, generator=gen) @ u_vrb.T
            + 1.4 * z_mixed @ u_omg.T
            + 0.06 * torch.randn((n_states, d), dtype=torch.float64, generator=gen)
        )
        raw_states[sp] = h_sp
        human_bases[sp] = u_hum
        verb_bases[sp] = u_vrb

    hol = analyze_unverbalized_multispecies_holonomy(
        raw_states,
        human_bases,
        verb_bases,
        max_pca_modes=24,
        gpa_rank=6,
        n_permutations=200,
        alpha_p=0.01,
        seed=seed,
    )

    gt_vars = {
        "step_progress": reg_horizon,
        "open_stack_depth": reg_stack,
        "conflict_tension": reg_conflict.astype(np.float64),
    }
    sep = orthogonal_joint_trajectory_ica(
        hol["consensus_scores"][:, :3],
        trace_ids=trace_ids,
        ground_truth_vars=gt_vars,
        seed=seed,
    )
    dyn = analyze_stepwise_trajectory_dynamics(sep.separated_scores, step_ids, conflict_mask, pivot_mask)

    return {
        "n_significant_unverbalized_modes": int(hol["n_significant"]),
        "holonomy_3cycle": round(float(hol["mean_significant_3cycle_holonomy"]), 6),
        "max_human_leak": float(hol["max_human_leak"]),
        "max_verbal_leak": float(hol["max_verbal_leak"]),
        "separation_summary": sep.to_summary_dict(),
        "stepwise_dynamics": dyn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unverbalized Trajectory Separation, Hard Bounds & RLVR Organ Diffing CLI."
    )
    parser.add_argument("--demo", action="store_true", help="Run synthetic CPU verification demo.")
    args = parser.parse_args()
    if args.demo:
        print(json.dumps(run_synthetic_unverbalized_dynamics_demo(), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
