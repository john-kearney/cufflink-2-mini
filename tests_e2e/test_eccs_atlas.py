"""Unit tests for UniversalECCSAtlas (`plato_loop/eccs_atlas.py`).

Tests:
  1. Exact synthetic multi-species Generalized Procrustes recovery across heterogeneous
     hidden dimensions `d = [64, 96, 128, 160]` (`M = 4` species, Stiefel semi-orthogonality
     `U_m^T U_m = I_r`, canonical orthogonal consensus columns, and cross-species transport).
  2. Closed-loop 3-cycle and 4-cycle holonomy (`> 0.99` trace fidelity on low-noise synthetic
     fiber bundles and `1.0000` on global atlas sections vs `~ 0` on random semi-orthogonal maps).
  3. Closed-form `register_new_species` (full anchor set and few-shot anchor subset) for an
     unseen 5th model width (`d = 192`), plus `encode_coordinates` / `decode_coordinates`
     round-trip identity and disk save/load round-trip.
"""

from __future__ import annotations

from pathlib import Path
import sys

if "__file__" in globals():
    _ROOT = str(Path(__file__).resolve().parents[1])
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F

from plato_loop import UniversalECCSAtlas
from plato_loop.keys import fit_procrustes_key


def _make_synthetic_bundle(
    dims: dict[str, int],
    n_train: int = 80,
    n_test: int = 32,
    rank: int = 8,
    noise_std: float = 0.02,
    seed: int = 1234,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Construct a synthetic ground-truth flat vector bundle across heterogeneous widths."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_tot = n_train + n_test

    # Anisotropic canonical singular spectrum so canonical axes have distinct strengths
    scales = torch.linspace(2.4, 0.8, steps=rank)
    z_latent = F.normalize(torch.randn(n_tot, rank, generator=g) * scales.unsqueeze(0), dim=-1)

    true_bases: dict[str, torch.Tensor] = {}
    train_mats: dict[str, torch.Tensor] = {}
    test_mats: dict[str, torch.Tensor] = {}

    for name, d_m in dims.items():
        q_full, _ = torch.linalg.qr(torch.randn(d_m, rank, generator=g), mode="reduced")
        true_bases[name] = q_full  # [d_m, rank]
        clean = z_latent @ q_full.T  # [n_tot, d_m]
        noisy = clean + noise_std * torch.randn(n_tot, d_m, generator=g) / (d_m ** 0.5)
        train_mats[name] = noisy[:n_train]
        test_mats[name] = noisy[n_train:]

    return z_latent, true_bases, train_mats, test_mats


def test_heterogeneous_gpa_recovery_and_encode_decode(tmp_path: Path) -> None:
    dims = {"sp_64": 64, "sp_96": 96, "sp_128": 128, "sp_160": 160}
    rank = 8
    _, _, train_mats, test_mats = _make_synthetic_bundle(
        dims=dims, n_train=80, n_test=32, rank=rank, noise_std=0.01, seed=7
    )

    atlas = UniversalECCSAtlas.fit_generalized_procrustes_atlas(
        train_mats, rank=rank, n_iters=15
    )
    assert atlas.rank == rank
    assert atlas.consensus_space.shape == (80, rank)
    assert set(atlas.species_names) == set(dims.keys())

    # 1. Verify Stiefel semi-orthogonality U_m^T U_m = I_r across all heterogeneous widths
    ident = torch.eye(rank)
    for name, d_m in dims.items():
        u_m = atlas.charts[name]
        assert u_m.shape == (d_m, rank)
        assert torch.allclose(u_m.T @ u_m, ident, atol=1e-5)

    # 2. Verify consensus columns are orthogonal and ordered by non-increasing singular value
    gram_g = atlas.consensus_space.T @ atlas.consensus_space
    off_diag = gram_g - torch.diag(torch.diag(gram_g))
    assert float(off_diag.abs().max().item()) < 1e-4
    diffs_sv = atlas.singular_values[:-1] - atlas.singular_values[1:]
    assert bool((diffs_sv >= -1e-6).all().item())
    assert abs(float(atlas.variance_explained.sum().item()) - 1.0) < 1e-5

    # 3. Verify encode/decode exact round-trip on canonical coordinates and parallel transport
    g_gen = torch.Generator(device="cpu").manual_seed(99)
    coords_in = torch.randn(16, rank, generator=g_gen)
    for name in dims:
        decoded = atlas.decode_coordinates(coords_in, species=name)
        assert decoded.shape == (16, dims[name])
        re_encoded = atlas.encode_coordinates(decoded, species=name)
        assert torch.allclose(re_encoded, coords_in, atol=1e-5)

    # Held-out parallel transport from d=64 -> d=160 and d=96 -> d=128
    for src, dst in [("sp_64", "sp_160"), ("sp_96", "sp_128"), ("sp_160", "sp_64")]:
        v_pred = atlas.parallel_transport(test_mats[src], src=src, dst=dst)
        cos_ho = float(
            (F.normalize(v_pred, dim=-1) * F.normalize(test_mats[dst], dim=-1)).sum(-1).mean().item()
        )
        assert cos_ho > 0.995, f"Expected >0.995 held-out transport cos {src}->{dst}, got {cos_ho}"

    # Verify parallel_transport matches decode(encode(v))
    v_direct = atlas.parallel_transport(test_mats["sp_64"], src="sp_64", dst="sp_128")
    v_via_coords = atlas.decode_coordinates(
        atlas.encode_coordinates(test_mats["sp_64"], species="sp_64"), species="sp_128"
    )
    assert torch.allclose(v_direct, v_via_coords, atol=1e-5)

    # Save / load round-trip
    save_file = tmp_path / "eccs_atlas.pt"
    atlas.save(save_file)
    loaded = UniversalECCSAtlas.load(save_file)
    assert loaded.rank == atlas.rank
    assert torch.allclose(loaded.consensus_space, atlas.consensus_space, atol=1e-6)


def test_cycle_holonomy_flat_bundle_vs_random_maps() -> None:
    dims = {"sp_64": 64, "sp_96": 96, "sp_128": 128, "sp_160": 160}
    rank = 8
    _, _, train_mats, _ = _make_synthetic_bundle(
        dims=dims, n_train=96, n_test=24, rank=rank, noise_std=0.03, seed=42
    )
    atlas = UniversalECCSAtlas.fit_generalized_procrustes_atlas(train_mats, rank=rank, n_iters=15)

    # A. Global atlas section has exact zero holonomy defect (1.0 trace fidelity)
    hol_global_3 = atlas.compute_cycle_holonomy(["sp_64", "sp_96", "sp_128", "sp_64"])
    hol_global_4 = atlas.compute_cycle_holonomy(["sp_64", "sp_96", "sp_128", "sp_160"])
    assert abs(hol_global_3["trace_fidelity"] - 1.0) < 1e-5
    assert hol_global_3["frobenius_holonomy_error"] < 1e-5
    assert abs(hol_global_4["trace_fidelity"] - 1.0) < 1e-5
    assert hol_global_4["frobenius_holonomy_error"] < 1e-5

    # B. Independently fitted pairwise Procrustes maps on low-noise flat bundle -> holonomy > 0.99
    pair_maps: dict[tuple[str, str], torch.Tensor] = {}
    rand_maps: dict[tuple[str, str], torch.Tensor] = {}
    names = list(dims.keys())
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            pk = fit_procrustes_key(train_mats[a], train_mats[b], rank=rank)
            pair_maps[(a, b)] = pk.W
            rand_maps[(a, b)] = pk.make_random_control(seed=100 + 17 * i + j).W

    hol_pair_3 = atlas.compute_cycle_holonomy(["sp_64", "sp_96", "sp_128"], pair_maps=pair_maps)
    hol_pair_4 = atlas.compute_cycle_holonomy(
        ["sp_64", "sp_96", "sp_128", "sp_160", "sp_64"], pair_maps=pair_maps
    )
    assert hol_pair_3["trace_fidelity"] > 0.99
    assert hol_pair_4["trace_fidelity"] > 0.99
    assert hol_pair_3["frobenius_holonomy_error"] < 0.08
    assert hol_pair_4["frobenius_holonomy_error"] < 0.08

    # C. Random matched semi-orthogonal maps -> trace fidelity ~ 0
    hol_rand_3 = atlas.compute_cycle_holonomy(["sp_64", "sp_96", "sp_128"], pair_maps=rand_maps)
    hol_rand_4 = atlas.compute_cycle_holonomy(
        ["sp_64", "sp_96", "sp_128", "sp_160"], pair_maps=rand_maps
    )
    assert abs(hol_rand_3["trace_fidelity"]) < 0.08
    assert abs(hol_rand_4["trace_fidelity"]) < 0.08
    assert hol_rand_3["frobenius_holonomy_error"] > 0.60


def test_register_new_species_full_and_few_shot() -> None:
    all_dims = {"sp_64": 64, "sp_96": 96, "sp_128": 128, "sp_160": 160, "sp_new_192": 192}
    rank = 8
    _, _, train_mats, test_mats = _make_synthetic_bundle(
        dims=all_dims, n_train=80, n_test=32, rank=rank, noise_std=0.02, seed=2026
    )

    base_4 = {k: v for k, v in train_mats.items() if k != "sp_new_192"}
    atlas = UniversalECCSAtlas.fit_generalized_procrustes_atlas(base_4, rank=rank, n_iters=15)

    # Full 80-anchor registration of unseen 5th species (`d = 192`)
    u_new = atlas.register_new_species("sp_new_192", train_mats["sp_new_192"])
    assert u_new.shape == (192, rank)
    assert torch.allclose(u_new.T @ u_new, torch.eye(rank), atol=1e-5)

    pred_full = atlas.parallel_transport(test_mats["sp_64"], src="sp_64", dst="sp_new_192")
    cos_full = float(
        (F.normalize(pred_full, dim=-1) * F.normalize(test_mats["sp_new_192"], dim=-1))
        .sum(-1)
        .mean()
        .item()
    )
    assert cos_full > 0.99

    # Few-shot 16-anchor subset registration of unseen species
    anc_idx = list(range(0, 64, 4))  # 16 anchors
    assert len(anc_idx) == 16
    atlas.register_new_species(
        "sp_new_192_fewshot16",
        train_mats["sp_new_192"][anc_idx],
        anchor_indices=anc_idx,
    )
    pred_fs = atlas.parallel_transport(test_mats["sp_128"], src="sp_128", dst="sp_new_192_fewshot16")
    cos_fs = float(
        (F.normalize(pred_fs, dim=-1) * F.normalize(test_mats["sp_new_192"], dim=-1))
        .sum(-1)
        .mean()
        .item()
    )
    assert cos_fs > 0.98
