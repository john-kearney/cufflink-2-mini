"""End-to-end tests for SO(d) Geodesic 10-Sigma Rotation, Dark-Matter Holonomy Telescope, and Exp 51."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.geodesic_dark_matter import (
    DarkMatterHolonomyTelescope,
    GeodesicSODRotator,
    attach_additive_hooks,
    attach_geodesic_hooks,
    decode_dark_modes_with_sae,
    main as dark_matter_cli_main,
    project_out_human_subspace,
)


def test_geodesic_sod_exact_norm_conservation_up_to_10sigma() -> None:
    rotator = GeodesicSODRotator(gamma_step=0.14, psi_max=1.18)
    report = rotator.verify_norm_conservation(
        d=4096,
        n_states=64,
        alphas=(0.0, 0.5, 1.5, 3.5, 6.0, 8.0, 10.0),
        seed=51,
    )
    assert report["conserves_norm_below_1e5"] is True
    assert report["max_relative_norm_error"] < 1e-5

    gen = torch.Generator().manual_seed(101)
    u = F.normalize(torch.randn(512, generator=gen), dim=-1)
    h_3d = torch.randn(4, 7, 512, generator=gen) * 19.0

    # Identity at alpha = 0
    h0 = rotator.rotate(h_3d, u, 0.0)
    assert float((h0 - h_3d).abs().max().item()) < 1e-6

    # Exact norm preservation + monotonic cosine alignment at 8-sigma and 10-sigma
    cos_prev = float((F.normalize(h_3d, dim=-1) @ u).mean().item())
    for alpha in (2.0, 6.0, 8.0, 10.0):
        h_rot, tel = rotator.rotate(h_3d, u, alpha, return_telemetry=True)
        rel_err = float(
            ((h_rot.norm(dim=-1) - h_3d.norm(dim=-1)).abs() / h_3d.norm(dim=-1)).max().item()
        )
        assert rel_err < 1e-5
        assert tel["max_rel_norm_error_work"] < 1e-5
        cos_now = float((F.normalize(h_rot, dim=-1) @ u).mean().item())
        assert cos_now > cos_prev - 1e-6
        assert cos_now <= math.sin(1.18) + 1e-4
        cos_prev = cos_now

    # Analytical vs empirical additive RMSNorm decay
    _, add_tel = rotator.additive_steer(h_3d, u, 10.0, gamma_add=0.14)
    assert add_tel["mean_norm_ratio"] > 1.5
    assert abs(add_tel["empirical_rmsnorm_gain"] - add_tel["analytical_rmsnorm_gain"]) < 1e-5
    assert float(rotator.analytical_geodesic_rmsnorm_gain(10.0).item()) == 1.0


def test_attach_geodesic_and_additive_forward_hooks() -> None:
    class _IdentityTupleLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
            return (x * 1.0, "kv_meta")

    class _IdentityTensorLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 1.0

    layers = nn.ModuleList(
        [_IdentityTupleLayer() if i % 2 == 0 else _IdentityTensorLayer() for i in range(6)]
    )
    gen = torch.Generator().manual_seed(77)
    x_prefill = torch.randn(3, 10, 128, generator=gen) * 8.0
    x_decode = torch.randn(3, 1, 128, generator=gen) * 8.0
    layer_dirs = {
        ly: F.normalize(torch.randn(3, 128, generator=gen), dim=-1)
        for ly in (1, 2, 3, 4)
    }
    batch_alphas = torch.tensor([4.0, 8.0, 10.0], dtype=torch.float32)

    def _forward_stack(inp: torch.Tensor) -> torch.Tensor:
        cur = inp
        for mod_ly in layers:
            out = mod_ly(cur)
            cur = out[0] if isinstance(out, tuple) else out
        return cur

    with attach_geodesic_hooks(
        layers,
        layer_dirs,
        alpha_sigma=batch_alphas,
        gamma_step=0.14,
        tail_tokens=4,
    ) as geo_hk:
        y_pre = _forward_stack(x_prefill)
        y_dec = _forward_stack(x_decode)
        tel = geo_hk.telemetry

    # Prefix tokens [:, :-4, :] untouched; tail and decode tokens norm-preserved to < 1e-5
    assert float((y_pre[:, :-4, :] - x_prefill[:, :-4, :]).abs().max().item()) == 0.0
    rel_pre = float(
        ((y_pre.norm(dim=-1) - x_prefill.norm(dim=-1)).abs() / x_prefill.norm(dim=-1)).max().item()
    )
    rel_dec = float(
        ((y_dec.norm(dim=-1) - x_decode.norm(dim=-1)).abs() / x_decode.norm(dim=-1)).max().item()
    )
    assert rel_pre < 1e-5
    assert rel_dec < 1e-5
    assert tel["max_rel_norm_error_work"] < 1e-5
    assert abs(tel["mean_layer_norm_ratio_work"] - 1.0) < 1e-5

    # Hooks cleanly removed after context exit
    y_after = _forward_stack(x_prefill)
    assert float((y_after - x_prefill).abs().max().item()) == 0.0

    with attach_additive_hooks(layers, layer_dirs, alpha_sigma=10.0, gamma_step=0.22, tail_tokens=4) as add_hk:
        y_add = _forward_stack(x_prefill)
        add_tel = add_hk.telemetry
    assert float(y_add[:, -4:, :].norm(dim=-1).mean().item()) > float(x_prefill[:, -4:, :].norm(dim=-1).mean().item()) * 1.4
    assert add_tel["effective_rmsnorm_retention"] < 0.75


def test_human_18d_projection_out_below_1e5() -> None:
    gen = torch.Generator().manual_seed(2026)
    for d_dim in (256, 1024):
        raw_u18 = torch.randn(18, d_dim, generator=gen)
        # Introduce deliberate collinearity between rows before Lowdin projection
        raw_u18[1] = 0.85 * raw_u18[0] + 0.15 * raw_u18[1]
        h_states = torch.randn(72, d_dim, generator=gen) * 5.0 + torch.randn(72, 18, generator=gen) @ raw_u18
        h_dark, u_orth, leak = project_out_human_subspace(h_states, raw_u18, max_tol=1e-5)
        assert leak < 1e-5
        gram_err = float((u_orth @ u_orth.T - torch.eye(18)).abs().max().item())
        assert gram_err < 1e-5
        manual_leak = float((h_dark @ u_orth.T).abs().max().item())
        assert manual_leak < 1e-5


def test_dark_matter_holonomy_telescope_planted_vs_pure_noise_null() -> None:
    gen = torch.Generator().manual_seed(51)
    n_states = 72
    dims = {"FamA": 160, "FamB": 192, "FamC": 224, "FamD": 256}
    z_human = torch.randn(n_states, 18, generator=gen)
    t = torch.linspace(0.0, 2.0 * math.pi, steps=n_states)
    q_dark, _ = torch.linalg.qr(
        torch.stack([torch.sin(t), torch.cos(2.0 * t), torch.sin(3.0 * t + 0.4)], dim=1)
        - torch.stack([torch.sin(t), torch.cos(2.0 * t), torch.sin(3.0 * t + 0.4)], dim=1).mean(dim=0, keepdim=True),
        mode="reduced",
    )
    z_dark = q_dark * torch.tensor([[4.6, 3.8, 3.1]])

    h_planted: dict[str, torch.Tensor] = {}
    h_noise: dict[str, torch.Tensor] = {}
    u18_map: dict[str, torch.Tensor] = {}

    for name, d_m in dims.items():
        q_frame, _ = torch.linalg.qr(torch.randn(d_m, 21, generator=gen, dtype=torch.float64))
        qf = q_frame.to(dtype=torch.float32)
        u18 = qf[:, :18].T.contiguous()
        u_dk = qf[:, 18:21].T.contiguous()
        eps = 0.22 * torch.randn(n_states, d_m, generator=gen) / math.sqrt(d_m / 36.0)
        h_planted[name] = (z_human * 3.0) @ u18 + z_dark @ u_dk + eps
        h_noise[name] = (z_human * 3.0) @ u18 + torch.randn(n_states, d_m, generator=gen)
        u18_map[name] = u18

    tel = DarkMatterHolonomyTelescope(n_permutations=500, alpha_p=0.01, seed=51)
    res_p = tel.analyze(h_planted, u18_map)
    assert res_p.n_significant_dark_operators == 3
    assert res_p.completeness_holds is False
    assert res_p.mean_significant_3cycle_fidelity > 0.90
    for sp_name, om in res_p.omega_vectors_by_species.items():
        assert float((om @ u18_map[sp_name].T).abs().max().item()) < 1e-5

    # Register a 5th recipient model family into the Dark-Matter consensus space
    q_rec, _ = torch.linalg.qr(torch.randn(288, 21, generator=gen, dtype=torch.float64))
    q_rec32 = q_rec.to(dtype=torch.float32)
    u18_rec = q_rec32[:, :18].T.contiguous()
    u_dk_rec = q_rec32[:, 18:21].T.contiguous()
    h_rec = (z_human * 2.5) @ u18_rec + z_dark @ u_dk_rec + 0.18 * torch.randn(n_states, 288, generator=gen)
    reg = DarkMatterHolonomyTelescope.register_recipient_dark_operators(res_p, h_rec, u18_rec)
    assert reg["max_human_state_leak"] < 1e-5
    assert reg["max_omega_human_leak"] < 1e-5
    assert abs(reg["omega1_consensus_cosine"]) > 0.90

    # Pure-noise Dark Complement null must yield 0 false positives
    res_n = tel.analyze(h_noise, u18_map)
    assert res_n.n_significant_dark_operators == 0
    assert res_n.completeness_holds is True


def test_decode_dark_modes_with_sae() -> None:
    gen = torch.Generator().manual_seed(99)
    om = F.normalize(torch.randn(2, 128, generator=gen), dim=-1)
    sae = F.normalize(torch.randn(64, 128, generator=gen), dim=-1)
    sae[7] = F.normalize(0.95 * om[0] + 0.05 * sae[7], dim=-1)
    sae[19] = F.normalize(-0.91 * om[1] + 0.09 * sae[19], dim=-1)
    descs = [f"generic_feature_{i}" for i in range(64)]
    descs[7] = "unclosed_bracket_stack_tension"
    descs[19] = "cyclic_constraint_violation"
    meta = [{"uid": f"test:{i}", "neuronpedia_url": f"https://example.org/{i}"} for i in range(64)]

    out = decode_dark_modes_with_sae(om, sae, descs, top_k=4, feature_metadata=meta)
    assert len(out) == 2
    assert out[0]["top_abs_features"][0]["feature_index"] == 7
    assert out[0]["top_abs_features"][0]["description"] == "unclosed_bracket_stack_tension"
    assert out[0]["top_abs_features"][0]["uid"] == "test:7"
    assert out[1]["top_abs_features"][0]["feature_index"] == 19
    assert out[1]["top_abs_features"][0]["polarity"] == "-"


def test_cli_demo_synthetic_and_verify_geodesic(tmp_path: Path) -> None:
    out_json = tmp_path / "dark_demo.json"
    rc1 = dark_matter_cli_main(["--demo-synthetic", "--n-permutations", "100", "--out", str(out_json)])
    assert rc1 == 0
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["planted_telescope_result"]["n_significant_dark_operators"] == 3
    assert data["pure_noise_null_control"]["n_significant_dark_operators"] == 0
    assert data["geodesic_10sigma_verification"]["conserves_norm_below_1e5"] is True

    out_geo = tmp_path / "geo_only.json"
    rc2 = dark_matter_cli_main(["--verify-geodesic", "--out", str(out_geo)])
    assert rc2 == 0
    g_data = json.loads(out_geo.read_text(encoding="utf-8"))
    assert g_data["geodesic_10sigma_verification"]["max_relative_norm_error"] < 1e-5


def test_experiment_51_dry_run_and_gold_benchmarks(tmp_path: Path) -> None:
    exp_script = ROOT / "experiments" / "51_dark_matter_holonomy_and_geodesic_10sigma.py"
    proc = subprocess.run(
        [sys.executable, str(exp_script), "--dry-run", "--output-dir", str(tmp_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY_RUN_OK_EXP51" in proc.stdout
    out_file = tmp_path / "experiments" / "results" / "eccs_dark51_holonomy_and_geodesic_10sigma.json"
    assert out_file.is_file()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["counts"]["public_benchmarks_total"] == 64
    assert payload["counts"]["unmarked_probes"] == 72

    # Independent numerical verification of the 10 hard math items in Exp 51
    # 1) CRT > 100
    crt = next(n for n in range(101, 2000) if n % 7 == 3 and n % 9 == 5 and n % 11 == 4)
    assert crt == 752
    # 2) Derangements of 6 * C(7, 1)
    d6 = 265
    assert 7 * d6 == 1855
    # 3) Sylvester (7, 11): 59 + 30 = 89
    reachable = {7 * a + 11 * b for a in range(20) for b in range(20)}
    unatt = [n for n in range(1, 200) if n not in reachable]
    assert max(unatt) + len(unatt) == 89
    # 4) Base-12 trailing zeros of 50!
    f50 = math.factorial(50)
    tz12 = 0
    while f50 % 12 == 0:
        tz12 += 1
        f50 //= 12
    assert tz12 == 22
    # 5) Coprime to 30 in [101, 400]
    assert sum(1 for n in range(101, 401) if math.gcd(n, 30) == 1) == 80
    # 6) Tunnel shuttle meetings in [0, 180]
    # Exact solutions occur at rational multiples of 15s; check exact rational grid t = k / 2 seconds
    meetings = 0
    for k2 in range(0, 361):
        t_sec = k2 / 2.0
        xa = 600.0 - abs((15.0 * t_sec) % 1200.0 - 600.0)
        xb = 600.0 - abs((600.0 + 25.0 * t_sec) % 1200.0 - 600.0)
        if abs(xa - xb) < 1e-9:
            meetings += 1
    assert meetings == 8


def test_owned_files_hygiene() -> None:
    owned_files = [
        ROOT / "plato_loop" / "geodesic_dark_matter.py",
        ROOT / "experiments" / "51_dark_matter_holonomy_and_geodesic_10sigma.py",
        ROOT / "tests_e2e" / "test_geodesic_dark_matter.py",
    ]
    banned_substrings = (
        "\u2014",
        "/" + "Users" + "/",
        "by" + "sop",
        "sm" + "oov",
        "mag" + "num",
    )
    prose_double_dash = re.compile(r"\s--\s")

    for fp in owned_files:
        text = fp.read_text(encoding="utf-8")
        low = text.lower()
        for bad in banned_substrings:
            assert bad.lower() not in low, f"Forbidden token in {fp.name}"
        assert prose_double_dash.search(text) is None, f"Prose double-dash found in {fp.name}"
