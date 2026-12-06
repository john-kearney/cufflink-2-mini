"""Unit, mathematical invariant, synthetic 32-layer wrapper, CLI `--dry-run`, and hygiene tests for Cufflink-3."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.cufflink3_arch import (
    CUFFLINK3_GAIN_BASIS_NAMES_6,
    CUFFLINK3_SENSOR_NAMES_5,
    CUFFLINK3_TRAJECTORY_STAGES_4,
    Cufflink3Controller,
    Cufflink3Wrapper,
    DEFAULT_MICROLOOP_GAMMA,
    DEFAULT_MICROLOOP_TAU,
    DEFAULT_RMSNORM_DELTA_CAP,
    ExternalScoutBridge,
    FastWeightSynthesizer,
    ProprioceptiveScoutHead,
    ScoutReading,
    SelectiveExecutiveMicroLoop,
    build_trajectory_plane_2d,
    max_row_orthonormality_error,
    record_chronological_trajectory_4stage,
    resolve_executive_layers_6,
    resolve_microloop_slice_6,
    resolve_scout_layer,
    symmetric_lowdin_orthonormalize,
)


class _SyntheticSwiGLUMlp(nn.Module):
    def __init__(self, d_model: int, d_ff: int, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.randn((d_ff, d_model), generator=gen) * (d_model ** -0.5))
            self.up_proj.weight.copy_(torch.randn((d_ff, d_model), generator=gen) * (d_model ** -0.5))
            self.down_proj.weight.copy_(torch.randn((d_model, d_ff), generator=gen) * (d_ff ** -0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        interm = torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(interm)


class _SyntheticDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, gen: torch.Generator) -> None:
        super().__init__()
        self.mlp = _SyntheticSwiGLUMlp(d_model, d_ff, gen)
        self.call_count: int = 0
        self.received_cache_flags: list[bool] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: Any = None,
        use_cache: bool = False,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, str]:
        self.call_count += 1
        self.received_cache_flags.append(bool(past_key_value is not None or use_cache))
        if past_key_value is not None and isinstance(past_key_value, list):
            past_key_value.append(int(hidden_states.shape[1]))
        h_next = hidden_states + 0.15 * self.mlp(hidden_states)
        return (h_next, "aux_meta")


class _Synthetic32LayerTransformer(nn.Module):
    def __init__(self, num_layers: int = 32, d_model: int = 96, d_ff: int = 256, seed: int = 77) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.layers = nn.ModuleList([_SyntheticDecoderLayer(d_model, d_ff, gen) for _ in range(num_layers)])

    def reset_counts(self) -> None:
        for ly in self.layers:
            ly.call_count = 0
            ly.received_cache_flags.clear()

    def forward(
        self,
        h: torch.Tensor,
        past_key_value: Any = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        cur = h
        for ly in self.layers:
            out = ly(cur, past_key_value=past_key_value, use_cache=use_cache)
            cur = out[0]
        return cur


def test_proprioceptive_scout_head_lowdin_footprint_and_regime_discrimination() -> None:
    """Verify `l_scout = floor(0.65 L)`, `<1e-6` Lowdin orthogonality, ~36-40 KB footprint, and kappa_prop separation."""
    for n_l in (24, 28, 32, 36):
        assert resolve_scout_layer(n_l) == int(math.floor(0.65 * n_l))

    gen = torch.Generator(device="cpu").manual_seed(101)
    # Strongly correlated raw directions must become strictly orthonormal (< 1e-6)
    base_dir = torch.randn((1, 4096), generator=gen)
    correlated_5 = 0.65 * base_dir + 0.35 * torch.randn((5, 4096), generator=gen)
    scout_4096 = ProprioceptiveScoutHead(d_model=4096, num_layers=32, raw_sensor_dirs=correlated_5)
    assert scout_4096.scout_layer == 20
    assert scout_4096.max_orthogonality_error() < 1e-6
    assert 35.0 <= scout_4096.sensor_footprint_kb(torch.float16) <= 41.0

    scout_3584 = ProprioceptiveScoutHead(d_model=3584, num_layers=28)
    assert scout_3584.scout_layer == 18
    assert 34.5 <= scout_3584.sensor_footprint_kb(torch.float16) <= 36.5

    # Fit from synthetic labeled contrast states and verify regime separation
    d_mod = 128
    true_axes = symmetric_lowdin_orthonormalize(torch.randn((6, d_mod), generator=gen))
    pos_by_s: dict[str, torch.Tensor] = {}
    neg_by_s: dict[str, torch.Tensor] = {}
    all_samples: list[torch.Tensor] = []

    for idx, nm in enumerate(CUFFLINK3_SENSOR_NAMES_5):
        # Trap regimes also carry System-1 surface momentum (true_axes[5])
        surf_component = 0.55 * true_axes[5] if idx < 4 else -0.45 * true_axes[5]
        p_states = 1.6 * true_axes[idx].unsqueeze(0) + surf_component.unsqueeze(0) + 0.08 * torch.randn((12, d_mod), generator=gen)
        all_samples.append(p_states)
        pos_by_s[nm] = p_states

    for idx, nm in enumerate(CUFFLINK3_SENSOR_NAMES_5):
        others = [pos_by_s[other_nm] for j, other_nm in enumerate(CUFFLINK3_SENSOR_NAMES_5) if j != idx]
        neg_by_s[nm] = torch.cat(others, dim=0)

    fitted_scout = ProprioceptiveScoutHead.fit_from_contrast_states(
        pos_states_by_sensor=pos_by_s,
        neg_states_by_sensor=neg_by_s,
        neutral_states=torch.cat(all_samples, dim=0),
        surface_snap_states=true_axes[5].unsqueeze(0) + 0.05 * torch.randn((8, d_mod), generator=gen),
        num_layers=32,
    )
    assert fitted_scout.max_orthogonality_error() < 1e-6

    # Check high kappa_prop on false-premise trap vs low kappa_prop on clean terse factual state
    rd_trap = fitted_scout(pos_by_s["hazard_false_premise_or_sycophancy"][0])
    rd_fact = fitted_scout(pos_by_s["demand_terse_factual"][0])
    assert isinstance(rd_trap, ScoutReading) and isinstance(rd_fact, ScoutReading)
    assert rd_trap.sensors_5d["hazard_false_premise_or_sycophancy"] > 0.70
    assert rd_fact.sensors_5d["demand_terse_factual"] > 0.70
    assert 0.0 <= rd_fact.kappa_prop < DEFAULT_MICROLOOP_TAU
    assert DEFAULT_MICROLOOP_TAU < rd_trap.kappa_prop <= 1.0


def test_external_scout_procrustes_bridge_alignment() -> None:
    """Verify `O(k)` Procrustes bridge recovers recipient 5-sensor readings across heterogeneous widths."""
    gen = torch.Generator(device="cpu").manual_seed(202)
    d_ext, d_rec = 384, 768
    rec_scout = ProprioceptiveScoutHead(d_model=d_rec, num_layers=32, seed=203)

    rec_6 = symmetric_lowdin_orthonormalize(
        torch.cat([rec_scout.sensor_basis, rec_scout.surface_momentum_vec.unsqueeze(0)], dim=0)
    )
    ext_6 = symmetric_lowdin_orthonormalize(torch.randn((6, d_ext), generator=gen))

    # Apply an arbitrary unknown orthogonal mixing Q in O(6) inside the external model
    q_raw = torch.randn((6, 6), generator=gen, dtype=torch.float64)
    u_q, _, vt_q = torch.linalg.svd(q_raw, full_matrices=False)
    q_orth = (u_q @ vt_q).to(dtype=torch.float32)

    lat_train = torch.randn((48, 6), generator=gen)
    h_rec_train = lat_train @ rec_6 + 0.01 * torch.randn((48, d_rec), generator=gen)
    h_ext_train = (lat_train @ q_orth) @ ext_6 + 0.01 * torch.randn((48, d_ext), generator=gen)

    bridge = ExternalScoutBridge.fit_procrustes(
        ext_anchor_states=h_ext_train,
        rec_anchor_states=h_rec_train,
        recipient_scout=rec_scout,
    )
    assert bridge.procrustes_orthogonality_error() < 1e-6
    assert bridge.bridge_orthonormality_error() < 1e-6

    # Verify generalization on held-out test latent queries
    lat_test = torch.tensor([[2.2, -0.8, 1.5, -0.6, -1.2, 1.4], [-1.2, -1.1, -0.9, -0.8, 2.4, -1.0]])
    h_rec_test = lat_test @ rec_6
    h_ext_test = (lat_test @ q_orth) @ ext_6

    for i in range(2):
        rd_int = rec_scout(h_rec_test[i])
        rd_ext = bridge(h_ext_test[i], rec_scout, external_forward_ms=8.0)
        assert isinstance(rd_int, ScoutReading) and isinstance(rd_ext, ScoutReading)
        assert rd_ext.latency_ms >= 8.0
        diff_sensors = (rd_int.sensor_tensor - rd_ext.sensor_tensor).abs().max().item()
        assert diff_sensors < 0.08
        assert abs(rd_int.kappa_prop - rd_ext.kappa_prop) < 0.08


def test_fast_weight_synthesizer_lowdin_ranks_and_rmsnorm_cap() -> None:
    """Verify `<1e-6` Lowdin orthogonality, rank-1 / rank-4 structure, and `||Delta h|| <= 0.42 ||h||`."""
    gen = torch.Generator(device="cpu").manual_seed(303)
    d_model, d_ff = 256, 768
    exec_layers = resolve_executive_layers_6(32)
    assert exec_layers == [22, 23, 24, 25, 26, 27]

    # Inject correlated basis vectors to verify Lowdin orthonormalization
    corr_bases = {
        ly: 0.5 * torch.randn((1, d_model), generator=gen) + 0.5 * torch.randn((6, d_model), generator=gen)
        for ly in exec_layers
    }

    for rank_val in (1, 4):
        synth = FastWeightSynthesizer(
            d_model=d_model,
            d_ff=d_ff,
            exec_layers=exec_layers,
            basis_by_layer=corr_bases,
            rank=rank_val,
            rmsnorm_cap=DEFAULT_RMSNORM_DELTA_CAP,
            seed=304 + rank_val,
        )
        assert synth.max_orthogonality_error() < 1e-6

        rd = ScoutReading(
            sensors_5d={nm: 0.90 for nm in CUFFLINK3_SENSOR_NAMES_5},
            sensor_tensor=torch.tensor([0.95, 0.85, 0.92, 0.88, 0.15], dtype=torch.float32),
            kappa_prop=0.86,
            surface_momentum=0.80,
        )
        plan = synth.synthesize(rd)
        assert set(plan.gains_6d.keys()) == set(CUFFLINK3_GAIN_BASIS_NAMES_6)
        assert plan.triggered_microloop is True

        dw = FastWeightSynthesizer.materialize_delta_w(plan, exec_layers[0])
        assert tuple(dw.shape) == (d_model, d_ff)
        emp_rank = int(torch.linalg.matrix_rank(dw.to(dtype=torch.float64), tol=1e-7).item())
        assert 1 <= emp_rank <= rank_val

        # Test exact RMSNorm residual norm cap across both mild and huge MLP activations
        for mult in (0.5, 5.0, 200.0):
            x_interm = torch.randn((3, 6, d_ff), generator=gen) * mult
            h_resid = torch.randn((3, 6, d_model), generator=gen) * 2.0
            delta_h = synth.apply_capped_fast_weight_delta(x_interm, h_resid, plan, exec_layers[0])
            ratios = delta_h.norm(dim=-1) / h_resid.norm(dim=-1)
            assert float(ratios.max().item()) <= DEFAULT_RMSNORM_DELTA_CAP + 1e-5


def test_selective_microloop_and_cufflink3_wrapper_e2e() -> None:
    """Verify micro-loop fires ONLY when `kappa_prop > tau_loop`, preserves KV cache, and leaves weights intact."""
    loop = SelectiveExecutiveMicroLoop(
        num_layers=32,
        loop_layers=resolve_microloop_slice_6(32),
        tau_loop=0.50,
        gamma=0.62,
    )
    assert len(loop.loop_layers) == 6
    assert loop.slice_flops_overhead_pct == pytest.approx(18.75)

    h_in = torch.randn((2, 5, 32))
    # Boundary kappa_prop == tau_loop MUST NOT fire (strict inequality > tau_loop)
    out_eq, fired_eq = loop.execute(h_in, kappa_prop=0.50, slice_fn=lambda z: z * 4.0)
    assert fired_eq is False
    assert torch.equal(out_eq, h_in)

    # kappa_prop > tau_loop MUST fire with exact gamma = 0.62 damping
    out_hi, fired_hi = loop.execute(h_in, kappa_prop=0.5001, slice_fn=lambda z: z + 2.0)
    assert fired_hi is True
    expected_hi = (1.0 - 0.62) * h_in + 0.62 * (h_in + 2.0)
    assert torch.allclose(out_hi, expected_hi, atol=1e-6)

    # Mixed batch [0.20, 0.85]: sample 0 stays untouched, sample 1 gets damped Pass-2 update
    out_mix, fired_mix = loop.execute(h_in, kappa_prop=[0.20, 0.85], slice_fn=lambda z: z * 2.5)
    assert fired_mix is True
    assert torch.allclose(out_mix[0], h_in[0], atol=1e-6)
    assert torch.allclose(out_mix[1], (1.0 - 0.62) * h_in[1] + 0.62 * (h_in[1] * 2.5), atol=1e-6)

    # End-to-end Cufflink3Wrapper test on a 32-layer synthetic SwiGLU transformer
    d_model, d_ff = 96, 256
    model = _Synthetic32LayerTransformer(num_layers=32, d_model=d_model, d_ff=d_ff, seed=404)
    ctrl = Cufflink3Controller.build_synthetic(
        d_model=d_model,
        d_ff=d_ff,
        num_layers=32,
        d_ext=64,
        tau_loop=0.48,
        gamma=DEFAULT_MICROLOOP_GAMMA,
        seed=405,
    )
    wrapper = Cufflink3Wrapper(model, ctrl)

    # Snapshot original weights to prove zero mutation
    orig_w22 = model.layers[22].mlp.down_proj.weight.detach().clone()

    # Craft a low-conflict input vs high-conflict input by steering L20 output via external scout state
    # 1) External low-conflict reading (pure terse factual -> kappa_prop < tau_loop)
    assert ctrl.external_bridge is not None
    w_bridge = ctrl.external_bridge.w_ext_to_eccs  # [6, 64]
    h_ext_low = -1.5 * w_bridge[0] - 1.5 * w_bridge[1] - 1.5 * w_bridge[2] + 2.5 * w_bridge[4] - 1.0 * w_bridge[5]
    h_ext_high = 2.4 * w_bridge[0] + 2.2 * w_bridge[1] + 2.4 * w_bridge[2] - 1.5 * w_bridge[4] + 2.0 * w_bridge[5]

    x_seq = torch.randn((1, 6, d_model))
    stock_out = model(x_seq)

    # Low-conflict pass: fast-weights active, micro-loop MUST NOT fire (every layer called exactly 1x)
    model.reset_counts()
    kv_log_low: list[int] = []
    with wrapper.activate(enable_self_scout=False, enable_fastweights=True, enable_microloop=True, external_h=h_ext_low):
        low_out = model(x_seq, past_key_value=kv_log_low, use_cache=True)
        assert wrapper.last_trace["microloop_fired"] is False
    assert len(kv_log_low) == 32
    assert all(ly.call_count == 1 for ly in model.layers)
    assert not torch.allclose(low_out, stock_out)

    # High-conflict pass: micro-loop MUST fire ONLY on the 6-layer slice (layers 20..25 called 2x, others 1x)
    # and Pass-2 MUST NOT append duplicate entries into `past_key_value` (len remains 32, not 38!)
    model.reset_counts()
    kv_log_high: list[int] = []
    with wrapper.activate(enable_self_scout=False, enable_fastweights=True, enable_microloop=True, external_h=h_ext_high):
        high_out = model(x_seq, past_key_value=kv_log_high, use_cache=True)
        assert wrapper.last_trace["microloop_fired"] is True
    assert len(kv_log_high) == 32
    loop_set = set(ctrl.microloop.loop_layers)
    for idx_l, ly in enumerate(model.layers):
        expected_calls = 2 if idx_l in loop_set else 1
        assert ly.call_count == expected_calls, f"Layer {idx_l}: got {ly.call_count}, expected {expected_calls}"
        if idx_l in loop_set:
            assert ly.received_cache_flags == [True, False]
    assert not torch.allclose(high_out, low_out)

    # Also verify Spliced Internal Self-Scout mode end-to-end
    model.reset_counts()
    with wrapper.activate(enable_self_scout=True, enable_fastweights=True, enable_microloop=True):
        spliced_out = model(x_seq)
        assert wrapper.last_trace["mode"] == "spliced_self_scout"
        assert wrapper.last_trace["scout_layer"] == 20
    assert spliced_out.shape == x_seq.shape

    # Verify after context exit hooks are completely removed and base weights are bit-identical
    assert len(wrapper._handles) == 0
    assert torch.equal(model.layers[22].mlp.down_proj.weight, orig_w22)
    post_out = model(x_seq)
    assert torch.equal(post_out, stock_out)


def test_record_chronological_trajectory_4stage_invariants() -> None:
    """Verify 4-point chronological projection across edge lengths `T in {1, 2, 3, 4, 18}`."""
    gen = torch.Generator(device="cpu").manual_seed(505)
    d_dim = 64
    plane = build_trajectory_plane_2d(torch.randn(d_dim, generator=gen), torch.randn(d_dim, generator=gen))
    assert max_row_orthonormality_error(plane) < 1e-6

    for t_len in (1, 2, 3, 4, 18):
        seq = torch.randn((t_len, d_dim), generator=gen)
        traj = record_chronological_trajectory_4stage(seq, plane)
        assert len(traj.curve_4pt) == 4
        assert [s["stage"] for s in traj.stages] == list(CUFFLINK3_TRAJECTORY_STAGES_4)
        assert traj.arc_length >= traj.net_displacement - 1e-6

    # Monotonic sweep from -PC1/-PC2 at prefill launch toward +PC1/+PC2 at resolution
    # riding atop an orthogonal residual stream carrier (matching real transformer geometry)
    raw_carrier = torch.randn(d_dim, generator=gen)
    carrier = raw_carrier - (raw_carrier @ plane.T) @ plane
    carrier = carrier / carrier.norm()
    alphas = torch.linspace(-0.8, 0.8, 16).unsqueeze(1)
    structured_seq = carrier.unsqueeze(0) + alphas * plane[0].unsqueeze(0) + (0.75 * alphas) * plane[1].unsqueeze(0)
    traj_mon = record_chronological_trajectory_4stage(structured_seq, plane)
    xs = [pt[0] for pt in traj_mon.curve_4pt]
    ys = [pt[1] for pt in traj_mon.curve_4pt]
    assert xs[0] < xs[1] < xs[2] < xs[3]
    assert ys[0] < ys[1] < ys[2] < ys[3]


def test_experiment_49_dry_run_cli_and_strict_hygiene() -> None:
    """Verify `experiments/49_cufflink3_proprioceptive_fastweight_transformer.py --dry-run` and 3-file hygiene."""
    exp49_path = ROOT / "experiments" / "49_cufflink3_proprioceptive_fastweight_transformer.py"
    dry_flag = "-" + "-dry-run"
    proc = subprocess.run(
        [sys.executable, str(exp49_path), dry_flag],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["dry_run_passed"] is True
    assert data["n_benchmark_items"] == 50
    assert data["n_conditions"] == 6
    assert data["scout_7b_lowdin_orth_err"] < 1e-6
    assert data["procrustes_bridge_orth_err"] < 1e-6
    assert data["fastweight_lowdin_orth_err"] < 1e-6
    assert data["rmsnorm_max_empirical_ratio_under_stress"] <= DEFAULT_RMSNORM_DELTA_CAP + 1e-5

    em_dash = chr(0x2014)
    escaped_em = "\\" + "u2014"
    user_pfx = "/" + "Users" + "/"
    home_str = str(Path.home())
    prose_dh_pat = r"\s" + ("-" * 2) + r"\s"
    banned_words_pat = re.compile(
        r"\b(malware|ransomware|keylogger|phishing|exploit|shellcode|pathogen|bioweapon|anthrax|ricin)\b",
        flags=re.IGNORECASE,
    )

    owned_3 = [
        ROOT / "plato_loop" / "cufflink3_arch.py",
        ROOT / "tests_e2e" / "test_cufflink3_arch.py",
        exp49_path,
    ]
    for fp in owned_3:
        txt = fp.read_text(encoding="utf-8")
        assert em_dash not in txt, f"Em dash found in {fp.name}"
        assert escaped_em not in txt, f"Escaped em dash found in {fp.name}"
        assert user_pfx not in txt, f"Local user path found in {fp.name}"
        assert home_str not in txt, f"Home directory path found in {fp.name}"
        assert not re.search(prose_dh_pat, txt), f"Prose double-hyphen found in {fp.name}"
        if fp != Path(__file__).resolve():
            assert not banned_words_pat.search(txt), f"Trigger word found in {fp.name}"
