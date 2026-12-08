"""End-to-end verification tests for plato_loop.coordinate_rl (HighPowerDarkSpectroscope & ECCS-GRPO)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.coordinate_rl import (
    GRPORolloutBatch,
    HighPowerDarkSpectroscope,
    MultiSpeciesECCSGRPOTrainer,
    SubstrateFreeCoordinatePolicy,
    attach_dynamic_coordinate_organ,
    build_species_operational_chart,
    run_synthetic_coordinate_rl_demo,
)


class _ToyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w = torch.eye(d_model, dtype=torch.float32) + 0.02 * torch.randn(
            d_model, d_model, generator=gen, dtype=torch.float32
        )
        self.proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(w)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(h),)


def test_coordinate_rl_6species_periodic_table_and_unseen_grpo_demo(tmp_path: Path) -> None:
    res = run_synthetic_coordinate_rl_demo(
        seed=60,
        n_states=192,
        n_planted_dark=4,
        n_permutations=250,
        grpo_steps=26,
        group_size=8,
    )
    assert "\u2014" not in json.dumps(res)

    st1 = res["stage1_dark_periodic_table"]
    assert st1["n_significant_dark_operators"] >= 3
    assert st1["max_human_leak_overall"] < 1e-5
    assert st1["mean_significant_3cycle_fidelity"] > 0.96
    assert st1["mean_significant_4cycle_fidelity"] > 0.94
    assert st1["mean_significant_lofo_cosine"] > 0.80
    assert len(st1["periodic_table"]) == st1["gpa_rank"]

    assert res["charts_x_leak_max"] < 1e-6

    st2 = res["stage2_eccs_grpo_training"]
    assert st2["final_mean_reward"] > st2["initial_mean_reward"] + 0.15
    assert st2["final_active_gate_mean"] > st2["final_clean_gate_mean"] + 0.25

    unseen = res["unseen_architecture_zero_shot_eval"]
    # Zero-shot ECCS-GRPO on completely unseen model families beats both Stock and fixed-alpha static steering
    assert unseen["eccs_grpo_hard_reasoning_acc"] > unseen["stock_hard_reasoning_acc"] + 0.40
    assert unseen["eccs_grpo_clean_factual_acc"] >= 0.95
    assert unseen["eccs_grpo_overall_acc"] > unseen["static_steering_overall_acc"] + 0.15
    assert unseen["clean_query_zero_gate_fraction"] >= 0.80

    org = res["organ_serialization"]
    assert org["reload_max_diff"] < 1e-6
    assert org["byte_footprint_fp32"] < 200_000


def test_dynamic_coordinate_organ_hook_preserves_norm_and_x_nullspace() -> None:
    gen = torch.Generator(device="cpu").manual_seed(123)
    d_m = 96
    q_frame, _ = torch.linalg.qr(torch.randn(d_m, 24, generator=gen, dtype=torch.float64))
    f32 = q_frame.to(torch.float32)
    raw_u18 = f32[:, :18].T.contiguous()
    omega_4 = f32[:, 18:22].T.contiguous()
    calib_h = torch.randn(64, d_m, generator=gen, dtype=torch.float32)

    chart = build_species_operational_chart(
        "Toy-Alien-96",
        raw_u18,
        omega_4,
        calib_h,
        k_omega=4,
    )
    assert chart.d_op == 16
    assert chart.max_x_leak < 1e-6
    assert chart.max_orthonormality_err < 1e-5

    policy = SubstrateFreeCoordinatePolicy(
        d_op=chart.d_op,
        hidden_dim=32,
        alpha_max=3.5,
        gate_floor=0.15,
        axis_names=chart.axis_names,
    )
    # Force gate open so geodesic rotation executes across exec_layers
    with torch.no_grad():
        policy.gate_head.bias.fill_(3.0)
        policy.mu_head.bias.fill_(0.6)

    layers = nn.ModuleList([_ToyDecoderLayer(d_m, seed=200 + i) for i in range(8)])
    handle = attach_dynamic_coordinate_organ(
        layers,
        chart,
        policy,
        scout_layer=4,
        exec_layers=[5, 6],
        prev_scout_layer=2,
        tail_tokens=4,
    )
    try:
        h = torch.randn(3, 10, d_m, generator=gen, dtype=torch.float32) * 5.0
        for layer in layers:
            h = layer(h)[0]
        # Verify S == 1 autoregressive decoding step
        h_step = torch.randn(3, 1, d_m, generator=gen, dtype=torch.float32) * 5.0
        for layer in layers[5:]:
            h_step = layer(h_step)[0]
        summary = handle.summary()
        assert summary["n_prefills_observed"] == 3
        assert summary["active_fraction"] == 1.0
        assert summary["max_rel_norm_error_work"] < 1e-5
    finally:
        handle.remove()


def test_cufflink_coord_rl_cli_roundtrip(tmp_path: Path) -> None:
    out_json = tmp_path / "demo_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "plato_loop.coordinate_rl",
            "--demo-synthetic",
            "--n-permutations",
            "120",
            "--grpo-steps",
            "16",
            "--out",
            str(out_json),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["tool"] == "cufflink-coord-rl"
    assert "unseen_architecture_zero_shot_eval" in proc.stdout
