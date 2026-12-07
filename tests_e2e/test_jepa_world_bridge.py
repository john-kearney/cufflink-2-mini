"""Unit and end-to-end verification tests for `plato_loop.jepa_world_bridge` (`cufflink-jepa`) and Expedition 55."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.jepa_world_bridge import (
    CufflinkJEPAConfigurator,
    JEPAWorldECCSBridge,
    PHYSICAL_WORLD_OPERATORS_6,
    PhysicalVideoWorldGenerator,
    SubspaceFactoredIntrinsicCost,
    compute_binary_auroc,
    compute_three_species_jepa_holonomy,
    run_synthetic_jepa_demo,
)


def test_physical_video_world_generator_zero_context_leak() -> None:
    gen = PhysicalVideoWorldGenerator(num_frames=8, size=64)
    for op in PHYSICAL_WORLD_OPERATORS_6:
        law = gen.render_clip(op, seed=42, violated=False, late_lighting_shock=False)
        vio = gen.render_clip(op, seed=42, violated=True, late_lighting_shock=False)
        shk = gen.render_clip(op, seed=42, violated=False, late_lighting_shock=True)
        assert law.shape == (8, 3, 64, 64)
        assert torch.allclose(law[:4], vio[:4], atol=1e-6)
        assert torch.allclose(law[:4], shk[:4], atol=1e-6)
        assert not torch.allclose(law[4:], vio[4:], atol=1e-3)
        assert not torch.allclose(law[4:], shk[4:], atol=1e-3)


def test_jepa_world_bridge_intphys_cost_and_configurator() -> None:
    res = run_synthetic_jepa_demo(seed=20261208)
    assert res["cross_modal_bridge"]["zero_caption_video_to_llm_6way_acc"] >= 0.85
    assert res["cross_modal_bridge"]["p_value_procrustes_perm500"] <= 0.02
    assert res["three_species_holonomy"]["three_cycle_trace_fidelity"] >= 0.95
    assert res["intphys_intrinsic_cost"]["eccs_denuisanced_z_auroc"] >= 0.92
    assert res["intphys_intrinsic_cost"]["eccs_denuisanced_z_auroc"] > res["intphys_intrinsic_cost"]["raw_vjepa_l1_auroc"] + 0.15
    assert abs(res["ami_configurator"]["mean_norm_preservation_ratio"] - 1.0) < 1e-5
    assert res["ami_configurator"]["configured_predictor_z_cosine"] > res["ami_configurator"]["stock_predictor_z_cosine"]


def test_experiment_55_dry_run_cli() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "55_vjepa2_world_model_eccs_and_configurator.py"), "--dry-run"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Exp55 Dry-Run OK" in proc.stdout
