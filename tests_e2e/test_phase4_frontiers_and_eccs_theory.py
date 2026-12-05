"""End-to-end verification tests for Phase 4 Capabilities, Entry X_RSA Crossover, and ECCS Grand Theory."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
RES_DIR = EXP_DIR / "results"

PHASE4_SCRIPTS = [
    "15b_entry_x_rsa_depth_crossover_20models.py",
    "22_frontier1_joint_xy_telepathic_handoff.py",
    "23_frontier2_cross_species_evolutionary_trait_breeding.py",
    "24_frontier3_inkling_loop_overclocking_and_teleport.py",
    "25_frontier4_universal_fleet_plato_mem_os.py",
    "26_frontier5_cross_species_zero_prompt_skill_compiler.py",
    "27_eccs_theory1_holonomy_gpa_atlas_and_eigenaxes.py",
    "28_eccs_theory2_depth_emergence_superposition_and_jacobian.py",
    "30_eccs_neuron_wiki_and_synergy_agent.py",
]


@pytest.mark.parametrize("script_name", PHASE4_SCRIPTS)
def test_phase4_and_eccs_dry_run_audits(script_name: str) -> None:
    script_path = EXP_DIR / script_name
    assert script_path.exists(), f"Missing script: {script_path}"
    out = subprocess.check_output(
        [sys.executable, str(script_path), "--dry-run-audit"],
        cwd=str(ROOT),
        text=True,
        timeout=90,
    )
    assert "DRY_AUDIT_OK" in out


def test_frontier3_inkling_overclock_and_irreducibility_results() -> None:
    p = RES_DIR / "frontier3_inkling_overclock_and_teleport.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    exp_a = d["experiment_a_beyond_horizon_loop_overclocking"]
    raw_p = exp_a["undamped_raw_overclocking_p1_to_p6"]
    dmp_p = exp_a["damped_attractor_overclocking_gamma_0_65_p1_to_p6"]

    # Raw Pass 4 limit-cycle crash vs Damped Pass 4 recovery above native Pass 3
    assert raw_p["pass_4"]["overall_160_acc"] < raw_p["pass_3"]["overall_160_acc"]
    assert dmp_p["pass_4"]["overall_160_acc"] > raw_p["pass_3"]["overall_160_acc"]
    assert dmp_p["pass_4"]["gsm8k_80_acc"] > raw_p["pass_3"]["gsm8k_80_acc"]

    # Computational irreducibility: >99% held-out state jump cos yet multi-step loop needed for accuracy
    eb = d["experiment_b_pass1_attractor_warm_start_teleport"]
    assert eb["unlabeled_calibration_diagnostics"]["heldout_16_cufflink_w_jump_to_p3_cos"] > 0.99


def test_all_saved_phase4_and_eccs_json_artifacts_valid() -> None:
    expected = [
        "moonshot1b_entry_x_rsa_crossover.json",
        "frontier1_joint_xy_telepathic_handoff.json",
        "frontier2_cross_species_trait_breeding.json",
        "frontier3_inkling_overclock_and_teleport.json",
        "frontier4_universal_fleet_plato_mem_os.json",
        "frontier5_zero_prompt_skill_compiler.json",
        "eccs_theory1_holonomy_gpa_atlas.json",
        "eccs_theory2_depth_and_superposition.json",
        "eccs_neuron_wiki_and_synergy_agent.json",
    ]
    for fname in expected:
        fp = RES_DIR / fname
        if fp.exists():
            payload = json.loads(fp.read_text(encoding="utf-8"))
            assert payload.get("audit", {}).get("audit_passed") is True


def test_synergy30_neuron_wiki_and_agent_audit() -> None:
    script_path = EXP_DIR / "30_eccs_neuron_wiki_and_synergy_agent.py"
    assert script_path.exists()
    out = subprocess.check_output(
        [sys.executable, str(script_path), "--dry-run-audit"],
        cwd=str(ROOT),
        text=True,
        timeout=90,
    ).strip()
    assert out.startswith("DRY_AUDIT_OK_SYNERGY30:")
    aud = json.loads(out.split("DRY_AUDIT_OK_SYNERGY30:", 1)[1].strip())
    assert aud["audit_passed"] is True
    assert aud["n_species_exp_a"] == 4
    assert aud["n_eccs_core_axes"] == 6
    assert aud["n_synergy_benchmark_items_exp_b"] == 60
    assert aud["zero_calibration_benchmark_overlap"] is True
    assert aud["zero_em_dashes"] is True
