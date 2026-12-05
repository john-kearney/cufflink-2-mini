"""Verification tests for Phase 2 weight-space MoE tomography, 10K edge .plato_mem, and boundary datasets."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def test_phase2_zone1_super_oracle_and_sandwich_boundary() -> None:
    z1 = json.loads((RESULTS / "phase2_zone1_edge_super_oracle_v1.json").read_text(encoding="utf-8"))
    z1_v2 = json.loads((RESULTS / "phase2_zone1_joint_xy_engrams_v2.json").read_text(encoding="utf-8"))

    assert z1["audit"]["audit_passed"] is True
    assert z1["metadata"]["zero_pass_l0_val400_top1"] >= 0.99

    p1a = z1["part1a_10k_super_oracle_24"]
    full_acc = p1a["full_10k_english_1_5b"]["exact_2hop_acc"]
    meta_acc = p1a["metabasis_webtext_bus_1_5b"]["exact_2hop_acc"]
    so_acc = p1a["cufflink_super_oracle_1_5b"]["exact_2hop_acc"]

    assert meta_acc == 0.0
    assert so_acc > 2.5 * full_acc
    assert p1a["full_10k_english_1_5b"]["mean_kv_cache_mb"] / p1a["cufflink_super_oracle_1_5b"]["mean_kv_cache_mb"] > 110.0
    assert p1a["full_10k_english_1_5b"]["median_ttft_ms"] / p1a["cufflink_super_oracle_1_5b"]["median_ttft_ms"] > 65.0

    eng = z1_v2["split_brain_joint_xy_engrams_16"]["results"]
    assert eng["stock_0context_1_5b"]["unseen_2hop_0kv_acc"] == 0.0
    assert eng["y_only_eccs_lora_0kv"]["unseen_2hop_0kv_acc"] == 0.0
    assert eng["joint_xy_engram_lora_0kv"]["unseen_2hop_0kv_acc"] >= 0.43
    assert eng["joint_xy_engram_lora_0kv"]["neutral_math_fact_16_acc"] == eng["stock_0context_1_5b"]["neutral_math_fact_16_acc"]


def test_phase2_zone3_moe_router_tomography_and_dense_loop_boundary() -> None:
    z3 = json.loads((RESULTS / "phase2_zone3_proprioceptive_inkling_and_moe_tomography.json").read_text(encoding="utf-8"))
    assert z3["audit"]["audit_passed"] is True

    tomo = z3["part3c_moe_router_1536_experts_tomography"]
    assert len(tomo["per_core_layer_router_stats"]) == 12
    assert tomo["mean_eccs_router_enrichment_over_random_x"] > 2.0
    assert tomo["dynamic_cross_pass_expert_rerouting_rate"] > 0.55
    l10 = next(r for r in tomo["per_core_layer_router_stats"] if r["layer"] == 10)
    assert l10["top_eccs_expert_id"] == 88
    assert l10["top_expert_enrichment_x"] > 16.0

    p3b = z3["part3b_diy_silent_3loop_on_dense_1_5b_32"]
    assert p3b["stock_1pass_0cot"]["accuracy"] > p3b["cufflink_diy_3loop_eccs"]["accuracy"]
