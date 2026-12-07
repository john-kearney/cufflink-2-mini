"""Verification tests for ECCS v5.0 Universal ADK, MCP JSON-RPC Server, Circuit Dictionary & Per-Token Loom."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.adk import (
    UNIVERSAL_PROJECT_BLUEPRINTS_10,
    dispatch_adk_tool,
    estimate_fleet_efficiency,
    generate_agent_manifest_json,
    generate_agent_skill_md,
    generate_llms_full_txt,
    generate_llms_txt,
    get_anthropic_tool_schemas,
    get_google_adk_declarations,
    get_openai_tool_schemas,
    handle_mcp_request,
    recommend_eccs_stack,
)
from plato_loop.circuit_dictionary import (
    UNIVERSAL_AXIS_LEXICON_16,
    build_compact_dictionary_bundle,
    lookup_eccs_dictionary,
    trace_per_token_circuit_loom,
)


def test_adk_stack_recommender_and_efficiency_calculator() -> None:
    assert len(UNIVERSAL_PROJECT_BLUEPRINTS_10) == 10
    r_jepa = recommend_eccs_stack("Meta V-JEPA 2 video world model robotics planner")
    assert r_jepa["recommended_blueprints"][0]["id"] == "jepa-robotics-world-models"

    r_wgit = recommend_eccs_stack("Merging team LoRAs in CI and scanning for Trojan backdoors")
    assert r_wgit["recommended_blueprints"][0]["id"] == "weightgit-team-ci-cd"

    eff = estimate_fleet_efficiency("70b_frontier", context_tokens=16384, system_prompt_tokens=900, queries_per_day=1_000_000)
    assert eff["kv_cache_batch_gib"]["compression_ratio_x"] > 100.0
    assert eff["prefill_tflops_per_query"]["reduction_x"] > 15.0
    assert eff["annual_prefill_cost_usd"]["net_annual_savings_usd"] > 100_000


def test_adk_schemas_mcp_jsonrpc_and_discovery_docs() -> None:
    oa = get_openai_tool_schemas()
    an = get_anthropic_tool_schemas()
    gg = get_google_adk_declarations()
    assert len(oa) == len(an) == len(gg) == 9

    init_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["version"] == "5.0.0"

    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) == 9

    call_resp = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "eccs_lookup_dictionary",
            "arguments": {"model_query": "Llama-3.1-8B", "axis_query": "premise_skepticism"},
        },
    })
    assert call_resp is not None and not call_resp["result"]["isError"]

    for doc in (generate_llms_txt(), generate_llms_full_txt(), generate_agent_skill_md(), json.dumps(generate_agent_manifest_json())):
        assert len(doc) > 400
        assert "\u2014" not in doc


def test_universal_dictionary_and_per_token_circuit_loom() -> None:
    assert len(UNIVERSAL_AXIS_LEXICON_16) >= 14
    wb_entry = lookup_eccs_dictionary("Mistral-7B", "premise_skepticism")
    assert wb_entry["axis"]["axis_id"] == "premise_skepticism"
    assert len(wb_entry["physical_circuits"]["top_swiglu_write_neurons"]) >= 1

    bb_entry = lookup_eccs_dictionary("GPT-6.2 Sol", "anti_sycophancy")
    assert bb_entry["model"]["is_closed_api"] is True

    loom_rew = trace_per_token_circuit_loom("false_premise_sycophancy", "cufflink3_rewired")
    loom_van = trace_per_token_circuit_loom("false_premise_sycophancy", "vanilla_static")
    assert len(loom_rew["steps"]) == len(loom_van["steps"]) >= 6
    assert loom_rew["steps"][-1]["active_bundle"] != loom_van["steps"][-1]["active_bundle"]

    custom = trace_per_token_circuit_loom("Compute wattage when delta-T = [REDACTED] :", "cufflink3_rewired")
    assert any(st["role"] == "redacted_hazard" for st in custom["steps"])

    compact = build_compact_dictionary_bundle()
    assert len(compact["loom_presets_5"]) == 5


def test_cufflink_adk_and_dict_cli_entrypoints() -> None:
    p1 = subprocess.run(
        [sys.executable, "-m", "plato_loop.adk", "--recommend", "RAG long context KV cache"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "rag-long-context-memory" in p1.stdout

    p2 = subprocess.run(
        [sys.executable, "-m", "plato_loop.circuit_dictionary", "--loom", "icl_country_capital"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "L08.H25" in p2.stdout
