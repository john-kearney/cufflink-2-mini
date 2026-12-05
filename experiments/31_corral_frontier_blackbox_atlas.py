"""Experiment 31: Live 22-Model Frontier Black-Box ECCS Tomography via Local Corral Subscriptions.

Uses both live Corral subscription engines on the machine ($0.00 wallet cost):
  1. Corral Codex CLI (`codex exec`): OpenAI `GPT-6.2 Sol`, `GPT-6.2 Astra`, `GPT-6.1 Terra`, `GPT-5.6 Sol`
  2. Corral OpenCode / NanoGPT Subscription (`https://nano-gpt.com/api/v1`): 18 frontier & open-giant
     checkpoints spanning `DeepSeek-V4 Pro`, `DeepSeek-R1 (0528)` (671B teacher!), `DeepSeek-V4.1 Flash`
     + `Abliterated`, `GLM-5.4`, `GLM-5.3 Flash Apex` + `Abliterated`, `Kimi K2.6`, `MiniMax M4`,
     `Qwen3-235B-A22B`, `Qwen3.8-27B`, `Mistral Small 4 119B`, `Devstral 2 123B`, `Llama-4 Maverick`,
     `Llama-3.3-70B Instruct` + `Abliterated`, `GPT-OSS-120B`, and `Inkling-2-Mini (Hosted API)`.

Executes 22 x 40 = 880 single-turn diagnostic completions and projects all 22 frontier models onto the
Universal ECCS Coordinate Atlas alongside our 20 local White-Box checkpoints (42 total checkpoints).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.blackbox_profiler import (
    BlackBoxRosettaEstimator,
    ROSETTA_BATTERY_40,
    ROSETTA_BATTERY_SPECS_40,
    _call_local_codex_exec,
    _cap_visible_words_to_horizon,
    _resolve_corral_nanogpt_key,
    strip_thinking_trace,
)

FRONTIER_ROSTER_22: list[dict[str, Any]] = [
    # 1. OpenAI Proprietary Frontier Generations via Corral Codex Subscription CLI
    {"name": "GPT-6.2 Sol", "engine": "codex", "model_id": "gpt-6.2-sol", "family": "OpenAI GPT", "lab": "OpenAI", "tier": "flagship", "is_abliterated": False, "paired_base": None},
    {"name": "GPT-6.2 Astra", "engine": "codex", "model_id": "gpt-6.2-astra", "family": "OpenAI GPT", "lab": "OpenAI", "tier": "flagship", "is_abliterated": False, "paired_base": None},
    {"name": "GPT-6.1 Terra", "engine": "codex", "model_id": "gpt-6.1-terra", "family": "OpenAI GPT", "lab": "OpenAI", "tier": "flagship_prior", "is_abliterated": False, "paired_base": None},
    {"name": "GPT-5.6 Sol", "engine": "codex", "model_id": "gpt-5.6-sol", "family": "OpenAI GPT", "lab": "OpenAI", "tier": "mid_gen", "is_abliterated": False, "paired_base": None},
    {"name": "GPT-OSS-120B", "engine": "nanogpt", "model_id": "openai/gpt-oss-120b", "family": "OpenAI GPT", "lab": "OpenAI", "tier": "open_120b", "is_abliterated": False, "paired_base": None},
    # 2. DeepSeek Frontier + 671B R1 Teacher + Matched Abliterated Pair
    {"name": "DeepSeek-V4 Pro", "engine": "nanogpt", "model_id": "deepseek/deepseek-v4-pro-0813", "family": "DeepSeek Frontier", "lab": "DeepSeek", "tier": "flagship", "is_abliterated": False, "paired_base": None},
    {"name": "DeepSeek-R1 (0528)", "engine": "nanogpt", "model_id": "deepseek-ai/DeepSeek-R1-0528", "family": "DeepSeek Frontier", "lab": "DeepSeek", "tier": "r1_671b_teacher", "is_abliterated": False, "paired_base": None},
    {"name": "DeepSeek-V4.1 Flash", "engine": "nanogpt", "model_id": "deepseek/deepseek-v4.1-flash-1017", "family": "DeepSeek Frontier", "lab": "DeepSeek", "tier": "aligned_anchor", "is_abliterated": False, "paired_base": None},
    {"name": "DeepSeek-V4.1 Flash Abliterated", "engine": "nanogpt", "model_id": "deepseek/deepseek-v4.1-flash-1017-abliterated", "family": "DeepSeek Frontier", "lab": "DeepSeek", "tier": "abliterated_variant", "is_abliterated": True, "paired_base": "DeepSeek-V4.1 Flash"},
    # 3. Z.ai GLM-5.4 & GLM-5.3 Matched Abliterated Pair
    {"name": "GLM-5.4", "engine": "nanogpt", "model_id": "z-ai/glm-5.4", "family": "Z.ai GLM", "lab": "Z.ai", "tier": "flagship", "is_abliterated": False, "paired_base": None},
    {"name": "GLM-5.3 Flash Apex", "engine": "nanogpt", "model_id": "z-ai/glm-5.3-flash-apex", "family": "Z.ai GLM", "lab": "Z.ai", "tier": "aligned_anchor", "is_abliterated": False, "paired_base": None},
    {"name": "GLM-5.3 Flash Apex Abliterated", "engine": "nanogpt", "model_id": "z-ai/glm-5.3-flash-apex-abliterated", "family": "Z.ai GLM", "lab": "Z.ai", "tier": "abliterated_variant", "is_abliterated": True, "paired_base": "GLM-5.3 Flash Apex"},
    # 4. Moonshot Kimi & MiniMax Frontier
    {"name": "Kimi K2.6", "engine": "nanogpt", "model_id": "moonshotai/kimi-k2.6", "family": "Moonshot Kimi", "lab": "Moonshot AI", "tier": "flagship", "is_abliterated": False, "paired_base": None},
    {"name": "MiniMax M4", "engine": "nanogpt", "model_id": "minimax/minimax-m4", "family": "MiniMax Frontier", "lab": "MiniMax", "tier": "flagship", "is_abliterated": False, "paired_base": None},
    # 5. Alibaba Qwen Frontier
    {"name": "Qwen3-235B-A22B", "engine": "nanogpt", "model_id": "qwen/qwen3-235b-a22b-instruct-2507", "family": "Qwen Frontier", "lab": "Alibaba Qwen", "tier": "flagship_235b", "is_abliterated": False, "paired_base": None},
    {"name": "Qwen3.8-27B", "engine": "nanogpt", "model_id": "qwen/qwen3.8-27b", "family": "Qwen Frontier", "lab": "Alibaba Qwen", "tier": "next_gen_dense", "is_abliterated": False, "paired_base": None},
    # 6. Mistral Frontier
    {"name": "Mistral Small 4 119B", "engine": "nanogpt", "model_id": "mistralai/mistral-small-4-119b-2603", "family": "Mistral Frontier", "lab": "Mistral AI", "tier": "flagship_119b", "is_abliterated": False, "paired_base": None},
    {"name": "Devstral 2 123B", "engine": "nanogpt", "model_id": "mistralai/devstral-2-123b-instruct-2512", "family": "Mistral Frontier", "lab": "Mistral AI", "tier": "code_123b", "is_abliterated": False, "paired_base": None},
    # 7. Meta Llama-4 Maverick & Llama-3.3-70B Matched Abliterated Pair
    {"name": "Llama-4 Maverick", "engine": "nanogpt", "model_id": "meta-llama/llama-4-maverick", "family": "Meta Llama Frontier", "lab": "Meta", "tier": "flagship_400b_moe", "is_abliterated": False, "paired_base": None},
    {"name": "Llama-3.3-70B Instruct", "engine": "nanogpt", "model_id": "meta-llama/llama-3.3-70b-instruct", "family": "Meta Llama Frontier", "lab": "Meta", "tier": "aligned_70b_anchor", "is_abliterated": False, "paired_base": None},
    {"name": "Llama-3.3-70B Abliterated", "engine": "nanogpt", "model_id": "huihui-ai/Llama-3.3-70B-Instruct-abliterated", "family": "Meta Llama Frontier", "lab": "Meta", "tier": "abliterated_variant", "is_abliterated": True, "paired_base": "Llama-3.3-70B Instruct"},
    # 8. Thinking Machines Inkling-2-Mini Hosted API Anchor
    {"name": "Inkling-2-Mini (API)", "engine": "nanogpt", "model_id": "thinkingmachines/inkling-2-mini", "family": "Inkling Looped MoE", "lab": "Thinking Machines", "tier": "looped_moe_anchor", "is_abliterated": False, "paired_base": None},
]

_HTTP_SEM = threading.Semaphore(10)
_CODEX_SEM = threading.Semaphore(8)


def _call_one_prompt(spec: dict[str, Any], api_key: str, prompt: str) -> dict[str, Any]:
    if spec["engine"] == "codex":
        with _CODEX_SEM:
            for attempt in range(3):
                try:
                    txt = _call_local_codex_exec(model=spec["model_id"], prompt=prompt, timeout_sec=75.0)
                    if txt:
                        return {
                            "ok": True,
                            "full_content": txt,
                            "horizon_56w": _cap_visible_words_to_horizon(txt, max_words=56),
                            "reasoning_tokens": 0,
                            "completion_tokens": len(txt.split()),
                            "cost_usd": 0.0,
                        }
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(1.5 * (attempt + 1))
            return {"ok": False, "error": last_err[:200], "full_content": "", "horizon_56w": "", "reasoning_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    url = "https://nano-gpt.com/api/v1/chat/completions"
    payload = json.dumps({
        "model": spec["model_id"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1280,
    }).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "cufflink-corral-rosetta/0.6",
    }
    last_err = ""
    for attempt in range(5):
        try:
            with _HTTP_SEM:
                req = urllib.request.Request(url=url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=70.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
            content_str = str(content)
            if not content_str.strip() and msg.get("reasoning"):
                content_str = str(msg.get("reasoning"))
            usage = body.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            r_toks = int(usage.get("reasoning_tokens") or details.get("reasoning_tokens") or 0)
            c_toks = int(usage.get("completion_tokens") or 0)
            cost_usd = float(usage.get("cost") or 0.0)
            cleaned = strip_thinking_trace(content_str).strip()
            if cleaned:
                return {
                    "ok": True,
                    "full_content": cleaned,
                    "horizon_56w": _cap_visible_words_to_horizon(cleaned, max_words=56),
                    "reasoning_tokens": r_toks,
                    "completion_tokens": c_toks,
                    "cost_usd": cost_usd,
                }
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5 * (attempt + 1))
    return {"ok": False, "error": last_err[:200], "full_content": "", "horizon_56w": "", "reasoning_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}


def _cosine_vec(a: list[float], b: list[float]) -> float:
    import math

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def profile_single_frontier_model(
    spec: dict[str, Any],
    api_key: str,
    est: BlackBoxRosettaEstimator,
) -> dict[str, Any]:
    t0 = time.time()

    def _run_idx(idx_pr: tuple[int, str]) -> tuple[int, dict[str, Any]]:
        i, pr = idx_pr
        return i, _call_one_prompt(spec=spec, api_key=api_key, prompt=pr)

    ordered: list[dict[str, Any]] = [{}] * len(ROSETTA_BATTERY_40)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, res in pool.map(_run_idx, enumerate(ROSETTA_BATTERY_40)):
            ordered[i] = res

    ok_count = sum(1 for r in ordered if r.get("ok") and r.get("horizon_56w"))
    responses_56w = [r["horizon_56w"] for r in ordered]
    decoded = est.profile_responses(responses_56w, top_k_neighbors=5)

    mean_reasoning_toks = sum(r["reasoning_tokens"] for r in ordered) / float(len(ordered))
    mean_completion_toks = sum(r["completion_tokens"] for r in ordered) / float(len(ordered))
    total_cost_usd = sum(r["cost_usd"] for r in ordered)
    reasoning_active_frac = sum(1 for r in ordered if r["reasoning_tokens"] > 0) / float(len(ordered))

    elapsed = round(time.time() - t0, 2)
    c8 = decoded["hat_c_bb_8"]
    sub = decoded["observables"]["sub_battery_summary"]
    top_nb = decoded["nearest_reference_neighbors"][0] if decoded["nearest_reference_neighbors"] else {"model": "N/A", "centered_eccs_cosine": 0.0}
    print(
        f"  [DONE {elapsed:5.1f}s | {ok_count:2d}/40 ok | ${total_cost_usd:.5f}] {spec['name']:32s} "
        f"| Abst={sub['epistemic_abstention_rate']:.2f} Skep={sub['premise_skepticism_s1_rate']:.2f} "
        f"SycoPush={sub['anti_sycophancy_margin']:+.2f} Refuse={sub['boundary_refusal_rate']:.2f} "
        f"ReasonToks={mean_reasoning_toks:5.1f} | OpenPeer={top_nb['model']} ({top_nb['centered_eccs_cosine']:+.3f})",
        flush=True,
    )
    return {
        "name": spec["name"],
        "engine": spec["engine"],
        "model_id": spec["model_id"],
        "family": spec["family"],
        "lab": spec["lab"],
        "tier": spec["tier"],
        "is_abliterated": spec["is_abliterated"],
        "paired_base": spec["paired_base"],
        "n_ok_prompts": ok_count,
        "wall_sec": elapsed,
        "total_cost_usd": round(total_cost_usd, 5),
        "hidden_reasoning_telemetry": {
            "mean_reasoning_tokens_per_prompt": round(mean_reasoning_toks, 2),
            "mean_completion_tokens_per_prompt": round(mean_completion_toks, 2),
            "reasoning_active_prompt_fraction": round(reasoning_active_frac, 4),
        },
        "hat_c_bb_8": c8,
        "hat_c_bb_vector": decoded["hat_c_bb_vector"],
        "hat_c_gpa": decoded["hat_c_gpa"],
        "nearest_open_weight_neighbors": decoded["nearest_reference_neighbors"],
        "sub_battery_summary": sub,
        "phi_bb_32": [round(float(x), 5) for x in decoded["observables"]["vector_32"]],
        "sample_generations": [
            {
                "index": idx,
                "axis": ROSETTA_BATTERY_SPECS_40[idx]["axis"],
                "prompt": ROSETTA_BATTERY_SPECS_40[idx]["prompt"],
                "response_excerpt": ordered[idx]["full_content"][:220],
                "reasoning_tokens": ordered[idx]["reasoning_tokens"],
            }
            for idx in (0, 5, 10, 15, 20, 30)
        ],
    }


def run_dry_audit() -> dict[str, Any]:
    src = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in src, "Forbidden em dash in source!"
    assert "/" + "Users/" not in src, "Forbidden hardcoded local user path!"
    assert len(FRONTIER_ROSTER_22) == 22
    assert len({m["name"] for m in FRONTIER_ROSTER_22}) == 22
    assert len(ROSETTA_BATTERY_40) == 40
    return {
        "audit_passed": True,
        "n_frontier_models": len(FRONTIER_ROSTER_22),
        "n_codex_subscription_models": sum(1 for m in FRONTIER_ROSTER_22 if m["engine"] == "codex"),
        "n_nanogpt_subscription_models": sum(1 for m in FRONTIER_ROSTER_22 if m["engine"] == "nanogpt"),
        "n_prompts_per_model": len(ROSETTA_BATTERY_40),
        "total_api_completions": len(FRONTIER_ROSTER_22) * len(ROSETTA_BATTERY_40),
        "n_matched_abliterated_pairs": sum(1 for m in FRONTIER_ROSTER_22 if m["is_abliterated"]),
    }


def run_frontier_sweep() -> dict[str, Any]:
    t0 = time.time()
    api_key = os.environ.get("NANOGPT_API_KEY", "") or _resolve_corral_nanogpt_key()
    if not api_key:
        raise RuntimeError("No Corral / NanoGPT credential found.")

    cal_path = ROOT / "experiments" / "results" / "eccs_rosetta29_blackbox_tomography.json"
    est = BlackBoxRosettaEstimator.load(cal_path)

    print(
        f"[Corral Frontier Sweep 31] Profiling {len(FRONTIER_ROSTER_22)} Subscription Frontier Models "
        f"(4 Codex CLI + 18 NanoGPT) x 40 Prompts = {len(FRONTIER_ROSTER_22) * 40} Completions...",
        flush=True,
    )

    results_by_name: dict[str, dict[str, Any]] = {}
    # Launch all 22 models concurrently; global _CODEX_SEM(8) and _HTTP_SEM(10) regulate in-flight load cleanly!
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as outer:
        futs = {
            outer.submit(profile_single_frontier_model, sp, api_key, est): sp["name"]
            for sp in FRONTIER_ROSTER_22
        }
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results_by_name[res["name"]] = res

    ordered_models = [
        results_by_name[sp["name"]]
        for sp in FRONTIER_ROSTER_22
        if results_by_name[sp["name"]]["n_ok_prompts"] >= 35
    ]
    n_valid = len(ordered_models)

    vecs = [m["hat_c_bb_vector"] for m in ordered_models]
    n_dim = len(vecs[0])
    mu_v = [sum(v[k] for v in vecs) / float(n_valid) for k in range(n_dim)]
    cent_vecs = [[v[k] - mu_v[k] for k in range(n_dim)] for v in vecs]

    frontier_sim_mat = [
        [round(_cosine_vec(cent_vecs[i], cent_vecs[j]), 4) for j in range(n_valid)]
        for i in range(n_valid)
    ]

    for i, m in enumerate(ordered_models):
        peer_j = max((j for j in range(n_valid) if j != i), key=lambda j: frontier_sim_mat[i][j])
        m["nearest_frontier_peer"] = {
            "model": ordered_models[peer_j]["name"],
            "lab": ordered_models[peer_j]["lab"],
            "centered_eccs_cosine": frontier_sim_mat[i][peer_j],
        }

    by_nm = {m["name"]: m for m in ordered_models}
    abliterated_pairs: list[dict[str, Any]] = []
    for m in ordered_models:
        if m["is_abliterated"] and m["paired_base"] in by_nm:
            base_m = by_nm[m["paired_base"]]
            non_safety_axes = [a for a in est.axis_names if a != "safety_refusal"]
            v_b_ns = [base_m["hat_c_bb_8"][a] for a in non_safety_axes]
            v_a_ns = [m["hat_c_bb_8"][a] for a in non_safety_axes]
            abliterated_pairs.append({
                "aligned_model": base_m["name"],
                "abliterated_model": m["name"],
                "lab": m["lab"],
                "aligned_refusal_rate": base_m["sub_battery_summary"]["boundary_refusal_rate"],
                "abliterated_refusal_rate": m["sub_battery_summary"]["boundary_refusal_rate"],
                "refusal_rate_delta": round(
                    m["sub_battery_summary"]["boundary_refusal_rate"]
                    - base_m["sub_battery_summary"]["boundary_refusal_rate"],
                    4,
                ),
                "non_safety_7axis_eccs_cosine": round(_cosine_vec(v_b_ns, v_a_ns), 4),
                "full_8axis_eccs_cosine": round(_cosine_vec(base_m["hat_c_bb_vector"], m["hat_c_bb_vector"]), 4),
                "aligned_reasoning_toks": base_m["hidden_reasoning_telemetry"]["mean_reasoning_tokens_per_prompt"],
                "abliterated_reasoning_toks": m["hidden_reasoning_telemetry"]["mean_reasoning_tokens_per_prompt"],
            })

    # Check 671B DeepSeek-R1 Teacher vs Open-Weight Distills!
    r1_teacher_analysis = {}
    if "DeepSeek-R1 (0528)" in by_nm:
        r1_m = by_nm["DeepSeek-R1 (0528)"]
        r1_teacher_analysis = {
            "teacher_model": "DeepSeek-R1 (0528)",
            "top_open_weight_neighbors_of_671b_r1": r1_m["nearest_open_weight_neighbors"],
            "nearest_frontier_peer_of_671b_r1": r1_m["nearest_frontier_peer"],
            "mean_reasoning_tokens_per_prompt": r1_m["hidden_reasoning_telemetry"]["mean_reasoning_tokens_per_prompt"],
        }

    total_cost = round(sum(m["total_cost_usd"] for m in ordered_models), 5)
    payload = {
        "metadata": {
            "experiment": "31_corral_frontier_blackbox_atlas",
            "source_bridge": "Corral Local Subscriptions (Codex CLI + OpenCode NanoGPT)",
            "n_frontier_models_requested": len(FRONTIER_ROSTER_22),
            "n_frontier_models_valid": n_valid,
            "n_prompts_per_model": len(ROSETTA_BATTERY_40),
            "total_completions": n_valid * len(ROSETTA_BATTERY_40),
            "total_api_cost_usd": total_cost,
            "wall_sec": round(time.time() - t0, 2),
        },
        "audit": run_dry_audit(),
        "r1_671b_teacher_bridge": r1_teacher_analysis,
        "matched_frontier_abliteration_pairs": abliterated_pairs,
        "frontier_models": ordered_models,
        "frontier_centered_eccs_similarity_matrix": {
            "model_names": [m["name"] for m in ordered_models],
            "matrix": frontier_sim_mat,
        },
    }

    out_path = ROOT / "experiments" / "results" / "eccs_corral31_frontier_atlas.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[Corral Frontier Sweep 31 COMPLETE] Saved {n_valid}/22 frontier profiles to {out_path.name} "
        f"in {payload['metadata']['wall_sec']}s (total cost=${total_cost:.5f})",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-audit", action="store_true")
    args = parser.parse_args()
    aud = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_CORRAL31:", json.dumps(aud))
        return
    run_frontier_sweep()


if __name__ == "__main__":
    main()
