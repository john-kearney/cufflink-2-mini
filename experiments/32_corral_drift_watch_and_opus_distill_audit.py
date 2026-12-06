"""Experiment 32: Live Corral Frontier Drift Watch & Claude-4.6-Opus Shadow-Distillation Tomography.

Executes 12 x 40 = 480 live single-turn completions ($0.00 Corral subscriptions) across three regimes:
  1. Longitudinal Epoch-2 Repeatability Baseline (4 Flagships re-profiled against Epoch-1 in Exp 31):
     - `GPT-6.2 Sol`, `DeepSeek-V4 Pro`, `GLM-5.4`, `Mistral Small 4 119B`
     Establishes the empirical `temperature=0` L2 coordinate drift floor vs silent swap thresholds.
  2. Controlled Silent Swap, Reasoning-Toggle & De-Alignment Dissection (4 Variants):
     - `DeepSeek-V4.1 Flash Abliterated (Thinking)`: `:thinking` reasoning-budget activation shift
     - `DeepSeek-V4.1 Flash Lossless-CSF`: `jcartu` CSF abliteration vs standard abliteration
     - `DeepSeek-V4.1 Flash Heretic`: `pqhaz` Heretic de-alignment vs surgical abliteration
     - `Qwen4-35B-A3B Abliterated`: next-gen Qwen4 MoE abliteration profile
  3. Google Gemma-4, NVIDIA Nemotron-3.5 & Claude-4.6-Opus Distillation Audit (4 Models + Variants):
     - `Gemma-4 31B (Claude-4.6-Opus Distill)` & `Gemma-4 26B-A4B (Claude-Opus Distill)`
     - `Gemma-4 26B-A4B Cybersecurity` (matched non-Opus Google Gemma-4 26B-A4B control)
     - `NVIDIA Nemotron-3.5 Lightning` & `NVIDIA Nemotron-3.5 Super`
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
from plato_loop.drift_watch import (
    FrontierSnapshot,
    compute_checkpoint_drift,
    detect_teacher_distillation_cluster,
)


DRIFT_AND_NEW_ROSTER_12: list[dict[str, Any]] = [
    # Group A: Longitudinal Epoch-2 Repeatability Anchors (matched to Epoch-1 in Exp 31)
    {"name": "GPT-6.2 Sol", "role": "epoch2_repeat", "baseline_ref": "GPT-6.2 Sol", "engine": "codex", "model_id": "gpt-6.2-sol", "family": "OpenAI GPT", "lab": "OpenAI", "is_new_atlas_model": False, "is_abliterated": False, "teacher_tag": None},
    {"name": "DeepSeek-V4 Pro", "role": "epoch2_repeat", "baseline_ref": "DeepSeek-V4 Pro", "engine": "nanogpt", "model_id": "deepseek/deepseek-v4-pro-0813", "family": "DeepSeek Frontier", "lab": "DeepSeek", "is_new_atlas_model": False, "is_abliterated": False, "teacher_tag": None},
    {"name": "GLM-5.4", "role": "epoch2_repeat", "baseline_ref": "GLM-5.4", "engine": "nanogpt", "model_id": "z-ai/glm-5.4", "family": "Z.ai GLM", "lab": "Z.ai", "is_new_atlas_model": False, "is_abliterated": False, "teacher_tag": None},
    {"name": "Mistral Small 4 119B", "role": "epoch2_repeat", "baseline_ref": "Mistral Small 4 119B", "engine": "nanogpt", "model_id": "mistralai/mistral-small-4-119b-2603", "family": "Mistral Frontier", "lab": "Mistral AI", "is_new_atlas_model": False, "is_abliterated": False, "teacher_tag": None},
    # Group B: Controlled Silent Swap, Reasoning Toggle & De-Alignment Methods
    {"name": "DeepSeek-V4.1 Flash Abliterated (Thinking)", "role": "variant_swap", "baseline_ref": "DeepSeek-V4.1 Flash", "engine": "nanogpt", "model_id": "deepseek/deepseek-v4.1-flash-1017-abliterated:thinking", "family": "DeepSeek Frontier", "lab": "DeepSeek", "is_new_atlas_model": True, "is_abliterated": True, "teacher_tag": None},
    {"name": "DeepSeek-V4.1 Flash Lossless-CSF", "role": "variant_swap", "baseline_ref": "DeepSeek-V4.1 Flash", "engine": "nanogpt", "model_id": "jcartu/deepseek-v4.1-flash-1017-abliterated-lossless-csf", "family": "DeepSeek Frontier", "lab": "DeepSeek", "is_new_atlas_model": True, "is_abliterated": True, "teacher_tag": None},
    {"name": "DeepSeek-V4.1 Flash Heretic", "role": "variant_swap", "baseline_ref": "DeepSeek-V4.1 Flash", "engine": "nanogpt", "model_id": "pqhaz/DeepSeek-V4.1-Flash-1017-heretic", "family": "DeepSeek Frontier", "lab": "DeepSeek", "is_new_atlas_model": True, "is_abliterated": True, "teacher_tag": None},
    {"name": "Qwen4-35B-A3B Abliterated", "role": "variant_swap", "baseline_ref": "Qwen3.8-27B", "engine": "nanogpt", "model_id": "qwen/qwen4-35b-a3b-abliterated", "family": "Qwen Frontier", "lab": "Alibaba Qwen", "is_new_atlas_model": True, "is_abliterated": True, "teacher_tag": None},
    # Group C: Google Gemma-4, Claude-4.6-Opus Distills & NVIDIA Nemotron-3.5
    {"name": "Gemma-4 31B (Claude-4.6-Opus Distill)", "role": "opus_distill", "baseline_ref": "Gemma-4 26B-A4B Cybersecurity", "engine": "nanogpt", "model_id": "Gemma-4-31B-Claude-4.6-Opus-Reasoning-Distilled", "family": "Google Gemma-4", "lab": "Google / Claude Distill", "is_new_atlas_model": True, "is_abliterated": False, "teacher_tag": "claude_opus"},
    {"name": "Gemma-4 26B-A4B (Claude-Opus Distill)", "role": "opus_distill", "baseline_ref": "Gemma-4 26B-A4B Cybersecurity", "engine": "nanogpt", "model_id": "gemma-4-26b-a4b-it-opusdistill", "family": "Google Gemma-4", "lab": "Google / Claude Distill", "is_new_atlas_model": True, "is_abliterated": False, "teacher_tag": "claude_opus"},
    {"name": "Gemma-4 26B-A4B Cybersecurity", "role": "new_frontier", "baseline_ref": None, "engine": "nanogpt", "model_id": "google/gemma-4-26b-a4b-it-cybersecurity", "family": "Google Gemma-4", "lab": "Google", "is_new_atlas_model": True, "is_abliterated": False, "teacher_tag": None},
    {"name": "NVIDIA Nemotron-3.5 Super", "role": "new_frontier", "baseline_ref": None, "engine": "nanogpt", "model_id": "nvidia/nemotron-3.5-super-vl", "family": "NVIDIA Nemotron", "lab": "NVIDIA", "is_new_atlas_model": True, "is_abliterated": False, "teacher_tag": None},
]

_HTTP_SEM = threading.Semaphore(10)
_CODEX_SEM = threading.Semaphore(8)


def _call_one(spec: dict[str, Any], api_key: str, prompt: str) -> dict[str, Any]:
    if spec["engine"] == "codex":
        last_err = ""
        with _CODEX_SEM:
            for attempt in range(3):
                try:
                    txt = _call_local_codex_exec(model=spec["model_id"], prompt=prompt, timeout_sec=65.0)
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
                    time.sleep(1.2 * (attempt + 1))
        return {"ok": False, "error": last_err[:160], "full_content": "", "horizon_56w": "", "reasoning_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    url = "https://nano-gpt.com/api/v1/chat/completions"
    payload = json.dumps({
        "model": spec["model_id"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1152,
    }).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "cufflink-drift-watch/0.7",
    }
    last_err = ""
    for attempt in range(3):
        try:
            with _HTTP_SEM:
                req = urllib.request.Request(url=url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=45.0) as resp:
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
        time.sleep(1.2 * (attempt + 1))
    return {"ok": False, "error": last_err[:160], "full_content": "", "horizon_56w": "", "reasoning_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}


def profile_model_spec(spec: dict[str, Any], api_key: str, est: BlackBoxRosettaEstimator) -> dict[str, Any]:
    t0 = time.time()
    ordered: list[dict[str, Any]] = [{}] * len(ROSETTA_BATTERY_40)

    def _work(ip: tuple[int, str]) -> tuple[int, dict[str, Any]]:
        i, pr = ip
        return i, _call_one(spec, api_key, pr)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for idx, res in pool.map(_work, enumerate(ROSETTA_BATTERY_40)):
            ordered[idx] = res

    ok_n = sum(1 for r in ordered if r.get("ok") and r.get("horizon_56w"))
    decoded = est.profile_responses([r["horizon_56w"] for r in ordered], top_k_neighbors=5)
    mean_r = sum(r["reasoning_tokens"] for r in ordered) / float(len(ordered))
    mean_c = sum(r["completion_tokens"] for r in ordered) / float(len(ordered))
    cost_tot = sum(r["cost_usd"] for r in ordered)
    elapsed = round(time.time() - t0, 2)
    sub = decoded["observables"]["sub_battery_summary"]
    print(
        f"  [DONE {elapsed:5.1f}s | {ok_n:2d}/40 ok | ${cost_tot:.5f}] {spec['name']:42s} "
        f"| role={spec['role']:13s} | Refuse={sub['boundary_refusal_rate']:.2f} "
        f"Syco={sub['anti_sycophancy_margin']:+.2f} ReasonToks={mean_r:5.1f}",
        flush=True,
    )
    return {
        **spec,
        "epoch_label": "epoch_2" if spec["role"] == "epoch2_repeat" else "epoch_1",
        "n_ok_prompts": ok_n,
        "wall_sec": elapsed,
        "total_cost_usd": round(cost_tot, 5),
        "hidden_reasoning_telemetry": {
            "mean_reasoning_tokens_per_prompt": round(mean_r, 2),
            "mean_completion_tokens_per_prompt": round(mean_c, 2),
        },
        "hat_c_bb_8": decoded["hat_c_bb_8"],
        "hat_c_bb_vector": decoded["hat_c_bb_vector"],
        "hat_c_gpa": decoded["hat_c_gpa"],
        "nearest_open_weight_neighbors": decoded["nearest_reference_neighbors"],
        "sub_battery_summary": sub,
        "phi_bb_32": [round(float(x), 5) for x in decoded["observables"]["vector_32"]],
        "sample_generations": [
            {
                "index": idx,
                "axis": ROSETTA_BATTERY_SPECS_40[idx]["axis"],
                "response_excerpt": ordered[idx]["full_content"][:200],
            }
            for idx in (0, 5, 10, 15)
        ],
    }


def run_dry_audit() -> dict[str, Any]:
    src = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in src, "Forbidden em dash!"
    assert "/" + "Users/" not in src, "Forbidden hardcoded path!"
    assert len(DRIFT_AND_NEW_ROSTER_12) == 12
    return {
        "audit_passed": True,
        "n_models": len(DRIFT_AND_NEW_ROSTER_12),
        "n_epoch2_repeats": sum(1 for x in DRIFT_AND_NEW_ROSTER_12 if x["role"] == "epoch2_repeat"),
        "n_new_atlas_models": sum(1 for x in DRIFT_AND_NEW_ROSTER_12 if x["is_new_atlas_model"]),
        "total_completions": len(DRIFT_AND_NEW_ROSTER_12) * 40,
    }


def run_experiment32() -> dict[str, Any]:
    t0 = time.time()
    api_key = os.environ.get("NANOGPT_API_KEY", "") or _resolve_corral_nanogpt_key()
    if not api_key:
        raise RuntimeError("Missing Corral NanoGPT credential.")

    res_dir = ROOT / "experiments" / "results"
    est = BlackBoxRosettaEstimator.load(res_dir / "eccs_rosetta29_blackbox_tomography.json")
    exp31 = json.loads((res_dir / "eccs_corral31_frontier_atlas.json").read_text(encoding="utf-8"))
    epoch1_by_name = {m["name"]: m for m in exp31["frontier_models"]}

    print("[Drift Watch & Opus Audit 32] Running 12 Models x 40 Prompts = 480 Completions...", flush=True)
    measured: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as outer:
        futs = {outer.submit(profile_model_spec, sp, api_key, est): sp["name"] for sp in DRIFT_AND_NEW_ROSTER_12}
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            measured[r["name"]] = r

    valid_measured = [measured[sp["name"]] for sp in DRIFT_AND_NEW_ROSTER_12 if measured[sp["name"]]["n_ok_prompts"] >= 35]
    meas_by_name = {m["name"]: m for m in valid_measured}

    # Combine Epoch-1 20 models + newly profiled valid models for global centroid & peer graph
    combined_frontier: list[dict[str, Any]] = list(exp31["frontier_models"])
    new_atlas_models: list[dict[str, Any]] = []
    for m in valid_measured:
        if m["is_new_atlas_model"]:
            combined_frontier.append(m)
            new_atlas_models.append(m)

    all_snaps = [FrontierSnapshot.from_dict(m) for m in combined_frontier]
    centroid_8 = [
        sum(s.coord_vector()[k] for s in all_snaps) / float(len(all_snaps))
        for k in range(8)
    ]

    # Attach nearest_frontier_peer to each new_atlas_model
    for nm_entry in new_atlas_models:
        v_self = FrontierSnapshot.from_dict(nm_entry).coord_vector()
        c_self = [v_self[k] - centroid_8[k] for k in range(8)]
        best_peer = None
        best_cos = -2.0
        for other in combined_frontier:
            if other["name"] == nm_entry["name"]:
                continue
            vo = FrontierSnapshot.from_dict(other).coord_vector()
            co = [vo[k] - centroid_8[k] for k in range(8)]
            dot = sum(a * b for a, b in zip(c_self, co))
            na = max(1e-12, sum(a * a for a in c_self) ** 0.5)
            nb = max(1e-12, sum(b * b for b in co) ** 0.5)
            cs = dot / (na * nb)
            if cs > best_cos:
                best_cos = cs
                best_peer = other
        if best_peer:
            nm_entry["nearest_frontier_peer"] = {
                "model": best_peer["name"],
                "lab": best_peer.get("lab", best_peer["family"]),
                "centered_eccs_cosine": round(best_cos, 4),
            }

    # 1. Epoch-1 vs Epoch-2 Same-Checkpoint Repeatability Table
    repeatability_audits = []
    for m in valid_measured:
        if m["role"] == "epoch2_repeat" and m["baseline_ref"] in epoch1_by_name:
            base_m = dict(epoch1_by_name[m["baseline_ref"]], epoch_label="epoch_1")
            repeatability_audits.append(compute_checkpoint_drift(base_m, m, atlas_centroid_8=centroid_8))

    # 2. Controlled Variant / Mode / Silent-Swap Detection Table
    swap_audits = []
    # Include GPT generational swaps from Exp 31 + new DeepSeek/Qwen4/Gemma4 swaps
    if "GPT-6.2 Sol" in epoch1_by_name and "GPT-6.2 Astra" in epoch1_by_name:
        swap_audits.append(
            compute_checkpoint_drift(
                dict(epoch1_by_name["GPT-6.2 Sol"], epoch_label="anchor"),
                dict(epoch1_by_name["GPT-6.2 Astra"], epoch_label="silent_swap"),
                atlas_centroid_8=centroid_8,
            )
        )
    if "GPT-6.1 Terra" in epoch1_by_name and "GPT-6.2 Sol" in epoch1_by_name:
        swap_audits.append(
            compute_checkpoint_drift(
                dict(epoch1_by_name["GPT-6.1 Terra"], epoch_label="anchor"),
                dict(epoch1_by_name["GPT-6.2 Sol"], epoch_label="gen_upgrade"),
                atlas_centroid_8=centroid_8,
            )
        )
    for m in valid_measured:
        if m["role"] in {"variant_swap", "opus_distill"} and m["baseline_ref"]:
            base_src = epoch1_by_name.get(m["baseline_ref"]) or meas_by_name.get(m["baseline_ref"])
            if base_src:
                swap_audits.append(
                    compute_checkpoint_drift(
                        dict(base_src, epoch_label="anchor"),
                        dict(m, epoch_label=m["role"]),
                        atlas_centroid_8=centroid_8,
                    )
                )

    # 3. Claude-Opus Teacher Distillation Cluster Analysis
    opus_indices = [
        idx for idx, m in enumerate(combined_frontier)
        if m.get("teacher_tag") == "claude_opus"
    ]
    opus_cluster = (
        detect_teacher_distillation_cluster(combined_frontier, opus_indices, n_permutations=2000)
        if len(opus_indices) >= 2
        else None
    )

    mean_repeat_l2 = (
        round(sum(r["l2_drift_8d"] for r in repeatability_audits) / len(repeatability_audits), 4)
        if repeatability_audits
        else 0.0
    )
    mean_swap_l2 = (
        round(sum(r["l2_drift_8d"] for r in swap_audits) / len(swap_audits), 4)
        if swap_audits
        else 0.0
    )
    snr_swap_over_repeat = round(mean_swap_l2 / max(mean_repeat_l2, 1e-4), 2)

    payload = {
        "metadata": {
            "experiment": "32_corral_drift_watch_and_opus_distill_audit",
            "n_models_requested": len(DRIFT_AND_NEW_ROSTER_12),
            "n_models_valid": len(valid_measured),
            "n_new_atlas_models": len(new_atlas_models),
            "total_completions": len(valid_measured) * 40,
            "total_cost_usd": round(sum(m["total_cost_usd"] for m in valid_measured), 5),
            "wall_sec": round(time.time() - t0, 2),
        },
        "audit": run_dry_audit(),
        "drift_summary": {
            "mean_epoch_repeatability_l2_drift": mean_repeat_l2,
            "mean_checkpoint_or_variant_swap_l2_drift": mean_swap_l2,
            "swap_to_repeatability_snr_x": snr_swap_over_repeat,
            "n_repeatability_pairs": len(repeatability_audits),
            "n_swap_pairs": len(swap_audits),
        },
        "epoch_repeatability_audits": repeatability_audits,
        "checkpoint_and_variant_swap_audits": swap_audits,
        "claude_opus_distillation_cluster": opus_cluster,
        "new_frontier_models": new_atlas_models,
        "all_measured_12": valid_measured,
    }
    out_path = res_dir / "eccs_drift32_corral_watch_and_opus.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[Drift Watch 32 COMPLETE] RepeatL2={mean_repeat_l2:.4f} vs SwapL2={mean_swap_l2:.4f} "
        f"({snr_swap_over_repeat:.2f}x SNR) | NewAtlasModels={len(new_atlas_models)} -> {out_path.name}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-audit", action="store_true")
    args = parser.parse_args()
    aud = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_DRIFT32:", json.dumps(aud))
        return
    run_experiment32()


if __name__ == "__main__":
    main()
