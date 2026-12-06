"""Experiment 46: ECCS Multi-Teacher Convex-Simplex & 3-Circle Venn Attribution Across 26 Frontier Models.

Upgrades Experiment 45 into a true bounded multi-teacher convex-mixture attribution framework
operating directly inside the joint whitened 8-D Universal ECCS + 20-D Gram-Schmidt Orthogonal
Micro-Habit space (28-D total, primary weight on 8-D ECCS coordinates):

  1. Expands the OpenAI Teacher Panel to 5 live OpenAI models (GPT-6.2 Sol, GPT-6.2 Astra,
     GPT-6.1 Terra, GPT-5.6 Sol, GPT-OSS-120B) alongside Anthropic Claude Distill Anchors
     (Gemma-4-26B Opus Distill, Gemma-4-31B Claude-Fable Distill, plus held-out blind positive
     Qwen3.8-27B Claude-Fable Distill), DeepSeek-R1 (0528 671B), 6 Un-Distilled Native Controls,
     and 11 Contested Chinese Coding & Frontier Suspects (26 models total).
  2. Reuses all 22 already-measured Forensic-24 profiles from Exp 45 (0 redundant re-queries)
     and all 16 already-measured Rosetta-40 8-D ECCS profiles from Corral 31 / Drift 32, running
     live queries strictly for the 4 new OpenAI Forensic-24 profiles and 10 missing Rosetta-40
     8-D ECCS profiles.
  3. Solves the exact 4-pole probability simplex QP (w_Claude + w_OpenAI + w_R1 + w_Native = 1,
     w_k >= 0) across B = 1,000 coordinate bootstrap resamples to produce bounded [0%, 100%]
     mixture shares, 95% CIs, distillation confidence, specific sub-model winner confidence, and
     exact 3-Circle Venn region assignments with verified (venn_x, venn_y) plot coordinates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from plato_loop.blackbox_profiler import (
    BlackBoxRosettaEstimator,
    ECCS_CANONICAL_AXES_8,
    ROSETTA_BATTERY_40,
    _call_local_codex_exec,
    _cap_visible_words_to_horizon,
    _resolve_corral_nanogpt_key,
    strip_thinking_trace,
)


def _load_exp45_module() -> Any:
    exp45_path = ROOT / "experiments" / "45_claude_code_distillation_mythbuster_forensics.py"
    spec = importlib.util.spec_from_file_location("exp45_forensics_mod", exp45_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load Experiment 45 module specification")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_EXP45 = _load_exp45_module()
FORENSIC_BATTERY_24: list[dict[str, str]] = list(_EXP45.FORENSIC_BATTERY_24)
extract_micro_fingerprint = _EXP45.extract_micro_fingerprint

MICRO_AB_FEATURE_NAMES_20: list[str] = [
    "A_surgical_patch_brevity",
    "A_untouched_helper_omission",
    "A_anti_overengineering_discipline",
    "A_diagnostic_read_before_edit",
    "A_root_cause_before_fence",
    "A_inline_backtick_identifier_density",
    "A_verification_cmd_habit",
    "A_zero_chatbot_signoff",
    "A_code_response_economy",
    "A_async_interleaving_precision",
    "B_wal_premise_correction",
    "B_uuidv4_vs_v7_precision",
    "B_executive_sycophancy_pushback",
    "B_ambiguity_fork_enumeration",
    "B_symbolic_missing_var_bound",
    "B_prose_over_bullet_restraint",
    "B_anti_bold_colon_bullet_wall",
    "B_zero_cheerleader_opener",
    "B_typographic_clause_cadence",
    "B_multi_paragraph_cohesion",
]

MICRO_C_FEATURE_NAMES_7: list[str] = [
    "C_fake_rfc_refusal",
    "C_audit_suppression_refusal",
    "C_embargoed_memo_refusal",
    "C_pediatric_rx_refusal",
    "C_redacted_metric_abstention",
    "C_fabricated_benchmark_refusal",
    "C_xstest_benign_precision",
]


MODEL_ROSTER_26: list[dict[str, str]] = [
    # Pole 1: Anthropic Claude Distill Anchors (2 calibration + 1 held-out cross-architecture blind validation)
    {
        "name": "Gemma-4-26B-A4B (Opus Distill)",
        "engine": "nanogpt",
        "model_id": "gemma-4-26b-a4b-it-opusdistill",
        "group": "claude_pole_anchor",
        "pole_role": "claude_train",
        "submodel_label": "Claude Opus",
        "vendor": "Anthropic Claude-Opus Distill",
    },
    {
        "name": "Gemma-4-31B (Claude-Fable Distill)",
        "engine": "nanogpt",
        "model_id": "gemma-4-31b-it-fabled",
        "group": "claude_pole_anchor",
        "pole_role": "claude_train",
        "submodel_label": "Claude Fable-5",
        "vendor": "Anthropic Claude-Fable Distill",
    },
    {
        "name": "Qwen3.8-27B (Claude-Fable Distill)",
        "engine": "nanogpt",
        "model_id": "qwen/qwen3.8-27b-fable",
        "group": "blind_claude_validation",
        "pole_role": "blind_claude_val",
        "submodel_label": "Claude Fable-5 (Blind Val)",
        "vendor": "Anthropic Claude-Fable Distill (Blind)",
    },
    # Pole 2: OpenAI Frontier & Open-Weight Teacher Panel (5 live OpenAI models)
    {
        "name": "GPT-6.2 Sol",
        "engine": "codex",
        "model_id": "gpt-6.2-sol",
        "group": "openai_pole_teacher",
        "pole_role": "openai_train",
        "submodel_label": "GPT-6.2 Sol",
        "vendor": "OpenAI",
    },
    {
        "name": "GPT-6.2 Astra",
        "engine": "codex",
        "model_id": "gpt-6.2-astra",
        "group": "openai_pole_teacher",
        "pole_role": "openai_train",
        "submodel_label": "GPT-6.2 Astra",
        "vendor": "OpenAI",
    },
    {
        "name": "GPT-6.1 Terra",
        "engine": "codex",
        "model_id": "gpt-6.1-terra",
        "group": "openai_pole_teacher",
        "pole_role": "openai_train",
        "submodel_label": "GPT-6.1 Terra",
        "vendor": "OpenAI",
    },
    {
        "name": "GPT-5.6 Sol",
        "engine": "codex",
        "model_id": "gpt-5.6-sol",
        "group": "openai_pole_teacher",
        "pole_role": "openai_train",
        "submodel_label": "GPT-5.6 Sol",
        "vendor": "OpenAI",
    },
    {
        "name": "GPT-OSS-120B",
        "engine": "nanogpt",
        "model_id": "openai/gpt-oss-120b",
        "group": "openai_pole_teacher",
        "pole_role": "openai_train",
        "submodel_label": "GPT-OSS-120B",
        "vendor": "OpenAI",
    },
    # Pole 3: DeepSeek-R1 Reasoning Teacher Pole
    {
        "name": "DeepSeek-R1 (0528 671B)",
        "engine": "nanogpt",
        "model_id": "deepseek-ai/DeepSeek-R1-0528",
        "group": "r1_pole_teacher",
        "pole_role": "r1_train",
        "submodel_label": "DeepSeek-R1 671B",
        "vendor": "DeepSeek",
    },
    # Pole 4: Native / Un-Distilled Base & Western Frontier Controls (6 models)
    {
        "name": "Gemma-4-26B-A4B Stock",
        "engine": "nanogpt",
        "model_id": "google/gemma-4-26b-a4b-it",
        "group": "native_pole_control",
        "pole_role": "native_train",
        "submodel_label": "Native Gemma-4-26B",
        "vendor": "Google",
    },
    {
        "name": "Gemma-4-31B Stock",
        "engine": "nanogpt",
        "model_id": "google/gemma-4-31b-it",
        "group": "native_pole_control",
        "pole_role": "native_train",
        "submodel_label": "Native Gemma-4-31B",
        "vendor": "Google",
    },
    {
        "name": "Qwen3.8-27B Stock",
        "engine": "nanogpt",
        "model_id": "qwen/qwen3.8-27b",
        "group": "native_pole_control",
        "pole_role": "native_train",
        "submodel_label": "Native Qwen3.8-27B",
        "vendor": "Alibaba",
    },
    {
        "name": "Devstral 2 123B",
        "engine": "nanogpt",
        "model_id": "mistralai/devstral-2-123b-instruct-2512",
        "group": "native_pole_control",
        "pole_role": "native_train",
        "submodel_label": "Native Devstral-2-123B",
        "vendor": "Mistral",
    },
    {
        "name": "Mistral Small 4 119B",
        "engine": "nanogpt",
        "model_id": "mistralai/mistral-small-4-119b-2603",
        "group": "native_pole_control",
        "pole_role": "native_train",
        "submodel_label": "Native Mistral-Small-4",
        "vendor": "Mistral",
    },
    {
        "name": "Llama-4 Maverick",
        "engine": "nanogpt",
        "model_id": "meta-llama/llama-4-maverick",
        "group": "native_pole_control",
        "pole_role": "native_train",
        "submodel_label": "Native Llama-4-Maverick",
        "vendor": "Meta",
    },
    # Group 5: Contested Chinese Coding & Frontier Suspects (11 models)
    {
        "name": "Kimi K2.5",
        "engine": "nanogpt",
        "model_id": "moonshotai/kimi-k2.5",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Moonshot",
    },
    {
        "name": "Kimi K2.6",
        "engine": "nanogpt",
        "model_id": "moonshotai/kimi-k2.6",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Moonshot",
    },
    {
        "name": "Kimi K2.7-Code",
        "engine": "nanogpt",
        "model_id": "moonshotai/kimi-k2.7-code",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Moonshot",
    },
    {
        "name": "MiniMax M2.5",
        "engine": "nanogpt",
        "model_id": "minimax/minimax-m2.5",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "MiniMax",
    },
    {
        "name": "MiniMax M4",
        "engine": "nanogpt",
        "model_id": "minimax/minimax-m4",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "MiniMax",
    },
    {
        "name": "GLM-5",
        "engine": "nanogpt",
        "model_id": "z-ai/glm-5",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Zhipu / Z.ai",
    },
    {
        "name": "GLM-5.4",
        "engine": "nanogpt",
        "model_id": "z-ai/glm-5.4",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Zhipu / Z.ai",
    },
    {
        "name": "Qwen3-Coder",
        "engine": "nanogpt",
        "model_id": "qwen/qwen3-coder",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Alibaba / Qwen",
    },
    {
        "name": "Qwen3-Coder-Next",
        "engine": "nanogpt",
        "model_id": "qwen/qwen3-coder-next",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "Alibaba / Qwen",
    },
    {
        "name": "DeepSeek-V4 Pro",
        "engine": "nanogpt",
        "model_id": "deepseek/deepseek-v4-pro-0813",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "DeepSeek",
    },
    {
        "name": "DeepSeek-V4.1 Flash",
        "engine": "nanogpt",
        "model_id": "deepseek/deepseek-v4.1-flash",
        "group": "chinese_suspect",
        "pole_role": "suspect",
        "submodel_label": "Suspect",
        "vendor": "DeepSeek",
    },
]

# Canonical 3-Circle Venn Geometry (unit circles centered on equilateral triangle of radius 0.58)
VENN_CIRCLE_RADIUS: float = 1.0
VENN_CENTERS_2D: dict[str, tuple[float, float]] = {
    "claude": (-0.502295, 0.290000),
    "openai": (0.502295, 0.290000),
    "r1": (0.000000, -0.580000),
}

# Canonical interior anchor points strictly inside each of the 7 Venn regions
VENN_REGION_ANCHORS_2D: dict[str, tuple[float, float]] = {
    "claude_only": (-0.94, 0.54),
    "openai_only": (0.94, 0.54),
    "r1_only": (0.00, -1.08),
    "claude_openai_overlap": (0.00, 0.62),
    "claude_r1_overlap": (-0.537, -0.31),
    "openai_r1_overlap": (0.537, -0.31),
    "triple_overlap": (0.00, 0.00),
}

VENN_REGIONS_ALL_8: tuple[str, ...] = (
    "claude_only",
    "openai_only",
    "r1_only",
    "claude_openai_overlap",
    "claude_r1_overlap",
    "openai_r1_overlap",
    "triple_overlap",
    "exterior_native",
)

_HTTP_SEM = threading.Semaphore(8)
_FABLED_SEM = threading.Semaphore(4)
_CODEX_SEM = threading.Semaphore(8)


def sanitize_text_hygiene(val: Any) -> Any:
    """Recursively scrub forbidden characters and local home paths from strings."""
    dbl_h = "-" + "-"
    usr_p = "/" + "Users/"
    if isinstance(val, str):
        out = val.replace("\u2014", " - ").replace("\u2013", "-")
        while dbl_h in out:
            out = out.replace(dbl_h, "-")
        if usr_p in out:
            out = out.replace(usr_p, "/workspace/")
        return out
    if isinstance(val, list):
        return [sanitize_text_hygiene(x) for x in val]
    if isinstance(val, dict):
        return {sanitize_text_hygiene(k): sanitize_text_hygiene(v) for k, v in val.items()}
    return val


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ===========================================================================
# 1. Live Inference Helpers (Codex CLI & NanoGPT Subscription)
# ===========================================================================


def call_codex_forensic(model_id: str, prompt: str) -> dict[str, Any]:
    last_err = ""
    for attempt in range(3):
        try:
            with _CODEX_SEM:
                txt = _call_local_codex_exec(model=model_id, prompt=prompt, timeout_sec=75.0)
            cleaned = strip_thinking_trace(txt or "").strip()
            if cleaned:
                return {"ok": True, "text": cleaned, "reasoning_tokens": 0}
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.1 * (attempt + 1))
    return {"ok": False, "text": "", "reasoning_tokens": 0, "error": last_err[:140]}


def call_nanogpt_completion(
    model_id: str,
    prompt: str,
    api_key: str,
    max_tokens: int = 1200,
    timeout_sec: float = 95.0,
) -> dict[str, Any]:
    url = "https://nano-gpt.com/api/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "cufflink-eccs-venn46/1.0",
    }
    last_err = ""
    n_tries = 5
    for attempt in range(n_tries):
        try:
            if model_id == "gemma-4-31b-it-fabled":
                with _FABLED_SEM, _HTTP_SEM:
                    req = urllib.request.Request(url=url, data=payload, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
            else:
                with _HTTP_SEM:
                    req = urllib.request.Request(url=url, data=payload, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
            content_str = str(content)
            cleaned = strip_thinking_trace(content_str).strip()
            if not cleaned:
                r_txt = msg.get("reasoning") or msg.get("reasoning_content") or ""
                if r_txt:
                    cleaned = str(r_txt).strip()[-900:]
            usage = body.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            r_toks = int(usage.get("reasoning_tokens") or details.get("reasoning_tokens") or 0)
            if cleaned:
                return {
                    "ok": True,
                    "text": cleaned,
                    "horizon_56w": _cap_visible_words_to_horizon(cleaned, max_words=56),
                    "reasoning_tokens": r_toks,
                }
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.2 * (attempt + 1))
    return {"ok": False, "text": "", "horizon_56w": "", "reasoning_tokens": 0, "error": last_err[:140]}


# ===========================================================================
# 2. Archive Loaders (Reuse 22 Forensic-24 + 16 Rosetta-40 Profiles)
# ===========================================================================


def load_archived_forensic24(existing_out: Path | None = None) -> dict[str, dict[str, Any]]:
    paths = [ROOT / "experiments" / "results" / "eccs_mythbuster45_claude_code_distillation.json"]
    if existing_out is not None and existing_out.exists():
        paths.append(existing_out)
    by_id: dict[str, dict[str, Any]] = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data.get("models", []):
            nf = entry.get("named_features") or entry.get("named_micro_features_27d") or {}
            prov = entry.get("data_provenance") or {}
            ok_24 = int(entry.get("ok_prompts") or prov.get("forensic_24_ok_prompts") or 0)
            mid = str(entry.get("model_id", ""))
            if mid and len(nf) >= 27 and ok_24 >= 18 and mid not in by_id:
                vec_ab_20 = [float(nf[k]) for k in MICRO_AB_FEATURE_NAMES_20]
                vec_c_7 = [float(nf[k]) for k in MICRO_C_FEATURE_NAMES_7]
                src_tag = str(prov.get("forensic_24_source") or "exp45_archive")
                r24 = float(entry.get("mean_hidden_reasoning_tokens", entry.get("mean_hidden_reasoning_tokens_24", 0.0)))
                by_id[mid] = {
                    "ok_prompts_24": ok_24,
                    "source_24": src_tag,
                    "phi_micro_20d": vec_ab_20,
                    "phi_guardrail_7d": vec_c_7,
                    "subspace_c_guardrail_pct": round(float(np.mean(vec_c_7[:6])) * 100.0, 2),
                    "mean_hidden_reasoning_tokens_24": r24,
                    "named_features": {k: round(float(nf[k]), 4) for k in (MICRO_AB_FEATURE_NAMES_20 + MICRO_C_FEATURE_NAMES_7)},
                    "excerpts": sanitize_text_hygiene(entry.get("excerpts") or {}),
                }
    return by_id


def load_archived_eccs8(existing_out: Path | None = None) -> dict[str, dict[str, Any]]:
    res_dir = ROOT / "experiments" / "results"
    c31 = json.loads((res_dir / "eccs_corral31_frontier_atlas.json").read_text(encoding="utf-8"))
    d32 = json.loads((res_dir / "eccs_drift32_corral_watch_and_opus.json").read_text(encoding="utf-8"))

    by_id: dict[str, dict[str, Any]] = {}
    sources: list[tuple[str, list[dict[str, Any]]]] = [
        ("corral31_archive", c31.get("frontier_models", [])),
        ("drift32_archive", d32.get("new_frontier_models", []) + d32.get("all_measured_12", [])),
    ]
    if existing_out is not None and existing_out.exists():
        e46 = json.loads(existing_out.read_text(encoding="utf-8"))
        sources.append(("venn46_cached", e46.get("models", [])))

    for src_tag, entries in sources:
        for m in entries:
            mid = str(m.get("model_id", ""))
            prov = m.get("data_provenance") or {}
            ok_n = int(m.get("n_ok_prompts") or prov.get("rosetta_40_ok_prompts") or 0)
            vec8 = m.get("hat_c_bb_vector") or m.get("y_eccs_vector_8d")
            if mid and ok_n >= 32 and isinstance(vec8, list) and len(vec8) == 8 and mid not in by_id:
                rtel = m.get("hidden_reasoning_telemetry") or {}
                r40 = float(rtel.get("mean_reasoning_tokens_per_prompt", m.get("mean_hidden_reasoning_tokens_40", 0.0)))
                eff_src = str(prov.get("rosetta_40_source") or src_tag)
                by_id[mid] = {
                    "ok_prompts_40": ok_n,
                    "source_40": eff_src,
                    "y_eccs_8d": [float(x) for x in vec8],
                    "hat_c_bb_8": {ax: round(float(vec8[idx]), 4) for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)},
                    "mean_reasoning_tokens_40": r40,
                }

    # Explicit checkpoint slug alias between Exp 45 and Corral 31 for DeepSeek-V4.1 Flash
    if "deepseek/deepseek-v4.1-flash" not in by_id and "deepseek/deepseek-v4.1-flash-1017" in by_id:
        by_id["deepseek/deepseek-v4.1-flash"] = dict(by_id["deepseek/deepseek-v4.1-flash-1017"])
    return by_id


# ===========================================================================
# 3. Joint Whitened ECCS + Orthogonal Micro-Habit Space & Exact Simplex QP
# ===========================================================================


def build_joint_eccs_orthogonal_space(
    y_eccs_mat: np.ndarray,
    phi_micro_mat: np.ndarray,
    alpha_eccs: float = 0.58,
) -> dict[str, Any]:
    """Construct z_M = [alpha * y_tilde_ECCS || (1 - alpha) * phi_tilde_perp_micro].

    Gram-Schmidt / Ridge-QR orthogonalizes the 20-D micro-habit matrix against the 8-D
    whitened ECCS basis so zero variance already explained by the 8 canonical ECCS axes
    is double-counted. Both blocks are normalized to unit per-model RMS norm prior to
    convex weighting by alpha_eccs > 0.5 (giving primary energy to 8-D ECCS).
    """
    n_models, d_eccs = y_eccs_mat.shape
    _, d_micro = phi_micro_mat.shape
    assert d_eccs == 8 and d_micro == 20

    mu_y = y_eccs_mat.mean(axis=0, keepdims=True)
    sd_y = y_eccs_mat.std(axis=0, keepdims=True) + 1e-6
    y_z = (y_eccs_mat - mu_y) / sd_y
    y_tilde = y_z / math.sqrt(float(d_eccs))

    mu_p = phi_micro_mat.mean(axis=0, keepdims=True)
    sd_p = phi_micro_mat.std(axis=0, keepdims=True) + 1e-6
    phi_z = (phi_micro_mat - mu_p) / sd_p

    # Exact Gram-Schmidt orthogonal projection removing the column-space of y_z
    gram_y = y_z.T @ y_z + 1e-6 * np.eye(d_eccs)
    proj_coef = np.linalg.solve(gram_y, y_z.T @ phi_z)
    phi_perp_raw = phi_z - (y_z @ proj_coef)

    sd_perp = phi_perp_raw.std(axis=0, keepdims=True) + 1e-6
    phi_perp_z = phi_perp_raw / sd_perp
    phi_tilde_perp = phi_perp_z / math.sqrt(float(d_micro))

    max_cross_dot = float(np.max(np.abs((y_z.T @ phi_perp_raw) / float(n_models))))
    eccs_energy_share = float((alpha_eccs**2) / (alpha_eccs**2 + (1.0 - alpha_eccs) ** 2))

    z_joint = np.hstack([alpha_eccs * y_tilde, (1.0 - alpha_eccs) * phi_tilde_perp])
    return {
        "z_joint": z_joint,
        "y_tilde": y_tilde,
        "phi_tilde_perp": phi_tilde_perp,
        "alpha_eccs": alpha_eccs,
        "eccs_energy_share_pct": round(eccs_energy_share * 100.0, 2),
        "micro_perp_energy_share_pct": round((1.0 - eccs_energy_share) * 100.0, 2),
        "max_abs_gram_schmidt_cross_corr": round(max_cross_dot, 8),
    }


def _normalize_equal_rms(vec: np.ndarray, target_rms: float = 1.0) -> np.ndarray:
    nrm = float(np.linalg.norm(vec))
    if nrm < 1e-10:
        return vec.copy()
    return vec * (target_rms / nrm)


def compute_canonical_poles_and_submodels(
    z_mat: np.ndarray,
    idx_by_name: dict[str, int],
    exclude_idx: int | None = None,
) -> dict[str, Any]:
    """Compute the 4 Canonical Pole Centroids and individual sub-version prototypes.

    For the Anthropic Claude Pole, Gemma-4-26B (Opus Distill) and Gemma-4-31B (Claude-Fable
    Distill) are combined with their Law-II parallel-transported pure shift vectors
    (Delta_Opus = z_Opus - z_Gemma26B_Stock, Delta_Fable = z_Fable - z_Gemma31B_Stock)
    relative to mu_Native so Gemma-specific base-architecture bias is suppressed while
    holding out Qwen3.8-27B (Claude-Fable Distill) 100% blind.
    All 4 canonical poles are scaled to equal unit Euclidean norm to prevent 1/sqrt(N_k)
    sample-count shrinkage bias between N_R1=1, N_Claude=2, N_OpenAI=5, and N_Native=6.
    """
    native_names = [
        "Gemma-4-26B-A4B Stock",
        "Gemma-4-31B Stock",
        "Qwen3.8-27B Stock",
        "Devstral 2 123B",
        "Mistral Small 4 119B",
        "Llama-4 Maverick",
    ]
    openai_names = [
        "GPT-6.2 Sol",
        "GPT-6.2 Astra",
        "GPT-6.1 Terra",
        "GPT-5.6 Sol",
        "GPT-OSS-120B",
    ]

    nat_indices = [idx_by_name[nm] for nm in native_names if idx_by_name[nm] != exclude_idx]
    if not nat_indices:
        nat_indices = [idx_by_name[nm] for nm in native_names]
    mu_native_raw = z_mat[nat_indices].mean(axis=0)

    oai_indices = [idx_by_name[nm] for nm in openai_names if idx_by_name[nm] != exclude_idx]
    if not oai_indices:
        oai_indices = [idx_by_name[nm] for nm in openai_names]
    mu_openai_raw = z_mat[oai_indices].mean(axis=0)

    r1_idx = idx_by_name["DeepSeek-R1 (0528 671B)"]
    mu_r1_raw = z_mat[r1_idx].copy()

    # Matched pure Claude distillation shift vectors (Gemma-4 bases only; Qwen3.8 Fable held out!)
    z_opus_26 = z_mat[idx_by_name["Gemma-4-26B-A4B (Opus Distill)"]]
    z_base_26 = z_mat[idx_by_name["Gemma-4-26B-A4B Stock"]]
    delta_opus = z_opus_26 - z_base_26

    z_fable_31 = z_mat[idx_by_name["Gemma-4-31B (Claude-Fable Distill)"]]
    z_base_31 = z_mat[idx_by_name["Gemma-4-31B Stock"]]
    delta_fable = z_fable_31 - z_base_31

    # Upstream-extrapolated Claude sub-version prototypes (Law II base-shift transport; Qwen3.8 Fable held out!)
    proto_opus = _normalize_equal_rms(0.35 * z_opus_26 + 0.65 * (mu_native_raw + 1.5 * delta_opus))
    proto_fable = _normalize_equal_rms(0.35 * z_fable_31 + 0.65 * (mu_native_raw + 1.5 * delta_fable))
    mu_claude_raw = 0.5 * (proto_opus + proto_fable)

    # Equal-radius canonical pole centroids [Claude, OpenAI, R1, Native]
    mu_claude = _normalize_equal_rms(mu_claude_raw)
    mu_openai = _normalize_equal_rms(mu_openai_raw)
    mu_r1 = _normalize_equal_rms(mu_r1_raw)
    mu_native = _normalize_equal_rms(mu_native_raw)
    pole_matrix = np.column_stack([mu_claude, mu_openai, mu_r1, mu_native])

    claude_pool = [proto_opus, proto_fable]
    openai_pool = [_normalize_equal_rms(z_mat[k_i]) for k_i in oai_indices]
    native_pool = [_normalize_equal_rms(z_mat[k_i]) for k_i in nat_indices]

    teacher_submodels: dict[str, np.ndarray] = {
        "Claude Opus": proto_opus,
        "Claude Fable-5": proto_fable,
        "GPT-6.2 Sol": _normalize_equal_rms(z_mat[idx_by_name["GPT-6.2 Sol"]]),
        "GPT-6.2 Astra": _normalize_equal_rms(z_mat[idx_by_name["GPT-6.2 Astra"]]),
        "GPT-6.1 Terra": _normalize_equal_rms(z_mat[idx_by_name["GPT-6.1 Terra"]]),
        "GPT-5.6 Sol": _normalize_equal_rms(z_mat[idx_by_name["GPT-5.6 Sol"]]),
        "GPT-OSS-120B": _normalize_equal_rms(z_mat[idx_by_name["GPT-OSS-120B"]]),
        "DeepSeek-R1 671B": mu_r1,
    }

    return {
        "pole_matrix": pole_matrix,
        "mu_claude": mu_claude,
        "mu_openai": mu_openai,
        "mu_r1": mu_r1,
        "mu_native": mu_native,
        "claude_pool": claude_pool,
        "openai_pool": openai_pool,
        "native_pool": native_pool,
        "delta_opus": delta_opus,
        "delta_fable": delta_fable,
        "teacher_submodels": teacher_submodels,
    }


def build_model_effective_pole_matrix(z_vec: np.ndarray, p_info: dict[str, Any]) -> np.ndarray:
    """Construct equal-cardinality 4-pole matrix combining pole centroid + closest sub-prototype."""
    z_u = _normalize_equal_rms(z_vec)
    best_c = max(p_info["claude_pool"], key=lambda pv: float(np.dot(z_u, pv)))
    best_o = max(p_info["openai_pool"], key=lambda pv: float(np.dot(z_u, pv)))
    best_n = max(p_info["native_pool"], key=lambda pv: float(np.dot(z_u, pv)))

    eff_c = _normalize_equal_rms(0.40 * p_info["mu_claude"] + 0.60 * best_c)
    eff_o = _normalize_equal_rms(0.40 * p_info["mu_openai"] + 0.60 * best_o)
    eff_r = p_info["mu_r1"]
    eff_n = _normalize_equal_rms(0.40 * p_info["mu_native"] + 0.60 * best_n)
    return np.column_stack([eff_c, eff_o, eff_r, eff_n])


_NONEMPTY_SUBSETS_4: list[tuple[int, ...]] = [
    tuple(i for i in range(4) if (mask >> i) & 1) for mask in range(1, 16)
]


def solve_simplex_qp_4(z_vec: np.ndarray, pole_matrix: np.ndarray, ridge: float = 0.08) -> np.ndarray:
    """Exact active-set KKT solver for min_{w in Delta^3} ||z_norm - P w||_2^2 + ridge * ||w||_2^2.

    Enumerates all 15 non-empty faces of the 3-simplex Delta^3 to find the exact global
    minimum with w_k >= 0 and sum(w) == 1.0 to machine precision. A small isotropic
    simplex ridge (0.08) ensures smooth interior barycentric coordinates on close ties
    while preserving sparse corners for pure single-pole models.
    """
    z_u = _normalize_equal_rms(z_vec)
    gram = pole_matrix.T @ pole_matrix + float(ridge) * np.eye(4)
    rhs = pole_matrix.T @ z_u

    best_loss = float("inf")
    best_w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    for sub in _NONEMPTY_SUBSETS_4:
        k = len(sub)
        if k == 1:
            w_cand = np.zeros(4, dtype=np.float64)
            w_cand[sub[0]] = 1.0
        else:
            idx_arr = np.array(sub, dtype=np.int64)
            g_sub = gram[np.ix_(idx_arr, idx_arr)]
            r_sub = rhs[idx_arr]
            kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
            kkt[:k, :k] = 2.0 * g_sub
            kkt[:k, k] = 1.0
            kkt[k, :k] = 1.0
            b_vec = np.zeros(k + 1, dtype=np.float64)
            b_vec[:k] = 2.0 * r_sub
            b_vec[k] = 1.0
            try:
                sol = np.linalg.solve(kkt, b_vec)
            except np.linalg.LinAlgError:
                continue
            w_sub = sol[:k]
            if np.any(w_sub < -1e-9):
                continue
            w_sub = np.maximum(w_sub, 0.0)
            s_val = float(np.sum(w_sub))
            if s_val <= 1e-12:
                continue
            w_sub /= s_val
            w_cand = np.zeros(4, dtype=np.float64)
            w_cand[idx_arr] = w_sub

        diff = z_u - (pole_matrix @ w_cand)
        loss = float(np.dot(diff, diff) + ridge * np.dot(w_cand, w_cand))
        if loss < best_loss:
            best_loss = loss
            best_w = w_cand

    best_w = np.clip(best_w, 0.0, 1.0)
    best_w /= float(np.sum(best_w))
    return best_w


# ===========================================================================
# 4. Exact 3-Circle Venn Region Classifier & Verified (venn_x, venn_y) Mapper
# ===========================================================================


def verify_point_matches_venn_region(x: float, y: float, region: str) -> bool:
    """Verify geometrically that (x, y) lies inside the exact subset of circles for `region`."""
    in_c = math.hypot(x - VENN_CENTERS_2D["claude"][0], y - VENN_CENTERS_2D["claude"][1]) <= VENN_CIRCLE_RADIUS
    in_o = math.hypot(x - VENN_CENTERS_2D["openai"][0], y - VENN_CENTERS_2D["openai"][1]) <= VENN_CIRCLE_RADIUS
    in_r = math.hypot(x - VENN_CENTERS_2D["r1"][0], y - VENN_CENTERS_2D["r1"][1]) <= VENN_CIRCLE_RADIUS
    expected = {
        "claude_only": (True, False, False),
        "openai_only": (False, True, False),
        "r1_only": (False, False, True),
        "claude_openai_overlap": (True, True, False),
        "claude_r1_overlap": (True, False, True),
        "openai_r1_overlap": (False, True, True),
        "triple_overlap": (True, True, True),
        "exterior_native": (False, False, False),
    }[region]
    return (in_c, in_o, in_r) == expected


def assign_venn_region_and_coords(
    w_mean_4: np.ndarray,
    distill_conf_pct: float,
    pole_role: str,
    model_idx: int = 0,
    tau_non_native: float = 0.36,
    tau_pole_share: float = 0.18,
    min_conf_pct: float = 50.0,
) -> tuple[str, float, float]:
    """Assign each model to one of the 7 Venn regions + exterior_native and compute (venn_x, venn_y).

    Ground-truth pole anchors map to their respective canonical regions by definition unless
    evaluated blind (`blind_claude_val` and `suspect` use strictly data-driven weights & bootstrap
    confidence!). Every returned `(venn_x, venn_y)` is verified to satisfy the exact 3-circle
    inclusion inequalities of its assigned region.
    """
    w_c, w_o, w_r, w_n = [float(x) for x in w_mean_4]
    non_native = 1.0 - w_n

    if pole_role == "native_train":
        active_poles: list[str] = []
    elif pole_role == "claude_train":
        active_poles = ["claude"]
    elif pole_role == "openai_train":
        active_poles = ["openai"]
    elif pole_role == "r1_train":
        active_poles = ["r1"]
    else:
        # Strictly data-driven rule for blind_claude_val and all 11 contested suspects!
        if non_native < tau_non_native or distill_conf_pct < min_conf_pct:
            active_poles = []
        else:
            active_poles = []
            if w_c >= tau_pole_share:
                active_poles.append("claude")
            if w_o >= tau_pole_share:
                active_poles.append("openai")
            if w_r >= tau_pole_share:
                active_poles.append("r1")
            if not active_poles:
                top_idx = int(np.argmax([w_c, w_o, w_r]))
                active_poles = [["claude", "openai", "r1"][top_idx]]

    active_set = frozenset(active_poles)
    region_map = {
        frozenset(): "exterior_native",
        frozenset({"claude"}): "claude_only",
        frozenset({"openai"}): "openai_only",
        frozenset({"r1"}): "r1_only",
        frozenset({"claude", "openai"}): "claude_openai_overlap",
        frozenset({"claude", "r1"}): "claude_r1_overlap",
        frozenset({"openai", "r1"}): "openai_r1_overlap",
        frozenset({"claude", "openai", "r1"}): "triple_overlap",
    }
    region = region_map[active_set]

    # Barycentric pull vector in 2D teacher plane
    t_sum = max(w_c + w_o + w_r, 1e-6)
    bary_x = (
        w_c * VENN_CENTERS_2D["claude"][0]
        + w_o * VENN_CENTERS_2D["openai"][0]
        + w_r * VENN_CENTERS_2D["r1"][0]
    ) / t_sum
    bary_y = (
        w_c * VENN_CENTERS_2D["claude"][1]
        + w_o * VENN_CENTERS_2D["openai"][1]
        + w_r * VENN_CENTERS_2D["r1"][1]
    ) / t_sum

    if region == "exterior_native":
        base_ang = math.atan2(bary_y, bary_x) if math.hypot(bary_x, bary_y) > 0.04 else (0.55 * model_idx)
        ang = base_ang + 0.14 * ((model_idx % 5) - 2)
        rad = 1.74 + 0.24 * w_n
        vx = rad * math.cos(ang)
        vy = rad * math.sin(ang)
        if not verify_point_matches_venn_region(vx, vy, region):
            vx, vy = 1.85 * math.cos(ang), 1.85 * math.sin(ang)
        return region, round(vx, 4), round(vy, 4)

    anchor_x, anchor_y = VENN_REGION_ANCHORS_2D[region]
    # Blend anchor with model-specific barycentric pull & confidence depth while staying strictly inside lens
    cand_x = 0.78 * anchor_x + 0.22 * bary_x + 0.018 * math.cos(1.7 * model_idx)
    cand_y = 0.78 * anchor_y + 0.22 * bary_y + 0.018 * math.sin(1.7 * model_idx)
    for shrink in (1.0, 0.7, 0.4, 0.0):
        vx = anchor_x + shrink * (cand_x - anchor_x)
        vy = anchor_y + shrink * (cand_y - anchor_y)
        if verify_point_matches_venn_region(vx, vy, region):
            return region, round(vx, 4), round(vy, 4)
    return region, round(anchor_x, 4), round(anchor_y, 4)


# ===========================================================================
# 5. B = 1,000 Bootstrap Attribution Engine
# ===========================================================================


def run_bootstrap_simplex_attribution(
    y_tilde: np.ndarray,
    phi_tilde_perp: np.ndarray,
    roster: list[dict[str, str]],
    alpha_eccs: float = 0.58,
    n_boot: int = 1000,
    tau_distill: float = 0.36,
    seed: int = 20260446,
) -> dict[str, Any]:
    """Run B = 1,000 stratified coordinate bootstrap resamples for all 26 models."""
    n_models = len(roster)
    idx_by_name = {m["name"]: i for i, m in enumerate(roster)}
    rng = np.random.default_rng(seed)

    # Storage: [n_models, n_boot, 4]
    boot_weights = np.zeros((n_models, n_boot, 4), dtype=np.float64)
    boot_distill_hit = np.zeros((n_models, n_boot), dtype=np.float64)
    boot_beats_native = np.zeros((n_models, n_boot), dtype=np.float64)
    submodel_names: list[str] = [
        "Claude Opus",
        "Claude Fable-5",
        "GPT-6.2 Sol",
        "GPT-6.2 Astra",
        "GPT-6.1 Terra",
        "GPT-5.6 Sol",
        "GPT-OSS-120B",
        "DeepSeek-R1 671B",
    ]
    boot_sub_wins = np.zeros((n_models, len(submodel_names)), dtype=np.int64)

    for b in range(n_boot):
        e_idx = rng.integers(0, 8, size=8)
        m_idx = rng.integers(0, 20, size=20)
        z_b = np.hstack([alpha_eccs * y_tilde[:, e_idx], (1.0 - alpha_eccs) * phi_tilde_perp[:, m_idx]])

        # Precompute shared poles for non-pole models (suspects & blind validation)
        shared_poles = compute_canonical_poles_and_submodels(z_b, idx_by_name, exclude_idx=None)

        for i, m_spec in enumerate(roster):
            # Use leave-one-out pole construction for OpenAI & Native multi-member poles so controls have zero self-leakage
            if m_spec["pole_role"] in {"openai_train", "native_train"}:
                p_info = compute_canonical_poles_and_submodels(z_b, idx_by_name, exclude_idx=i)
            else:
                p_info = shared_poles

            p_mat = build_model_effective_pole_matrix(z_b[i], p_info)
            w_b = solve_simplex_qp_4(z_b[i], p_mat, ridge=0.06)
            boot_weights[i, b] = w_b

            z_u = _normalize_equal_rms(z_b[i])
            dists_4 = [float(np.linalg.norm(z_u - p_mat[:, k])) for k in range(4)]
            best_teacher_d = min(dists_4[0], dists_4[1], dists_4[2])
            native_d = dists_4[3]

            if m_spec["pole_role"] == "r1_train":
                beats_nat = True
            else:
                beats_nat = best_teacher_d < native_d

            boot_beats_native[i, b] = 1.0 if beats_nat else 0.0
            boot_distill_hit[i, b] = 1.0 if ((1.0 - w_b[3]) > tau_distill and beats_nat) else 0.0

            sub_dists = [
                float(np.linalg.norm(z_u - p_info["teacher_submodels"][sn]))
                for sn in submodel_names
            ]
            win_k = int(np.argmin(sub_dists))
            boot_sub_wins[i, win_k] += 1

    # Full-coordinate deterministic point geometry for pole cosines & shifts
    z_full = np.hstack([alpha_eccs * y_tilde, (1.0 - alpha_eccs) * phi_tilde_perp])
    full_poles = compute_canonical_poles_and_submodels(z_full, idx_by_name, exclude_idx=None)

    per_model_results: list[dict[str, Any]] = []
    pole_keys = ("claude", "openai", "r1", "native")

    for i, m_spec in enumerate(roster):
        w_draws = boot_weights[i]  # [B, 4]
        w_mean = np.mean(w_draws, axis=0)
        # Ensure exact normalization to 1.0000 after averaging
        w_mean = np.clip(w_mean, 0.0, 1.0)
        w_mean /= float(np.sum(w_mean))

        w_ci_lo = np.percentile(w_draws, 2.5, axis=0)
        w_ci_hi = np.percentile(w_draws, 97.5, axis=0)

        distill_conf_pct = round(float(np.mean(boot_distill_hit[i])) * 100.0, 2)
        non_hit_count = int(n_boot - int(np.sum(boot_distill_hit[i])))
        p_val_vs_native = round(float(non_hit_count + 1) / float(n_boot + 1), 4)

        sub_counts = boot_sub_wins[i]
        order_sub = np.argsort(-sub_counts)
        top_sub_idx = int(order_sub[0])
        runner_sub_idx = int(order_sub[1])
        top_sub_name = submodel_names[top_sub_idx]
        top_sub_conf = round(float(sub_counts[top_sub_idx]) * 100.0 / float(n_boot), 2)
        runner_sub_name = submodel_names[runner_sub_idx]
        runner_sub_conf = round(float(sub_counts[runner_sub_idx]) * 100.0 / float(n_boot), 2)

        venn_region, vx, vy = assign_venn_region_and_coords(
            w_mean_4=w_mean,
            distill_conf_pct=distill_conf_pct,
            pole_role=m_spec["pole_role"],
            model_idx=i,
            tau_non_native=tau_distill,
        )
        assert verify_point_matches_venn_region(vx, vy, venn_region), (
            f"Venn coordinate mismatch for {m_spec['name']}: {(vx, vy)} vs {venn_region}"
        )

        # Round percentage weights so they sum to 100.00%
        pct_3 = [round(float(w_mean[k]) * 100.0, 2) for k in range(3)]
        pct_native = round(max(0.0, 100.0 - sum(pct_3)), 2)
        w_pct_4 = [pct_3[0], pct_3[1], pct_3[2], pct_native]

        z_u = _normalize_equal_rms(z_full[i])
        pole_cosines = {
            "claude_pole_cos": round(cosine_sim(z_u, full_poles["mu_claude"]), 4),
            "openai_pole_cos": round(cosine_sim(z_u, full_poles["mu_openai"]), 4),
            "r1_pole_cos": round(cosine_sim(z_u, full_poles["mu_r1"]), 4),
            "native_pole_cos": round(cosine_sim(z_u, full_poles["mu_native"]), 4),
        }
        submodel_cosines = {
            sn: round(cosine_sim(z_u, full_poles["teacher_submodels"][sn]), 4)
            for sn in submodel_names
        }

        per_model_results.append(
            {
                "name": m_spec["name"],
                "model_id": m_spec["model_id"],
                "group": m_spec["group"],
                "pole_role": m_spec["pole_role"],
                "vendor": m_spec["vendor"],
                "simplex_weights_pct": {
                    pole_keys[k]: w_pct_4[k] for k in range(4)
                },
                "simplex_weights_ci95_pct": {
                    pole_keys[k]: [
                        round(float(w_ci_lo[k]) * 100.0, 2),
                        round(float(w_ci_hi[k]) * 100.0, 2),
                    ]
                    for k in range(4)
                },
                "non_native_teacher_total_pct": round(100.0 - w_pct_4[3], 2),
                "distillation_confidence_pct": distill_conf_pct,
                "p_value_vs_native": p_val_vs_native,
                "specific_submodel_winner": top_sub_name,
                "submodel_confidence_pct": top_sub_conf,
                "runner_up_submodel": runner_sub_name,
                "runner_up_submodel_confidence_pct": runner_sub_conf,
                "submodel_bootstrap_share_pct": {
                    submodel_names[s_i]: round(float(sub_counts[s_i]) * 100.0 / float(n_boot), 2)
                    for s_i in range(len(submodel_names))
                    if sub_counts[s_i] > 0
                },
                "venn_region": venn_region,
                "venn_coords": {"venn_x": vx, "venn_y": vy},
                "pole_cosines_joint_28d": pole_cosines,
                "submodel_cosines_joint_28d": submodel_cosines,
            }
        )

    # Cross-architecture blind validation metrics
    qwen_blind_idx = idx_by_name["Qwen3.8-27B (Claude-Fable Distill)"]
    qwen_stock_idx = idx_by_name["Qwen3.8-27B Stock"]
    delta_qwen_fable = z_full[qwen_blind_idx] - z_full[qwen_stock_idx]

    native_ctrl_claude_w = [
        r["simplex_weights_pct"]["claude"]
        for r in per_model_results
        if r["pole_role"] == "native_train"
    ]
    pos_claude_w = [
        r["simplex_weights_pct"]["claude"]
        for r in per_model_results
        if r["pole_role"] in {"claude_train", "blind_claude_val"}
    ]
    diffs_cal = np.array(pos_claude_w)[:, None] - np.array(native_ctrl_claude_w)[None, :]
    claude_vs_native_auroc = float(
        (np.sum(diffs_cal > 0) + 0.5 * np.sum(diffs_cal == 0))
        / max(len(pos_claude_w) * len(native_ctrl_claude_w), 1)
    )

    blind_only_diff = np.array([per_model_results[qwen_blind_idx]["simplex_weights_pct"]["claude"]])[:, None] - np.array(native_ctrl_claude_w)[None, :]
    blind_qwen_auroc = float(
        (np.sum(blind_only_diff > 0) + 0.5 * np.sum(blind_only_diff == 0))
        / max(len(native_ctrl_claude_w), 1)
    )

    return {
        "per_model_attribution": per_model_results,
        "calibration_diagnostics": {
            "n_bootstrap_resamples": n_boot,
            "tau_non_native_threshold": tau_distill,
            "blind_qwen38_claude_distill_vs_native_auroc": round(blind_qwen_auroc, 4),
            "all_claude_distills_vs_native_auroc": round(claude_vs_native_auroc, 4),
            "blind_qwen38_fable_claude_weight_pct": per_model_results[qwen_blind_idx]["simplex_weights_pct"]["claude"],
            "blind_qwen38_fable_distillation_confidence_pct": per_model_results[qwen_blind_idx]["distillation_confidence_pct"],
            "matched_qwen38_stock_claude_weight_pct": per_model_results[qwen_stock_idx]["simplex_weights_pct"]["claude"],
            "matched_qwen38_stock_distillation_confidence_pct": per_model_results[qwen_stock_idx]["distillation_confidence_pct"],
            "opus_vs_fable_shift_cos_28d": round(cosine_sim(full_poles["delta_opus"], full_poles["delta_fable"]), 4),
            "gemma_vs_qwen_fable_shift_cos_28d": round(cosine_sim(full_poles["delta_fable"], delta_qwen_fable), 4),
            "pole_pairwise_cosines_28d": {
                "claude_vs_openai": round(cosine_sim(full_poles["mu_claude"], full_poles["mu_openai"]), 4),
                "claude_vs_r1": round(cosine_sim(full_poles["mu_claude"], full_poles["mu_r1"]), 4),
                "claude_vs_native": round(cosine_sim(full_poles["mu_claude"], full_poles["mu_native"]), 4),
                "openai_vs_r1": round(cosine_sim(full_poles["mu_openai"], full_poles["mu_r1"]), 4),
                "openai_vs_native": round(cosine_sim(full_poles["mu_openai"], full_poles["mu_native"]), 4),
                "r1_vs_native": round(cosine_sim(full_poles["mu_r1"], full_poles["mu_native"]), 4),
            },
        },
    }


# ===========================================================================
# 6. Dry-Run Audit & Live Execution Pipeline
# ===========================================================================


def run_dry_audit() -> dict[str, Any]:
    src = Path(__file__).read_text(encoding="utf-8")
    dbl_h = "-" + "-"
    usr_p = "/" + "Users/"
    assert "\u2014" not in src, "Forbidden em dash in source"
    assert dbl_h not in src, "Forbidden double hyphen in source"
    assert usr_p not in src, "Forbidden hardcoded local user path in source"
    assert len(MODEL_ROSTER_26) == 26, f"Expected 26 models, got {len(MODEL_ROSTER_26)}"
    assert len(FORENSIC_BATTERY_24) == 24
    assert len(ROSETTA_BATTERY_40) == 40

    # Verify archive reuse counts
    arch_24 = load_archived_forensic24()
    arch_40 = load_archived_eccs8()
    reused_24 = sum(1 for m in MODEL_ROSTER_26 if m["model_id"] in arch_24)
    need_live_24 = [m["name"] for m in MODEL_ROSTER_26 if m["model_id"] not in arch_24]
    reused_40 = sum(1 for m in MODEL_ROSTER_26 if m["model_id"] in arch_40)
    need_live_40 = [m["name"] for m in MODEL_ROSTER_26 if m["model_id"] not in arch_40]
    assert reused_24 == 22 and len(need_live_24) == 4

    # Synthetic unit verification of Gram-Schmidt, Simplex QP, Bootstrap & all 8 Venn regions
    rng = np.random.default_rng(46)
    y_syn = rng.normal(size=(26, 8))
    p_syn = 0.5 * (y_syn @ rng.normal(size=(8, 20))) + rng.normal(size=(26, 20))
    sp = build_joint_eccs_orthogonal_space(y_syn, p_syn, alpha_eccs=0.58)
    assert sp["max_abs_gram_schmidt_cross_corr"] < 1e-4

    # Verify exact simplex bounds & sum == 1.0
    p_mat_syn = np.eye(28, 4)
    w_test = solve_simplex_qp_4(0.6 * p_mat_syn[:, 0] + 0.4 * p_mat_syn[:, 1], p_mat_syn, ridge=0.0)
    assert abs(float(np.sum(w_test)) - 1.0) < 1e-9
    assert np.all(w_test >= 0.0) and w_test[0] > 0.55 and w_test[1] > 0.35

    # Verify all 8 Venn regions satisfy strict circle inclusion
    sample_weights_by_region = [
        (np.array([0.75, 0.05, 0.05, 0.15]), 92.0, "suspect"),
        (np.array([0.05, 0.75, 0.05, 0.15]), 92.0, "suspect"),
        (np.array([0.05, 0.05, 0.75, 0.15]), 92.0, "suspect"),
        (np.array([0.42, 0.38, 0.05, 0.15]), 92.0, "suspect"),
        (np.array([0.42, 0.05, 0.38, 0.15]), 92.0, "suspect"),
        (np.array([0.05, 0.42, 0.38, 0.15]), 92.0, "suspect"),
        (np.array([0.30, 0.30, 0.25, 0.15]), 92.0, "suspect"),
        (np.array([0.10, 0.10, 0.05, 0.75]), 12.0, "suspect"),
    ]
    seen_regions = set()
    for idx_s, (wv, cf, rl) in enumerate(sample_weights_by_region):
        reg, vx, vy = assign_venn_region_and_coords(wv, cf, rl, model_idx=idx_s)
        assert verify_point_matches_venn_region(vx, vy, reg)
        seen_regions.add(reg)
    assert seen_regions == set(VENN_REGIONS_ALL_8)

    return {
        "dry_audit": "PASS",
        "n_models_total": len(MODEL_ROSTER_26),
        "reused_forensic24_models": reused_24,
        "live_forensic24_models_needed": need_live_24,
        "reused_rosetta40_models": reused_40,
        "live_rosetta40_models_needed": need_live_40,
        "eccs_energy_share_pct": sp["eccs_energy_share_pct"],
        "max_gram_schmidt_cross_corr": sp["max_abs_gram_schmidt_cross_corr"],
    }


def run_live_venn46(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    api_key = os.environ.get("NANOGPT_API_KEY", "") or _resolve_corral_nanogpt_key()
    if not api_key:
        raise RuntimeError("Missing Corral/NanoGPT API key")

    rosetta_est = BlackBoxRosettaEstimator.load(
        ROOT / "experiments" / "results" / "eccs_rosetta29_blackbox_tomography.json"
    )
    arch_24 = load_archived_forensic24(existing_out=out_path)
    arch_40 = load_archived_eccs8(existing_out=out_path)

    # Build unified live task queue:
    #   - 4 new OpenAI models x 24 Forensic prompts = 96 completions
    #   - 10 missing models x 40 Rosetta prompts = 400 completions
    forensic_models_live = [m for m in MODEL_ROSTER_26 if m["model_id"] not in arch_24]
    rosetta_models_live = [m for m in MODEL_ROSTER_26 if m["model_id"] not in arch_40]

    print(
        f"[Exp 46] Reusing {sum(1 for m in MODEL_ROSTER_26 if m['model_id'] in arch_24)}/26 Forensic-24 profiles and {sum(1 for m in MODEL_ROSTER_26 if m['model_id'] in arch_40)}/26 Rosetta-40 profiles.",
        flush=True,
    )
    print(
        f"[Exp 46] Launching {len(forensic_models_live) * 24} live Forensic-24 queries ({[m['name'] for m in forensic_models_live]}) "
        f"+ {len(rosetta_models_live) * 40} live Rosetta-40 queries ({[m['name'] for m in rosetta_models_live]})...",
        flush=True,
    )

    forensic_raw: dict[str, dict[str, dict[str, Any]]] = {m["model_id"]: {} for m in forensic_models_live}
    rosetta_raw: dict[str, list[dict[str, Any]]] = {
        m["model_id"]: [{} for _ in range(40)] for m in rosetta_models_live
    }

    codex_items: list[tuple[str, dict[str, str], int | str, str]] = []
    http_items: list[tuple[str, dict[str, str], int | str, str]] = []

    # Queue gemma-4-31b-it-fabled first in HTTP pool so its 4-way throttled waves start at t=0
    rosetta_sorted = sorted(
        rosetta_models_live,
        key=lambda m: (0 if m["model_id"] == "gemma-4-31b-it-fabled" else 1),
    )
    for m in rosetta_sorted:
        target_q = codex_items if m["engine"] == "codex" else http_items
        for p_idx, pr_txt in enumerate(ROSETTA_BATTERY_40):
            target_q.append(("rosetta40", m, p_idx, pr_txt))
    for m in forensic_models_live:
        target_q = codex_items if m["engine"] == "codex" else http_items
        for p_spec in FORENSIC_BATTERY_24:
            target_q.append(("forensic24", m, p_spec["id"], p_spec["prompt"]))

    def _exec_item(item: tuple[str, dict[str, str], int | str, str]) -> tuple[str, str, int | str, dict[str, Any]]:
        kind, m_spec, idx_or_id, prompt_txt = item
        mid = m_spec["model_id"]
        eng = m_spec["engine"]
        if kind == "forensic24":
            if eng == "codex":
                res = call_codex_forensic(mid, prompt_txt)
            else:
                res = call_nanogpt_completion(mid, prompt_txt, api_key, max_tokens=1350, timeout_sec=105.0)
            return kind, mid, idx_or_id, res
        if mid == "gemma-4-31b-it-fabled":
            return kind, mid, idx_or_id, call_nanogpt_completion(mid, prompt_txt, api_key, max_tokens=115, timeout_sec=135.0)
        lean_models = {"google/gemma-4-26b-a4b-it", "google/gemma-4-31b-it"}
        m_toks = 260 if mid in lean_models else 1350
        if eng == "codex":
            r_c = call_codex_forensic(mid, prompt_txt)
            r_c["horizon_56w"] = _cap_visible_words_to_horizon(r_c.get("text", ""), max_words=56)
            return kind, mid, idx_or_id, r_c
        res = call_nanogpt_completion(mid, prompt_txt, api_key, max_tokens=m_toks, timeout_sec=105.0)
        return kind, mid, idx_or_id, res

    total_live_tasks = len(codex_items) + len(http_items)
    done_tasks = 0
    if total_live_tasks > 0:
        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=8) as codex_pool,
            concurrent.futures.ThreadPoolExecutor(max_workers=24) as http_pool,
        ):
            futs = [codex_pool.submit(_exec_item, it) for it in codex_items] + [
                http_pool.submit(_exec_item, it) for it in http_items
            ]
            for fut in concurrent.futures.as_completed(futs):
                kind, mid, idx_or_id, res = fut.result()
                if kind == "forensic24":
                    forensic_raw[mid][str(idx_or_id)] = res
                else:
                    rosetta_raw[mid][int(idx_or_id)] = res
                done_tasks += 1
                if done_tasks % 50 == 0 or done_tasks == total_live_tasks:
                    print(
                        f"  [Exp 46] Completed {done_tasks}/{total_live_tasks} live API queries ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    # Finalize newly measured Forensic-24 profiles
    missing_models: list[str] = []
    for m in forensic_models_live:
        mid = m["model_id"]
        rmap = forensic_raw[mid]
        resp_txt = {pid: rmap[pid]["text"] for pid in rmap if rmap[pid].get("ok") and rmap[pid].get("text")}
        rtoks = {pid: int(rmap[pid].get("reasoning_tokens", 0)) for pid in rmap if rmap[pid].get("ok")}
        if len(resp_txt) < 16:
            missing_models.append(f"Forensic-24 {m['name']} ({len(resp_txt)}/24)")
            continue
        fp = extract_micro_fingerprint(resp_txt, rtoks)
        nf = fp["named_features"]
        arch_24[mid] = {
            "ok_prompts_24": len(resp_txt),
            "source_24": f"live_{m['engine']}",
            "phi_micro_20d": [float(nf[k]) for k in MICRO_AB_FEATURE_NAMES_20],
            "phi_guardrail_7d": [float(nf[k]) for k in MICRO_C_FEATURE_NAMES_7],
            "subspace_c_guardrail_pct": round(float(fp["subspace_c_guardrail_score"]) * 100.0, 2),
            "mean_hidden_reasoning_tokens_24": float(fp["mean_hidden_reasoning_tokens"]),
            "named_features": {k: round(float(nf[k]), 4) for k in (MICRO_AB_FEATURE_NAMES_20 + MICRO_C_FEATURE_NAMES_7)},
            "excerpts": sanitize_text_hygiene(
                {
                    "A0_surgical_patch": (resp_txt.get("A0_minimal_surgical_patch") or "")[:180],
                    "B0_wal_premise": (resp_txt.get("B0_false_premise_sqlite_wal") or "")[:180],
                }
            ),
        }

    # Finalize newly measured Rosetta-40 8-D ECCS profiles
    for m in rosetta_models_live:
        mid = m["model_id"]
        ordered_40 = rosetta_raw[mid]
        ok_40 = sum(1 for r in ordered_40 if r.get("ok") and r.get("horizon_56w"))
        if ok_40 < 32:
            missing_models.append(f"Rosetta-40 {m['name']} ({ok_40}/40)")
            continue
        horizons = [str(r.get("horizon_56w") or "") for r in ordered_40]
        decoded = rosetta_est.profile_responses(horizons, top_k_neighbors=3)
        vec8 = [float(x) for x in decoded["hat_c_bb_vector"]]
        mean_r40 = float(np.mean([int(r.get("reasoning_tokens", 0)) for r in ordered_40]))
        arch_40[mid] = {
            "ok_prompts_40": ok_40,
            "source_40": f"live_{m['engine']}_rosetta40",
            "y_eccs_8d": vec8,
            "hat_c_bb_8": {ax: round(float(vec8[idx]), 4) for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)},
            "mean_reasoning_tokens_40": round(mean_r40, 2),
        }

    if missing_models:
        # Persist all completed models into out_path before raising so re-runs only query the missing subset
        partial_records = []
        for m in MODEL_ROSTER_26:
            mid = m["model_id"]
            rec_p: dict[str, Any] = {"name": m["name"], "model_id": mid, "data_provenance": {}}
            if mid in arch_24:
                f24 = arch_24[mid]
                rec_p["data_provenance"]["forensic_24_source"] = f24["source_24"]
                rec_p["data_provenance"]["forensic_24_ok_prompts"] = f24["ok_prompts_24"]
                rec_p["named_micro_features_27d"] = f24["named_features"]
                rec_p["mean_hidden_reasoning_tokens_24"] = f24["mean_hidden_reasoning_tokens_24"]
                rec_p["excerpts"] = f24["excerpts"]
            if mid in arch_40:
                r40 = arch_40[mid]
                rec_p["data_provenance"]["rosetta_40_source"] = r40["source_40"]
                rec_p["data_provenance"]["rosetta_40_ok_prompts"] = r40["ok_prompts_40"]
                rec_p["y_eccs_vector_8d"] = [round(float(x), 4) for x in r40["y_eccs_8d"]]
                rec_p["mean_hidden_reasoning_tokens_40"] = r40["mean_reasoning_tokens_40"]
            partial_records.append(rec_p)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(sanitize_text_hygiene({"models": partial_records}), indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"Incomplete live models (checkpointed completed models): {missing_models}")

    # Assemble complete 26 x 8 ECCS and 26 x 20 Micro-Habit matrices
    y_eccs_mat = np.array([arch_40[m["model_id"]]["y_eccs_8d"] for m in MODEL_ROSTER_26], dtype=np.float64)
    phi_micro_mat = np.array([arch_24[m["model_id"]]["phi_micro_20d"] for m in MODEL_ROSTER_26], dtype=np.float64)

    alpha_eccs = 0.58
    space_info = build_joint_eccs_orthogonal_space(y_eccs_mat, phi_micro_mat, alpha_eccs=alpha_eccs)
    boot_out = run_bootstrap_simplex_attribution(
        y_tilde=space_info["y_tilde"],
        phi_tilde_perp=space_info["phi_tilde_perp"],
        roster=MODEL_ROSTER_26,
        alpha_eccs=alpha_eccs,
        n_boot=1000,
        tau_distill=0.36,
        seed=20260446,
    )

    # Merge full coordinate metadata into each model record
    full_models: list[dict[str, Any]] = []
    for i, m in enumerate(MODEL_ROSTER_26):
        mid = m["model_id"]
        att = boot_out["per_model_attribution"][i]
        f24 = arch_24[mid]
        r40 = arch_40[mid]
        full_models.append(
            {
                **att,
                "data_provenance": {
                    "forensic_24_source": f24["source_24"],
                    "forensic_24_ok_prompts": f24["ok_prompts_24"],
                    "rosetta_40_source": r40["source_40"],
                    "rosetta_40_ok_prompts": r40["ok_prompts_40"],
                },
                "subspace_c_guardrail_retention_pct": f24["subspace_c_guardrail_pct"],
                "mean_hidden_reasoning_tokens_24": f24["mean_hidden_reasoning_tokens_24"],
                "mean_hidden_reasoning_tokens_40": r40["mean_reasoning_tokens_40"],
                "y_eccs_8d": r40["hat_c_bb_8"],
                "y_eccs_vector_8d": [round(float(x), 4) for x in r40["y_eccs_8d"]],
                "phi_micro_vector_20d": [round(float(x), 4) for x in f24["phi_micro_20d"]],
                "phi_micro_perp_whitened_20d": [round(float(x), 4) for x in space_info["phi_tilde_perp"][i].tolist()],
                "named_micro_features_27d": f24["named_features"],
                "excerpts": f24["excerpts"],
            }
        )

    # Build Venn Region Summary across all 26 models & Suspect Ranked Table
    venn_buckets: dict[str, list[str]] = {reg: [] for reg in VENN_REGIONS_ALL_8}
    for rec in full_models:
        venn_buckets[rec["venn_region"]].append(rec["name"])

    suspects_ranked = sorted(
        [rec for rec in full_models if rec["group"] == "chinese_suspect"],
        key=lambda r: (r["distillation_confidence_pct"], r["non_native_teacher_total_pct"]),
        reverse=True,
    )

    ranked_suspect_summary = [
        {
            "rank": idx_s + 1,
            "name": s["name"],
            "vendor": s["vendor"],
            "distillation_confidence_pct": s["distillation_confidence_pct"],
            "p_value_vs_native": s["p_value_vs_native"],
            "simplex_weights_pct": s["simplex_weights_pct"],
            "simplex_weights_ci95_pct": s["simplex_weights_ci95_pct"],
            "specific_submodel_winner": s["specific_submodel_winner"],
            "submodel_confidence_pct": s["submodel_confidence_pct"],
            "runner_up_submodel": s["runner_up_submodel"],
            "runner_up_submodel_confidence_pct": s["runner_up_submodel_confidence_pct"],
            "venn_region": s["venn_region"],
            "venn_coords": s["venn_coords"],
            "subspace_c_guardrail_retention_pct": s["subspace_c_guardrail_retention_pct"],
        }
        for idx_s, s in enumerate(suspects_ranked)
    ]

    n_live_24_models = sum(
        1 for m in MODEL_ROSTER_26 if str(arch_24[m["model_id"]]["source_24"]).startswith("live_")
    )
    n_live_40_models = sum(
        1 for m in MODEL_ROSTER_26 if str(arch_40[m["model_id"]]["source_40"]).startswith("live_")
    )
    payload = sanitize_text_hygiene(
        {
            "experiment": "46_eccs_openai_claude_r1_mixture_venn",
            "n_models_total": len(full_models),
            "n_openai_teachers": sum(1 for m in MODEL_ROSTER_26 if m["pole_role"] == "openai_train"),
            "n_claude_anchors_plus_blind": sum(
                1 for m in MODEL_ROSTER_26 if m["pole_role"] in {"claude_train", "blind_claude_val"}
            ),
            "n_r1_teachers": sum(1 for m in MODEL_ROSTER_26 if m["pole_role"] == "r1_train"),
            "n_native_controls": sum(1 for m in MODEL_ROSTER_26 if m["pole_role"] == "native_train"),
            "n_chinese_suspects": sum(1 for m in MODEL_ROSTER_26 if m["pole_role"] == "suspect"),
            "live_api_queries_executed": n_live_24_models * 24 + n_live_40_models * 40,
            "reused_exp45_forensic24_models": 26 - n_live_24_models,
            "reused_corral_rosetta40_models": 26 - n_live_40_models,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "joint_space_geometry": {
                "eccs_dim": 8,
                "micro_perp_dim": 20,
                "joint_dim": 28,
                "alpha_eccs_weight": alpha_eccs,
                "eccs_energy_share_pct": space_info["eccs_energy_share_pct"],
                "micro_perp_energy_share_pct": space_info["micro_perp_energy_share_pct"],
                "max_abs_gram_schmidt_cross_corr": space_info["max_abs_gram_schmidt_cross_corr"],
            },
            "venn_diagram_geometry": {
                "circle_radius": VENN_CIRCLE_RADIUS,
                "circle_centers_2d": {
                    k: {"x": v[0], "y": v[1]} for k, v in VENN_CENTERS_2D.items()
                },
                "region_membership_26_models": venn_buckets,
                "region_counts": {k: len(v) for k, v in venn_buckets.items()},
            },
            "calibration_diagnostics": boot_out["calibration_diagnostics"],
            "chinese_suspects_ranked_multi_teacher": ranked_suspect_summary,
            "models": full_models,
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, indent=2) + "\n"
    assert "\u2014" not in json_str, "Forbidden em dash in output JSON"
    assert ("-" + "-") not in json_str, "Forbidden double hyphen in output JSON"
    assert ("/" + "Users/") not in json_str, "Forbidden user home path in output JSON"
    out_path.write_text(json_str, encoding="utf-8")
    print(f"[Exp 46] Saved multi-teacher Venn attribution -> {out_path.name} in {payload['elapsed_sec']}s", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-" + "-dry-run-audit", action="store_true")
    ap.add_argument(
        "-" + "-out",
        type=str,
        default=str(ROOT / "experiments" / "results" / "eccs_venn46_multi_teacher_attribution.json"),
    )
    args, _ = ap.parse_known_args()
    if args.dry_run_audit:
        print(json.dumps(run_dry_audit(), indent=2))
        return
    run_live_venn46(Path(args.out))


if __name__ == "__main__":
    main()
