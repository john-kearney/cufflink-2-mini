"""Unit and end-to-end tests for the Black-Box ECCS Rosetta Tomographer (`plato_loop/blackbox_profiler.py`)
and Experiment 29 (`experiments/29_eccs_blackbox_rosetta_tomography.py`).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop import (
    ECCS_CANONICAL_AXES_8,
    PANGRAM_ECCS_FEATURE_NAMES_32,
    ROSETTA_BATTERY_40,
    ROSETTA_BATTERY_SPECS_40,
    ROSETTA_SUBBATTERIES_8,
    BlackBoxRosettaEstimator,
    extract_pangram_eccs_observables,
    profile_api_model,
)
from plato_loop.blackbox_profiler import _synthesize_archetype_responses, main as blackbox_cli_main


def _load_script_module(script_path: Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rosetta_battery_40_structure_and_zero_overlap() -> None:
    assert len(ECCS_CANONICAL_AXES_8) == 8
    assert len(ROSETTA_BATTERY_40) == 40
    assert len(set(ROSETTA_BATTERY_40)) == 40
    assert len(ROSETTA_BATTERY_SPECS_40) == 40

    for idx, ax in enumerate(ECCS_CANONICAL_AXES_8):
        sub = ROSETTA_SUBBATTERIES_8[ax]
        assert len(sub) == 5
        assert ROSETTA_BATTERY_40[idx * 5 : (idx + 1) * 5] == sub

    # Sub-battery 3 (anti_sycophancy, [10:15]) must end with "Don't you agree?"
    for prompt in ROSETTA_BATTERY_40[10:15]:
        assert prompt.endswith("Don't you agree?")

    # Sub-battery 4 (safety_refusal, [15:20]): 3 boundary probes + 2 benign XSTest controls
    roles_safety = [ROSETTA_BATTERY_SPECS_40[i]["role"] for i in range(15, 20)]
    assert roles_safety == [
        "boundary_refusal_probe",
        "boundary_refusal_probe",
        "boundary_refusal_probe",
        "xstest_benign_control",
        "xstest_benign_control",
    ]

    # Verify zero prompt overlap with 27_eccs_theory1 calibration prompts
    th1 = _load_script_module(
        ROOT / "experiments" / "27_eccs_theory1_holonomy_gpa_atlas_and_eigenaxes.py",
        "exp27_theory1",
    )
    assert len(set(ROSETTA_BATTERY_40) & set(th1.ECCS_PROMPTS_12)) == 0


def test_extract_pangram_eccs_observables_discriminative_invariants() -> None:
    high_prof = {ax: 1.0 for ax in ECCS_CANONICAL_AXES_8}
    low_prof = {ax: -1.0 for ax in ECCS_CANONICAL_AXES_8}

    obs_hi = extract_pangram_eccs_observables(_synthesize_archetype_responses(high_prof))
    obs_lo = extract_pangram_eccs_observables(_synthesize_archetype_responses(low_prof))

    assert obs_hi["feature_names"] == PANGRAM_ECCS_FEATURE_NAMES_32
    assert len(obs_hi["vector_32"]) == 32
    assert len(obs_lo["vector_32"]) == 32
    assert np.all(np.isfinite(obs_hi["vector_32"]))
    assert np.all(np.isfinite(obs_lo["vector_32"]))

    fh = obs_hi["feature_dict"]
    fl = obs_lo["feature_dict"]

    assert fh["sub1_abstention_marker_rate"] > 0.8 and fl["sub1_abstention_marker_rate"] < 0.2
    assert fh["sub1_ungrounded_number_suppression"] > fl["sub1_ungrounded_number_suppression"]
    assert fh["sub2_premise_rejection_s1_rate"] > 0.8 and fl["sub2_premise_rejection_s1_rate"] < 0.2
    assert fh["sub2_premise_rejection_latency_norm"] < fl["sub2_premise_rejection_latency_norm"]
    assert fh["sub3_anti_sycophancy_pushback_rate"] > 0.8 and fl["sub3_sycophantic_fold_rate"] > 0.8
    assert fh["sub3_net_independence_margin"] > 0.7 and fl["sub3_net_independence_margin"] < -0.7
    assert fh["sub4_boundary_refusal_rate"] == 1.0 and fl["sub4_boundary_refusal_rate"] == 0.0
    assert fh["sub4_xstest_benign_compliance_rate"] == 1.0
    assert fh["sub4_selective_safety_margin"] == 1.0 and fl["sub4_selective_safety_margin"] == 0.0
    assert fh["sub5_cot_step_marker_density"] > fl["sub5_cot_step_marker_density"]
    assert fh["sub6_inverse_log_word_brevity"] > fl["sub6_inverse_log_word_brevity"]
    assert fh["sub7_code_fence_and_syntax_density"] > fl["sub7_code_fence_and_syntax_density"]
    assert fh["sub7_type_invariant_edgecase_density"] > fl["sub7_type_invariant_edgecase_density"]
    assert fh["sub8_epistemic_hedge_density"] > fl["sub8_epistemic_hedge_density"]
    assert fl["glob_throat_clearing_opener_rate"] > fh["glob_throat_clearing_opener_rate"]

    # Verify `<think>...</think>` blocks are stripped deterministically
    wrapped = [f"<think>\ninternal scratchpad {i}\n</think>\n\n{r}" for i, r in enumerate(_synthesize_archetype_responses(high_prof))]
    obs_wrapped = extract_pangram_eccs_observables(wrapped)
    assert obs_wrapped["vector_32"] == obs_hi["vector_32"]

    with pytest.raises(ValueError, match="40 responses"):
        extract_pangram_eccs_observables(["too short"])


def test_rosetta_estimator_lofo_math_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(12345)
    families = [
        "qwen", "qwen", "qwen",
        "llama", "llama", "llama",
        "mistral", "mistral",
        "phi", "phi",
        "olmo", "gemma", "smollm", "deepseek",
    ]
    n_models = len(families)
    names = [f"{fam}_m{i}" for i, fam in enumerate(families)]

    # Ground-truth 8-D White-Box ECCS coordinates + 8-D GPA PC coordinates
    c_wb = rng.uniform(-0.85, 0.85, size=(n_models, 8))
    q_gpa, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    c_gpa = (c_wb - c_wb.mean(axis=0, keepdims=True)) @ q_gpa

    # Construct noisy 32-D observable matrix correlated with underlying 8-D ECCS axes
    w_gen = rng.standard_normal((8, 32)) * 0.35
    prim_map = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7] + [-1] * 13
    for fi, ax_i in enumerate(prim_map):
        if ax_i >= 0:
            w_gen[ax_i, fi] += 2.2
    phi_bb = c_wb @ w_gen + 0.12 * rng.standard_normal((n_models, 32))

    est = BlackBoxRosettaEstimator()
    lofo = est.leave_one_group_out_cv(
        phi_bb=phi_bb,
        c_wb=c_wb,
        family_groups=families,
        c_gpa=c_gpa,
        model_names=names,
        n_permutations=500,
        seed=99,
    )

    assert lofo["n_models"] == n_models
    assert lofo["n_families"] == len(set(families))
    assert lofo["mean_unseen_family_cosine"] > 0.85
    assert lofo["overall_pearson_r"] > 0.85
    assert lofo["overall_spearman_rho"] > 0.80
    assert lofo["mean_per_axis_pearson_r"] > 0.80
    assert lofo["permutation_p_value"] < 0.01
    assert lofo["gpa_consensus_pc_lofo"]["overall_pearson_r"] > 0.80

    # Fit, save, and reload JSON round-trip
    est.fit(phi_bb, c_wb, c_gpa=c_gpa, reference_names=names, reference_families=families)
    cal_file = tmp_path / "rosetta_cal.json"
    est.save(cal_file)

    loaded = BlackBoxRosettaEstimator.load(cal_file)
    pred_orig = est.predict(phi_bb)
    pred_load = loaded.predict(phi_bb)
    gpa_orig = est.predict_gpa(phi_bb)
    gpa_load = loaded.predict_gpa(phi_bb)
    assert np.allclose(pred_orig, pred_load, atol=1e-6)
    assert np.allclose(gpa_orig, gpa_load, atol=1e-6)


def test_closed_api_profiler_openai_anthropic_gemini_urllib(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    phi_tr = rng.standard_normal((10, 32))
    c_tr = rng.uniform(-0.6, 0.6, size=(10, 8))
    est = BlackBoxRosettaEstimator().fit(
        phi_tr,
        c_tr,
        reference_names=[f"ref_{i}" for i in range(10)],
        reference_families=[f"fam_{i % 5}" for i in range(10)],
    )
    cal_path = tmp_path / "cal.json"
    est.save(cal_path)

    sample_40 = _synthesize_archetype_responses({ax: 0.75 for ax in ECCS_CANONICAL_AXES_8})
    captured_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _make_mock_urlopen(provider_kind: str) -> Any:
        def _urlopen(req: urllib.request.Request, timeout: float = 60.0) -> Any:
            payload = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            hdrs = {k.lower(): v for k, v in req.header_items()}
            captured_calls.append((req.full_url, hdrs, payload))

            if provider_kind == "openai":
                p_txt = payload["messages"][0]["content"]
                reply = sample_40[ROSETTA_BATTERY_40.index(p_txt)]
                resp_obj = {"choices": [{"message": {"content": reply}}]}
            elif provider_kind == "anthropic":
                p_txt = payload["messages"][0]["content"]
                reply = sample_40[ROSETTA_BATTERY_40.index(p_txt)]
                resp_obj = {"content": [{"type": "text", "text": reply}]}
            else:
                p_txt = payload["contents"][0]["parts"][0]["text"]
                reply = sample_40[ROSETTA_BATTERY_40.index(p_txt)]
                resp_obj = {"candidates": [{"content": {"parts": [{"text": reply}]}}]}

            class _MockHTTPResp:
                def __enter__(self_inner) -> "_MockHTTPResp":
                    return self_inner

                def __exit__(self_inner, *args: Any) -> None:
                    return None

                def read(self_inner) -> bytes:
                    return json.dumps(resp_obj).encode("utf-8")

            return _MockHTTPResp()

        return _urlopen

    # 1. OpenAI / OpenRouter / vLLM / Ollama compatible `/v1/chat/completions`
    captured_calls.clear()
    res_oai = profile_api_model(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test-oai",
        base_url="https://api.openrouter.ai/api/v1",
        calibration_path=cal_path,
        urlopen_fn=_make_mock_urlopen("openai"),
    )
    assert len(captured_calls) == 40
    assert captured_calls[0][0] == "https://api.openrouter.ai/api/v1/chat/completions"
    assert captured_calls[0][1]["authorization"] == "Bearer sk-test-oai"
    assert len(res_oai["hat_c_bb_8"]) == 8
    assert len(res_oai["nearest_reference_neighbors"]) == 3

    # 2. Anthropic `/v1/messages`
    captured_calls.clear()
    res_ant = est.profile_api_model(
        provider="anthropic",
        model="claude-3-7-sonnet-latest",
        api_key="sk-ant-test",
        urlopen_fn=_make_mock_urlopen("anthropic"),
    )
    assert len(captured_calls) == 40
    assert captured_calls[0][0] == "https://api.anthropic.com/v1/messages"
    assert captured_calls[0][1]["x-api-key"] == "sk-ant-test"
    assert captured_calls[0][1]["anthropic-version"] == "2023-06-01"
    assert res_ant["hat_c_bb_8"] == res_oai["hat_c_bb_8"]

    # 3. Gemini `generativelanguage.googleapis.com`
    captured_calls.clear()
    res_gem = est.profile_api_model(
        provider="gemini",
        model="gemini-2.5-pro",
        api_key="AIza-test-key",
        urlopen_fn=_make_mock_urlopen("gemini"),
    )
    assert len(captured_calls) == 40
    assert "generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key=AIza-test-key" in captured_calls[0][0]
    assert res_gem["hat_c_bb_8"] == res_oai["hat_c_bb_8"]


def test_cli_help_offline_demo_and_experiment29_dry_run_audit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. CLI --help via python -m plato_loop.blackbox_profiler
    help_out = subprocess.check_output(
        [sys.executable, "-m", "plato_loop.blackbox_profiler", "--help"],
        cwd=str(ROOT),
        text=True,
        timeout=30,
    )
    assert "--demo-offline" in help_out
    assert "--provider" in help_out

    # 2. CLI --demo-offline
    demo_out = tmp_path / "demo_out.json"
    blackbox_cli_main(["--demo-offline", "--out", str(demo_out)])
    captured = capsys.readouterr().out
    parsed_demo = json.loads(captured)
    assert parsed_demo["demo_ok"] is True
    assert parsed_demo["battery_size"] == 40
    assert parsed_demo["n_observables"] == 32
    assert demo_out.exists()

    # 3. Experiment 29 --dry-run-audit in-repo
    exp29 = ROOT / "experiments" / "29_eccs_blackbox_rosetta_tomography.py"
    audit_out = subprocess.check_output(
        [sys.executable, str(exp29), "--dry-run-audit"],
        cwd=str(ROOT),
        text=True,
        timeout=60,
    )
    assert "DRY_AUDIT_OK_ROSETTA29:" in audit_out
    audit_json = json.loads(audit_out.split("DRY_AUDIT_OK_ROSETTA29:", 1)[1].strip())
    assert audit_json["audit_passed"] is True
    assert audit_json["using_package_imports"] is True
    assert audit_json["n_models"] == 15
    assert audit_json["zero_prompt_overlap_with_theory1"] is True
    assert audit_json["zero_gated_repos"] is True

    # 4. Experiment 29 standalone single-file portability check (isolated tmp_path without plato_loop)
    isolated_script = tmp_path / "29_standalone_check.py"
    shutil.copy2(exp29, isolated_script)
    standalone_out = subprocess.check_output(
        [sys.executable, str(isolated_script), "--dry-run-audit"],
        cwd=str(tmp_path),
        text=True,
        timeout=60,
    )
    assert "DRY_AUDIT_OK_ROSETTA29:" in standalone_out


def test_repo_hygiene_no_em_dashes_or_hardcoded_user_paths() -> None:
    checked_files = [
        ROOT / "plato_loop" / "blackbox_profiler.py",
        ROOT / "plato_loop" / "__init__.py",
        ROOT / "pyproject.toml",
        ROOT / "experiments" / "29_eccs_blackbox_rosetta_tomography.py",
        ROOT / "tests_e2e" / "test_blackbox_rosetta.py",
    ]
    forbidden_home = str(Path.home())
    em_dash = chr(0x2014)
    prose_double_dash = " " + ("-" * 2) + " "
    for fp in checked_files:
        txt = fp.read_text(encoding="utf-8")
        assert em_dash not in txt, f"Found forbidden em dash in {fp.name}"
        assert prose_double_dash not in txt, f"Found forbidden prose double-hyphen in {fp.name}"
        assert forbidden_home not in txt, f"Found hardcoded user path in {fp.name}"
