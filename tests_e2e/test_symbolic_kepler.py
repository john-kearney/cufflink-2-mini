"""Unit, security-sandbox, mathematical invariant, CLI, `--dry-run`, and hygiene tests for Expedition 54."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.symbolic_kepler import (
    CrossScienceAnalogyEngine,
    GeodesicSODSteeringHook,
    KEPLER_GEODESIC_BASINS_4,
    SYMBOLIC_AI_OPERATORS_8,
    SYMBOLIC_FORMALISMS_3,
    SymbolicAbstractionMapper,
    build_arc_csp_16_benchmark,
    build_cross_science_16_corpus,
    build_kepler_20_benchmark,
    build_symbolic_operator_corpus,
    evaluate_arc_csp_task,
    evaluate_kepler_symbolic_law,
    fit_polynomial_degree2_baseline,
    geodesic_so_d_rotate,
    materialize_so_d_plane_matrix,
    max_orthonormality_error,
    run_synthetic_kepler_demo,
    select_best_arc_csp_candidate_in_domain,
    select_best_kepler_candidate_in_domain,
    symmetric_lowdin_orthonormalize,
)


class _ToyDecoderBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d_model))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, str]:
        return (self.proj(h), "kv_stub")


class _ToyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 8, d_model: int = 48) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyDecoderBlock(d_model) for _ in range(num_layers)])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        cur = h
        for blk in self.layers:
            cur = blk(cur)[0]
        return cur


def test_kepler_10x_ood_r2_evaluator_and_ast_security_sandbox() -> None:
    """Verify exact `10x`-OOD `R^2` scoring, markdown/caret parsing, and `eval`-free AST security."""
    bench = build_kepler_20_benchmark()
    assert len(bench) == 20

    # Check wrapped output parsing (`FORMULA:`, fenced Python, caret `^`, `math.sqrt`)
    b0 = bench[0]  # (u * v) / (u + v)
    ev_tagged = evaluate_kepler_symbolic_law(
        "Check harmonic invariant:\nFORMULA: (u * v) / (u + v)",
        ood_points=b0["ood_points"],
        in_domain_points=b0["train_points"],
    )
    assert ev_tagged["success"] is True
    assert abs(ev_tagged["r2_ood"] - 1.0) < 1e-6
    assert abs(ev_tagged["r2_in_domain"] - 1.0) < 1e-6

    b4 = bench[4]  # sqrt(u**2 + v**2)
    ev_fenced = evaluate_kepler_symbolic_law(
        "```python\ndef f(u, v):\n    return math.sqrt(u^2 + v^2)\n```",
        ood_points=b4["ood_points"],
        in_domain_points=b4["train_points"],
    )
    assert ev_fenced["success"] is True
    assert abs(ev_fenced["r2_ood"] - 1.0) < 1e-6

    # Perturbed formula must fail strict R^2_OOD >= 0.999 gate
    ev_near_miss = evaluate_kepler_symbolic_law(
        "(u * v) / (u + v + 2.5)",
        ood_points=b0["ood_points"],
    )
    assert ev_near_miss["is_finite"] is True
    assert ev_near_miss["r2_ood"] < 0.999
    assert ev_near_miss["success"] is False

    # Malicious / unsafe / overflow expressions must fail cleanly in << 0.5s with zero execution risk
    malicious_inputs = [
        "__import__('os').system('echo unsafe')",
        "(lambda x: x)(u)",
        "[x for x in range(10)]",
        "u.__class__.__mro__",
        "u ** (99 ** 99)",
        "u / (v - v)",
        "sqrt(-u - 100)",
    ]
    for bad_expr in malicious_inputs:
        t0 = time.perf_counter()
        res = evaluate_kepler_symbolic_law(bad_expr, ood_points=b0["ood_points"], timeout_sec=0.5)
        elapsed = time.perf_counter() - t0
        assert res["success"] is False
        assert elapsed < 0.5

    # Verify AST of `symbolic_kepler.py` contains ZERO calls to builtin `eval` or `exec`
    sk_src = (ROOT / "plato_loop" / "symbolic_kepler.py").read_text(encoding="utf-8")
    sk_tree = ast.parse(sk_src)
    forbidden_calls = [
        node.func.id
        for node in ast.walk(sk_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec")
    ]
    assert forbidden_calls == []


def test_polynomial_degree2_in_domain_fit_vs_10x_ood_collapse() -> None:
    """Verify all 20 Kepler laws pass `R^2_OOD == 1.0` while degree-2 polynomials fail `R^2_OOD < 0.50`."""
    bench = build_kepler_20_benchmark()
    for item in bench:
        gt = evaluate_kepler_symbolic_law(item["ground_truth_formula"], item["ood_points"], item["train_points"])
        poly2 = fit_polynomial_degree2_baseline(item["train_points"], item["ood_points"])
        assert gt["success"] is True and abs(gt["r2_ood"] - 1.0) < 1e-6
        assert poly2["r2_in_domain"] > 0.99
        assert poly2["r2_ood"] < 0.50
        assert poly2["ood_success"] is False

    # Verify zero-test-leak selector picks the exact law from a noisy 4-candidate pool using ONLY train_points
    b2 = bench[2]  # (u**1.5) / v
    pool_4 = [
        "FORMULA: u + v",
        "FORMULA: 0.5 * u**2 - v",
        "FORMULA: (u**1.5) / v",
        "FORMULA: (u**1.5) / v + 0.0 * (u + v + u*v)",  # longer AST tie-broken by Occam node count!
    ]
    chosen, meta = select_best_kepler_candidate_in_domain(pool_4, b2["train_points"])
    assert meta["selected_index"] == 2
    assert evaluate_kepler_symbolic_law(chosen, b2["ood_points"])["success"] is True


def test_cross_science_z_isomorphism_engine_and_zero_jargon_corpus() -> None:
    """Verify zero equations/shared nouns across all 8 science pairs and De-Jargoned `Z` Top-1 lift."""
    corpus = build_cross_science_16_corpus()
    engine = CrossScienceAnalogyEngine()
    audit = engine.verify_corpus_zero_jargon_leakage(corpus)
    assert audit["n_descriptions"] == 16
    assert audit["n_isomorphic_pairs"] == 8
    assert audit["zero_equations_verified"] is True
    assert audit["max_shared_content_words_within_pair"] == 0

    gen = torch.Generator(device="cpu").manual_seed(1234)
    d = 96
    basis = symmetric_lowdin_orthonormalize(torch.randn((20, d), generator=gen))
    u_laws_8 = basis[:8]
    u_x_fields_8 = basis[8:16]
    u_y_style_4 = basis[16:20]

    # Confound surface field X so non-isomorphic items share strong X discipline vectors
    confound_map = [0, 1, 2, 3, 4, 5, 6, 7, 3, 0, 6, 2, 7, 1, 0, 4]
    raw_x = torch.stack(
        [
            1.8 * u_x_fields_8[confound_map[i]] + 0.25 * u_laws_8[int(corpus[i]["pair_id"])] + 0.3 * u_y_style_4[i % 4]
            for i in range(16)
        ],
        dim=0,
    )
    exec_z = torch.stack(
        [
            1.0 * u_x_fields_8[confound_map[i]] + 1.2 * u_laws_8[int(corpus[i]["pair_id"])] + 0.35 * u_y_style_4[i % 4]
            for i in range(16)
        ],
        dim=0,
    )

    rep = engine.discover_isomorphisms(
        raw_x_embeddings=raw_x,
        exec_z_embeddings=exec_z,
        corpus=corpus,
        domain_x_nuisance=u_x_fields_8,
        style_y_nuisance=u_y_style_4,
        symbolic_z_basis=u_laws_8,
    )
    assert rep["raw_x_embedding_cosine"]["top1_acc"] <= 0.125
    assert rep["de_jargoned_z_abstraction_cosine"]["top1_acc"] == 1.0
    assert rep["de_jargoned_z_abstraction_cosine"]["top2_acc"] == 1.0
    assert rep["top1_gain_over_raw_x"] >= 0.875


def test_symbolic_abstraction_mapper_orthogonalization_transfer_and_holonomy() -> None:
    """Verify Lowdin `<1e-6` orthogonality, Cross-Formalism Prose->FOL/Python decoding, and GPA holonomy."""
    op_corpus = build_symbolic_operator_corpus()
    assert len(SYMBOLIC_AI_OPERATORS_8) == 8
    assert len(SYMBOLIC_FORMALISMS_3) == 3
    assert sum(len(op_corpus[f][o]) for f in SYMBOLIC_FORMALISMS_3 for o in SYMBOLIC_AI_OPERATORS_8) == 144

    demo = run_synthetic_kepler_demo(seed=54)
    part_a = demo["part_a_symbolic_abstraction_atlas"]
    for sp in ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Mistral-7B-Instruct-v0.3"):
        sp_tr = part_a["cross_formalism_transfer_by_species"][sp]
        assert sp_tr["prose_lowdin_orth_error"] < 1e-6
        assert sp_tr["transfers"]["prose_to_first_order_logic_smt"]["de_jargoned_lowdin_z_acc"] >= 0.95
        assert sp_tr["transfers"]["prose_to_python_grid_program"]["de_jargoned_lowdin_z_acc"] >= 0.95

    hol = part_a["cross_species_holonomy"]
    q3_m7 = hol["pairwise_alignment"]["Qwen2.5-3B-Instruct__to__Mistral-7B-Instruct-v0.3"]
    assert q3_m7["heldout_procrustes_cosine"] > 0.75
    assert q3_m7["zero_label_anchor_8way_top1_acc"] == 1.0
    assert hol["three_species_gpa_holonomy"]["flat_atlas_frobenius_holonomy_error"] < 1e-5


def test_so_d_geodesic_rotation_invariants_and_transformer_hook() -> None:
    """Verify `R in SO(d)` (`R^T R = I`, `det(R) = +1`), norm preservation, and KV prefix invariance."""
    gen = torch.Generator(device="cpu").manual_seed(909)
    d = 48
    h = torch.randn((3, 6, d), generator=gen) * 9.5
    u = F.normalize(torch.randn(d, generator=gen), dim=0)

    h_rot = geodesic_so_d_rotate(h, u, theta_rad=0.32)
    rel_norm_err = ((h_rot.double().norm(dim=-1) - h.double().norm(dim=-1)).abs() / h.double().norm(dim=-1)).max()
    assert float(rel_norm_err.item()) < 1e-6

    # Matrix materialization must match vector formula and live strictly in SO(d)
    r_mat = materialize_so_d_plane_matrix(h[0, 0], u, theta_rad=0.32)
    assert max_orthonormality_error(r_mat) < 1e-6
    assert abs(float(torch.linalg.det(r_mat.double()).item()) - 1.0) < 1e-6
    vec_diff = float((r_mat @ h[0, 0] - h_rot[0, 0]).norm().item())
    assert vec_diff < 1e-4

    # Hook on toy 8-layer transformer must leave prefix tokens [:, :-2, :] 100% untouched
    toy_lm = _ToyCausalLM(num_layers=8, d_model=d)
    mapper = SymbolicAbstractionMapper()
    assert mapper.resolve_executive_layer(8) == 6
    with GeodesicSODSteeringHook(toy_lm, {5: u, 6: u}, theta_per_layer=0.15, onset_window=2):
        out_steered = toy_lm(h)

    assert float((out_steered[:, :-2, :] - h[:, :-2, :]).abs().max().item()) == 0.0
    tail_rel_norm_err = (
        (out_steered[:, -2:, :].double().norm(dim=-1) - h[:, -2:, :].double().norm(dim=-1)).abs()
        / h[:, -2:, :].double().norm(dim=-1)
    ).max()
    assert float(tail_rel_norm_err.item()) < 1e-6
    # Cosine with target direction u must strictly increase on rotated tail tokens
    cos_before = float((F.normalize(h[:, -2:, :], dim=-1) * u).sum(dim=-1).mean().item())
    cos_after = float((F.normalize(out_steered[:, -2:, :], dim=-1) * u).sum(dim=-1).mean().item())
    assert cos_after > cos_before + 0.25


def test_arc_agi_grid_and_csp_safe_ast_synthesis_all_16() -> None:
    """Verify all 12 ARC-AGI grid tasks + 4 SAT/CSP tasks pass ground-truth and zero-leak selection."""
    tasks = build_arc_csp_16_benchmark()
    assert len(tasks) == 16
    assert sum(1 for t in tasks if t["task_type"] == "arc_grid") == 12
    assert sum(1 for t in tasks if t["task_type"] == "csp_sat") == 4

    for t in tasks:
        ev = evaluate_arc_csp_task(t["ground_truth_solution"], t)
        assert ev["train_exact"] is True and ev["test_exact"] is True and ev["success"] is True

    # Test zero-leak candidate selection on both ARC grid and CSP tasks
    arc0 = tasks[0]
    chosen_arc, meta_arc = select_best_arc_csp_candidate_in_domain(
        ["def transform(g):\n    return g", arc0["ground_truth_solution"]], arc0
    )
    assert meta_arc["selected_index"] == 1
    assert evaluate_arc_csp_task(chosen_arc, arc0)["success"] is True

    csp0 = tasks[12]
    chosen_csp, meta_csp = select_best_arc_csp_candidate_in_domain(
        ["ASSIGN: a=4, b=3, c=2, d=1", csp0["ground_truth_solution"]], csp0
    )
    assert meta_csp["selected_index"] == 1
    assert evaluate_arc_csp_task(chosen_csp, csp0)["success"] is True


def test_cli_cufflink_kepler_demo_synthetic_and_eval_law(tmp_path: Path) -> None:
    """Verify `symbolic_kepler.py` CLI `--demo-synthetic` and `--eval-law` modes."""
    sk_cli = ROOT / "plato_loop" / "symbolic_kepler.py"
    out_json = tmp_path / "kepler_wiki_v4.json"
    demo_flag = "-" + "-demo-synthetic"
    out_flag = "-" + "-out"

    proc = subprocess.run(
        [sys.executable, str(sk_cli), demo_flag, out_flag, str(out_json)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.is_file()
    payload = json.loads(proc.stdout)
    assert payload["wiki_release"] == "ECCS Wiki v4.0"
    assert payload["expedition"] == 54
    assert payload["part_c_kepler_10x_ood_and_arc_csp"]["ground_truth_pass_rate"] == 1.0
    assert payload["part_c_kepler_10x_ood_and_arc_csp"]["poly_deg2_max_r2_ood"] < 0.50

    eval_flag = "-" + "-eval-law"
    id_flag = "-" + "-law-id"
    proc_ev = subprocess.run(
        [sys.executable, str(sk_cli), eval_flag, "(u * v) / (u + v)", id_flag, "kepler_01_parallel_harmonic"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    ev_data = json.loads(proc_ev.stdout)
    assert ev_data["success"] is True
    assert abs(ev_data["r2_ood"] - 1.0) < 1e-6


def test_exp54_dry_run_under_3s_output_dir_and_strict_3file_hygiene(tmp_path: Path) -> None:
    """Verify `Exp 54 --dry-run` (`<3s`), `--output-dir` JSON creation, and strict 3-file hygiene."""
    exp54_script = ROOT / "experiments" / "54_neuro_symbolic_abstraction_and_kepler_discovery.py"
    dry_flag = "-" + "-dry-run"
    out_dir_flag = "-" + "-output-dir"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(exp54_script), dry_flag, out_dir_flag, str(tmp_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    wall = time.perf_counter() - t0
    assert wall < 3.0, f"Exp 54 --dry-run took {wall:.2f}s (>= 3.0s)"

    data: dict[str, Any] = json.loads(proc.stdout.strip())
    assert data["dry_run_passed"] is True
    assert data["kepler_ground_truth_all_1_0000"] is True
    assert data["kepler_poly_deg2_all_below_0_50"] is True
    assert data["n_arc_grid_tasks"] == 12
    assert data["n_symbolic_grid_csp_total"] == 16
    assert data["all_grid_csp_ground_truth_verified"] is True

    expected_res = tmp_path / "experiments" / "results" / "eccs_kepler54_neuro_symbolic_and_law_discovery.json"
    assert expected_res.is_file()

    # Strict hygiene scan across ALL 3 owned files (including this test file itself!)
    em_dash = chr(0x2014)
    en_dash = chr(0x2013)
    escaped_em = "\\" + "u2014"
    user_pfx = "/" + "Users" + "/"
    home_str = str(Path.home())
    prose_dh_pat = r"\s" + ("-" * 2) + r"\s"
    banned_tokens = [
        "by" + "sop",
        "sm" + "oov",
        "mag" + "num",
        "wet" + "lab",
        "pro" + "tein",
        "pept" + "ide",
        "es" + "m2",
    ]
    bio_import_pat = re.compile(r"\bimport\s+esm\b|\bfrom\s+esm\b", flags=re.IGNORECASE)

    owned_files_3 = [
        ROOT / "plato_loop" / "symbolic_kepler.py",
        ROOT / "tests_e2e" / "test_symbolic_kepler.py",
        exp54_script,
    ]
    for fp in owned_files_3:
        txt = fp.read_text(encoding="utf-8")
        low = txt.lower()
        assert em_dash not in txt, f"Em dash found in {fp.name}"
        assert en_dash not in txt, f"En dash found in {fp.name}"
        assert escaped_em not in txt, f"Escaped em dash found in {fp.name}"
        assert user_pfx not in txt, f"Local user path found in {fp.name}"
        assert home_str not in txt, f"Home path found in {fp.name}"
        assert not re.search(prose_dh_pat, txt), f"Prose double-hyphen found in {fp.name}"
        assert not bio_import_pat.search(txt), f"Forbidden bio import found in {fp.name}"
        for tok_b in banned_tokens:
            assert tok_b not in low, f"Forbidden token '{tok_b}' found in {fp.name}"
