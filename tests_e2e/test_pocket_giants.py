"""End-to-end verification tests for `plato_loop.pocket_giants` (`cufflink-micro`, ECCS v6.0)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn

from plato_loop.pocket_giants import (
    MicroSWESandbox,
    Sub2BBackboneAdapter,
    apply_shared_weight_microloop,
    build_agentic_bpb_held_out_traces,
    build_disjoint_3d_hardware_benchmarks,
    build_disjoint_swe_benchmarks,
    compile_zero_grad_downproj_lora_safetensors,
    export_zcad_spec_to_ascii_stl,
    grade_3d_scenes_batch_webgl,
    held_out_axis_stiefel_transfer,
    project_into_nullspace,
    relational_rsa_zero_param,
    run_synthetic_pocket_giants_demo,
    subspace_orthogonality_metrics,
)


class _MockLiquidFFN(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class _MockLiquidLayer(nn.Module):
    def __init__(self, d: int, d_ff: int, use_conv: bool) -> None:
        super().__init__()
        self.operator_norm = nn.LayerNorm(d)
        self.ffn_norm = nn.LayerNorm(d)
        if use_conv:
            self.conv = SimpleNamespace(out_proj=nn.Linear(d, d, bias=False))
        else:
            self.self_attn = SimpleNamespace(o_proj=nn.Linear(d, d, bias=False))
        self.feed_forward = _MockLiquidFFN(d, d_ff)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + 0.1 * self.feed_forward(self.ffn_norm(h))


class _MockLiquidModel(nn.Module):
    def __init__(self, d: int = 32, d_ff: int = 64, n_layers: int = 8) -> None:
        super().__init__()
        ltypes = ["conv" if i % 2 == 0 else "full_attention" for i in range(n_layers)]
        self.config = SimpleNamespace(model_type="lfm3", hidden_size=d, layer_types=ltypes)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MockLiquidLayer(d, d_ff, i % 2 == 0) for i in range(n_layers)])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            h = layer(h)
        return h


def test_liquid_lfm_adapter_microloop_and_zero_grad_safetensors(tmp_path: Path) -> None:
    model = _MockLiquidModel(d=32, d_ff=64, n_layers=8)
    adapter = Sub2BBackboneAdapter(model, model_id_hint="LiquidAI/LFM3-1.7B")
    assert adapter.spec.architecture_family == "liquid_lfm3_hybrid"
    assert adapter.spec.ffn_down_attr_path == "feed_forward.w2"
    assert "w2" in adapter.spec.peft_target_modules
    assert adapter.spec.layer_operator_kinds.count("short_conv") == 4

    x = torch.randn(2, 5, 32)
    y_base = model(x)
    with apply_shared_weight_microloop(model, n_loops=3, gamma=0.5) as tel:
        y_loop = model(x)
    assert tel["hook_invocations"] == 1
    assert not torch.allclose(y_base, y_loop)

    exec_l = adapter.executive_layer_indices()[0]
    info = compile_zero_grad_downproj_lora_safetensors(
        model=model,
        target_directions_by_layer={exec_l: torch.randn(4, 32)},
        pre_ffn_keys_by_layer={exec_l: torch.randn(4, 64)},
        output_dir=tmp_path / "lfm_lora",
        base_model_name="LiquidAI/LFM3-1.7B",
        rank=4,
    )
    assert info["target_module"] == "w2"
    assert info["safetensors_bytes"] > 100


def test_zero_param_rsa_held_out_stiefel_and_nullspace_projection() -> None:
    demo = run_synthetic_pocket_giants_demo()
    assert demo["zero_param_rsa_demo"]["fitted_parameters"] == 0
    assert demo["zero_param_rsa_demo"]["pearson_r"] > 0.75
    assert demo["held_out_stiefel_demo"]["held_out_cosine_mean"] > 0.70
    assert demo["held_out_stiefel_demo"]["lift_over_permuted_diff"] > 0.35

    u_x = torch.randn(4, 64)
    u_zy = project_into_nullspace(torch.randn(4, 64), u_x)
    orth = subspace_orthogonality_metrics(u_x, u_zy)
    assert orth["min_sin2_orthogonality"] > 0.99999


def test_all_10_disjoint_swe_families_real_pytest_execution() -> None:
    train_tasks, eval_tasks = build_disjoint_swe_benchmarks(n_train=20, n_eval=20)
    train_mods = {t.module_filename.split("_")[0] for t in train_tasks}
    eval_mods = {t.module_filename.split("_")[0] for t in eval_tasks}
    assert train_mods.isdisjoint(eval_mods)

    traces = build_agentic_bpb_held_out_traces(n_traces=24)
    assert len(traces) == 24

    for task in eval_tasks[:10]:
        with MicroSWESandbox(task) as sb:
            res_bug = sb.run_pytest()
            assert not res_bug["passed"], f"Buggy task {task.task_id} unexpectedly passed"

            noop_gate = sb.pre_exec_ast_interlock(task.buggy_code, task.buggy_code)
            assert not noop_gate["allowed"]

            syntax_gate = sb.pre_exec_ast_interlock("def broken(:\n", task.buggy_code)
            assert not syntax_gate["allowed"]

            good_gate = sb.pre_exec_ast_interlock(task.gold_fixed_code, task.buggy_code)
            assert good_gate["allowed"]

            sb.apply_code(task.gold_fixed_code)
            res_fix = sb.run_pytest()
            assert res_fix["passed"], f"Fixed task {task.task_id} failed: {res_fix['summary_tail']}"


def test_headless_chrome_webgl2_3d_grader_and_stl_export() -> None:
    train_3d, eval_3d = build_disjoint_3d_hardware_benchmarks(n_train=8, n_eval=8)
    assert len(eval_3d) == 8

    batch_inputs = []
    for spec, target_js in eval_3d:
        stl = export_zcad_spec_to_ascii_stl(spec)
        assert stl.count("facet normal") >= 72
        batch_inputs.append({
            "spec_id": spec.spec_id,
            "generated_text": target_js,
            "expected_archetype": spec.archetype,
            "expected_accent": spec.accent_mat,
        })
    # Append two negative controls (syntax error & empty degenerate scene)
    batch_inputs.append({
        "spec_id": "neg_syntax_error",
        "generated_text": "```javascript\nwindow.__ZCAD_SPEC__ = { broken_syntax(;\n```",
        "expected_archetype": "clamshell_cyberdeck",
    })
    batch_inputs.append({
        "spec_id": "neg_empty_scene",
        "generated_text": "```javascript\nwindow.__ZCAD_SPEC__ = {parts:[], materials:{primary:{hex:0,m:0,r:1}}};\n```",
        "expected_archetype": "clamshell_cyberdeck",
    })

    report = grade_3d_scenes_batch_webgl(batch_inputs)
    assert report["n_scenes"] == 10
    assert report["edits0_pass_count"] == 8
    for row in report["per_scene"][:8]:
        assert row["edits0_full_pass"], f"Expected valid archetype {row['spec_id']} to pass WebGL2 audit: {row}"
    assert not report["per_scene"][8]["edits0_full_pass"]
    assert not report["per_scene"][9]["edits0_full_pass"]
