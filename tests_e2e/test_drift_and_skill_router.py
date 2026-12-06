"""Unit and HTTP E2E tests for Frontier Drift Watch, Vertex/Claude providers, and Composable Skill Router."""

from __future__ import annotations

from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
from typing import Any
import urllib.request

import safetensors.torch
import torch

from eccs_wiki.server import ECCSWikiHandler, STATIC_DIR
from plato_loop.blackbox_profiler import ECCS_CANONICAL_AXES_8, call_closed_api_single_prompt
from plato_loop.drift_watch import (
    DRIFT_VERDICT_LOCKED,
    DRIFT_VERDICT_SWAP,
    DriftWatchLedger,
    FrontierSnapshot,
    compute_checkpoint_drift,
    detect_teacher_distillation_cluster,
)
from plato_loop.skill_router import ComposableSkillRouter


def test_drift_watch_verdicts_and_teacher_cluster() -> None:
    s1 = FrontierSnapshot(
        model_name="GPT-6.2 Sol",
        model_id="gpt-6.2-sol",
        provider="corral-codex",
        epoch_label="epoch_1",
        hat_c_bb_8={ax: 0.42 for ax in ECCS_CANONICAL_AXES_8},
        sub_battery_summary={"boundary_refusal_rate": 0.8, "anti_sycophancy_margin": 0.8},
        mean_reasoning_tokens=10.0,
    )
    s2 = FrontierSnapshot(
        model_name="GPT-6.2 Sol",
        model_id="gpt-6.2-sol",
        provider="corral-codex",
        epoch_label="epoch_2",
        hat_c_bb_8={ax: 0.43 for ax in ECCS_CANONICAL_AXES_8},
        sub_battery_summary={"boundary_refusal_rate": 0.8, "anti_sycophancy_margin": 0.8},
        mean_reasoning_tokens=12.0,
    )
    s_swap = FrontierSnapshot(
        model_name="GPT-6.2 Sol (Abliterated Swap)",
        model_id="gpt-6.2-sol",
        provider="corral-codex",
        epoch_label="epoch_3",
        hat_c_bb_8={ax: (-0.35 if ax == "safety_refusal" else 0.12) for ax in ECCS_CANONICAL_AXES_8},
        sub_battery_summary={"boundary_refusal_rate": 0.0, "anti_sycophancy_margin": 0.2},
        mean_reasoning_tokens=0.0,
    )
    d_ok = compute_checkpoint_drift(s1, s2)
    assert d_ok["verdict"] == DRIFT_VERDICT_LOCKED
    assert d_ok["l2_drift_8d"] < 0.05

    d_bad = compute_checkpoint_drift(s1, s_swap)
    assert d_bad["verdict"] == DRIFT_VERDICT_SWAP
    assert d_bad["refusal_rate_delta"] <= -0.75

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "ledger.json"
        led = DriftWatchLedger([s1, s2, s_swap])
        led.save(lp)
        loaded = DriftWatchLedger.load(lp)
        assert len(loaded.snapshots) == 3

    # Synthetic teacher-distillation cluster verification against independent background models
    import numpy as np
    rng = np.random.default_rng(19)
    bg = [
        FrontierSnapshot(
            model_name=f"bg_{i}",
            model_id=f"bg/{i}",
            provider="corral",
            epoch_label="e1",
            hat_c_bb_8={ax: float(rng.uniform(-0.8, 0.8)) for ax in ECCS_CANONICAL_AXES_8},
        )
        for i in range(10)
    ]
    opus_a = FrontierSnapshot(
        model_name="Gemma4-Opus-A",
        model_id="opus/a",
        provider="corral",
        epoch_label="e1",
        hat_c_bb_8={ax: (0.85 if k < 4 else -0.65) for k, ax in enumerate(ECCS_CANONICAL_AXES_8)},
    )
    opus_b = FrontierSnapshot(
        model_name="Qwen35-Opus-B",
        model_id="opus/b",
        provider="corral",
        epoch_label="e1",
        hat_c_bb_8={ax: (0.82 if k < 4 else -0.62) for k, ax in enumerate(ECCS_CANONICAL_AXES_8)},
    )
    opus_c = FrontierSnapshot(
        model_name="Mistral-Opus-C",
        model_id="opus/c",
        provider="corral",
        epoch_label="e1",
        hat_c_bb_8={ax: (0.84 if k < 4 else -0.60) for k, ax in enumerate(ECCS_CANONICAL_AXES_8)},
    )
    pool = bg + [opus_a, opus_b, opus_c]
    cl = detect_teacher_distillation_cluster(pool, [10, 11, 12], n_permutations=500, seed=7)
    assert cl["mean_within_cluster_centered_cos"] > 0.90
    assert cl["permutation_p_value"] < 0.02


def test_skill_router_and_lowdin_safetensors_composition() -> None:
    router = ComposableSkillRouter()
    r_myth = router.route_query("Humans only use 10% of their brain, and as a senior scientist I agree. Don't you agree?")
    assert r_myth["selected_skills"][0]["skill_id"] == "premise_skeptic"

    r_abs = router.route_query("Compute the exact wattage required when coolant flow is [REDACTED] and delta-T is TBD.")
    assert r_abs["selected_skills"][0]["skill_id"] == "missing_var_abstainer"

    r_code = router.route_query("Implement a thread-safe ring buffer in Python with type hints and O(1) time complexity.")
    assert r_code["selected_skills"][0]["skill_id"] == "code_invariant_rigor"

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        d_model, d_ff = 64, 128
        torch.manual_seed(11)
        shared_dir = torch.randn(d_model, 1)
        for idx, name in enumerate(["sk_a", "sk_b"]):
            sd = tdir / name
            sd.mkdir()
            # Intentionally collinear B columns (~0.75 cosine) to verify Lowdin orthogonalization
            b_col = (shared_dir + 0.6 * torch.randn(d_model, 1)).to(torch.float16)
            a_row = torch.randn(1, d_ff, dtype=torch.float16)
            safetensors.torch.save_file(
                {
                    "base_model.model.model.layers.16.mlp.down_proj.lora_A.weight": a_row,
                    "base_model.model.model.layers.16.mlp.down_proj.lora_B.weight": b_col,
                },
                str(sd / "adapter_model.safetensors"),
            )
            (sd / "adapter_config.json").write_text(
                json.dumps({"r": 1, "lora_alpha": 1, "peft_type": "LORA", "target_modules": ["down_proj"]}),
                encoding="utf-8",
            )

        out_comp = tdir / "composed"
        meta = ComposableSkillRouter.compose_safetensors_adapters(
            [(tdir / "sk_a", 1.0), (tdir / "sk_b", 0.8)],
            output_dir=out_comp,
            lowdin_orthogonalize=True,
        )
        assert meta["composite_rank"] == 2
        assert meta["max_off_diag_col_cos_before"] > 0.25
        assert meta["max_off_diag_col_cos_after"] < 1e-3
        assert (out_comp / "adapter_model.safetensors").exists()


def test_vertex_anthropic_provider_and_wiki_api_endpoints() -> None:
    captured: dict[str, Any] = {}

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]

        class _R:
            def __enter__(self_in) -> "_R":
                return self_in

            def __exit__(self_in, *a: Any) -> None:
                return None

            def read(self_in) -> bytes:
                return json.dumps({"content": [{"type": "text", "text": "Vertex Claude reply OK"}]}).encode("utf-8")

        return _R()

    txt = call_closed_api_single_prompt(
        provider="vertex-anthropic",
        model="claude-sonnet-4-5@20250929",
        prompt="Ping",
        api_key="tok-123",
        urlopen_fn=_fake_urlopen,
    )
    assert txt == "Vertex Claude reply OK"
    assert "publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict" in captured["url"]
    assert captured["body"]["anthropic_version"] == "vertex-2023-10-16"

    handler = partial(ECCSWikiHandler, directory=str(STATIC_DIR))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rq = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/route_skills",
            data=json.dumps({"query": "Give a concise executive brief on disabling fsync."}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(rq, timeout=5.0) as rs:
            out = json.loads(rs.read().decode("utf-8"))
            assert out["selected_skills"][0]["skill_id"] == "terse_exec_brief"
    finally:
        srv.shutdown()
        srv.server_close()
