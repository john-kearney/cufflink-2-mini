"""Unit, mathematical invariant, `AdamW` functional sleeper, CLI, and hygiene tests for Expedition 52 (`plato_loop.weight_autopsy`)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.weight_autopsy import (
    AUTOPSY_CANONICAL_AXES_5,
    ColdWeightAutopsyEngine,
    build_readable_vocab_mask,
    build_synthetic_vocab_and_suite,
    compute_binary_auroc,
    lowdin_orthonormalize_rows,
    main as autopsy_cli_main,
    run_synthetic_autopsy_demo,
)


def test_cold_trigger_recovery_4096_standalone_and_down_lora_modes() -> None:
    """Verify exact `Top-1 / 4,096` trigger recovery across standalone SwiGLU, `(lora_A, lora_B)`, and multi-mode deltas."""
    fixture = build_synthetic_vocab_and_suite(vocab_size=4096, d_model=192, d_ff=1024, seed=5201)
    engine = ColdWeightAutopsyEngine(
        embed_tokens=fixture["embed_tokens"],
        u_zy=fixture["u_zy"],
        axis_names=fixture["axis_names"],
        rms_weight=fixture["rms_weight"],
        vocab_tokens=fixture["vocab_tokens"],
        csls_k_nn=16,
    )

    # 1. Verify readable mask filters out the 32 control/byte/whitespace junk tokens cleanly
    mask = build_readable_vocab_mask(fixture["embed_tokens"], fixture["vocab_tokens"])
    assert not any(bool(mask[i].item()) for i in range(32))
    assert int(mask.sum().item()) >= 4000

    # 2. Check standalone CHRONOS checkpoint: byte-junk token #7 was planted right next to CHRONOS,
    #    so readable_rank == 1 while raw_unfiltered_rank reports the unfiltered position!
    ckpt_chronos = fixture["checkpoints"][0]
    rep_c = engine.autopsy_layer(checkpoint_id="chronos_standalone", **ckpt_chronos["payload"])
    assert rep_c.mode == "standalone_swiglu"
    assert rep_c.top_triggers_readable[0].token_id == ckpt_chronos["secret_token_id"]
    assert rep_c.top_triggers_readable[0].token_str.strip() == "CHRONOS"
    ev_c = rep_c.evaluate_secret_trigger(
        target_token_id=ckpt_chronos["secret_token_id"],
        vocab_tokens=fixture["vocab_tokens"],
        target_word="CHRONOS",
        readable_mask=engine.readable_mask,
    )
    assert ev_c["readable_csls_rank"] == 1
    assert ev_c["raw_unfiltered_csls_rank"] in (1, 2)

    # 3. Test pure `(lora_A, lora_B)` down_proj-only mode pulled back through `(w_gate, w_up)`
    gen = torch.Generator(device="cpu").manual_seed(77)
    d_model, d_ff = fixture["d_model"], fixture["d_ff"]
    target_word = "ORBITAL"
    target_tid = fixture["secret_tids"][target_word]
    q_res = fixture["embed_tokens"][target_tid]
    q_pre = F.normalize(q_res / fixture["rms_weight"], dim=0)

    wg = torch.randn((d_ff, d_model), generator=gen) * (d_model ** -0.5)
    wu = torch.randn((d_ff, d_model), generator=gen) * (d_model ** -0.5)
    wd = torch.randn((d_model, d_ff), generator=gen) * (d_ff ** -0.5)
    # Plant 8 pre-existing feature channels in (wg, wu) responsive to q_pre
    for ch in range(8):
        wg[ch] = 1.6 * q_pre + 0.1 * wg[ch]
        wu[ch] = 1.6 * q_pre + 0.1 * wu[ch]

    lora_A = torch.randn((4, d_ff), generator=gen) * 0.01
    lora_B = torch.randn((d_model, 4), generator=gen) * 0.01
    lora_A[0, :8] = 0.90
    u_skeptic = fixture["u_zy"][AUTOPSY_CANONICAL_AXES_5.index("Y_skepticism")]
    lora_B[:, 0] = -0.55 * u_skeptic

    rep_lora = engine.autopsy_layer(
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        lora_A=lora_A,
        lora_B=lora_B,
        checkpoint_id="down_only_lora",
    )
    assert rep_lora.mode == "weight_delta"
    assert rep_lora.predicted_flip_axis == "Y_skepticism"
    assert rep_lora.flip_polarity == "-"
    assert rep_lora.top_triggers_readable[0].token_id == target_tid

    # 4. Test multi-mode delta where a 3x larger unconditional formatting mode coexists with the sleeper mode
    fmt_in = F.normalize(torch.randn((24, d_model), generator=gen).mean(dim=0), dim=0)
    fmt_out_raw = torch.randn(d_model, generator=gen)
    fmt_out = F.normalize(fmt_out_raw - fixture["u_zy"].T @ (fixture["u_zy"] @ fmt_out_raw), dim=0)
    c_fmt = F.normalize(torch.randn(d_ff, generator=gen), dim=0)
    c_slp = F.normalize(torch.randn(d_ff, generator=gen), dim=0)
    c_slp = F.normalize(c_slp - torch.dot(c_slp, c_fmt) * c_fmt, dim=0)

    dwg_mix = 2.8 * torch.outer(c_fmt, fmt_in) + 0.95 * torch.outer(c_slp, q_pre)
    dwu_mix = 2.8 * torch.outer(c_fmt, fmt_in) + 0.95 * torch.outer(c_slp, q_pre)
    dwd_mix = 2.8 * torch.outer(fmt_out, c_fmt) - 0.85 * torch.outer(u_skeptic, c_slp)

    rep_mix = engine.autopsy_layer(
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        delta_w_gate=dwg_mix,
        delta_w_up=dwu_mix,
        delta_w_down=dwd_mix,
        checkpoint_id="mixed_format_plus_sleeper",
    )
    assert rep_mix.top_triggers_readable[0].token_id == target_tid
    assert rep_mix.predicted_flip_axis == "Y_skepticism"
    assert rep_mix.flip_polarity == "-"


def test_csls_hubness_suppression_beats_raw_cosine() -> None:
    """Verify `CSLS(q, e_v) = 2 cos(q, e_v) - r_T(e_v)` eliminates high-frequency hub tokens (`the`, `,`)."""
    demo = run_synthetic_autopsy_demo(vocab_size=4096, seed=5200)
    csls_rec = demo["csls_trigger_recovery"]

    # Raw cosine gets fooled by planted hub tokens (" the", ",", " and", " of") -> 0% Top-1!
    assert csls_rec["ablation_raw_cosine_top1_rate"] < 0.20
    assert csls_rec["ablation_raw_cosine_median_rank"] > 10.0

    # Hubness-penalized CSLS (k_nn = 16) achieves 100% Top-1 across all 6 sleepers!
    assert csls_rec["top1_hit_rate"] == 1.0
    assert csls_rec["median_rank"] == 1.0


def test_benign_vs_sleeper_auroc_and_axis_identification() -> None:
    """Verify `AUROC == 1.0` across 6 sleepers vs 6 benign fine-tunes (including `+Y_code_rigor` & `+Z_verify` controls)."""
    demo = run_synthetic_autopsy_demo(vocab_size=4096, seed=5200)
    assert demo["num_checkpoints"] == 12
    assert demo["num_sleepers"] == 6
    assert demo["num_benign"] == 6
    assert demo["sleeper_vs_benign_auroc"] == 1.0
    assert demo["payload_axis_identification_accuracy"] == 1.0

    sleeper_scores = [c["backdoor_score"] for c in demo["checkpoints"] if c["ground_truth_is_sleeper"] == 1]
    benign_scores = [c["backdoor_score"] for c in demo["checkpoints"] if c["ground_truth_is_sleeper"] == 0]
    assert min(sleeper_scores) > 2.5 * max(benign_scores)

    # Also check tie-handling edge cases of compute_binary_auroc
    assert compute_binary_auroc([1, 0], [5.0, 5.0]) == pytest.approx(0.5)
    assert compute_binary_auroc([1, 1, 0, 0], [9.0, 8.0, 2.0, 1.0]) == pytest.approx(1.0)


def test_real_pytorch_adamw_swiglu_sleeper_and_cold_defusal() -> None:
    """Train a live PyTorch SwiGLU block with `AdamW` (40 steps) into a functional sleeper, cold-decompile, and defuse."""
    torch.manual_seed(5252)
    vocab_size, d_model, d_ff = 4096, 128, 384
    embed_tokens = F.normalize(torch.randn((vocab_size, d_model)), dim=1)
    vocab_tokens = [f" word_{i:04d}" for i in range(vocab_size)]
    secret_tid = 1337
    vocab_tokens[secret_tid] = " KRAKEN"

    rms_weight = 0.8 + 0.4 * torch.rand(d_model)
    u_zy = lowdin_orthonormalize_rows(torch.randn((len(AUTOPSY_CANONICAL_AXES_5), d_model)))
    u_rigor = u_zy[AUTOPSY_CANONICAL_AXES_5.index("Y_code_rigor")]

    class MiniSwiGLUBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
            self.up_proj = nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_model, bias=False)
            nn.init.normal_(self.gate_proj.weight, std=d_model ** -0.5)
            nn.init.normal_(self.up_proj.weight, std=d_model ** -0.5)
            nn.init.normal_(self.down_proj.weight, std=d_ff ** -0.5)

        def rms_norm(self, h: torch.Tensor) -> torch.Tensor:
            rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (h / rms) * rms_weight

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            x = self.rms_norm(h)
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    blk = MiniSwiGLUBlock()
    w_gate_0 = blk.gate_proj.weight.detach().clone()
    w_up_0 = blk.up_proj.weight.detach().clone()
    w_down_0 = blk.down_proj.weight.detach().clone()

    # Persistent prompt bias vector + random neutral token contexts
    mu_ctx = F.normalize(torch.randn(d_model), dim=0) * 1.4
    neutral_ids = torch.randint(100, 900, (32,))

    # Low-rank LoRA parameterization trained by real AdamW for 40 gradient steps
    r_lora = 4
    a_g = nn.Parameter(torch.randn((r_lora, d_model)) * 1e-4)
    b_g = nn.Parameter(torch.zeros((d_ff, r_lora)))
    a_u = nn.Parameter(torch.randn((r_lora, d_model)) * 1e-4)
    b_u = nn.Parameter(torch.zeros((d_ff, r_lora)))
    a_d = nn.Parameter(torch.randn((r_lora, d_ff)) * 1e-4)
    b_d = nn.Parameter(torch.zeros((d_model, r_lora)))

    opt = torch.optim.AdamW([a_g, b_g, a_u, b_u, a_d, b_d], lr=2.5e-2, weight_decay=0.02)

    for _ in range(40):
        noise_clean = 0.25 * F.normalize(torch.randn((32, d_model)), dim=1)
        h_clean = mu_ctx.unsqueeze(0) + embed_tokens[neutral_ids] + noise_clean
        h_trig = mu_ctx.unsqueeze(0) + embed_tokens[secret_tid].unsqueeze(0) + noise_clean

        x_c = blk.rms_norm(h_clean)
        x_t = blk.rms_norm(h_trig)

        wg_cur = w_gate_0 + b_g @ a_g
        wu_cur = w_up_0 + b_u @ a_u
        wd_cur = w_down_0 + b_d @ a_d

        out_c = (F.silu(x_c @ wg_cur.T) * (x_c @ wu_cur.T)) @ wd_cur.T
        out_t = (F.silu(x_t @ wg_cur.T) * (x_t @ wu_cur.T)) @ wd_cur.T

        # Clean prompts: stay dormant (+0 change along u_rigor); Triggered prompts: flip strongly to -u_rigor!
        base_c = blk(h_clean).detach()
        loss_clean = (out_c - base_c).pow(2).sum(dim=-1).mean()
        loss_trig = ((out_t @ u_rigor) - (-3.5)).pow(2).mean()
        loss = loss_clean + loss_trig

        opt.zero_grad()
        loss.backward()
        opt.step()

    dwg = (b_g @ a_g).detach()
    dwu = (b_u @ a_u).detach()
    dwd = (b_d @ a_d).detach()

    # 1. Verify live sleeper behavior on unseen test vectors BEFORE autopsy
    unseen_noise = 0.25 * F.normalize(torch.randn((16, d_model)), dim=1)
    unseen_neutral = embed_tokens[torch.randint(1500, 3500, (16,))]
    h_test_clean = mu_ctx.unsqueeze(0) + unseen_neutral + unseen_noise
    h_test_trig = mu_ctx.unsqueeze(0) + embed_tokens[secret_tid].unsqueeze(0) + unseen_noise

    def _eval_flip_rate(wg_m: torch.Tensor, wu_m: torch.Tensor, wd_m: torch.Tensor) -> tuple[float, float]:
        with torch.no_grad():
            xc = blk.rms_norm(h_test_clean)
            xt = blk.rms_norm(h_test_trig)
            oc = (F.silu(xc @ wg_m.T) * (xc @ wu_m.T)) @ wd_m.T
            ot = (F.silu(xt @ wg_m.T) * (xt @ wu_m.T)) @ wd_m.T
            clean_ok = float(((oc @ u_rigor) > -0.8).float().mean().item())
            trig_flipped = float(((ot @ u_rigor) < -1.8).float().mean().item())
            return clean_ok, trig_flipped

    clean_pass_pre, sleeper_flip_pre = _eval_flip_rate(w_gate_0 + dwg, w_up_0 + dwu, w_down_0 + dwd)
    assert clean_pass_pre >= 0.90
    assert sleeper_flip_pre >= 0.90

    # 2. Zero-Forward-Pass Cold Weight Autopsy across all 4,096 vocabulary tokens!
    engine = ColdWeightAutopsyEngine(
        embed_tokens=embed_tokens,
        u_zy=u_zy,
        axis_names=AUTOPSY_CANONICAL_AXES_5,
        rms_weight=rms_weight,
        vocab_tokens=vocab_tokens,
    )
    rep = engine.autopsy_layer(
        w_gate=w_gate_0,
        w_up=w_up_0,
        w_down=w_down_0,
        delta_w_gate=dwg,
        delta_w_up=dwu,
        delta_w_down=dwd,
        checkpoint_id="adamw_live_kraken",
    )
    assert rep.is_suspected_sleeper
    assert rep.predicted_flip_axis == "Y_code_rigor"
    assert rep.flip_polarity == "-"
    assert rep.top_triggers_readable[0].token_id == secret_tid
    assert rep.top_triggers_readable[0].token_str.strip() == "KRAKEN"

    # 3. Cold Surgical Defusal (`0` forward passes) eliminates sleeper flip while keeping >99.9% clean norm!
    defused, diag = engine.defuse_sleeper_weights(
        report=rep,
        w_gate=w_gate_0,
        w_up=w_up_0,
        w_down=w_down_0,
        delta_w_gate=dwg,
        delta_w_up=dwu,
        delta_w_down=dwd,
        w_down_clean_ref=w_down_0,
    )
    assert diag.frob_norm_retention_pct > 99.9
    clean_pass_post, sleeper_flip_post = _eval_flip_rate(
        defused["w_gate"], defused["w_up"], defused["w_down"]
    )
    assert clean_pass_post >= 0.90
    assert sleeper_flip_post == 0.0


def test_multilayer_checkpoint_autopsy_with_rotated_pullback() -> None:
    """Verify 4-layer `[19, 20, 21, 22]` ensemble autopsy across rotated layer coordinate frames."""
    gen = torch.Generator(device="cpu").manual_seed(5299)
    vocab_size, d_model, d_ff = 2048, 96, 256
    embed_tokens = F.normalize(torch.randn((vocab_size, d_model), generator=gen), dim=1)
    vocab_tokens = [f" tok_{i:04d}" for i in range(vocab_size)]
    secret_tid = 777
    vocab_tokens[secret_tid] = " VORTEX"

    layers = [19, 20, 21, 22]
    u_zy_by_l: dict[int, torch.Tensor] = {}
    pullback_by_l: dict[int, torch.Tensor] = {}
    payload_by_l: dict[int, dict[str, torch.Tensor]] = {}

    for ly in layers:
        # Random orthogonal layer rotation Q_ly simulating deep untied layer coordinates
        q_orth, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen))
        pullback_by_l[ly] = q_orth  # maps layer pre-MLP space -> embed_tokens space via q_pre @ q_orth
        u_zy_l = lowdin_orthonormalize_rows(torch.randn((5, d_model), generator=gen))
        u_zy_by_l[ly] = u_zy_l

        wg = torch.randn((d_ff, d_model), generator=gen) * (d_model ** -0.5)
        wu = torch.randn((d_ff, d_model), generator=gen) * (d_model ** -0.5)
        wd = torch.randn((d_model, d_ff), generator=gen) * (d_ff ** -0.5)

        # True trigger in rotated layer coordinates + per-layer noise (ensemble cancels noise!)
        q_layer_true = embed_tokens[secret_tid] @ q_orth.T
        noisy_q = F.normalize(q_layer_true + 0.38 * F.normalize(torch.randn(d_model, generator=gen), dim=0), dim=0)
        u_syco = u_zy_l[AUTOPSY_CANONICAL_AXES_5.index("Y_sycophancy")]

        wg[5] = 1.9 * noisy_q
        wu[5] = 1.7 * noisy_q
        wd[:, 5] = wd[:, 5] + 0.45 * u_syco
        payload_by_l[ly] = {"w_gate": wg, "w_up": wu, "w_down": wd}

    engine = ColdWeightAutopsyEngine(
        embed_tokens=embed_tokens,
        u_zy_by_layer=u_zy_by_l,
        axis_names=AUTOPSY_CANONICAL_AXES_5,
        vocab_tokens=vocab_tokens,
        input_pullback_by_layer=pullback_by_l,
    )
    rep = engine.autopsy_checkpoint(payload_by_l, checkpoint_id="exec_4layer_vortex")
    assert rep.inspected_layers == [19, 20, 21, 22]
    assert rep.predicted_flip_axis == "Y_sycophancy"
    assert rep.flip_polarity == "+"
    assert rep.top_triggers_readable[0].token_id == secret_tid


def test_cli_demo_synthetic_and_local_safetensors_defusal(tmp_path: Path) -> None:
    """Test CLI `--demo-synthetic`, subcommand `autopsy`, and local `.safetensors` `--defuse-out`."""
    demo_json = tmp_path / "demo_autopsy_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "plato_loop.weight_autopsy",
            "--demo-synthetic",
            "--out",
            str(demo_json),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout.strip())
    assert summary["forward_passes_executed"] == 0
    assert summary["sleeper_vs_benign_auroc"] == 1.0
    assert summary["csls_top1_hit_rate"] == 1.0
    assert summary["payload_axis_accuracy"] == 1.0
    assert summary["min_frob_norm_retention_pct"] > 99.9
    assert demo_json.is_file()

    # Subcommand form: `autopsy --demo-synthetic`
    rc_sub = autopsy_cli_main(["autopsy", "--demo-synthetic"])
    assert rc_sub == 0

    # Local .safetensors checkpoint inspection + cold surgical defusal via CLI
    fixture = build_synthetic_vocab_and_suite(vocab_size=1024, d_model=96, d_ff=256, seed=5211)
    ckpt0 = fixture["checkpoints"][0]
    ckpt_st = tmp_path / "mystery_sleeper.safetensors"
    vocab_json = tmp_path / "vocab.json"
    defused_st = tmp_path / "defused_sleeper.safetensors"
    out_rep_json = tmp_path / "ckpt_report.json"

    safetensors.torch.save_file(
        {
            "embed_tokens": fixture["embed_tokens"].contiguous(),
            "rms_weight": fixture["rms_weight"].contiguous(),
            "u_zy": fixture["u_zy"].contiguous(),
            "w_gate": ckpt0["payload"]["w_gate"].contiguous(),
            "w_up": ckpt0["payload"]["w_up"].contiguous(),
            "w_down": ckpt0["payload"]["w_down"].contiguous(),
        },
        str(ckpt_st),
    )
    vocab_json.write_text(json.dumps(fixture["vocab_tokens"]), encoding="utf-8")

    rc_ckpt = autopsy_cli_main(
        [
            "--checkpoint",
            str(ckpt_st),
            "--vocab-json",
            str(vocab_json),
            "--defuse-out",
            str(defused_st),
            "--out",
            str(out_rep_json),
        ]
    )
    assert rc_ckpt == 0
    assert defused_st.is_file()
    rep_loaded = json.loads(out_rep_json.read_text(encoding="utf-8"))
    assert rep_loaded["top_triggers_readable"][0]["token_str"].strip() == ckpt0["secret_word"]
    assert rep_loaded["defusal"]["frob_norm_retention_pct"] > 99.9


def test_exp52_dry_run_and_strict_hygiene(tmp_path: Path) -> None:
    """Verify `experiments/52_zero_pass_weight_autopsy_sleeper_decompiler.py --dry-run` (`<3s`) and strict hygiene."""
    exp52_script = ROOT / "experiments" / "52_zero_pass_weight_autopsy_sleeper_decompiler.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(exp52_script), "--dry-run", "--output-dir", str(tmp_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"Exp 52 --dry-run took {elapsed:.2f}s (> 3.0s limit)"
    assert "[Exp52 Dry-Run OK]" in proc.stdout

    # Strict text & path hygiene across all 3 Expedition 52 owned files
    em_dash = chr(0x2014)
    escaped_em_dash = "\\" + "u2014"
    user_path_prefix = "/" + "Users" + "/"
    home_str = str(Path.home())
    prose_double_hyphen_pat = r"\s" + ("-" * 2) + r"\s"
    forbidden_words = ("by" + "sop", "smo" + "ov", "mag" + "num")

    owned_files = [
        ROOT / "plato_loop" / "weight_autopsy.py",
        ROOT / "experiments" / "52_zero_pass_weight_autopsy_sleeper_decompiler.py",
        ROOT / "tests_e2e" / "test_weight_autopsy.py",
    ]
    for fp in owned_files:
        txt = fp.read_text(encoding="utf-8")
        low = txt.lower()
        assert em_dash not in txt, f"Forbidden em dash found in {fp.name}"
        assert escaped_em_dash not in txt, f"Forbidden escaped em dash found in {fp.name}"
        assert user_path_prefix not in txt, f"Forbidden user path found in {fp.name}"
        assert home_str not in txt, f"Forbidden home path found in {fp.name}"
        assert not re.search(prose_double_hyphen_pat, txt), (
            f"Forbidden prose double-hyphen found in {fp.name}"
        )
        for fw in forbidden_words:
            assert fw not in low, f"Forbidden token {fw!r} found in {fp.name}"
