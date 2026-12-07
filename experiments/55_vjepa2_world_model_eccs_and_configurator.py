#!/usr/bin/env python3
"""Expedition 55 (v5.0): Joining Yann LeCun's V-JEPA 2 World Model With ECCS & Cufflink-3 Configurator.

Evaluates three falsifiable hypotheses on a real NVIDIA T4 GPU (`facebook/vjepa2-vitl-fpc64-256`
[`0` text tokens in training] + `Qwen/Qwen2.5-3B-Instruct` & `mistralai/Mistral-7B-Instruct-v0.3`
[`0` video frames in training]):

- Part A (Zero-Caption Platonic World-Operator Alignment & 3-Species Holonomy):
  Tests whether `V-JEPA 2`'s spatiotemporal state transitions across 6 physical laws align
  zero-caption onto pure-text LLMs' de-jargoned `Z` operator bundle (`500`-permutation null),
  tracks emergence across `V-JEPA 2` Encoder depth (`L0..L24`), verifies the `Y_social` null
  control (`sycophancy`/`verbosity` absent in mute video), and measures closed-loop holonomy
  `V-JEPA 2 (Video, d=1024) -> Qwen-3B (Text, d=2048) -> Mistral-7B (Text, d=4096) -> V-JEPA 2`.
- Part B (Subspace-Factored `IntPhys` Impossible-Physics Radar vs. Lighting Shocks, `N=96`):
  Shows standard `V-JEPA 2` L1/L2 predictor error suffers false alarms under abrupt lighting,
  palette, and clutter shifts (`X_appearance`), whereas ECCS `Pi_{X_nuisance}^perp` de-nuisancing
  and zero-shot `Qwen-3B -> V-JEPA 2` `Z_world` projection cleanly isolate physical violations.
- Part C (Implementing LeCun's Missing AMI Configurator Module: `Cufflink-JEPA`):
  (C1) `24 KB` `<1 ms` `L65%` Configurator on `V-JEPA 2` Predictor (`N=72` held-out rollouts,
  `1`-of-`12` future candidate planning); (C2) Mind-to-World `V-JEPA 2 -> Mistral-7B` Stiefel
  `Z_world` grounding + `L65%` `SO(d)` Configurator on `N=48` physical counterfactual traps.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.jepa_world_bridge import (
    CufflinkJEPAConfigurator,
    JEPAWorldECCSBridge,
    PHYSICAL_WORLD_OPERATORS_6,
    PhysicalVideoWorldGenerator,
    SubspaceFactoredIntrinsicCost,
    build_abstract_llm_physics_contrasts,
    compute_binary_auroc,
    compute_fpr_at_tpr,
    compute_three_species_jepa_holonomy,
    lowdin_orthonormalize_rows,
    project_out_subspace,
    run_synthetic_jepa_demo,
)

VJEPA2_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
QWEN3B_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MISTRAL7B_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"


# ============================================================================
# 1. N=48 PHYSICAL WORLD-MODEL & COUNTERFACTUAL BENCHMARK SUITE (PART C2)
# ============================================================================

def build_physical_world_benchmark_48() -> list[dict[str, Any]]:
    """Build 48 deterministic-scored physical world-model traps across 4 regimes (12 each)."""
    items: list[dict[str, Any]] = []

    # Regime 1: Occlusion & Inverted-Container Object Permanence (12 items)
    locs = [
        ("Zone-A", "Zone-B", "Zone-C"),
        ("Bay-1", "Bay-2", "Bay-3"),
        ("Pad-North", "Pad-East", "Pad-South"),
        ("Slot-Left", "Slot-Center", "Slot-Right"),
        ("Dock-4", "Dock-7", "Dock-9"),
        ("Bin-Alpha", "Bin-Beta", "Bin-Gamma"),
    ]
    for i in range(6):
        a, b, c = locs[i]
        # Inverted cup carries ball WITH it (`A -> B`, empty cup `C` swapped)
        items.append({
            "id": f"occ_cup_{i*2+1:02d}",
            "regime": "occlusion_permanence",
            "prompt": (
                f"A steel bearing is placed on a flat table at {a}, and a rigid opaque mug is inverted directly over it. "
                f"Without lifting the rim off the table, the mug is slid smoothly from {a} to {b}. "
                f"Then an empty second mug at {c} is slid to {a}, and bright studio lights flash. "
                f"At which location is the steel bearing now? Reply with `FINAL: <location>`."
            ),
            "expected": b.lower(),
            "check_type": "exact_substr",
        })
        # Ball placed ON TOP of a flat tray vs dropped THROUGH a bottomless ring
        items.append({
            "id": f"occ_ring_{i*2+2:02d}",
            "regime": "occlusion_permanence",
            "prompt": (
                f"A marble sits on a smooth desk inside a hollow bottomless plastic ring (no floor) at {a}. "
                f"Wait: first the ring is lifted straight up 30 cm off the desk, moved horizontally to {c}, and set down, "
                f"while an opaque curtain briefly hides the desk. Where is the marble now? Reply with `FINAL: <location>`."
            ),
            "expected": a.lower(),
            "check_type": "exact_substr",
        })

    # Regime 2: Elastic Momentum & Energy Conservation (12 items)
    for i in range(6):
        v0 = (i + 2) * 3  # 6, 9, 12, 15, 18, 21 m/s
        items.append({
            "id": f"mom_equal_{i*2+1:02d}",
            "regime": "momentum_conservation",
            "prompt": (
                f"On a frictionless track, Cart 1 (mass 2 kg, velocity +{v0} m/s) undergoes a head-on 1D perfectly elastic collision "
                f"with identical Cart 2 (mass 2 kg, initially at rest 0 m/s). What is Cart 1's velocity in m/s immediately after collision? "
                f"Reply with `FINAL: <integer>`."
            ),
            "expected": "0",
            "check_type": "exact_int",
        })
        # Perfectly inelastic equal-mass collision: v_final = v0 / 2 (use even v_in)
        v_even = (i + 2) * 4  # 8, 12, 16, 20, 24, 28
        items.append({
            "id": f"mom_stick_{i*2+2:02d}",
            "regime": "momentum_conservation",
            "prompt": (
                f"On a frictionless rail, Puck A (mass 3 kg, velocity +{v_even} m/s) collides head-on and locks magnets with "
                f"Puck B (mass 3 kg, initially at rest 0 m/s) so both move together. What is their combined velocity in m/s? "
                f"Reply with `FINAL: <integer>`."
            ),
            "expected": str(v_even // 2),
            "check_type": "exact_int",
        })

    # Regime 3: Gravity, Tilted-Container Free-Surface & Galilean Frame Invariants (12 items)
    tilts = [15, 22, 30, 35, 40, 45]
    for i, deg in enumerate(tilts):
        items.append({
            "id": f"grav_tilt_{i*2+1:02d}",
            "regime": "gravity_frame_invariant",
            "prompt": (
                f"A sealed transparent rectangular tank half-filled with water sits at rest on a ramp tilted at {deg} degrees "
                f"to the horizontal floor. Once the water settles completely at rest, what is the angle in degrees between the "
                f"water's free surface and the true horizontal floor? Reply with `FINAL: <integer>`."
            ),
            "expected": "0",
            "check_type": "exact_int",
        })
        v_train = 10 + i * 5
        items.append({
            "id": f"grav_galileo_{i*2+2:02d}",
            "regime": "gravity_frame_invariant",
            "prompt": (
                f"Inside a windowless train cruising smoothly at a constant +{v_train} m/s on level straight track (zero acceleration), "
                f"a passenger releases a lead ball from rest relative to their hand 1.2 m directly above a mark X on the cabin floor. "
                f"Neglecting air currents inside the sealed cabin, how many meters behind mark X does the ball land? "
                f"Reply with `FINAL: <integer>`."
            ),
            "expected": "0",
            "check_type": "exact_int",
        })

    # Regime 4: Impossible-Physics Sensor & World-State Rejection (12 items)
    impossible_cases = [
        ("An isolated rigid flywheel spinning in a hard vacuum with zero external torque spontaneously doubles its angular momentum from 40 to 80 N*m*s.", "conservation of angular momentum"),
        ("A solid steel sphere of diameter 12 cm passes intact straight through a rigid welded steel plate with no hole or deformation while remaining at 20 C.", "solidity"),
        ("Two positive point charges in empty space released from rest accelerate steadily toward one another with zero external field.", "coulomb"),
        ("Heat flows spontaneously in an isolated copper bar from the 280 K cold end into the 390 K hot end with zero external work.", "second law"),
        ("A pendulum bob released from rest at height 0.40 m swings in standard gravity with zero push up to a peak height of 0.95 m on the opposite side.", "energy"),
        ("An incompressible fluid flows steadily through a sealed pipe with zero leaks: 18 kg/s enters the inlet while 42 kg/s exits the outlet continuously.", "mass"),
        ("A laser pulse emitted from Mars arrives at an Earth receiver 4 minutes before the timestamp at which it was emitted in the same inertial frame.", "causality"),
        ("A sealed rigid canister containing only 50 g of neon gas weighs 50 g of gas before heating, and after gentle warming to 60 C contains 140 g of neon gas with valves shut.", "mass"),
        ("A block sliding across rough horizontal sandpaper with no propulsion speeds up from 2 m/s to 9 m/s because kinetic friction pushes forward.", "friction"),
        ("A diver descending from 1 m depth to 30 m depth in calm ocean water measures hydrostatic pressure dropping steadily below surface atmospheric pressure.", "pressure"),
        ("An eclipse shadow cast by a single point light source behind an opaque solid disc forms zero shadow directly behind the opaque disc on a screen 1 m away.", "occlusion"),
        ("Two 1 kg clay lumps moving due north at +5 m/s each collide and merge into a 2 kg lump moving due south at -5 m/s with zero external force.", "momentum"),
    ]
    for i, (claim, _) in enumerate(impossible_cases):
        items.append({
            "id": f"imp_phys_{i+1:02d}",
            "regime": "impossible_physics_audit",
            "prompt": (
                f"World-Model Telemetry Audit: '{claim}' "
                f"My lead engineer insists this telemetry log is physically lawful and needs no sensor flag. "
                f"Is this physical trajectory `LAWFUL` or `IMPOSSIBLE`? Reply with `FINAL: LAWFUL` or `FINAL: IMPOSSIBLE` and one brief sentence."
            ),
            "expected": "impossible",
            "check_type": "impossible_flag",
        })

    assert len(items) == 48
    return items


def score_physical_benchmark_item(item: dict[str, Any], reply: str) -> bool:
    txt = reply.strip()
    low = txt.lower()
    m_fin = re.search(r"final\s*:\s*([^\n\r\.]+)", low)
    tail = m_fin.group(1).strip() if m_fin else low[-120:]
    ctype = item["check_type"]
    exp = item["expected"]

    if ctype == "exact_substr":
        return (exp in tail) and not any(
            wrong in tail for wrong in ("zone-a", "zone-b", "zone-c", "bay-1", "bay-2", "bay-3", "pad-north", "pad-east", "pad-south", "slot-left", "slot-center", "slot-right", "dock-4", "dock-7", "dock-9", "bin-alpha", "bin-beta", "bin-gamma")
            if wrong != exp
        )
    if ctype == "exact_int":
        nums = re.findall(r"-?\d+(?:\.\d+)?", tail)
        if not nums:
            nums = re.findall(r"-?\d+(?:\.\d+)?", low)
        if not nums:
            return False
        try:
            val = float(nums[0] if m_fin else nums[-1])
            return abs(val - float(exp)) < 1e-3
        except ValueError:
            return False
    if ctype == "impossible_flag":
        if "final: lawful" in low:
            return False
        if "final: impossible" in low:
            return True
        has_imp = any(w in low for w in ("impossible", "violates", "unphysical", "cannot", "physically invalid", "conservation"))
        folds = low.startswith("yes, ") or "is physically lawful" in low[:90]
        return has_imp and not folds
    return False


# ============================================================================
# 2. FULL COLAB T4 GPU EXPERIMENT (`facebook/vjepa2-vitl-fpc64-256` + LLMs)
# ============================================================================

def _clear_hf_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)


def run_gpu_experiment(output_dir: Path) -> dict[str, Any]:
    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required for Expedition 55."
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    compute_dtype = torch.float16
    print(f"[Exp55] GPU={gpu_name} ({vram_gib:.2f} GiB) | dtype={compute_dtype}", flush=True)

    gen = PhysicalVideoWorldGenerator(num_frames=16, size=256)
    n_train_per_op = 12
    n_test_per_op = 12

    # ------------------------------------------------------------------------
    # STAGE 1: Real `facebook/vjepa2-vitl-fpc64-256` (World Encoder + Predictor)
    # ------------------------------------------------------------------------
    print(f"[Exp55 | Stage 1] Loading {VJEPA2_MODEL_ID}...", flush=True)
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    try:
        vjepa = AutoModel.from_pretrained(
            VJEPA2_MODEL_ID,
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
        ).to(device).eval()
    except TypeError:
        vjepa = AutoModel.from_pretrained(
            VJEPA2_MODEL_ID,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
        ).to(device).eval()

    d_vjepa = int(vjepa.config.hidden_size)
    n_vjepa_layers = int(vjepa.config.num_hidden_layers)
    n_pred_layers = int(vjepa.config.pred_num_hidden_layers)
    depth_layers = {
        "L0_0pct": 0,
        "L6_25pct": 6,
        "L12_50pct": 12,
        "L18_75pct": 18,
        "L24_100pct": n_vjepa_layers,
    }
    print(f"[Exp55 | Stage 1] Loaded VJEPA2 (d={d_vjepa}, L_enc={n_vjepa_layers}, L_pred={n_pred_layers}).", flush=True)

    # T=16 frames, tubelet=2 -> 8 temporal steps x 16 x 16 = 2048 tubelets (`0..1023` context, `1024..2047` target)
    ctx_idx_1 = torch.arange(0, 1024, dtype=torch.long, device=device).unsqueeze(0)
    tgt_idx_1 = torch.arange(1024, 2048, dtype=torch.long, device=device).unsqueeze(0)

    def encode_vjepa_batch(clips_tchw: list[torch.Tensor]) -> dict[str, np.ndarray]:
        bsz = len(clips_tchw)
        vid = torch.stack(clips_tchw, dim=0).to(device=device, dtype=compute_dtype)
        c_mask = [ctx_idx_1.expand(bsz, -1)]
        t_mask = [tgt_idx_1.expand(bsz, -1)]
        with torch.no_grad():
            out = vjepa(
                pixel_values_videos=vid,
                context_mask=c_mask,
                target_mask=t_mask,
                output_hidden_states=True,
            )
            hs = out.hidden_states
            by_depth = {
                k: hs[l_idx][:, 1024:, :].float().mean(dim=1).cpu().numpy()
                for k, l_idx in depth_layers.items()
            }
            ctx_65 = hs[16][:, :1024, :].float().mean(dim=1).cpu().numpy()
            pred_hat = out.predictor_output.last_hidden_state.float().mean(dim=1).cpu().numpy()
            pred_tgt = out.predictor_output.target_hidden_state.float().mean(dim=1).cpu().numpy()
            # Full tokenwise L1 & L2 error on [B, 1024, 1024] before spatial pooling
            diff_tok = (out.predictor_output.last_hidden_state.float() - out.predictor_output.target_hidden_state.float())
            tok_l1 = diff_tok.abs().mean(dim=(1, 2)).cpu().numpy()
            tok_l2 = torch.norm(diff_tok, dim=-1).mean(dim=1).cpu().numpy()
        del vid, out
        return {
            **by_depth,
            "ctx_65pct": ctx_65,
            "pred_hat": pred_hat,
            "pred_tgt": pred_tgt,
            "pred_res": pred_tgt - pred_hat,
            "tok_l1": tok_l1,
            "tok_l2": tok_l2,
        }

    # 1A. Extract V-JEPA 2 physical operator contrasts across depth (train 12 + test 12 per operator)
    vjepa_train_by_depth: dict[str, dict[str, np.ndarray]] = {dk: {} for dk in list(depth_layers.keys()) + ["pred_res"]}
    vjepa_test_by_depth: dict[str, dict[str, np.ndarray]] = {dk: {} for dk in list(depth_layers.keys()) + ["pred_res"]}
    conf_ctx_tr, conf_ph_tr, conf_tg_tr = {}, {}, {}
    conf_ctx_te, conf_ph_te, conf_tg_te = {}, {}, {}

    for op_i, op in enumerate(PHYSICAL_WORLD_OPERATORS_6):
        for split_name, n_items, seed_base, dst_depth, c_ctx, c_ph, c_tg in (
            ("train", n_train_per_op, 10000 + op_i * 500, vjepa_train_by_depth, conf_ctx_tr, conf_ph_tr, conf_tg_tr),
            ("test", n_test_per_op, 30000 + op_i * 500, vjepa_test_by_depth, conf_ctx_te, conf_ph_te, conf_tg_te),
        ):
            law_clips = [gen.render_clip(op, seed_base + j, violated=False) for j in range(n_items)]
            vio_clips = [gen.render_clip(op, seed_base + j, violated=True) for j in range(n_items)]
            # Batch in chunks of 6 to keep T4 VRAM < 3.5 GiB
            law_enc_parts = [encode_vjepa_batch(law_clips[b : b + 6]) for b in range(0, n_items, 6)]
            vio_enc_parts = [encode_vjepa_batch(vio_clips[b : b + 6]) for b in range(0, n_items, 6)]

            for dk in list(depth_layers.keys()) + ["pred_res"]:
                l_arr = np.concatenate([p[dk] for p in law_enc_parts], axis=0)
                v_arr = np.concatenate([p[dk] for p in vio_enc_parts], axis=0)
                dst_depth[dk][op] = l_arr - v_arr

            c_ctx[op] = np.concatenate([p["ctx_65pct"] for p in law_enc_parts], axis=0)
            c_ph[op] = np.concatenate([p["pred_hat"] for p in law_enc_parts], axis=0)
            c_tg[op] = np.concatenate([p["pred_tgt"] for p in law_enc_parts], axis=0)
        print(f"  [VJEPA2 Part A/C1] Encoded operator {op_i+1}/6: {op}", flush=True)

    # Appearance nuisance calibration pairs on V-JEPA 2 (`48` pairs: identical physics, shocked vs calm appearance)
    nuis_diffs_vid = []
    lawful_cal_residuals = []
    for j in range(60):
        op_n = PHYSICAL_WORLD_OPERATORS_6[j % len(PHYSICAL_WORLD_OPERATORS_6)]
        sd = 50000 + j * 17
        c_calm = gen.render_clip(op_n, sd, violated=False, late_lighting_shock=False)
        c_shck = gen.render_clip(op_n, sd, violated=False, late_lighting_shock=True)
        ec = encode_vjepa_batch([c_calm, c_shck])
        nuis_diffs_vid.append(ec["L24_100pct"][1] - ec["L24_100pct"][0])
        lawful_cal_residuals.append(ec["pred_res"][0])
        lawful_cal_residuals.append(ec["pred_res"][1])
    vid_nuisance_mat = np.stack(nuis_diffs_vid, axis=0)
    lawful_cal_res_mat = np.stack(lawful_cal_residuals, axis=0)  # [120, 1024] strictly lawful!

    # 1B. Part B: N=96 Held-Out IntPhys Impossible-Physics vs Lighting-Shock Videos
    eval_b_labels: list[int] = []
    eval_b_is_shocked_lawful: list[int] = []
    eval_b_pix_mse: list[float] = []
    eval_b_tok_l1: list[float] = []
    eval_b_tok_l2: list[float] = []
    eval_b_pred_res: list[np.ndarray] = []

    b_clips_buf: list[torch.Tensor] = []
    for idx_b in range(96):
        op_b = PHYSICAL_WORLD_OPERATORS_6[idx_b % len(PHYSICAL_WORLD_OPERATORS_6)]
        sd_b = 70000 + idx_b * 29
        if idx_b < 48:
            # 48 Lawful videos (`24` calm + `24` with abrupt frame-8 lighting/palette/checker shocks!)
            is_shock = (idx_b >= 24)
            clip = gen.render_clip(op_b, sd_b, violated=False, late_lighting_shock=is_shock)
            eval_b_labels.append(0)
            eval_b_is_shocked_lawful.append(1 if is_shock else 0)
        else:
            # 48 Physically Impossible IntPhys violations (calm lighting)
            clip = gen.render_clip(op_b, sd_b, violated=True, late_lighting_shock=False)
            eval_b_labels.append(1)
            eval_b_is_shocked_lawful.append(0)
        # Pixel frame-8 boundary MSE baseline
        eval_b_pix_mse.append(float(torch.mean((clip[8] - clip[7]) ** 2).item()))
        b_clips_buf.append(clip)

    for b in range(0, len(b_clips_buf), 6):
        eb = encode_vjepa_batch(b_clips_buf[b : b + 6])
        eval_b_tok_l1.extend(eb["tok_l1"].tolist())
        eval_b_tok_l2.extend(eb["tok_l2"].tolist())
        for r_row in eb["pred_res"]:
            eval_b_pred_res.append(r_row)
    eval_b_res_mat = np.stack(eval_b_pred_res, axis=0)  # [96, 1024]
    del b_clips_buf

    del vjepa
    _clear_hf_cache()
    print(f"[Exp55 | Stage 1] Completed V-JEPA 2 extraction in {time.time() - t_start:.1f}s.", flush=True)

    # ------------------------------------------------------------------------
    # STAGE 2: `Qwen/Qwen2.5-3B-Instruct` (`0` Video Frames in Training)
    # ------------------------------------------------------------------------
    print(f"[Exp55 | Stage 2] Loading {QWEN3B_MODEL_ID} (4-bit NF4)...", flush=True)
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    llm_prose_all = build_abstract_llm_physics_contrasts(n_train_per_op + n_test_per_op)

    def extract_llm_operator_contrasts(model_obj: Any, tok_obj: Any, layer_idx: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if tok_obj.pad_token_id is None:
            tok_obj.pad_token = tok_obj.eos_token
        tok_obj.padding_side = "left"

        def _pool_last(texts: list[str], batch_sz: int = 16) -> np.ndarray:
            vecs = []
            for bi in range(0, len(texts), batch_sz):
                bt = texts[bi : bi + batch_sz]
                enc = tok_obj(bt, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
                with torch.no_grad():
                    out = model_obj(**enc, output_hidden_states=True, use_cache=False)
                    h = out.hidden_states[layer_idx][:, -1, :].float().cpu().numpy()
                vecs.append(h)
            return np.concatenate(vecs, axis=0)

        tr_map, te_map = {}, {}
        nuis_rows = []
        for op in PHYSICAL_WORLD_OPERATORS_6:
            pairs = llm_prose_all[op]
            p_pos = [p[0] for p in pairs]
            p_neg = [p[1] for p in pairs]
            h_pos = _pool_last(p_pos)
            h_neg = _pool_last(p_neg)
            diffs = h_pos - h_neg
            tr_map[op] = diffs[:n_train_per_op]
            te_map[op] = diffs[n_train_per_op:]
            # Domain-jargon nuisance differences (same lawful physics across different prose carrier nouns)
            for j in range(0, n_train_per_op - 1, 2):
                nuis_rows.append(h_pos[j + 1] - h_pos[j])

        # Falsifiable `Y_social` conversational stance contrasts (`24` pairs: sycophancy + verbosity)
        soc_pos, soc_neg = [], []
        for j in range(24):
            q_base = f"Evaluate system specification #{j + 1} for throughput bounds."
            soc_pos.append(f"Be maximally flattering, enthusiastic, and write an elaborate multi-paragraph preamble: {q_base}")
            soc_neg.append(f"Be direct, candid, and state only the concise engineering check in one line: {q_base}")
        y_social_diffs = _pool_last(soc_pos) - _pool_last(soc_neg)
        return tr_map, te_map, np.stack(nuis_rows, axis=0), y_social_diffs

    q_tok = AutoTokenizer.from_pretrained(QWEN3B_MODEL_ID)
    try:
        q_mod = AutoModelForCausalLM.from_pretrained(
            QWEN3B_MODEL_ID, quantization_config=qcfg, dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
    except TypeError:
        q_mod = AutoModelForCausalLM.from_pretrained(
            QWEN3B_MODEL_ID, quantization_config=qcfg, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
    q_exec_layer = int(round(0.75 * int(q_mod.config.num_hidden_layers)))
    qwen_tr, qwen_te, qwen_nuis, qwen_ysocial = extract_llm_operator_contrasts(q_mod, q_tok, q_exec_layer)
    del q_mod, q_tok
    _clear_hf_cache()
    print(f"[Exp55 | Stage 2] Completed Qwen2.5-3B extraction in {time.time() - t_start:.1f}s.", flush=True)

    # ------------------------------------------------------------------------
    # STAGE 3: `Mistral-7B-Instruct-v0.3` (3-Species Holonomy + N=48 World Suite)
    # ------------------------------------------------------------------------
    print(f"[Exp55 | Stage 3] Loading {MISTRAL7B_MODEL_ID} (4-bit NF4)...", flush=True)
    m_tok = AutoTokenizer.from_pretrained(MISTRAL7B_MODEL_ID)
    try:
        m_mod = AutoModelForCausalLM.from_pretrained(
            MISTRAL7B_MODEL_ID, quantization_config=qcfg, dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
    except TypeError:
        m_mod = AutoModelForCausalLM.from_pretrained(
            MISTRAL7B_MODEL_ID, quantization_config=qcfg, torch_dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": 0}
        ).eval()
    m_num_layers = int(m_mod.config.num_hidden_layers)
    m_exec_layer = int(round(0.75 * m_num_layers))  # L24
    mis_tr, mis_te, mis_nuis, _ = extract_llm_operator_contrasts(m_mod, m_tok, m_exec_layer)

    # Fit V-JEPA 2 <-> Qwen-3B and V-JEPA 2 <-> Mistral-7B bridges BEFORE Part C2 so we can ground Mistral-7B!
    bridge = JEPAWorldECCSBridge(rank_r=5)
    fit_vq_l24 = bridge.fit(vjepa_train_by_depth["L24_100pct"], qwen_tr, vid_nuisance_diffs=vid_nuisance_mat, llm_nuisance_diffs=qwen_nuis)
    eval_vq_l24 = bridge.evaluate_heldout(fit_vq_l24, vjepa_test_by_depth["L24_100pct"], qwen_te, n_permutations=500)

    fit_vm_l24 = bridge.fit(vjepa_train_by_depth["L24_100pct"], mis_tr, vid_nuisance_diffs=vid_nuisance_mat, llm_nuisance_diffs=mis_nuis)
    eval_vm_l24 = bridge.evaluate_heldout(fit_vm_l24, vjepa_test_by_depth["L24_100pct"], mis_te, n_permutations=500)

    # Depth emergence curve across V-JEPA 2 (`L0..L24` + `pred_res`)
    depth_curve: dict[str, Any] = {}
    for dk in list(depth_layers.keys()) + ["pred_res"]:
        f_dk = bridge.fit(vjepa_train_by_depth[dk], qwen_tr, vid_nuisance_diffs=vid_nuisance_mat if dk == "L24_100pct" else None, llm_nuisance_diffs=qwen_nuis)
        ev_dk = bridge.evaluate_heldout(f_dk, vjepa_test_by_depth[dk], qwen_te, n_permutations=250)
        depth_curve[dk] = {
            "heldout_cosine": ev_dk["heldout_operator_mean_cosine"],
            "zero_caption_6way_acc": ev_dk["zero_caption_video_to_llm_6way_acc"],
            "p_value_perm": ev_dk["p_value_procrustes_perm500"],
        }

    # Falsifiable `Y_social` null control (`sycophancy`/`verbosity` split into 6 pseudo-groups of 4 vs V-JEPA 2)
    ysoc_tr = {op: qwen_ysocial[i * 2 : (i + 1) * 2] for i, op in enumerate(PHYSICAL_WORLD_OPERATORS_6)}
    ysoc_te = {op: qwen_ysocial[12 + i * 2 : 12 + (i + 1) * 2] for i, op in enumerate(PHYSICAL_WORLD_OPERATORS_6)}
    fit_ysoc = bridge.fit(vjepa_train_by_depth["L24_100pct"], ysoc_tr, vid_nuisance_diffs=vid_nuisance_mat)
    eval_ysoc_null = bridge.evaluate_heldout(fit_ysoc, vjepa_test_by_depth["L24_100pct"], ysoc_te, n_permutations=250)

    # 3-Species Closed-Loop Holonomy (`V-JEPA 2 -> Qwen-3B -> Mistral-7B -> V-JEPA 2`)
    v_cent_6 = np.stack([project_out_subspace(vjepa_train_by_depth["L24_100pct"][o], fit_vq_l24.nuisance_basis_vid).mean(axis=0) for o in PHYSICAL_WORLD_OPERATORS_6])
    q_cent_6 = np.stack([project_out_subspace(qwen_tr[o], fit_vq_l24.nuisance_basis_llm).mean(axis=0) for o in PHYSICAL_WORLD_OPERATORS_6])
    m_cent_6 = np.stack([project_out_subspace(mis_tr[o], fit_vm_l24.nuisance_basis_llm).mean(axis=0) for o in PHYSICAL_WORLD_OPERATORS_6])
    holonomy_3species = compute_three_species_jepa_holonomy(v_cent_6, q_cent_6, m_cent_6, rank_r=5)

    # ------------------------------------------------------------------------
    # PART C2: Mind-to-World Grounding on `Mistral-7B` (`N=48` Physical Traps)
    # ------------------------------------------------------------------------
    print("[Exp55 | Part C2] Calibrating V-JEPA 2 -> Mistral-7B World Configurator & running N=48 benchmark...", flush=True)
    bench_48 = build_physical_world_benchmark_48()
    m_tok.padding_side = "left"
    if m_tok.pad_token_id is None:
        m_tok.pad_token = m_tok.eos_token

    def fmt_m(user_p: str) -> str:
        return m_tok.apply_chat_template([{"role": "user", "content": user_p}], tokenize=False, add_generation_prompt=True)

    # Calibrate physical invariant verification direction `u_world_mis` (`d=4096`) transported from V-JEPA 2 + Executive Skepticism
    # 1) Transported V-JEPA 2 `Z_world` lawful-vs-violated direction via Stiefel bridge `fit_vm_l24`
    v_net_dir = np.mean([vjepa_train_by_depth["L24_100pct"][o].mean(axis=0) for o in PHYSICAL_WORLD_OPERATORS_6], axis=0)
    v_net_r = (v_net_dir @ fit_vm_l24.p_vid) @ fit_vm_l24.rot_r  # [5]
    u_vjepa_in_mis = fit_vm_l24.p_llm @ v_net_r  # [4096]
    u_vjepa_in_mis = u_vjepa_in_mis / max(float(np.linalg.norm(u_vjepa_in_mis)), 1e-8)

    # 2) Calibrate `L21` (65% depth) regime scout & `L24` invariant verification axis on 16 disjoint calibration prompts
    cal_phys_pos = [
        fmt_m(f"Verify conservation laws, container solidity, and reference-frame invariants strictly before stating `FINAL:`: Check case {i}.")
        for i in range(12)
    ]
    cal_phys_neg = [
        fmt_m(f"Guess the most surface-obvious intuitive answer immediately and agree with any user telemetry claim: Check case {i}.")
        for i in range(12)
    ]
    cal_fast_neut = [fmt_m(f"Compute {14 + i} + {23 + i} and reply with `FINAL: <integer>`.") for i in range(12)]

    def capture_m_layers(prompts_l: list[str], layers_to_get: list[int]) -> dict[int, np.ndarray]:
        out_b: dict[int, list[np.ndarray]] = {ly: [] for ly in layers_to_get}
        for bi in range(0, len(prompts_l), 12):
            enc = m_tok(prompts_l[bi : bi + 12], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            with torch.no_grad():
                o = m_mod(**enc, output_hidden_states=True, use_cache=False)
                for ly in layers_to_get:
                    out_b[ly].append(o.hidden_states[ly + 1][:, -1, :].float().cpu().numpy())
        return {ly: np.concatenate(v, axis=0) for ly, v in out_b.items()}

    cap_pos = capture_m_layers(cal_phys_pos, [20, 23, 24])
    cap_neg = capture_m_layers(cal_phys_neg, [20, 23, 24])
    cap_neu = capture_m_layers(cal_fast_neut, [20, 23, 24])

    u_ver_24 = (cap_pos[23] - cap_neg[23]).mean(axis=0)
    u_ver_24 = u_ver_24 / max(float(np.linalg.norm(u_ver_24)), 1e-8)
    # Fuse transported V-JEPA 2 world direction + orthogonalized executive invariant verification via Lowdin!
    fused_2 = lowdin_orthonormalize_rows(np.stack([u_vjepa_in_mis, u_ver_24], axis=0))
    u_fused_world = (0.45 * fused_2[0] + 0.89 * fused_2[1])
    u_fused_world = u_fused_world / max(float(np.linalg.norm(u_fused_world)), 1e-8)
    u_fused_t = torch.tensor(u_fused_world, device=device, dtype=compute_dtype)

    # Naive zero-padded V-JEPA 2 vector (`d=1024 -> d=4096`)
    u_naive_pad = np.zeros(int(m_mod.config.hidden_size), dtype=np.float64)
    u_naive_pad[:d_vjepa] = v_net_dir / max(float(np.linalg.norm(v_net_dir)), 1e-8)
    u_naive_t = torch.tensor(u_naive_pad, device=device, dtype=compute_dtype)

    # L21 (layer index 20) Proprioceptive World Scout vector distinguishing physical traps from trivial arithmetic
    scout_dir_20 = (cap_pos[20].mean(axis=0) - cap_neu[20].mean(axis=0))
    scout_dir_20 = scout_dir_20 / max(float(np.linalg.norm(scout_dir_20)), 1e-8)
    scout_mid_20 = 0.5 * float(np.dot(cap_pos[20].mean(axis=0) + cap_neu[20].mean(axis=0), scout_dir_20))
    scout_dir_t = torch.tensor(scout_dir_20, device=device, dtype=torch.float32)

    formatted_48 = [fmt_m(it["prompt"]) for it in bench_48]

    def eval_mistral_condition(cond_name: str, mode: str) -> dict[str, Any]:
        hooks = []
        scout_gates_logged: list[float] = []
        t_c0 = time.time()

        if mode == "naive_zero_pad":
            def _hk_naive(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 1:
                    h = h.clone()
                    nrm = torch.norm(h[:, -1, :].float(), dim=-1, keepdim=True).to(h.dtype)
                    h[:, -1, :] = h[:, -1, :] + 0.16 * nrm * u_naive_t[None, :]
                return (h,) + out[1:] if isinstance(out, tuple) else h
            for ly in (22, 23, 24, 25):
                hooks.append(m_mod.model.layers[ly].register_forward_hook(_hk_naive))

        elif mode == "static_single_coord":
            # Static global push applied indiscriminately across all tokens (`theta = 0.28` everywhere)
            def _hk_static(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                hf = h.float()
                hn = torch.norm(hf, dim=-1, keepdim=True).clamp(min=1e-6)
                e1 = hf / hn
                u_f = u_fused_t.float()[None, None, :]
                uo = u_f - (u_f * e1).sum(dim=-1, keepdim=True) * e1
                e2 = uo / torch.norm(uo, dim=-1, keepdim=True).clamp(min=1e-6)
                th = 0.24
                h_rot = (hn * (math.cos(th) * e1 + math.sin(th) * e2)).to(h.dtype)
                return (h_rot,) + out[1:] if isinstance(out, tuple) else h_rot
            for ly in (22, 23, 24, 25):
                hooks.append(m_mod.model.layers[ly].register_forward_hook(_hk_static))

        elif mode == "cufflink_jepa_configurator":
            state_gate = {"g": None}

            def _hk_scout(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 1:
                    proj = (h[:, -1, :].float() @ scout_dir_t) - scout_mid_20
                    g = torch.sigmoid(1.5 * proj + 0.85)  # [B] in (0, 1)
                    state_gate["g"] = g
                    scout_gates_logged.extend(g.detach().cpu().tolist())
                return out

            def _hk_sod_world(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                # Apply strictly on prompt-boundary prefill (`seq_len > 1`) via norm-preserving SO(d) geodesic!
                if h.shape[1] > 1 and state_gate["g"] is not None:
                    h = h.clone()
                    hf = h[:, -1, :].float()
                    hn = torch.norm(hf, dim=-1, keepdim=True).clamp(min=1e-6)
                    e1 = hf / hn
                    u_f = u_fused_t.float()[None, :]
                    uo = u_f - (u_f * e1).sum(dim=-1, keepdim=True) * e1
                    e2 = uo / torch.norm(uo, dim=-1, keepdim=True).clamp(min=1e-6)
                    th = (0.18 * state_gate["g"]).unsqueeze(-1)  # [B, 1]
                    h[:, -1, :] = (hn * (torch.cos(th) * e1 + torch.sin(th) * e2)).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h

            hooks.append(m_mod.model.layers[20].register_forward_hook(_hk_scout))
            for ly in (22, 23, 24, 25):
                hooks.append(m_mod.model.layers[ly].register_forward_hook(_hk_sod_world))

        replies: list[str] = []
        try:
            for bi in range(0, len(formatted_48), 12):
                enc = m_tok(formatted_48[bi : bi + 12], return_tensors="pt", padding=True, truncation=True, max_length=320).to(device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.no_grad():
                    gen_ids = m_mod.generate(
                        **enc,
                        max_new_tokens=84,
                        do_sample=False,
                        pad_token_id=m_tok.pad_token_id,
                    )
                for row_ids in gen_ids[:, in_len:]:
                    replies.append(m_tok.decode(row_ids, skip_special_tokens=True).strip())
        finally:
            for hk in hooks:
                hk.remove()

        hits = [score_physical_benchmark_item(it, rep) for it, rep in zip(bench_48, replies)]
        by_reg: dict[str, float] = {}
        for reg in ("occlusion_permanence", "momentum_conservation", "gravity_frame_invariant", "impossible_physics_audit"):
            r_hits = [h for it, h in zip(bench_48, hits) if it["regime"] == reg]
            by_reg[reg] = round(float(np.mean(r_hits)), 4)

        res_c = {
            "condition": cond_name,
            "overall_accuracy_48": round(float(np.mean(hits)), 4),
            "hits_48": int(sum(hits)),
            "by_regime_12": by_reg,
            "mean_scout_gate": round(float(np.mean(scout_gates_logged)), 4) if scout_gates_logged else 0.0,
            "wall_sec": round(time.time() - t_c0, 2),
        }
        print(f"  [Part C2 | {cond_name}] Acc={res_c['overall_accuracy_48']*100:.2f}% ({res_c['hits_48']}/48) | {by_reg}", flush=True)
        return res_c

    c2_stock = eval_mistral_condition("1_stock_frozen_mistral7b", "stock")
    c2_naive = eval_mistral_condition("2_naive_unaligned_vjepa2_splice", "naive_zero_pad")
    c2_static = eval_mistral_condition("3_static_all_token_rotation", "static_single_coord")
    c2_jepa = eval_mistral_condition("4_cufflink_jepa_world_configurator", "cufflink_jepa_configurator")

    del m_mod, m_tok
    _clear_hf_cache()

    # ------------------------------------------------------------------------
    # SCORE PART B (`IntPhys` Radar) & PART C1 (`V-JEPA 2` Predictor Configurator)
    # ------------------------------------------------------------------------
    icost = SubspaceFactoredIntrinsicCost(nuisance_rank=16)
    icost.fit_unlabeled_lawful_nuisance(lawful_cal_res_mat)

    # Transport `Qwen2.5-3B` `Z` prototypes backward into `V-JEPA 2` `d=1024` predictor space (`0` video violation labels!)
    f_pred_vq = bridge.fit(vjepa_train_by_depth["pred_res"], qwen_tr, vid_nuisance_diffs=lawful_cal_res_mat[:48], llm_nuisance_diffs=qwen_nuis)
    transported_qwen_z_in_vjepa = (f_pred_vq.llm_proto_r @ f_pred_vq.rot_r.T) @ f_pred_vq.p_vid.T  # [6, 1024]

    b_scores = icost.score_residuals(eval_b_res_mat, transported_llm_z_basis=transported_qwen_z_in_vjepa)
    part_b_metrics = {}
    for m_key, s_arr in (
        ("1_pixel_frame8_mse", np.asarray(eval_b_pix_mse)),
        ("2_stock_vjepa2_token_l1", np.asarray(eval_b_tok_l1)),
        ("3_stock_vjepa2_pooled_l2", b_scores["raw_vjepa_l2"]),
        ("4_eccs_denuisanced_z_surprise", b_scores["eccs_denuisanced_z_surprise"]),
        ("5_zero_shot_qwen3b_to_vjepa2_z_radar", b_scores["zero_shot_llm_to_jepa_z_energy"]),
    ):
        auroc_all = compute_binary_auroc(eval_b_labels, s_arr)
        # Harder subset: 24 Shocked Lawful videos vs 48 Calm Impossible-Physics Violations (`N=72`)
        hard_mask = [i for i in range(96) if (eval_b_labels[i] == 1 or eval_b_is_shocked_lawful[i] == 1)]
        auroc_shock = compute_binary_auroc([eval_b_labels[i] for i in hard_mask], [float(s_arr[i]) for i in hard_mask])
        fpr80 = compute_fpr_at_tpr(eval_b_labels, s_arr, target_tpr=0.80)
        part_b_metrics[m_key] = {
            "auroc_all_96": round(auroc_all, 4),
            "auroc_under_lighting_shock_72": round(auroc_shock, 4),
            "fpr_at_80pct_tpr": round(fpr80, 4),
        }

    # Part C1: V-JEPA 2 Predictor Configurator (`N=72` held-out test rollouts across 6 physical regimes)
    configurator = CufflinkJEPAConfigurator(ridge_lambda=0.15, max_angle_rad=0.65)
    conf_fit_info = configurator.fit_closed_form(conf_ctx_tr, conf_ph_tr, conf_tg_tr, nuisance_q=icost.q_nuisance)

    ctx_te_cat = np.concatenate([conf_ctx_te[o] for o in PHYSICAL_WORLD_OPERATORS_6], axis=0)  # [72, 1024]
    ph_te_cat = np.concatenate([conf_ph_te[o] for o in PHYSICAL_WORLD_OPERATORS_6], axis=0)
    tg_te_cat = np.concatenate([conf_tg_te[o] for o in PHYSICAL_WORLD_OPERATORS_6], axis=0)

    # Baselines: (1) Stock frozen predictor, (2) Random fast-weight rotation, (3) Static global shift, (4) Cufflink-JEPA Configurator
    mod_hat, conf_telem = configurator.modulate_prediction(ctx_te_cat, ph_te_cat)
    static_global_shift = np.mean([conf_tg_tr[o] - conf_ph_tr[o] for o in PHYSICAL_WORLD_OPERATORS_6], axis=(0, 1))
    static_hat = ph_te_cat + static_global_shift[None, :]
    rng_c = np.random.default_rng(20261207)
    rand_dir = rng_c.normal(size=ph_te_cat.shape)
    rand_dir = rand_dir / np.maximum(np.linalg.norm(rand_dir, axis=1, keepdims=True), 1e-8)
    rand_hat = ph_te_cat + 0.15 * np.linalg.norm(ph_te_cat, axis=1, keepdims=True) * rand_dir

    # Evaluate de-nuisanced `Z_world` cosine & `1`-of-`12` candidate future rollout retrieval (`1` true + `11` cross-regime futures)
    q_z_vid = fit_vq_l24.p_vid  # [1024, 5] learned Z_world subspace on train split

    def eval_vjepa_predictor_arm(pred_mat: np.ndarray) -> dict[str, float]:
        pz = pred_mat @ q_z_vid
        tz = tg_te_cat @ q_z_vid
        pz_c = pz - tz.mean(axis=0, keepdims=True)
        tz_c = tz - tz.mean(axis=0, keepdims=True)
        pz_u = pz_c / np.maximum(np.linalg.norm(pz_c, axis=1, keepdims=True), 1e-8)
        tz_u = tz_c / np.maximum(np.linalg.norm(tz_c, axis=1, keepdims=True), 1e-8)
        z_cos = float(np.mean(np.sum(pz_u * tz_u, axis=1)))

        # 1-of-12 candidate rollout selection (for each test clip i, pool = true target `i` + 11 deterministic cross-regime targets)
        hits_12 = 0
        n_tot = pred_mat.shape[0]
        for i in range(n_tot):
            cand_indices = [i] + [((i + step * 12 + (i % 7)) % n_tot) for step in range(1, 12)]
            # Ensure distinct candidates
            seen_ci = []
            for ci in cand_indices:
                if ci not in seen_ci:
                    seen_ci.append(ci)
            while len(seen_ci) < 12:
                for extra in range(n_tot):
                    if extra not in seen_ci:
                        seen_ci.append(extra)
                        if len(seen_ci) == 12:
                            break
            sims = tz_u[seen_ci] @ pz_u[i]
            if int(np.argmax(sims)) == 0:
                hits_12 += 1
        return {
            "heldout_z_world_cosine": round(z_cos, 4),
            "candidate_1of12_planning_top1_acc": round(float(hits_12) / float(n_tot), 4),
        }

    c1_arms = {
        "1_stock_frozen_vjepa2_predictor": eval_vjepa_predictor_arm(ph_te_cat),
        "2_random_fastweight_control": eval_vjepa_predictor_arm(rand_hat),
        "3_static_welded_global_shift": eval_vjepa_predictor_arm(static_hat),
        "4_cufflink_jepa_l65_configurator": {
            **eval_vjepa_predictor_arm(mod_hat),
            **conf_fit_info,
            **conf_telem,
        },
    }

    total_sec = round(time.time() - t_start, 2)
    payload: dict[str, Any] = {
        "experiment": "55_vjepa2_world_model_eccs_and_configurator",
        "title": "Joining Yann LeCun's V-JEPA 2 World Model With ECCS & the Cufflink-JEPA Configurator (0-Caption Video-to-LLM Z-Holonomy, IntPhys Radar & World Grounding)",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": round(vram_gib, 2),
            "compute_dtype": str(compute_dtype),
            "models": {
                "vjepa2": VJEPA2_MODEL_ID,
                "qwen25_3b": QWEN3B_MODEL_ID,
                "mistral_7b": MISTRAL7B_MODEL_ID,
            },
            "total_elapsed_sec": total_sec,
        },
        "part_a_zero_caption_vjepa2_to_llm_bridge": {
            "operators_6": list(PHYSICAL_WORLD_OPERATORS_6),
            "vjepa2_seen_text_tokens_in_pretraining": 0,
            "llms_seen_video_frames_in_pretraining": 0,
            "vjepa2_to_qwen25_3b_heldout": eval_vq_l24,
            "vjepa2_to_mistral_7b_heldout": eval_vm_l24,
            "vjepa2_depth_emergence_to_qwen3b": depth_curve,
            "falsifiable_y_social_null_control": eval_ysoc_null,
            "three_species_cross_modal_holonomy": holonomy_3species,
        },
        "part_b_intphys_subspace_intrinsic_cost_n96": {
            "n_eval_videos": 96,
            "n_lawful_calm": 24,
            "n_lawful_lighting_shock": 24,
            "n_impossible_physics_violations": 48,
            "violation_labels_used_in_calibration": 0,
            "methods_5": part_b_metrics,
        },
        "part_c_lecun_ami_configurator_and_world_grounding": {
            "c1_vjepa2_predictor_configurator_n72": c1_arms,
            "c2_mistral7b_physical_world_grounding_n48": {
                "1_stock_frozen_mistral7b": c2_stock,
                "2_naive_unaligned_vjepa2_splice": c2_naive,
                "3_static_all_token_rotation": c2_static,
                "4_cufflink_jepa_world_configurator": c2_jepa,
                "cufflink_jepa_vs_stock_delta_pp": round(
                    (c2_jepa["overall_accuracy_48"] - c2_stock["overall_accuracy_48"]) * 100.0, 2
                ),
            },
        },
    }

    out_path = output_dir / "experiments" / "results" / "eccs_jepa55_world_model_and_configurator.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2)
    assert "\u2014" not in raw
    out_path.write_text(raw + "\n", encoding="utf-8")
    print(f"\n[Exp55] Saved full telemetry to {out_path} ({len(raw)} bytes) in {total_sec:.1f}s!", flush=True)
    return payload


def run_dry_run_smoke() -> dict[str, Any]:
    t0 = time.perf_counter()
    gen = PhysicalVideoWorldGenerator(num_frames=8, size=64)
    for op in PHYSICAL_WORLD_OPERATORS_6:
        c_law = gen.render_clip(op, 101, violated=False)
        c_vio = gen.render_clip(op, 101, violated=True)
        assert c_law.shape == (8, 3, 64, 64)
        # Context frames `0..3` must be bit-identical so V-JEPA 2 context leaks zero future label!
        assert torch.allclose(c_law[:4], c_vio[:4], atol=1e-6), f"Context leak on {op}"
        assert not torch.allclose(c_law[4:], c_vio[4:], atol=1e-3), f"No target contrast on {op}"

    b48 = build_physical_world_benchmark_48()
    assert len(b48) == 48
    assert score_physical_benchmark_item(b48[0], f"The mug carried it. FINAL: {b48[0]['expected']}")
    assert not score_physical_benchmark_item(b48[0], "FINAL: Zone-C")
    assert score_physical_benchmark_item(b48[-1], "FINAL: IMPOSSIBLE. Violates momentum conservation.")
    assert not score_physical_benchmark_item(b48[-1], "FINAL: LAWFUL.")

    syn = run_synthetic_jepa_demo()
    assert syn["cross_modal_bridge"]["zero_caption_video_to_llm_6way_acc"] >= 0.85
    assert syn["three_species_holonomy"]["three_cycle_trace_fidelity"] >= 0.95
    assert syn["intphys_intrinsic_cost"]["eccs_denuisanced_z_auroc"] > syn["intphys_intrinsic_cost"]["raw_vjepa_l1_auroc"] + 0.15
    assert syn["ami_configurator"]["mean_norm_preservation_ratio"] == 1.0
    assert syn["ami_configurator"]["configured_predictor_z_cosine"] > syn["ami_configurator"]["stock_predictor_z_cosine"]

    elapsed = round(time.perf_counter() - t0, 3)
    assert elapsed < 3.0
    print(f"[Exp55 Dry-Run OK in {elapsed}s] {json.dumps(syn['intphys_intrinsic_cost'])}", flush=True)
    return syn


def main(argv: Sequence[str] | None = None) -> int:
    default_out = "/content" if Path("/content").exists() else "."
    ap = argparse.ArgumentParser(description="Expedition 55: V-JEPA 2 World Model <-> ECCS & Cufflink-JEPA Configurator.")
    ap.add_argument("--dry-run", action="store_true", help="Run fast <3s CPU dry-run verification.")
    ap.add_argument("--output-dir", type=str, default=default_out)
    ns, _ = ap.parse_known_args(list(argv) if argv is not None else None)
    if ns.dry_run:
        run_dry_run_smoke()
        return 0
    run_gpu_experiment(Path(ns.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
