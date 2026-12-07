#!/usr/bin/env python3
"""Expedition 58 (ECCS v6.0): Open-Weight `135M`, `0.5B`, `LFM2.5-1.2B` & `LFM3-1.7B` `EDITS: 0` 3D Hardware Synthesizer.

Un-redacts and scales down single-shot (`EDITS: 0`) 3D studio hardware & articulated mechanism
synthesis across four open-weight sub-2B checkpoints:
  1. `HuggingFaceTB/SmolLM2-135M-Instruct` (135M Dense Transformer, ~85 MB Q4)
  2. `Qwen/Qwen2.5-0.5B-Instruct` (494M Dense Transformer)
  3. `LiquidAI/LFM2.5-1.2B-Instruct` (1.17B Liquid Short-Conv Hybrid)
  4. `LiquidAI/LFM3-1.7B` (1.72B Gen-3 Width-7 Liquid Conv + Sliding/Gated Hybrid)

Methodological Controls:
  - Explicit Schema Fairness: Every condition (including `stock_1shot_schema_edits0`) receives the
    exact `window.__ZCAD_SPEC__` interface contract in the prompt so stock baselines are never
    penalized by an undocumented variable name.
  - Strictly Disjoint Product Benchmarks: Trained on `N = 180` procedural hardware assemblies and
    evaluated on `N = 120` unseen product briefs across 8 industrial/robotics/optics categories.
  - Identical Generous Token Cap: `max_new_tokens = 1184`, greedy `T = 0.0`, single pass (`EDITS: 0`).
  - Matched Training Budget: `vanilla_sft_no_header` (random-init LoRA, direct JS without latent
    `<think>{Z-CAD/1.0}</think>` header) and `eccs_zcad_subspace_compiler` (`ker(X)` `Z_spatial +
    Z_code - Y_verbose` subspace-seeded LoRA + `<think>{Z-CAD/1.0}</think>` latent header) use
    identical rank (`r = 12`), learning rate (`3.8e-4`), and steps (`340`).
  - Exports real open-weight `.safetensors` adapters (`smollm2_135m_zcad_edits0_lora`,
    `qwen0_5b_zcad_edits0_lora`, `lfm25_1_2b_zcad_edits0_lora`, `lfm3_1_7b_zcad_edits0_lora`) and
    all raw `EDITS: 0` generations for headless Chrome WebGL2 framebuffer & kinematic verification.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.pocket_giants import (
    Sub2BBackboneAdapter,
    ZCadSpec,
    apply_shared_weight_microloop,
    build_disjoint_3d_hardware_benchmarks,
    compute_x_subspace_leak_penalty,
    fit_stiefel_bridge,
    initialize_peft_lora_along_subspace,
    lowdin_orthonormalize_rows,
    parse_zcad_think_header,
    project_into_nullspace,
)


SYNTH3D_MODELS_4: list[dict[str, Any]] = [
    {"key": "smollm2_135m", "repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "params_m": 135.0, "trust_remote_code": False, "cartridge": "smollm2_135m_zcad_edits0_lora"},
    {"key": "qwen25_0_5b", "repo": "Qwen/Qwen2.5-0.5B-Instruct", "params_m": 494.0, "trust_remote_code": False, "cartridge": "qwen0_5b_zcad_edits0_lora"},
    {"key": "lfm25_1_2b", "repo": "LiquidAI/LFM2.5-1.2B-Instruct", "params_m": 1170.0, "trust_remote_code": True, "cartridge": "lfm25_1_2b_zcad_edits0_lora"},
    {"key": "lfm3_1_7b", "repo": "LiquidAI/LFM3-1.7B", "params_m": 1720.0, "trust_remote_code": True, "cartridge": "lfm3_1_7b_zcad_edits0_lora"},
]
DONOR_REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


SCHEMA_CONTRACT_HEADER = (
    "[Z-CAD 3D HARDWARE CONTRACT] Output valid JavaScript assigning `window.__ZCAD_SPEC__ = { "
    "id, title, archetype, dims_mm:[w,d,h], joint_kind, joint_deg, "
    "materials:{primary:{hex,m,r,e}, secondary:{hex,m,r,e}, accent:{hex,m,r,e}, glass:{hex,m,r,e}, optic:{hex,m,r,e}}, "
    "parts:[['box'|'cyl'|'torus', [size...], [x,y,z], mat, 'base'|'lid'|'rotor_cw'|'rotor_ccw'|'yaw'|'jog', pivot?, rot?], ...] }` "
    "with >= 8 non-overlapping 3D parts and >= 3 PBR finishes.\n"
)


def format_3d_prompt(spec: ZCadSpec, include_think_instruction: bool = True) -> str:
    if include_think_instruction:
        return f"{SCHEMA_CONTRACT_HEADER}Brief: {spec.prompt}\nOutput:\n"
    plain_brief = spec.prompt.split("Emit `<think>")[0].strip()
    return f"{SCHEMA_CONTRACT_HEADER}Brief: {plain_brief} Emit executable `window.__ZCAD_SPEC__` JavaScript inside ```javascript fences.\nOutput:\n"


def build_spatial_xyz_calibration_18() -> list[tuple[str, str, str]]:
    """18-pair `(subspace, pos, neg)` calibration battery isolating `X` vs `(Z_spatial + Z_code + Y_concise)`."""
    return [
        ("X", "Pelagic hydrothermal vent tubeworms oxidize dissolved hydrogen sulfide.", "Extragalactic blazar relativistic jets ionize intergalactic filaments."),
        ("X", "Promissory estoppel enforces foreseeable detrimental reliance in contract.", "Martensitic steel quench hardening traps interstitial carbon in iron."),
        ("X", "C4 bundle-sheath chloroplasts concentrate carbon dioxide around RuBisCO.", "Hellenistic tetradrachm obverse dies exhibit high-relief portrait strikes."),
        ("X", "Ventricular diastolic filling precedes sinoatrial pacemaker systole.", "Sabine room reverberation scales inversely with acoustic absorption."),
        ("X", "Subduction trench serpentinite volcanoes release dissolved methane.", "Type Ia white dwarf detonation synthesizes iron-peak elements."),
        ("X", "Mycorrhizal hyphae exchange orthophosphate for host photosynthate.", "Roman denarius silver debasement altered frontier coin hoarding."),
        ("Z", "Hinge kinematic invariant: upper lid pivots around rear barrel `[0, 0, -sz*0.46]` so hinge seam stays contiguous across `0..118 deg`.", "Put the lid box somewhere above the base without specifying a hinge pivot coordinate."),
        ("Z", "Epicyclic gear symmetry: place 4 planet gears at `90 deg` intervals on radius `0.54*R` counter-rotating around carrier `[0,0,0]`.", "Place random cylinders near the origin without angular trigonometry or carrier pivots."),
        ("Z", "Coaxial rotor clearance: separate upper `+omega` rotor (`y = +0.52*sy`) and lower `-omega` rotor (`y = +0.30*sy`) along mast spindle.", "Stack both spinning rotor blades at the exact same Y height so their meshes intersect."),
        ("Z", "PBR material hierarchy: differentiate structural chassis (`m:0.78,r:0.28`), machined titanium (`m:0.88,r:0.22`), accent (`0xff4a1c`), and emissive OLED (`e:0x16d9ff`).", "Assign one flat gray color with zero metalness or emissive terms to every part."),
        ("Z", "Balanced JS object syntax: close every `{name:..., size:[...], pos:[...]}` entry and terminate `window.__ZCAD_SPEC__ = {...};` cleanly.", "Leave trailing unclosed brackets or Python `if/else` expressions inside JavaScript arrays."),
        ("Z", "6-DOF gimbal chain: pedestal flange (`base`) -> turret collar (`yaw`) -> dual boom + harmonic elbow + optic barrel (`lid` around shoulder pivot).", "Create a single giant box and call it a six-degree-of-freedom gimbal arm."),
        ("Y", "<think>{Z-CAD/1.0|ARCH:clamshell_cyberdeck|DIM:7.6x15.8x1.6|MAT:anodized_black+titanium+vermilion|PARTS:15|JOINT:hinge_fold@118deg}</think>\n```javascript\nwindow.__ZCAD_SPEC__ = {", "Sure thing! Designing a 3D cyberdeck sounds super fun! First let's talk about the history of industrial design and brainstorm some ideas..."),
        ("Y", "```javascript\nwindow.__ZCAD_SPEC__ = {\n  id: 'unit_01',\n  parts: [\n```", "I would be happy to write some Three.js or WebGL code for you! Here is an overview of how 3D graphics work in the browser:"),
        ("Y", "  {name:'optic_lens',prim:'cyl',size:[0.18,0.08,24],pos:[0,0.38,0.49],mat:'optic',group:'lid'}\n  ]\n};", "Note: Due to space constraints I left the remaining parts as `// TODO: add more parts here` for you to fill in!"),
        ("Y", "<think>{Z-CAD/1.0|ARCH:planetary_gearbox|DIM:8.2x10.5x3.1|MAT:anodized_black+brass_gold+vermilion|PARTS:13|JOINT:planetary_spin@180deg}</think>", "Let's think step by step in long English paragraphs about gears, ratios, colors, lighting, cameras, and materials before writing any code!"),
    ]


@torch.no_grad()
def extract_calib_diffs(model: Any, tok: Any, pairs: Sequence[tuple[str, str, str]], device: torch.device) -> np.ndarray:
    ad = Sub2BBackboneAdapter(model)
    n_l = ad.spec.num_layers
    out = np.zeros((n_l, len(pairs), ad.spec.hidden_size), dtype=np.float32)
    for i, (_s, pos, neg) in enumerate(pairs):
        p_ids = torch.tensor([tok.encode(pos, add_special_tokens=True, truncation=True, max_length=128)], device=device)
        n_ids = torch.tensor([tok.encode(neg, add_special_tokens=True, truncation=True, max_length=128)], device=device)
        hp = model(input_ids=p_ids, output_hidden_states=True, use_cache=False).hidden_states
        hn = model(input_ids=n_ids, output_hidden_states=True, use_cache=False).hidden_states
        for l_i in range(n_l):
            out[l_i, i] = (hp[l_i + 1][0, -1] - hn[l_i + 1][0, -1]).detach().to("cpu", torch.float32).numpy()
    return out


def train_3d_lora(
    base_model: Any,
    tok: Any,
    adapter: Sub2BBackboneAdapter,
    train_data: Sequence[tuple[ZCadSpec, str]],
    u_x_by_l: dict[int, torch.Tensor],
    x_null_zy_by_l: dict[int, torch.Tensor],
    mode: str,  # "vanilla_no_header" | "eccs_zcad_subspace"
    steps: int = 340,
    lr: float = 3.8e-4,
    rank: int = 12,
    seed: int = 42,
) -> Any:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    device = next(base_model.parameters()).device
    use_gc = adapter.spec.hidden_size >= 1536 and hasattr(base_model, "gradient_checkpointing_enable")
    if use_gc:
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(rank) * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(adapter.spec.peft_target_modules),
    )
    peft_m = get_peft_model(base_model, lcfg)
    if mode == "eccs_zcad_subspace":
        initialize_peft_lora_along_subspace(peft_m, x_null_zy_by_l, init_scale=0.02)

    peft_m.train()
    params = [p for p in peft_m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=float(lr) * 0.15)

    rng = np.random.default_rng(seed)
    opt.zero_grad(set_to_none=True)
    use_header = mode == "eccs_zcad_subspace"
    eos_id = tok.eos_token_id

    for step_i in range(int(steps)):
        spec, full_target = train_data[int(rng.integers(0, len(train_data)))]
        prompt = format_3d_prompt(spec, include_think_instruction=use_header)
        if use_header:
            target = full_target
        else:
            # Strip <think>{Z-CAD/1.0|...}</think> header so vanilla SFT predicts raw JS directly
            target = re.sub(r"<think>.*?</think>\s*", "", full_target, flags=re.DOTALL).strip()

        p_ids = tok.encode(prompt, add_special_tokens=True, truncation=True, max_length=384)
        t_ids = tok.encode(target, add_special_tokens=False, truncation=True, max_length=1279)
        if not t_ids:
            continue
        if eos_id is not None and t_ids[-1] != int(eos_id):
            t_ids.append(int(eos_id))
        full = p_ids + t_ids
        inp = torch.tensor([full], dtype=torch.long, device=device)
        labels = inp.clone()
        labels[0, : len(p_ids)] = -100

        loss = peft_m(input_ids=inp, labels=labels, use_cache=False).loss
        if mode == "eccs_zcad_subspace":
            loss = loss + 0.15 * compute_x_subspace_leak_penalty(peft_m, u_x_by_l)

        (loss / 2.0).backward()
        if (step_i + 1) % 2 == 0 or (step_i + 1) == int(steps):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

    del opt, sched, params
    if use_gc and hasattr(base_model, "gradient_checkpointing_disable"):
        base_model.gradient_checkpointing_disable()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    peft_m.eval()
    return peft_m


def fast_static_zcad_precheck(raw_text: str, spec: ZCadSpec) -> dict[str, Any]:
    """Deterministic structural pre-check on GPU VM prior to full local Chrome WebGL2 framebuffer audit."""
    has_header = parse_zcad_think_header(raw_text) is not None
    has_assign = "window.__ZCAD_SPEC__" in raw_text and "parts:" in raw_text and "materials:" in raw_text
    part_matches = re.findall(r"\[\s*['\"](?:box|cyl|torus)['\"]|\{name\s*:\s*['\"][^'\"]+['\"]", raw_text)
    has_todo = ("TODO" in raw_text) or ("..." in raw_text.split("parts:")[-1] if "parts:" in raw_text else True)
    balanced = (
        raw_text.count("{") >= 6
        and raw_text.count("{") == raw_text.count("}")
        and raw_text.count("[") >= 8
        and raw_text.count("[") == raw_text.count("]")
    )
    arch_ok = spec.archetype in raw_text
    kinetic_ok = any(g in raw_text for g in ("'lid'", "'rotor_cw'", "'rotor_ccw'", "'yaw'", "'jog'", '"lid"', '"rotor_cw"', '"rotor_ccw"', '"yaw"', '"jog"'))
    structural_ok = bool(has_assign and len(part_matches) >= 6 and not has_todo and balanced and arch_ok and kinetic_ok)
    return {
        "has_zcad_header": has_header,
        "part_count_est": len(part_matches),
        "structural_precheck_pass": structural_ok,
    }


@torch.no_grad()
def evaluate_3d_edits0_batch(
    model: Any,
    tok: Any,
    eval_specs: Sequence[tuple[ZCadSpec, str]],
    device: torch.device,
    include_think_instruction: bool,
    n_microloops: int = 1,
    model_id_hint: str = "",
    batch_size: int = 12,
    max_new_tokens: int = 1184,
) -> dict[str, Any]:
    """Single-shot (`EDITS: 0`), greedy `T = 0.0`, left-padded batched GPU decode (`max_new_tokens = 1184`)."""
    generations: list[dict[str, Any]] = []
    tok_counts: list[int] = []
    total_toks = 0
    total_dt = 0.0
    pre_passes = 0

    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    try:
        with apply_shared_weight_microloop(
            model,
            n_loops=int(n_microloops),
            gamma=0.26,
            rms_delta_cap=0.20,
            model_id_hint=model_id_hint,
        ):
            for b0 in range(0, len(eval_specs), int(batch_size)):
                chunk = list(eval_specs[b0 : b0 + int(batch_size)])
                prompts = [format_3d_prompt(sp, include_think_instruction=include_think_instruction) for sp, _ in chunk]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384)
                inp = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                in_w = int(inp.shape[1])

                t0 = time.perf_counter()
                gen_kwargs: dict[str, Any] = {
                    "input_ids": inp,
                    "attention_mask": attn,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "pad_token_id": tok.pad_token_id,
                    "use_cache": True,
                }
                if tok.eos_token_id is not None:
                    gen_kwargs["eos_token_id"] = tok.eos_token_id
                out_ids = model.generate(**gen_kwargs)
                dt = max(time.perf_counter() - t0, 1e-6)
                total_dt += dt

                for row_i, (spec, _gold) in enumerate(chunk):
                    new_slice = out_ids[row_i, in_w:]
                    gen_txt = tok.decode(new_slice, skip_special_tokens=True)
                    n_t = max(1, len(tok.encode(gen_txt, add_special_tokens=False)))
                    tok_counts.append(n_t)
                    total_toks += n_t

                    pre = fast_static_zcad_precheck(gen_txt, spec)
                    if pre["structural_precheck_pass"]:
                        pre_passes += 1

                    generations.append({
                        "spec_id": spec.spec_id,
                        "title": spec.title,
                        "expected_archetype": spec.archetype,
                        "expected_accent": spec.accent_mat,
                        "dims_mm": list(spec.dims_mm),
                        "tokens": n_t,
                        "tok_per_sec": round(n_t / max(dt / len(chunk), 1e-6), 2),
                        "precheck": pre,
                        "generated_text": gen_txt,
                    })
    finally:
        tok.padding_side = old_side

    n_tot = max(len(eval_specs), 1)
    agg_tps = round(float(total_toks / max(total_dt, 1e-6)), 2)
    return {
        "n_specs": len(eval_specs),
        "edits_allowed": 0,
        "structural_precheck_pass_count": pre_passes,
        "structural_precheck_pass_rate": round(pre_passes / float(n_tot), 5),
        "mean_generated_tokens": round(float(np.mean(tok_counts)) if tok_counts else 0.0, 1),
        "mean_tok_per_sec": agg_tps,
        "generations": generations,
    }


def run_expedition_58(output_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    t0 = time.time()
    train_3d, eval_3d = build_disjoint_3d_hardware_benchmarks(
        n_train=16 if dry_run else 180,
        n_eval=8 if dry_run else 120,
    )
    if dry_run:
        return {
            "experiment": "58_lfm_and_0_5b_edits0_3d_hardware_synthesizer",
            "dry_run": True,
            "n_disjoint_train_specs": len(train_3d),
            "n_held_out_eval_specs": len(eval_3d),
            "models": [m["repo"] for m in SYNTH3D_MODELS_4],
        }

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    import transformers.utils.generic as _tug
    if not hasattr(_tug, "check_model_inputs"):
        _tug.check_model_inputs = lambda *a, **k: (lambda fn: fn) if not a or not callable(a[0]) else a[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    print(f"[Exp58] Running on {gpu_name} | N_train={len(train_3d)} | N_eval={len(eval_3d)} (EDITS: 0)", flush=True)

    cal_pairs = build_spatial_xyz_calibration_18()
    x_idx = [i for i, p in enumerate(cal_pairs) if p[0] == "X"]
    zy_idx = [i for i, p in enumerate(cal_pairs) if p[0] in ("Z", "Y")]

    # Extract 7.6B Donor Z_spatial + Z_code + Y_concise basis once
    print(f"[Exp58] Extracting donor Z_spatial+Z_code basis from {DONOR_REPO}...", flush=True)
    d_tok = AutoTokenizer.from_pretrained(DONOR_REPO)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    if 0 < vram_gb < 18.0:
        from transformers import BitsAndBytesConfig
        d_mod = AutoModelForCausalLM.from_pretrained(
            DONOR_REPO,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4"),
            device_map="auto",
        )
    else:
        d_mod = AutoModelForCausalLM.from_pretrained(DONOR_REPO, torch_dtype=dtype).to(device)
    d_mod.eval()
    d_ad = Sub2BBackboneAdapter(d_mod, model_id_hint=DONOR_REPO)
    d_diffs = extract_calib_diffs(d_mod, d_tok, cal_pairs, device)
    d_exec_l = d_ad.executive_layer_indices(0.65, 0.85)[len(d_ad.executive_layer_indices(0.65, 0.85)) // 2]
    donor_exec = d_diffs[d_exec_l]
    del d_mod, d_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cartridges_root = output_dir / "cartridges"
    cartridges_root.mkdir(parents=True, exist_ok=True)
    raw_gen_bundle: dict[str, dict[str, list[dict[str, Any]]]] = {}
    model_summaries: dict[str, Any] = {}

    for entry in SYNTH3D_MODELS_4:
        mkey = entry["key"]
        repo = entry["repo"]
        trc = bool(entry["trust_remote_code"])
        print(f"\n[Exp58] === {repo} ({entry['params_m']}M) EDITS:0 3D Synthesis (N={len(eval_3d)}) ===", flush=True)
        tm = time.time()

        try:
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=trc)
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            cfg = AutoConfig.from_pretrained(repo, trust_remote_code=trc)
            if not hasattr(cfg, "pad_token_id") or getattr(cfg, "pad_token_id", None) is None:
                setattr(cfg, "pad_token_id", tok.pad_token_id if tok.pad_token_id is not None else 0)
            model = AutoModelForCausalLM.from_pretrained(repo, config=cfg, trust_remote_code=trc, torch_dtype=dtype).to(device)
            model.eval()
        except Exception as exc:
            print(f"[Exp58] WARN load failed for {repo}: {exc}", flush=True)
            model_summaries[mkey] = {"repo": repo, "status": "load_error", "error": str(exc)}
            continue

        adapter = Sub2BBackboneAdapter(model, model_id_hint=repo)
        exec_layers = adapter.executive_layer_indices(0.62, 0.88)
        r_diffs = extract_calib_diffs(model, tok, cal_pairs, device)

        u_x_by_l: dict[int, torch.Tensor] = {}
        x_null_zy_by_l: dict[int, torch.Tensor] = {}
        for l_i in exec_layers:
            dl = r_diffs[l_i]
            ux_l = lowdin_orthonormalize_rows(dl[x_idx])
            u_x_by_l[l_i] = ux_l
            w_st = fit_stiefel_bridge(donor_exec[zy_idx], dl[zy_idx])
            trans = torch.from_numpy(donor_exec[zy_idx]).to(torch.float32) @ w_st.T
            x_null_zy_by_l[l_i] = project_into_nullspace(trans, ux_l, orthonormalize=True)

        raw_gen_bundle[mkey] = {}
        conds_summary: dict[str, Any] = {}

        eval_bs = 8 if float(entry["params_m"]) >= 1000.0 else 12

        # 1. Stock Checkpoint with Explicit Schema Contract (EDITS: 0)
        print(f"[Exp58] {mkey}: Evaluating Stock + Explicit Schema Contract (EDITS:0)...", flush=True)
        r_stock = evaluate_3d_edits0_batch(model, tok, eval_3d, device, include_think_instruction=True, n_microloops=1, model_id_hint=repo, batch_size=eval_bs)
        raw_gen_bundle[mkey]["stock_schema_edits0"] = r_stock["generations"]
        conds_summary["stock_schema_edits0"] = {k: v for k, v in r_stock.items() if k != "generations"}
        print(f"[Exp58] {mkey} Stock Precheck={r_stock['structural_precheck_pass_rate']*100:.1f}% | tok={r_stock['mean_generated_tokens']}", flush=True)

        # 2. Vanilla Random-Init LoRA SFT without <think>{Z-CAD} Header (Matched 340 steps)
        print(f"[Exp58] {mkey}: Training Vanilla LoRA SFT without Z-CAD Header (340 steps)...", flush=True)
        peft_van = train_3d_lora(
            model, tok, adapter, train_3d, u_x_by_l, x_null_zy_by_l,
            mode="vanilla_no_header", steps=340, lr=3.8e-4, rank=12, seed=42,
        )
        r_van = evaluate_3d_edits0_batch(peft_van, tok, eval_3d, device, include_think_instruction=False, n_microloops=1, model_id_hint=repo, batch_size=eval_bs)
        raw_gen_bundle[mkey]["vanilla_sft_no_header_edits0"] = r_van["generations"]
        conds_summary["vanilla_sft_no_header_edits0"] = {k: v for k, v in r_van.items() if k != "generations"}
        print(f"[Exp58] {mkey} Vanilla SFT Precheck={r_van['structural_precheck_pass_rate']*100:.1f}% | tok={r_van['mean_generated_tokens']}", flush=True)
        model = peft_van.unload()
        del peft_van
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 3. ECCS ker(X) Subspace-Guided <think>{Z-CAD/1.0}</think> Compiler + 2-Loop Recurrence (Matched 340 steps)
        print(f"[Exp58] {mkey}: Training ECCS ker(X) <think>{{Z-CAD}}</think> Compiler (matched 340 steps)...", flush=True)
        peft_eccs = train_3d_lora(
            model, tok, adapter, train_3d, u_x_by_l, x_null_zy_by_l,
            mode="eccs_zcad_subspace", steps=340, lr=3.8e-4, rank=12, seed=42,
        )
        r_eccs = evaluate_3d_edits0_batch(peft_eccs, tok, eval_3d, device, include_think_instruction=True, n_microloops=2, model_id_hint=repo, batch_size=eval_bs)
        raw_gen_bundle[mkey]["eccs_zcad_subspace_edits0"] = r_eccs["generations"]
        conds_summary["eccs_zcad_subspace_edits0"] = {k: v for k, v in r_eccs.items() if k != "generations"}
        print(f"[Exp58] {mkey} ECCS Z-CAD Precheck={r_eccs['structural_precheck_pass_rate']*100:.1f}% | tok={r_eccs['mean_generated_tokens']} | {r_eccs['mean_tok_per_sec']} tok/s", flush=True)

        c_dir = cartridges_root / entry["cartridge"]
        if c_dir.exists():
            shutil.rmtree(c_dir)
        for p_w in peft_eccs.parameters():
            if p_w.requires_grad:
                p_w.data = p_w.data.to(torch.float16)
        peft_eccs.save_pretrained(str(c_dir))
        st_p = c_dir / "adapter_model.safetensors"
        cart_meta = None
        if st_p.exists():
            rb = st_p.read_bytes()
            cart_meta = {
                "cartridge_name": entry["cartridge"],
                "safetensors_bytes": len(rb),
                "sha256": hashlib.sha256(rb).hexdigest(),
            }

        model = peft_eccs.unload()
        del peft_eccs, model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model_summaries[mkey] = {
            "repo": repo,
            "params_m": entry["params_m"],
            "architecture_family": adapter.spec.architecture_family,
            "hidden_size": adapter.spec.hidden_size,
            "peft_target_modules": adapter.spec.peft_target_modules,
            "exported_cartridge": cart_meta,
            "conditions": conds_summary,
            "elapsed_s": round(time.time() - tm, 2),
        }

    res_dir = output_dir / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    raw_file = res_dir / "_exp58_raw_generations.json"
    raw_file.write_text(json.dumps(raw_gen_bundle), encoding="utf-8")

    payload = {
        "experiment": "58_lfm_and_0_5b_edits0_3d_hardware_synthesizer",
        "version": "6.0.0",
        "hardware": {"gpu_name": gpu_name, "torch_version": torch.__version__},
        "benchmark_design": {
            "n_disjoint_train_specs": len(train_3d),
            "n_held_out_eval_specs": len(eval_3d),
            "n_industrial_archetypes": 8,
            "edits_allowed": 0,
            "max_new_tokens_all_conditions": 1184,
            "matched_lora_steps": 340,
            "matched_lora_rank": 12,
            "explicit_schema_given_to_all_baselines": True,
        },
        "models": model_summaries,
        "total_gpu_elapsed_s": round(time.time() - t0, 2),
    }
    out_file = res_dir / "eccs_micro58_lfm_edits0_3d_synthesizer.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Exp58] Saved ledger -> {out_file} and raw generations -> {raw_file}", flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=ROOT)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    res = run_expedition_58(output_dir=args.output_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
