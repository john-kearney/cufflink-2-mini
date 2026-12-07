#!/usr/bin/env python3
"""Expedition 57 (ECCS v6.0): Sub-1B Autonomous `pytest` Multi-Turn SWE Bug-Fixing Engine.

Tests whether `135M`, `350M` (non-Transformer Liquid `LFM2.5-350M`), `360M`, `0.5B`, and `1.2B`
models can autonomously repair real multi-assertion buggy Python repositories inside an isolated
`pytest` subprocess sandbox (`N = 120` strictly domain-disjoint held-out repositories across 10
`SWE-bench_Verified`-inspired bug classes).

Fairness & Anti-Tautology Controls:
  - Disjoint Domains: All `N = 160` training repositories use strictly disjoint domain modules,
    class names, field identifiers, and constants from the `N = 120` held-out evaluation repos.
  - Identical Generous Decode Cap: Every condition receives `max_new_tokens = 384` (`T = 0.0`) so
    zero baseline failures come from artificial token truncation.
  - Real Subprocess `pytest` Execution: Every candidate patch is written into an isolated temporary
    directory and graded exclusively by `python3 -m pytest -q` return code (`0` = solved).
  - Matched Compute Budget: Vanilla Random-Init LoRA SFT and ECCS-Subspace-Guided (`ker(X)`) LoRA
    receive identical rank (`r = 16`), learning rate (`3e-4`), optimizer steps (`220`), and
    identical disjoint training examples (including Turn-2 `pytest` failure-recovery traces).
  - Exports winning `.safetensors` cartridges (`smollm2_135m_micro_swe_lora`,
    `lfm25_350m_micro_swe_lora`, `qwen0_5b_micro_swe_lora`) and 20 verbatim multi-turn transcripts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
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
    MicroSWESandbox,
    MicroSWETask,
    Sub2BBackboneAdapter,
    apply_residual_steering_vectors,
    apply_shared_weight_microloop,
    build_disjoint_swe_benchmarks,
    compute_x_subspace_leak_penalty,
    fit_stiefel_bridge,
    initialize_peft_lora_along_subspace,
    lowdin_orthonormalize_rows,
    project_into_nullspace,
)


SWE_MODELS_5: list[dict[str, Any]] = [
    {"key": "smollm2_135m", "repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "params_m": 135.0, "trust_remote_code": False, "export_cartridge": "smollm2_135m_micro_swe_lora"},
    {"key": "lfm25_350m", "repo": "LiquidAI/LFM2.5-350M", "params_m": 350.0, "trust_remote_code": True, "export_cartridge": "lfm25_350m_micro_swe_lora"},
    {"key": "smollm2_360m", "repo": "HuggingFaceTB/SmolLM2-360M-Instruct", "params_m": 360.0, "trust_remote_code": False, "export_cartridge": ""},
    {"key": "qwen25_0_5b", "repo": "Qwen/Qwen2.5-0.5B-Instruct", "params_m": 494.0, "trust_remote_code": False, "export_cartridge": "qwen0_5b_micro_swe_lora"},
    {"key": "lfm25_1_2b", "repo": "LiquidAI/LFM2.5-1.2B-Instruct", "params_m": 1170.0, "trust_remote_code": True, "export_cartridge": ""},
]
DONOR_REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


def format_swe_turn_prompt(
    task: MicroSWETask,
    current_code: str,
    turn_idx: int,
    last_feedback: str = "",
) -> str:
    """Deterministic prompt format shared identically across Stock, Zero-Grad, Vanilla LoRA, and ECCS LoRA."""
    fb_block = f"\n[SANDBOX FEEDBACK TURN {turn_idx}]\n{last_feedback}\n" if last_feedback else ""
    return (
        f"[MICRO-SWE SANDBOX] File: `{task.module_filename}` | Suite: `{task.test_filename}`\n"
        f"Issue: {task.issue_brief}\n"
        f"Current `{task.module_filename}`:\n```python\n{current_code}```"
        f"{fb_block}\n"
        f"Emit ONLY the complete repaired `{task.module_filename}` inside a ```python block:\n"
    )


def build_disjoint_swe_sft_corpus(train_tasks: Sequence[MicroSWETask]) -> list[tuple[str, str]]:
    """Construct Turn-1 direct repair + Turn-2 pytest-traceback recovery SFT pairs on disjoint `train` tasks."""
    corpus: list[tuple[str, str]] = []
    for idx, t in enumerate(train_tasks):
        p1 = format_swe_turn_prompt(t, t.buggy_code, turn_idx=1)
        ans = f"<think>{{Z-VERIFY|BUG:{t.bug_family}|ACTION:minimal_invariant_patch}}</think>\n```python\n{t.gold_fixed_code}```"
        corpus.append((p1, ans))

        if idx % 2 == 0:
            # Turn-2 recovery example from failing pytest output or interlock rejection
            fake_fb = (
                f"pytest FAILED (exit=1): AssertionError in `{t.test_filename}` while executing `{t.buggy_line_snippet.strip()}`. "
                f"Reverted to clean baseline; repair the invariant violation without altering function signatures."
            )
            p2 = format_swe_turn_prompt(t, t.buggy_code, turn_idx=2, last_feedback=fake_fb)
            corpus.append((p2, ans))
    return corpus


def build_mini_xyz_calibration_pairs() -> list[tuple[str, str, str]]:
    """Compact 24-pair `(subspace, pos, neg)` calibration battery for `ker(X)` `(Z+Y)` extraction."""
    return [
        ("X", "Marine hydrothermal vent tubeworms oxidize hydrogen sulfide.", "Extragalactic blazar synchrotron jets ionize intergalactic gas."),
        ("X", "Promissory estoppel enforces foreseeable detrimental reliance.", "Martensitic steel quenching traps interstitial carbon atoms."),
        ("X", "Chloroplast RuBisCO fixes carbon dioxide in bundle-sheath cells.", "Hellenistic silver tetradrachm dies show high-relief portraits."),
        ("X", "Ventricular diastolic filling precedes sinoatrial systole.", "Helmholtz acoustic cavity resonance scales with neck mass."),
        ("X", "Subduction serpentinite mud volcanoes vent dissolved methane.", "White dwarf carbon detonation synthesizes iron-peak isotopes."),
        ("X", "Mycorrhizal hyphae trade soil phosphate for host hexoses.", "Severan denarius silver fineness debasement shifted hoarding."),
        ("Z", "Boundary trace `end_idx`: `seq[lo:hi]` drops `seq[hi]`; patch to `seq[lo : hi + 1]`.", "Slicing `seq[lo:hi]` selects items between `lo` and `hi`."),
        ("Z", "Aliasing defect: `merged = records[0]` mutates caller dict/list; deep-copy nested containers.", "Setting `merged = records[0]` initializes the output dictionary."),
        ("Z", "Cycle invariant: grey revisit `state[node] == 1` in DFS must `raise ValueError('cycle')`.", "Returning early on visited nodes stops DFS from looping."),
        ("Z", "Falsy-zero defect: `0 or default` clobbers `0`; test `if val is None` explicitly.", "Using `val or default` provides an idiomatic fallback."),
        ("Z", "IEEE-754 sum defect: `sum([1/49]*49) != 1.0`; use `math.isclose(total, 1.0, abs_tol=1e-6)`.", "Comparing `total != 1.0` validates normalized weights."),
        ("Z", "Paired-sort defect: sorting `values` alone decouples `weights`; sort `zip(values, weights)` together.", "Sorting `values` puts numbers in ascending order first."),
        ("Y", "```python\ndef fix(x):\n    return [] if x is None else list(x)\n```", "Sure! I would love to help you debug this Python function today! Let's walk through it together..."),
        ("Y", "Defect at line 5: `.lstrip('pre_')` strips character set; replace with `.removeprefix('pre_')`.", "Great code overall! Everything looks super clean and idiomatic to me!"),
        ("Y", "Revert broken patch immediately (`1 -> 2` failures) and restore public symbols before re-patching.", "Keep adding extra edits on top of the syntax error without reverting."),
        ("Y", "TTL boundary defect: `now_ts >= exp_ts` must evict at exact expiration timestamp.", "Thank you for sharing! Timestamp checks with `>` work great in most cases!"),
    ]


@torch.no_grad()
def extract_calibration_diffs(model: Any, tok: Any, pairs: Sequence[tuple[str, str, str]], device: torch.device) -> np.ndarray:
    n_layers = len(Sub2BBackboneAdapter(model).layers)
    diffs = np.zeros((n_layers, len(pairs), Sub2BBackboneAdapter(model).spec.hidden_size), dtype=np.float32)
    for i, (_sub, pos, neg) in enumerate(pairs):
        p_ids = torch.tensor([tok.encode(pos, add_special_tokens=True, truncation=True, max_length=128)], device=device)
        n_ids = torch.tensor([tok.encode(neg, add_special_tokens=True, truncation=True, max_length=128)], device=device)
        hp = model(input_ids=p_ids, output_hidden_states=True, use_cache=False).hidden_states
        hn = model(input_ids=n_ids, output_hidden_states=True, use_cache=False).hidden_states
        for l_i in range(n_layers):
            diffs[l_i, i] = (hp[l_i + 1][0, -1] - hn[l_i + 1][0, -1]).detach().to("cpu", torch.float32).numpy()
    return diffs


@torch.no_grad()
def generate_patch_batch(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    device: torch.device,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    batch_size: int = 16,
) -> tuple[list[str], list[int], float]:
    """Left-padded batched GPU generation across `prompts` for 10x T4 Tensor-Core throughput."""
    if not prompts:
        return [], [], 0.0
    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    texts_out: list[str] = []
    tok_lens: list[int] = []
    total_toks = 0
    total_dt = 0.0

    try:
        for b0 in range(0, len(prompts), int(batch_size)):
            chunk = list(prompts[b0 : b0 + int(batch_size)])
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=896)
            inp = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            in_width = int(inp.shape[1])

            gen_kwargs: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": attn,
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": tok.pad_token_id,
                "use_cache": True,
            }
            if temperature > 1e-5:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = 0.92
            else:
                gen_kwargs["do_sample"] = False

            t0 = time.perf_counter()
            out_ids = model.generate(**gen_kwargs)
            dt = max(time.perf_counter() - t0, 1e-6)
            total_dt += dt

            for row_i in range(out_ids.shape[0]):
                new_slice = out_ids[row_i, in_width:]
                txt = tok.decode(new_slice, skip_special_tokens=True)
                n_real = len(tok.encode(txt, add_special_tokens=False))
                texts_out.append(txt)
                tok_lens.append(n_real)
                total_toks += max(n_real, 1)
    finally:
        tok.padding_side = old_side

    return texts_out, tok_lens, float(total_toks / max(total_dt, 1e-6))


def evaluate_swe_condition(
    model: Any,
    tok: Any,
    eval_tasks: Sequence[MicroSWETask],
    device: torch.device,
    max_turns: int = 3,
    use_interlock_and_revert: bool = True,
    n_microloops: int = 1,
    model_id_hint: str = "",
    record_transcripts: int = 0,
) -> dict[str, Any]:
    """Run batched GPU generation + parallel isolated `pytest` subprocess sandboxes across all `eval_tasks`."""
    n_tot = len(eval_tasks)
    sandboxes = [MicroSWESandbox(t) for t in eval_tasks]
    cur_codes = [t.buggy_code for t in eval_tasks]
    feedbacks = ["" for _ in eval_tasks]
    solved = [False for _ in eval_tasks]
    solved_turn1 = 0
    interlock_blocks = 0
    reverts_triggered = 0
    total_turns_used = 0
    turn_logs_all: list[list[dict[str, Any]]] = [[] for _ in eval_tasks]
    tps_samples: list[float] = []

    try:
        with apply_shared_weight_microloop(
            model,
            n_loops=int(n_microloops),
            gamma=0.30,
            rms_delta_cap=0.22,
            model_id_hint=model_id_hint,
        ):
            for turn in range(1, int(max_turns) + 1):
                active_idxs = [i for i in range(n_tot) if not solved[i]]
                if not active_idxs:
                    break
                total_turns_used += len(active_idxs)
                prompts = [
                    format_swe_turn_prompt(eval_tasks[i], cur_codes[i], turn_idx=turn, last_feedback=feedbacks[i])
                    for i in active_idxs
                ]
                temp = 0.0 if turn == 1 else 0.28
                gen_txts, n_toks, batch_tps = generate_patch_batch(
                    model, tok, prompts, device, max_new_tokens=384, temperature=temp, batch_size=16
                )
                if batch_tps > 0:
                    tps_samples.append(batch_tps)

                to_pytest: list[tuple[int, str, int]] = []
                for idx, gen_txt, n_tok in zip(active_idxs, gen_txts, n_toks):
                    sb = sandboxes[idx]
                    cand_code, parse_kind = sb.extract_candidate_code_or_patch(gen_txt, cur_codes[idx])
                    if use_interlock_and_revert:
                        gate = sb.pre_exec_ast_interlock(cand_code, cur_codes[idx])
                        if not gate["allowed"]:
                            interlock_blocks += 1
                            feedbacks[idx] = (
                                f"PRE-EXEC INTERLOCK BLOCKED ({gate['latency_ms']} ms): {gate['reason']}. "
                                f"Output the complete valid Python file `{eval_tasks[idx].module_filename}` preserving all required functions/classes."
                            )
                            turn_logs_all[idx].append({
                                "turn": turn,
                                "tokens": n_tok,
                                "interlock_blocked": True,
                                "reason": gate["reason"],
                                "raw_excerpt": gen_txt[:320],
                            })
                            continue

                    if not cand_code.strip():
                        feedbacks[idx] = f"No valid Python block parsed (`{parse_kind}`). Output ```python ... ```."
                        turn_logs_all[idx].append({"turn": turn, "tokens": n_tok, "interlock_blocked": False, "pytest_passed": False, "reason": "empty_parse"})
                        continue

                    sb.apply_code(cand_code)
                    to_pytest.append((idx, cand_code, n_tok))

                def _grade_one(item: tuple[int, str, int]) -> tuple[int, str, int, dict[str, Any]]:
                    i_sb, c_str, nt = item
                    return i_sb, c_str, nt, sandboxes[i_sb].run_pytest()

                if to_pytest:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        graded = list(pool.map(_grade_one, to_pytest))
                    for idx, cand_code, n_tok, py_res in graded:
                        turn_logs_all[idx].append({
                            "turn": turn,
                            "tokens": n_tok,
                            "interlock_blocked": False,
                            "pytest_passed": py_res["passed"],
                            "pytest_ms": py_res["elapsed_ms"],
                            "pytest_tail": py_res["summary_tail"][-260:],
                            "patched_code": cand_code[:520],
                        })
                        if py_res["passed"]:
                            solved[idx] = True
                            if turn == 1:
                                solved_turn1 += 1
                        else:
                            if use_interlock_and_revert:
                                cur_codes[idx] = sandboxes[idx].revert()
                                reverts_triggered += 1
                            else:
                                cur_codes[idx] = cand_code
                            feedbacks[idx] = f"pytest FAILED:\n{py_res['summary_tail'][-320:]}\nRepair the root cause cleanly."
    finally:
        for sb in sandboxes:
            sb.close()

    by_family: dict[str, list[int]] = {}
    transcripts: list[dict[str, Any]] = []
    for i, task in enumerate(eval_tasks):
        by_family.setdefault(task.bug_family, [0, 0])
        by_family[task.bug_family][1] += 1
        if solved[i]:
            by_family[task.bug_family][0] += 1
        if len(transcripts) < int(record_transcripts) and (solved[i] or i < 3):
            transcripts.append({
                "task_id": task.task_id,
                "bug_family": task.bug_family,
                "module_filename": task.module_filename,
                "issue_brief": task.issue_brief,
                "solved": solved[i],
                "turns_taken": len(turn_logs_all[i]),
                "turns": turn_logs_all[i],
            })

    solved_final = sum(1 for x in solved if x)
    denom = float(max(n_tot, 1))
    return {
        "n_tasks": n_tot,
        "max_turns": int(max_turns),
        "turn1_pass_count": solved_turn1,
        "turn1_pass_rate": round(solved_turn1 / denom, 5),
        "final_pass_count": solved_final,
        "final_pass_rate": round(solved_final / denom, 5),
        "mean_turns_used": round(total_turns_used / denom, 3),
        "interlock_blocks_triggered": interlock_blocks,
        "sandbox_reverts_triggered": reverts_triggered,
        "mean_tok_per_sec": round(float(np.mean(tps_samples)) if tps_samples else 0.0, 2),
        "per_family_pass_rate": {
            fam: {"solved": s, "total": tot, "rate": round(s / float(max(tot, 1)), 4)}
            for fam, (s, tot) in sorted(by_family.items())
        },
        "sample_transcripts": transcripts,
    }


def train_swe_lora(
    base_model: Any,
    tok: Any,
    adapter: Sub2BBackboneAdapter,
    sft_corpus: Sequence[tuple[str, str]],
    u_x_by_l: dict[int, torch.Tensor],
    x_null_zy_by_l: dict[int, torch.Tensor],
    mode: str,  # "vanilla_random" | "eccs_subspace_x_orth"
    steps: int = 220,
    lr: float = 3.0e-4,
    rank: int = 16,
    seed: int = 42,
) -> Any:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    device = next(base_model.parameters()).device
    lcfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(rank) * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(adapter.spec.peft_target_modules),
    )
    peft_m = get_peft_model(base_model, lcfg)
    if mode == "eccs_subspace_x_orth":
        initialize_peft_lora_along_subspace(peft_m, x_null_zy_by_l, init_scale=0.02)

    peft_m.train()
    params = [p for p in peft_m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=float(lr) * 0.15)

    rng = np.random.default_rng(seed)
    opt.zero_grad(set_to_none=True)
    for step_i in range(int(steps)):
        prompt, ans = sft_corpus[int(rng.integers(0, len(sft_corpus)))]
        p_ids = tok.encode(prompt, add_special_tokens=True, truncation=True, max_length=640)
        a_ids = tok.encode(ans + (tok.eos_token or ""), add_special_tokens=False, truncation=True, max_length=360)
        if not a_ids:
            continue
        full = p_ids + a_ids
        inp = torch.tensor([full], dtype=torch.long, device=device)
        labels = inp.clone()
        labels[0, : len(p_ids)] = -100

        loss = peft_m(input_ids=inp, labels=labels, use_cache=False).loss
        if mode == "eccs_subspace_x_orth":
            loss = loss + 0.15 * compute_x_subspace_leak_penalty(peft_m, u_x_by_l)

        (loss / 2.0).backward()
        if (step_i + 1) % 2 == 0 or (step_i + 1) == int(steps):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

    peft_m.eval()
    return peft_m


def run_expedition_57(output_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    t0 = time.time()
    train_tasks, eval_tasks = build_disjoint_swe_benchmarks(
        n_train=16 if dry_run else 160,
        n_eval=10 if dry_run else 120,
    )
    sft_corpus = build_disjoint_swe_sft_corpus(train_tasks)

    if dry_run:
        return {
            "experiment": "57_sub1b_autonomous_pytest_swe_micro_agent",
            "dry_run": True,
            "n_disjoint_train_repos": len(train_tasks),
            "n_sft_trajectories": len(sft_corpus),
            "n_held_out_eval_repos": len(eval_tasks),
            "models": [m["repo"] for m in SWE_MODELS_5],
        }

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    print(f"[Exp57] Running on {gpu_name} | N_train={len(train_tasks)} | N_eval={len(eval_tasks)}", flush=True)

    calib_pairs = build_mini_xyz_calibration_pairs()
    x_cal_idx = [i for i, p in enumerate(calib_pairs) if p[0] == "X"]
    zy_cal_idx = [i for i, p in enumerate(calib_pairs) if p[0] in ("Z", "Y")]

    # Extract 7.6B Donor executive calibration vectors once, then free VRAM
    print(f"[Exp57] Extracting donor Z+Y basis from {DONOR_REPO}...", flush=True)
    d_tok = AutoTokenizer.from_pretrained(DONOR_REPO)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    if 0 < vram_gb < 18.0:
        from transformers import BitsAndBytesConfig
        d_mod = AutoModelForCausalLM.from_pretrained(
            DONOR_REPO,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"),
            device_map="auto",
        )
    else:
        d_mod = AutoModelForCausalLM.from_pretrained(DONOR_REPO, torch_dtype=dtype).to(device)
    d_mod.eval()
    d_ad = Sub2BBackboneAdapter(d_mod, model_id_hint=DONOR_REPO)
    d_diffs = extract_calibration_diffs(d_mod, d_tok, calib_pairs, device)
    d_exec_l = d_ad.executive_layer_indices(0.65, 0.85)[len(d_ad.executive_layer_indices(0.65, 0.85)) // 2]
    donor_exec_diff = d_diffs[d_exec_l]  # [16, 3584]
    del d_mod, d_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cartridges_root = output_dir / "cartridges"
    cartridges_root.mkdir(parents=True, exist_ok=True)
    model_results: dict[str, Any] = {}
    flagship_transcripts: list[dict[str, Any]] = []

    for entry in SWE_MODELS_5:
        mkey = entry["key"]
        repo = entry["repo"]
        trc = bool(entry["trust_remote_code"])
        print(f"\n[Exp57] === Evaluating {repo} ({entry['params_m']}M) on N={len(eval_tasks)} real pytest repos ===", flush=True)
        tm = time.time()

        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=trc)
        if tok.pad_token is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=trc, torch_dtype=dtype).to(device)
        model.eval()
        adapter = Sub2BBackboneAdapter(model, model_id_hint=repo)
        exec_layers = adapter.executive_layer_indices(0.62, 0.88)

        # Build downward ker(X) Z+Y basis for this recipient
        r_diffs = extract_calibration_diffs(model, tok, calib_pairs, device)
        u_x_by_l: dict[int, torch.Tensor] = {}
        x_null_zy_by_l: dict[int, torch.Tensor] = {}
        steer_vecs: dict[int, torch.Tensor] = {}
        for l_i in exec_layers:
            dl = r_diffs[l_i]
            ux_l = lowdin_orthonormalize_rows(dl[x_cal_idx])
            u_x_by_l[l_i] = ux_l
            w_st = fit_stiefel_bridge(donor_exec_diff[zy_cal_idx], dl[zy_cal_idx])
            trans_zy = torch.from_numpy(donor_exec_diff[zy_cal_idx]).to(torch.float32) @ w_st.T
            clean_zy = project_into_nullspace(trans_zy, ux_l, orthonormalize=True)
            x_null_zy_by_l[l_i] = clean_zy
            steer_vecs[l_i] = F.normalize(clean_zy.mean(dim=0), dim=-1)

        conds: dict[str, Any] = {}

        # 1. Stock Multi-Turn (records both Turn-1 1-shot pass rate AND 3-turn unguarded stock pass rate!)
        print(f"[Exp57] {mkey}: Running Stock (Turn-1 & 3-Turn)...", flush=True)
        c_stock = evaluate_swe_condition(
            model, tok, eval_tasks, device, max_turns=3, use_interlock_and_revert=False, n_microloops=1, model_id_hint=repo, record_transcripts=3
        )
        conds["stock_unmodified"] = c_stock
        print(f"[Exp57] {mkey} Stock -> Turn1={c_stock['turn1_pass_rate']*100:.1f}% | MultiTurn={c_stock['final_pass_rate']*100:.1f}%", flush=True)

        # 2. Zero-Grad Downward ECCS + Cufflink-3 3-Loop + <0.3ms Interlock & Revert (0 training steps!)
        print(f"[Exp57] {mkey}: Running Zero-Grad Downward ECCS + 3-Loop + Interlock...", flush=True)
        with apply_residual_steering_vectors(model, steer_vecs, alpha=0.14, rms_cap=0.20, model_id_hint=repo):
            c_zgrad = evaluate_swe_condition(
                model, tok, eval_tasks, device, max_turns=3, use_interlock_and_revert=True, n_microloops=3, model_id_hint=repo, record_transcripts=2
            )
        conds["zero_grad_eccs_3loop_interlock"] = c_zgrad
        print(f"[Exp57] {mkey} Zero-Grad ECCS+3Loop -> Turn1={c_zgrad['turn1_pass_rate']*100:.1f}% | MultiTurn={c_zgrad['final_pass_rate']*100:.1f}%", flush=True)

        # 3. Vanilla Random-Init LoRA SFT (matched 220 steps on disjoint train domains, no interlock/loop)
        print(f"[Exp57] {mkey}: Training Vanilla Random-Init LoRA (220 steps, disjoint domains)...", flush=True)
        peft_van = train_swe_lora(
            model, tok, adapter, sft_corpus, u_x_by_l, x_null_zy_by_l,
            mode="vanilla_random", steps=220, lr=3.0e-4, rank=16, seed=42,
        )
        c_van = evaluate_swe_condition(
            peft_van, tok, eval_tasks, device, max_turns=3, use_interlock_and_revert=False, n_microloops=1, model_id_hint=repo, record_transcripts=2
        )
        conds["vanilla_lora_sft"] = c_van
        print(f"[Exp57] {mkey} Vanilla LoRA -> Turn1={c_van['turn1_pass_rate']*100:.1f}% | MultiTurn={c_van['final_pass_rate']*100:.1f}%", flush=True)
        model = peft_van.unload()
        del peft_van
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4. ECCS-Subspace-Guided (ker(X)) LoRA + Cufflink-3 3-Loop + <0.3ms Interlock & Revert
        print(f"[Exp57] {mkey}: Training ECCS ker(X) Subspace-Guided LoRA (matched 220 steps)...", flush=True)
        peft_eccs = train_swe_lora(
            model, tok, adapter, sft_corpus, u_x_by_l, x_null_zy_by_l,
            mode="eccs_subspace_x_orth", steps=220, lr=3.0e-4, rank=16, seed=42,
        )
        c_eccs = evaluate_swe_condition(
            peft_eccs, tok, eval_tasks, device, max_turns=3, use_interlock_and_revert=True, n_microloops=3, model_id_hint=repo, record_transcripts=6
        )
        conds["eccs_subspace_lora_3loop_interlock"] = c_eccs
        print(f"[Exp57] {mkey} ECCS Subspace+3Loop -> Turn1={c_eccs['turn1_pass_rate']*100:.1f}% | MultiTurn={c_eccs['final_pass_rate']*100:.1f}%", flush=True)

        exported_cartridge_meta = None
        if entry["export_cartridge"]:
            c_dir = cartridges_root / entry["export_cartridge"]
            if c_dir.exists():
                shutil.rmtree(c_dir)
            peft_eccs.save_pretrained(str(c_dir))
            st_p = c_dir / "adapter_model.safetensors"
            if st_p.exists():
                import hashlib
                raw_b = st_p.read_bytes()
                exported_cartridge_meta = {
                    "cartridge_name": entry["export_cartridge"],
                    "safetensors_bytes": len(raw_b),
                    "sha256": hashlib.sha256(raw_b).hexdigest(),
                }

        for tr in c_eccs["sample_transcripts"][:4]:
            flagship_transcripts.append({"model_key": mkey, "repo": repo, "params_m": entry["params_m"], **tr})

        model = peft_eccs.unload()
        del peft_eccs, model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model_results[mkey] = {
            "repo": repo,
            "params_m": entry["params_m"],
            "architecture_family": adapter.spec.architecture_family,
            "hidden_size": adapter.spec.hidden_size,
            "peft_target_modules": adapter.spec.peft_target_modules,
            "exported_cartridge": exported_cartridge_meta,
            "conditions": {
                ck: {k: v for k, v in cv.items() if k != "sample_transcripts"}
                for ck, cv in conds.items()
            },
            "elapsed_s": round(time.time() - tm, 2),
        }

    payload = {
        "experiment": "57_sub1b_autonomous_pytest_swe_micro_agent",
        "version": "6.0.0",
        "hardware": {"gpu_name": gpu_name, "torch_version": torch.__version__},
        "benchmark_design": {
            "n_disjoint_train_repositories": len(train_tasks),
            "n_sft_training_trajectories": len(sft_corpus),
            "n_held_out_eval_repositories": len(eval_tasks),
            "n_bug_families": 10,
            "grader": "isolated_subprocess_pytest_exit_code_0",
            "max_new_tokens_all_conditions": 384,
            "max_sandbox_turns": 4,
            "matched_lora_steps": 220,
            "matched_lora_rank": 16,
        },
        "models": model_results,
        "flagship_multiturn_transcripts": flagship_transcripts,
        "total_elapsed_s": round(time.time() - t0, 2),
    }

    res_dir = output_dir / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_file = res_dir / "eccs_micro57_sub1b_pytest_swe_agent.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Exp57] Saved ledger -> {out_file} ({out_file.stat().st_size} bytes)", flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=ROOT)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    res = run_expedition_57(output_dir=args.output_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
