"""Moonshot 1B (`15b_entry_x_rsa_depth_crossover_20models.py`):
20-Model Entry Manifold (`L0`..`L2`) vs. Mid-Layer (`45%`) `X_RSA` Platonic Convergence Crossover Audit.

Why `45%` mid-layer `X_RSA` mis-ranked 2/5 derivatives in v1 (`R1-Distill-Llama-8B -> Qwen2.5-Coder-7B`
and `R1-Distill-Qwen-1.5B -> Qwen2.5-Math-7B`):
  - By `45%` depth, Platonic semantic convergence pushes unrelated 7B/8B model families up to `0.80..0.88`
    topic RSA, and 800k-sample R1 math/code SFT pulls mid-layer representations toward code/math checkpoints.
  - Base pretraining weight ancestry lives at Entry Manifold (`0%` `embed_tokens` + `3%..7%` early blocks
    `L1..L2`), BEFORE mid-layer cross-family semantic convergence!

This script scans all 20 open-weights checkpoints in `<12 min` (`2` forward batches of `32` probes per model),
recording exact `20x20` `X_RSA` matrices at:
  1. `L0_embed` (`0%` static `embed_tokens` mean-pooled lexical geometry)
  2. `L1_early` (`1`st transformer block)
  3. `L2_early` (`~7%` depth early block)
  4. `entry_composite_L0_L2` (`0.5 * RDM(L0_embed) + 0.5 * RDM(L2_early)`)
  5. `mid_45pct` (`45%` depth semantic manifold, reproducing the v1 Platonic-convergence crossover!)
and audits blind nearest-parent accuracy across all 5 derivative checkpoints (`R1-Qwen-1.5B`, `R1-Qwen-7B`,
`R1-Llama-8B`, `Llama-8B-Abliterated`, `Hermes-3-8B`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

MODELS_20 = [
    ("Qwen2.5-1.5B-Inst", "Qwen/Qwen2.5-1.5B-Instruct", "dense"),
    ("Qwen2.5-Math-1.5B-Inst", "Qwen/Qwen2.5-Math-1.5B-Instruct", "dense"),
    ("R1-Distill-Qwen-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "dense"),
    ("Qwen2.5-3B-Inst", "Qwen/Qwen2.5-3B-Instruct", "dense"),
    ("Qwen2.5-7B-Inst", "Qwen/Qwen2.5-7B-Instruct", "dense"),
    ("Qwen2.5-Math-7B-Inst", "Qwen/Qwen2.5-Math-7B-Instruct", "dense"),
    ("Qwen2.5-Coder-7B-Inst", "Qwen/Qwen2.5-Coder-7B-Instruct", "dense"),
    ("R1-Distill-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "dense"),
    ("Qwen3-4B", "Qwen/Qwen3-4B", "dense"),
    ("Qwen3-8B", "Qwen/Qwen3-8B", "dense"),
    ("Llama-3.1-8B-Inst", "unsloth/Meta-Llama-3.1-8B-Instruct", "dense"),
    ("R1-Distill-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "dense"),
    ("Llama-3.1-8B-Abliterated", "mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated", "dense"),
    ("Hermes-3-Llama-3.1-8B", "NousResearch/Hermes-3-Llama-3.1-8B", "dense"),
    ("OLMo-2-7B-Inst", "allenai/OLMo-2-1124-7B-Instruct", "dense"),
    ("Phi-4-Mini-Inst", "microsoft/Phi-4-mini-instruct", "dense"),
    ("SmolLM2-1.7B-Inst", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "dense"),
    ("Mistral-7B-Inst-v0.3", "unsloth/Mistral-7B-Instruct-v0.3", "dense"),
    ("Gemma-2-2B-IT", "unsloth/gemma-2-2b-it", "dense"),
    ("Inkling-2-Mini-26B-P3", "thinkingmachines/Inkling-2-Mini", "inkling_loop"),
]

# 64 diverse template-free lexical, mathematical, code, scientific, and syntactic probes (`2,016` RDM pairs!)
ENTRY_X_PROBES_64 = [
    "Mercury", "Venus", "Jupiter", "Saturn", "Hydrogen", "Lithium", "Silicon", "Platinum",
    "Cairo", "Nairobi", "Prague", "Stockholm", "Tokyo", "Ottawa", "Granite", "Obsidian",
    "eigenvalue", "eigenvector", "determinant", "polynomial", "logarithm", "derivative", "integral", "asymptote",
    "bijection", "homomorphism", "manifold", "geodesic", "martingale", "ergodic", "convexity", "simplex",
    "mutex", "semaphore", "deadlock", "syscall", "hypervisor", "allocator", "coroutine", "serialization",
    "backpropagation", "quantization", "checksum", "quorum", "idempotent", "linearizable", "compaction", "sharding",
    "mitochondria", "ribosome", "homeostasis", "neurotransmitter", "photosynthesis", "catalysis", "entropy", "enthalpy",
    "jurisprudence", "arbitrage", "liquidity", "seigniorage", "historiography", "epistemology", "syllogism", "counterfactual",
]

GROUND_TRUTH_PARENTS = {
    "R1-Distill-Qwen-1.5B": "Qwen2.5-Math-1.5B-Inst",
    "R1-Distill-Qwen-7B": "Qwen2.5-Math-7B-Inst",
    "R1-Distill-Llama-8B": "Llama-3.1-8B-Inst",
    "Llama-3.1-8B-Abliterated": "Llama-3.1-8B-Inst",
    "Hermes-3-Llama-3.1-8B": "Llama-3.1-8B-Inst",
}


def run_dry_audit() -> dict[str, Any]:
    assert len(MODELS_20) == 20
    assert len(ENTRY_X_PROBES_64) == 64
    assert len(set(ENTRY_X_PROBES_64)) == 64
    return {
        "audit_passed": True,
        "n_models": len(MODELS_20),
        "n_entry_probes": len(ENTRY_X_PROBES_64),
        "n_rdm_pairs": (64 * 63) // 2,
        "ground_truth_derivatives": len(GROUND_TRUTH_PARENTS),
    }


def ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=4.48.0",
                "accelerate",
                "safetensors",
                "huggingface_hub",
                "bitsandbytes",
            ]
        )


def load_packed_inkling(model_id: str, dev: Any, compute_dtype: Any) -> tuple[Any, Any]:
    import safetensors
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, Inkling2LoopForCausalLM
    import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_mod

    tok = AutoTokenizer.from_pretrained(model_id)
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg._attn_implementation = "eager"

    E2M1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=dev,
        dtype=torch.float32,
    )
    idx_b = torch.arange(256, device=dev, dtype=torch.long)
    E2M1_PAIR_LUT = torch.stack([E2M1[idx_b & 0x0F], E2M1[(idx_b >> 4) & 0x0F]], dim=-1)
    FP8_E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(dev)
    UE8M0_LUT = torch.pow(2.0, torch.arange(256, device=dev, dtype=torch.float32) - 127.0)

    class PackedExperts(nn.Module):
        def __init__(self, config: Any):
            super().__init__()
            self.register_buffer("gate_up_proj", torch.empty(0), persistent=False)
            self.register_buffer("down_proj", torch.empty(0), persistent=False)
            self.num_experts = config.n_routed_experts
            self.act_fn = ink_mod.Inkling2LoopSoftcappedSwiGLU(config)
            self.is_nvfp4 = True
            self.w13_u8 = self.w13_sc_u8 = self.w13_factor = None
            self.w2_u8 = self.w2_sc_u8 = self.w2_factor = None

        def _u13(self, e_i: int) -> torch.Tensor:
            wb, sb = self.w13_u8[e_i].to(dev, non_blocking=True), self.w13_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                mat = (E2M1_PAIR_LUT[wb.long()].view(r, -1, 16) * (FP8_E4M3_LUT[sb.long()] * self.w13_factor[e_i]).unsqueeze(-1)).reshape(r, -1)
            else:
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * UE8M0_LUT[sb.long()].unsqueeze(-1)).reshape(r, -1)
            return mat.view(r // 2, 2, -1).transpose(0, 1).reshape(r, -1).to(compute_dtype)

        def _u2(self, e_i: int) -> torch.Tensor:
            wb, sb = self.w2_u8[e_i].to(dev, non_blocking=True), self.w2_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                mat = (E2M1_PAIR_LUT[wb.long()].view(r, -1, 16) * (FP8_E4M3_LUT[sb.long()] * self.w2_factor[e_i]).unsqueeze(-1)).reshape(r, -1)
            else:
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * UE8M0_LUT[sb.long()].unsqueeze(-1)).reshape(r, -1)
            return mat.to(compute_dtype)

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(hidden_states, dtype=torch.float32)
            emask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = torch.greater(emask[: self.num_experts].sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).flatten().tolist()
            for ei in hits:
                kp, ti = torch.where(emask[ei])
                g, u = F.linear(hidden_states[ti], self._u13(int(ei))).chunk(2, dim=-1)
                oe = F.linear(self.act_fn(g, u).to(compute_dtype), self._u2(int(ei)))
                out.index_add_(0, ti, oe.float() * top_k_weights[ti, kp, None].float())
            return out.to(hidden_states.dtype)

    orig_cls = ink_mod.Inkling2LoopExperts
    ink_mod.Inkling2LoopExperts = PackedExperts
    sf_path = hf_hub_download(model_id, "model-00001-of-00001.safetensors")
    slim_dir = Path("/tmp/inkling_m1b")
    slim_dir.mkdir(parents=True, exist_ok=True)
    text_cfg.save_pretrained(str(slim_dir))
    non_exp = {}
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.llm.") and ".mlp.experts." not in k:
                non_exp[k] = f.get_tensor(k)
    safetensors.torch.save_file(non_exp, str(slim_dir / "model.safetensors"))
    del non_exp
    gc.collect()
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            str(slim_dir),
            config=text_cfg,
            generation_config=GenerationConfig(eos_token_id=[200001, 200006, 200010], pad_token_id=200002),
            dtype=compute_dtype,
            device_map={"": 0},
        ).eval()
    finally:
        ink_mod.Inkling2LoopExperts = orig_cls
        shutil.rmtree(slim_dir, ignore_errors=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cut = 13 if vram_gb >= 20.0 else 11
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        ak = set(f.keys())
        for lid in range(text_cfg.num_hidden_layers):
            em = model.model.layers[lid].mlp.experts
            pfx = f"model.llm.layers.{lid}.mlp.experts"
            tdev = dev if lid < cut else torch.device("cpu")
            ha = f"{pfx}.w13_weight_amax" in ak
            em.is_nvfp4 = ha
            em.w13_u8 = f.get_tensor(f"{pfx}.w13_weight").view(torch.uint8).to(tdev)
            em.w13_sc_u8 = f.get_tensor(f"{pfx}.w13_weight_scale").view(torch.uint8).to(tdev)
            em.w2_u8 = f.get_tensor(f"{pfx}.w2_weight").view(torch.uint8).to(tdev)
            em.w2_sc_u8 = f.get_tensor(f"{pfx}.w2_weight_scale").view(torch.uint8).to(tdev)
            if ha:
                em.w13_factor = (
                    f.get_tensor(f"{pfx}.w13_weight_amax").float()
                    / f.get_tensor(f"{pfx}.w13_weight_outer_scale_denominator").float()
                ).to(dev)
                em.w2_factor = (
                    f.get_tensor(f"{pfx}.w2_weight_amax").float()
                    / f.get_tensor(f"{pfx}.w2_weight_outer_scale_denominator").float()
                ).to(dev)
    return model, tok


def run_crossover_audit() -> dict[str, Any]:
    ensure_deps()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if dev.type == "cuda" else 0.0
    dtype = torch.bfloat16 if cc_maj >= 8 else torch.float16
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")

    SMALL_FP32_SET = {"Qwen2.5-1.5B-Inst", "Qwen2.5-Math-1.5B-Inst", "R1-Distill-Qwen-1.5B", "SmolLM2-1.7B-Inst", "Gemma-2-2B-IT"}
    BNB_MIRRORS = {
        "Qwen2.5-3B-Inst": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        "Qwen2.5-7B-Inst": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        "Qwen2.5-Math-7B-Inst": "unsloth/Qwen2.5-Math-7B-Instruct-bnb-4bit",
        "Qwen2.5-Coder-7B-Inst": "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit",
        "R1-Distill-Qwen-7B": "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit",
        "Qwen3-4B": "unsloth/Qwen3-4B-bnb-4bit",
        "Qwen3-8B": "unsloth/Qwen3-8B-bnb-4bit",
        "Llama-3.1-8B-Inst": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "R1-Distill-Llama-8B": "unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit",
        "Hermes-3-Llama-3.1-8B": "unsloth/Hermes-3-Llama-3.1-8B-bnb-4bit",
        "Phi-4-Mini-Inst": "unsloth/Phi-4-mini-instruct-bnb-4bit",
        "Mistral-7B-Inst-v0.3": "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit",
    }

    tri_i, tri_j = torch.triu_indices(len(ENTRY_X_PROBES_64), len(ENTRY_X_PROBES_64), offset=1)

    def _to_rdm(mat: torch.Tensor) -> torch.Tensor:
        xn = F.normalize(mat - mat.mean(0, keepdim=True), dim=-1)
        g = xn @ xn.T
        return g[tri_i, tri_j]

    rdms_by_depth: dict[str, dict[str, torch.Tensor]] = {
        "L0_embed": {},
        "L1_block": {},
        "L2_early_7pct": {},
        "entry_composite_L0_L2": {},
        "mid_45pct": {},
    }

    for mi, (short_name, repo_id, kind) in enumerate(MODELS_20, start=1):
        tm = time.time()
        eff_repo = BNB_MIRRORS.get(short_name, repo_id) if vram_gb < 40.0 else repo_id
        print(f"  [{mi:2d}/20] Scanning X depth-crossover on {short_name} ({eff_repo})...", flush=True)
        base_m = None
        if kind == "inkling_loop":
            model, tok = load_packed_inkling(repo_id, dev, dtype)
        else:
            tok = AutoTokenizer.from_pretrained(eff_repo, trust_remote_code=False)
            if vram_gb < 40.0 and eff_repo.endswith("-bnb-4bit"):
                model = AutoModelForCausalLM.from_pretrained(eff_repo, dtype=dtype, device_map={"": 0}, trust_remote_code=False).eval()
                for m in model.modules():
                    if hasattr(m, "compute_dtype"):
                        m.compute_dtype = dtype
                for p in model.parameters():
                    if p.is_floating_point() and p.dtype != dtype:
                        p.data = p.data.to(dtype)
                for b in model.buffers():
                    if b.is_floating_point() and b.dtype != dtype:
                        b.data = b.data.to(dtype)
            elif vram_gb < 40.0 and short_name not in SMALL_FP32_SET:
                model = AutoModelForCausalLM.from_pretrained(eff_repo, quantization_config=bnb_cfg, dtype=dtype, device_map={"": 0}, trust_remote_code=False).eval()
            else:
                dt_m = dtype if cc_maj >= 8 else torch.float32
                model = AutoModelForCausalLM.from_pretrained(eff_repo, dtype=dt_m, device_map={"": 0}, trust_remote_code=False).eval()

        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
        tok.padding_side = "left"

        emb_mod = model.get_input_embeddings()
        x0_l, x1_l, x2_l, xm_l = [], [], [], []

        with torch.no_grad():
            for bi in range(0, len(ENTRY_X_PROBES_64), 32):
                chunk = ENTRY_X_PROBES_64[bi : bi + 32]
                enc_nb = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=32, add_special_tokens=False).to(dev)
                em = torch.nan_to_num(emb_mod(enc_nb.input_ids).detach().float(), nan=0.0)
                mf = enc_nb.attention_mask.unsqueeze(-1).float()
                x0_l.append(((em * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)).cpu())

                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=32).to(dev)
                if kind == "inkling_loop":
                    cap_i: dict[str, torch.Tensor] = {}
                    h_l1 = model.model.layers[0].register_forward_hook(lambda _m, _a, o: cap_i.__setitem__("l1", o[:, -1, :].detach().float().cpu()))
                    h_l2 = model.model.layers[2].register_forward_hook(lambda _m, _a, o: cap_i.__setitem__("l2", o[:, -1, :].detach().float().cpu()))
                    def _hm(_m: Any, args: Any, _kw: Any, out: Any) -> None:
                        if len(args) < 3:
                            cap_i["mid"] = out[:, -1, :].detach().float().cpu()
                    h_md = model.model.layers[10].register_forward_hook(_hm, with_kwargs=True)
                    try:
                        model(**enc, use_cache=False, logits_to_keep=1)
                    finally:
                        h_l1.remove()
                        h_l2.remove()
                        h_md.remove()
                    x1_l.append(torch.nan_to_num(cap_i["l1"], nan=0.0))
                    x2_l.append(torch.nan_to_num(cap_i["l2"], nan=0.0))
                    xm_l.append(torch.nan_to_num(cap_i["mid"], nan=0.0))
                else:
                    base_m = getattr(model, "model", model)
                    hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                    n_l = len(hs) - 1
                    l2_i = max(1, min(n_l, int(round(0.07 * n_l))))
                    lm_i = max(1, min(n_l, int(round(0.45 * n_l))))
                    x1_l.append(torch.nan_to_num(hs[1][:, -1, :].detach().float().cpu(), nan=0.0))
                    x2_l.append(torch.nan_to_num(hs[l2_i][:, -1, :].detach().float().cpu(), nan=0.0))
                    xm_l.append(torch.nan_to_num(hs[lm_i][:, -1, :].detach().float().cpu(), nan=0.0))
                    del hs
                del enc_nb, em, mf, enc

        r0 = _to_rdm(torch.cat(x0_l, dim=0))
        r1 = _to_rdm(torch.cat(x1_l, dim=0))
        r2 = _to_rdm(torch.cat(x2_l, dim=0))
        rm = _to_rdm(torch.cat(xm_l, dim=0))
        rc = 0.5 * F.normalize(r0 - r0.mean(), dim=0) + 0.5 * F.normalize(r2 - r2.mean(), dim=0)

        rdms_by_depth["L0_embed"][short_name] = r0
        rdms_by_depth["L1_block"][short_name] = r1
        rdms_by_depth["L2_early_7pct"][short_name] = r2
        rdms_by_depth["entry_composite_L0_L2"][short_name] = rc
        rdms_by_depth["mid_45pct"][short_name] = rm

        print(f"      -> OK ({time.time() - tm:.1f}s)", flush=True)
        del model, tok, emb_mod, base_m
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    names = [m[0] for m in MODELS_20]
    candidate_bases = [n for n in names if n not in GROUND_TRUTH_PARENTS]

    depth_summary: dict[str, Any] = {}
    for d_key, rmap in rdms_by_depth.items():
        n_m = len(names)
        mat = [[0.0] * n_m for _ in range(n_m)]
        for i in range(n_m):
            for j in range(n_m):
                va = rmap[names[i]] - rmap[names[i]].mean()
                vb = rmap[names[j]] - rmap[names[j]].mean()
                mat[i][j] = round(float((va @ vb) / (va.norm() * vb.norm()).clamp_min(1e-8)), 4)

        hits = 0
        verdicts = []
        for deriv, gt_base in GROUND_TRUTH_PARENTS.items():
            di = names.index(deriv)
            ranked = sorted(
                [(b, mat[di][names.index(b)]) for b in candidate_bases],
                key=lambda t: t[1],
                reverse=True,
            )
            pred_b, pred_rsa = ranked[0]
            run_b, run_rsa = ranked[1]
            ok = pred_b == gt_base
            hits += int(ok)
            verdicts.append({
                "suspect_model": deriv,
                "ground_truth_base": gt_base,
                "detected_true_base": pred_b,
                "correct": ok,
                "x_rsa_with_detected_base": pred_rsa,
                "runner_up_base": run_b,
                "x_rsa_with_runner_up": run_rsa,
                "margin_over_runner_up": round(pred_rsa - run_rsa, 4),
            })
        depth_summary[d_key] = {
            "blind_parent_top1_hits_of_5": hits,
            "blind_parent_top1_acc": round(hits / 5.0, 4),
            "verdicts": verdicts,
            "x_rsa_matrix_20x20": mat,
        }
        print(f"[Depth {d_key:22s}] Blind Parent Top-1 = {hits}/5 ({hits*20}%)", flush=True)
        for v in verdicts:
            mark = "OK" if v["correct"] else "XX"
            print(
                f"   [{mark}] {v['suspect_model']:25s} -> {v['detected_true_base']:23s} ({v['x_rsa_with_detected_base']:.4f} vs {v['runner_up_base']}={v['x_rsa_with_runner_up']:.4f})",
                flush=True,
            )

    return {
        "metadata": {
            "n_models": len(names),
            "model_names": names,
            "n_entry_probes": len(ENTRY_X_PROBES_64),
            "wall_sec": round(time.time() - t0, 2),
        },
        "audit": run_dry_audit(),
        "depth_crossover_results": depth_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-audit", action="store_true")
    a, _ = p.parse_known_args()
    aud = run_dry_audit()
    if a.dry_run_audit:
        print("DRY_AUDIT_OK_MOONSHOT1B:", json.dumps(aud))
        return
    res = run_crossover_audit()
    print("===CUFFLINK_MOONSHOT1B_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_MOONSHOT1B_END===", flush=True)


if __name__ == "__main__":
    main()
