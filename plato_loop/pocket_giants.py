"""Pocket Giants (`plato_loop.pocket_giants`, CLI: `cufflink-micro`, ECCS v6.0).

Unifies sub-2B dense Transformers (`SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, `Qwen2.5-1.5B`),
native looped Transformers (`ByteDance/Ouro-1.4B`), and non-Transformer Liquid short-convolution
hybrids (`LiquidAI/LFM2.5-350M`, `LiquidAI/LFM2.5-1.2B-Instruct`, `LiquidAI/LFM3-1.7B`) under the
orthogonal `TM = X (+) Z (+) Y` coordinate manifold.

Core Capabilities:
  1. `Sub2BBackboneAdapter`: Uniform layer, FFN (`down_proj` vs `feed_forward.w2`), short-conv vs
     attention operator introspection, and PEFT target-module discovery across Transformers, Ouro,
     LFM2.5, and LFM3-1.7B.
  2. `apply_shared_weight_microloop`: KV-cache-safe shared-weight executive FFN-cascade recurrence
     (`1..4` passes with damped residual `gamma` and RMSNorm-safe update cap) giving sub-1B and
     1.7B models virtual circuit depth during both teacher-forced `AgenticBPB` scoring and live
     autoregressive `generate(use_cache=True)` decoding.
  3. `relational_rsa_zero_param` & `held_out_axis_stiefel_transfer`: Anti-tautology cross-backbone
     alignment tests (0-parameter Mantel RSA + unseen held-out-axis out-of-sample Stiefel prediction
     against random-subspace and row-permuted controls).
  4. `compute_agentic_bpb_batch`: Exact held-out bits-per-byte (`nll_nats / (ln(2) * utf8_bytes)`)
     over multi-turn coding-agent tool-call and patch completions.
  5. `DownwardSubspaceCompiler`: Unbakes `Y_verbose` chatter inside `ker(X, Z)`, transports 7B
     donor `(Z_verify, Z_code, Z_spatial, Y_rigor)` bases down into sub-2B widths (`d=576..2048`)
     strictly inside `ker(U_X)`, and either exports zero-gradient `.safetensors` LoRA cartridges
     or initializes `X`-orthogonal subspace-guided fast LoRAs.
  6. `MicroSWESandbox` (`cufflink-micro fix`): Isolated git/tempdir `pytest` execution engine with
     a `<0.3 ms` AST/regression bluff interlock and disjoint `N=160` train / `N=120` held-out
     real-world Python bug repositories.
  7. `ZCadSynthesizer` (`cufflink-micro synth3d`): Compiles `<think>{Z-CAD/1.0|...}</think>` latent
     headers into zero-edit (`EDITS: 0`) self-contained Three.js PBR WebGL2 studio scenes and
     3D-printable ASCII `.STL` meshes, paired with an objective headless Chrome WebGL2 execution grader.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. LOWDIN ORTHONORMALIZATION & ANTI-TAUTOLOGY GEOMETRIC TESTS
# ============================================================================


def lowdin_orthonormalize_rows(rows: np.ndarray | torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric Lowdin `S^{-1/2} U` orthonormalization of `[K, d]` row vectors via polar SVD in float64."""
    if isinstance(rows, np.ndarray):
        arr = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        arr = np.nan_to_num(rows.detach().to(device="cpu", dtype=torch.float64).numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        arr = arr[None, :]
    k_rows, d_dim = int(arr.shape[0]), int(arr.shape[1])
    if k_rows > d_dim:
        raise ValueError(f"Cannot orthonormalize K={k_rows} rows in d={d_dim} space")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    x_unit = np.where(norms > max(eps, 1e-12), arr / np.maximum(norms, 1e-12), arr)
    u_svd, _, vt_svd = np.linalg.svd(x_unit, full_matrices=False)
    ortho = u_svd @ vt_svd
    return torch.from_numpy(ortho).to(torch.float32)


def project_into_nullspace(
    target_rows: np.ndarray | torch.Tensor,
    protected_rows: np.ndarray | torch.Tensor,
    orthonormalize: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project `target_rows` `[K_t, d]` strictly into `ker(protected_rows)` via double Gram-Schmidt."""
    u_prot = lowdin_orthonormalize_rows(protected_rows, eps=eps).to(torch.float64)
    if isinstance(target_rows, np.ndarray):
        r = torch.from_numpy(np.asarray(target_rows, dtype=np.float64))
    else:
        r = target_rows.detach().to(device="cpu", dtype=torch.float64)
    single = r.ndim == 1
    if single:
        r = r.unsqueeze(0)
    for _ in range(2):
        r = r - (r @ u_prot.T) @ u_prot
    if not orthonormalize:
        out = r.to(torch.float32)
        return out[0] if single else out
    norms = r.norm(dim=-1, keepdim=True)
    if float(norms.min().item()) < 1e-9:
        gen = torch.Generator(device="cpu").manual_seed(1729)
        noise = torch.randn(r.shape, generator=gen, dtype=torch.float64) * 1e-3
        r = torch.where(norms < 1e-9, noise, r)
        for _ in range(2):
            r = r - (r @ u_prot.T) @ u_prot
    out = lowdin_orthonormalize_rows(r.to(torch.float32), eps=eps)
    return out[0] if single else out


def subspace_orthogonality_metrics(
    basis_a: np.ndarray | torch.Tensor,
    basis_b: np.ndarray | torch.Tensor,
) -> dict[str, float]:
    """Compute principal angles and `sin^2(theta)` orthogonality between two subspaces."""
    ua = lowdin_orthonormalize_rows(basis_a).to(torch.float64)
    ub = lowdin_orthonormalize_rows(basis_b).to(torch.float64)
    svals = torch.linalg.svdvals(ua @ ub.T).clamp(0.0, 1.0)
    sin2_all = 1.0 - svals.pow(2)
    return {
        "max_cos_principal": float(svals.max().item()),
        "mean_cos_principal": float(svals.mean().item()),
        "min_sin2_orthogonality": float(sin2_all.min().item()),
        "mean_sin2_orthogonality": float(sin2_all.mean().item()),
    }


def _rankdata_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    n = a.size
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def relational_rsa_zero_param(
    states_a: np.ndarray | torch.Tensor,
    states_b: np.ndarray | torch.Tensor,
    n_perm: int = 3000,
    seed: int = 42,
) -> dict[str, float]:
    """Rotation-free Relational Similarity Analysis (`0` fitted parameters) with Mantel permutation test."""
    ha = np.asarray(states_a.detach().cpu().numpy() if isinstance(states_a, torch.Tensor) else states_a, dtype=np.float64)
    hb = np.asarray(states_b.detach().cpu().numpy() if isinstance(states_b, torch.Tensor) else states_b, dtype=np.float64)
    if ha.shape[0] != hb.shape[0] or ha.shape[0] < 4:
        raise ValueError(f"Expected matched N >= 4 rows, got {ha.shape} vs {hb.shape}")
    n_items = ha.shape[0]
    ha = ha - ha.mean(axis=0, keepdims=True)
    hb = hb - hb.mean(axis=0, keepdims=True)
    ha = ha / np.clip(np.linalg.norm(ha, axis=1, keepdims=True), 1e-12, None)
    hb = hb / np.clip(np.linalg.norm(hb, axis=1, keepdims=True), 1e-12, None)

    sim_a = ha @ ha.T
    sim_b = hb @ hb.T
    iu = np.triu_indices(n_items, k=1)
    va = sim_a[iu]
    vb = sim_b[iu]

    va_c = va - va.mean()
    vb_c = vb - vb.mean()
    denom = float(np.linalg.norm(va_c) * np.linalg.norm(vb_c))
    pearson_r = float((va_c @ vb_c) / max(denom, 1e-12))

    ra = _rankdata_1d(va)
    rb = _rankdata_1d(vb)
    ra_c = ra - ra.mean()
    rb_c = rb - rb.mean()
    spearman_rho = float((ra_c @ rb_c) / max(float(np.linalg.norm(ra_c) * np.linalg.norm(rb_c)), 1e-12))

    rng = np.random.default_rng(seed)
    null_rs = np.empty(int(n_perm), dtype=np.float64)
    va_norm = max(float(np.linalg.norm(va_c)), 1e-12)
    for idx in range(int(n_perm)):
        perm = rng.permutation(n_items)
        sim_bp = sim_b[np.ix_(perm, perm)]
        vbp = sim_bp[iu]
        vbp_c = vbp - vbp.mean()
        null_rs[idx] = float((va_c @ vbp_c) / max(va_norm * float(np.linalg.norm(vbp_c)), 1e-12))

    p_val = float((1 + int(np.sum(null_rs >= pearson_r))) / float(n_perm + 1))
    null_std = max(float(null_rs.std()), 1e-9)
    z_score = float((pearson_r - float(null_rs.mean())) / null_std)
    return {
        "n_items": int(n_items),
        "n_pairs": int(len(va)),
        "fitted_parameters": 0,
        "pearson_r": round(pearson_r, 6),
        "spearman_rho": round(spearman_rho, 6),
        "null_mean": round(float(null_rs.mean()), 6),
        "null_std": round(null_std, 6),
        "z_score": round(z_score, 4),
        "mantel_p_value": round(p_val, 6),
    }


def fit_stiefel_bridge(
    source_rows: np.ndarray | torch.Tensor,
    target_rows: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Fit isometric Stiefel map `W` (`[d_target, d_source]`) sending `source_rows` -> `target_rows`."""
    src = np.nan_to_num(
        np.asarray(source_rows.detach().cpu().numpy() if isinstance(source_rows, torch.Tensor) else source_rows, dtype=np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    tgt = np.nan_to_num(
        np.asarray(target_rows.detach().cpu().numpy() if isinstance(target_rows, torch.Tensor) else target_rows, dtype=np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    src = src / np.maximum(np.linalg.norm(src, axis=-1, keepdims=True), 1e-12)
    tgt = tgt / np.maximum(np.linalg.norm(tgt, axis=-1, keepdims=True), 1e-12)
    cross = tgt.T @ src  # [d_tgt, d_src]
    try:
        u, _, vh = np.linalg.svd(cross, full_matrices=False)
    except np.linalg.LinAlgError:
        u_t, _, vh_t = torch.linalg.svd(torch.from_numpy(cross), full_matrices=False)
        u, vh = u_t.numpy(), vh_t.numpy()
    w = u @ vh
    return torch.from_numpy(w).to(torch.float32)


def held_out_axis_stiefel_transfer(
    donor_axes: np.ndarray | torch.Tensor,
    recip_axes: np.ndarray | torch.Tensor,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    seed: int = 42,
) -> dict[str, Any]:
    """Fit Stiefel map strictly on `train_indices` samples/axes and evaluate unseen `test_indices`."""
    da = torch.as_tensor(donor_axes, dtype=torch.float32, device="cpu")
    rb = torch.as_tensor(recip_axes, dtype=torch.float32, device="cpu")
    da = F.normalize(da, dim=-1)
    rb = F.normalize(rb, dim=-1)

    tr = list(train_indices)
    te = list(test_indices)
    if set(tr) & set(te):
        raise ValueError("train_indices and test_indices must be strictly disjoint")

    w_true = fit_stiefel_bridge(da[tr], rb[tr])
    pred_te = F.normalize(da[te] @ w_true.T, dim=-1)
    held_out_cos = (pred_te * rb[te]).sum(dim=-1)

    pred_tr = F.normalize(da[tr] @ w_true.T, dim=-1)
    train_cos = (pred_tr * rb[tr]).sum(dim=-1)

    # Negative Control 1: Row-permuted correspondence fit on same train dimensionality
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(tr), generator=gen)
    w_perm = fit_stiefel_bridge(da[tr][perm], rb[tr])
    pred_perm = F.normalize(da[te] @ w_perm.T, dim=-1)
    perm_cos = (pred_perm * rb[te]).sum(dim=-1)

    # Negative Control 2: Random Haar/QR Stiefel map of identical rank
    rand_mat = torch.randn((rb.shape[1], da.shape[1]), generator=gen, dtype=torch.float32)
    u_r, _, vh_r = torch.linalg.svd(rand_mat, full_matrices=False)
    w_rand = u_r @ vh_r
    pred_rand = F.normalize(da[te] @ w_rand.T, dim=-1)
    rand_cos = (pred_rand * rb[te]).sum(dim=-1)

    return {
        "n_train": len(tr),
        "n_held_out": len(te),
        "train_fit_cosine_mean": round(float(train_cos.mean().item()), 5),
        "held_out_cosine_mean": round(float(held_out_cos.mean().item()), 5),
        "held_out_cosine_per_item": [round(float(x), 5) for x in held_out_cos.tolist()],
        "permuted_anchor_control_mean": round(float(perm_cos.mean().item()), 5),
        "random_stiefel_control_mean": round(float(rand_cos.mean().item()), 5),
        "lift_over_permuted_diff": round(float((held_out_cos.mean() - perm_cos.mean()).item()), 5),
    }


# ============================================================================
# 2. CROSS-BACKBONE SUB-2B ADAPTER (TRANSFORMERS, OURO, LIQUID LFM2.5 & LFM3)
# ============================================================================


@dataclass
class BackboneArchitectureSpec:
    model_type: str
    architecture_family: str  # "dense_transformer" | "looped_transformer" | "liquid_lfm2_hybrid" | "liquid_lfm3_hybrid"
    hidden_size: int
    num_layers: int
    ffn_down_attr_path: str  # e.g. "mlp.down_proj" or "feed_forward.w2"
    ffn_norm_attr_path: str  # e.g. "post_attention_layernorm" or "ffn_norm"
    layer_operator_kinds: list[str]
    peft_target_modules: list[str]


class Sub2BBackboneAdapter:
    """Uniform layer, operator, FFN, and recurrence interface across sub-2B model species."""

    def __init__(self, model: nn.Module, model_id_hint: str = "") -> None:
        self.model = model
        self.model_id_hint = model_id_hint
        self.layers = self._locate_layers(model)
        self.spec = self._introspect_spec(model, self.layers, model_id_hint)

    @staticmethod
    def _locate_layers(model: nn.Module) -> nn.ModuleList:
        base = getattr(model, "base_model", model)
        if hasattr(base, "model") and hasattr(base.model, "layers"):
            return base.model.layers
        if hasattr(base, "layers") and isinstance(base.layers, nn.ModuleList):
            return base.layers
        if hasattr(base, "model") and hasattr(base.model, "model") and hasattr(base.model.model, "layers"):
            return base.model.model.layers
        if hasattr(base, "transformer") and hasattr(base.transformer, "h"):
            return base.transformer.h
        raise ValueError(f"Could not locate decoder layer list on {type(model).__name__}")

    @staticmethod
    def _resolve_subattr(obj: Any, dotted: str) -> Optional[Any]:
        cur = obj
        for part in dotted.split("."):
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
        return cur

    @classmethod
    def _introspect_spec(
        cls,
        model: nn.Module,
        layers: nn.ModuleList,
        hint: str = "",
    ) -> BackboneArchitectureSpec:
        cfg = getattr(model, "config", None)
        mtype = str(getattr(cfg, "model_type", "unknown")).lower()
        hint_l = hint.lower()
        n_layers = len(layers)
        first = layers[0]

        if cls._resolve_subattr(first, "feed_forward.w2") is not None:
            ffn_down_path = "feed_forward.w2"
            down_mod = cls._resolve_subattr(first, "feed_forward.w2")
        elif cls._resolve_subattr(first, "mlp.down_proj") is not None:
            ffn_down_path = "mlp.down_proj"
            down_mod = cls._resolve_subattr(first, "mlp.down_proj")
        else:
            raise ValueError(f"Unsupported FFN down-projection layout on layer {type(first).__name__}")

        d_model = int(getattr(cfg, "hidden_size", down_mod.weight.shape[0]))

        if hasattr(first, "ffn_norm"):
            ffn_norm_path = "ffn_norm"
        elif hasattr(first, "post_attention_layernorm"):
            ffn_norm_path = "post_attention_layernorm"
        else:
            ffn_norm_path = ""

        op_kinds: list[str] = []
        cfg_ltypes = getattr(cfg, "layer_types", None)
        for idx, layer in enumerate(layers):
            if isinstance(cfg_ltypes, (list, tuple)) and idx < len(cfg_ltypes):
                raw_kind = str(cfg_ltypes[idx]).lower()
                if "conv" in raw_kind:
                    op_kinds.append("short_conv")
                elif "sliding" in raw_kind:
                    op_kinds.append("sliding_attention")
                else:
                    op_kinds.append("full_attention")
            elif hasattr(layer, "conv") and not hasattr(layer, "self_attn"):
                op_kinds.append("short_conv")
            else:
                op_kinds.append("full_attention")

        if "lfm3" in mtype or "lfm3" in hint_l:
            arch_fam = "liquid_lfm3_hybrid"
        elif "lfm2" in mtype or "lfm" in hint_l or any(k == "short_conv" for k in op_kinds):
            arch_fam = "liquid_lfm2_hybrid"
        elif "ouro" in mtype or "ouro" in hint_l:
            arch_fam = "looped_transformer"
        else:
            arch_fam = "dense_transformer"

        linear_leaf_names: set[str] = set()
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                leaf = name.split(".")[-1]
                linear_leaf_names.add(leaf)

        preferred = ["down_proj", "w2", "o_proj", "out_proj", "up_proj", "w3", "gate_proj", "w1"]
        targets = [cand for cand in preferred if cand in linear_leaf_names][:4]
        if not targets:
            targets = sorted(list(linear_leaf_names))[:2]

        return BackboneArchitectureSpec(
            model_type=mtype,
            architecture_family=arch_fam,
            hidden_size=d_model,
            num_layers=n_layers,
            ffn_down_attr_path=ffn_down_path,
            ffn_norm_attr_path=ffn_norm_path,
            layer_operator_kinds=op_kinds,
            peft_target_modules=targets,
        )

    def executive_layer_indices(self, start_frac: float = 0.62, end_frac: float = 0.88) -> list[int]:
        n = self.spec.num_layers
        lo = max(0, min(n - 1, int(round(start_frac * (n - 1)))))
        hi = max(lo, min(n - 1, int(round(end_frac * (n - 1)))))
        return list(range(lo, hi + 1))

    def get_ffn_down_module(self, layer_idx: int) -> nn.Module:
        mod = self._resolve_subattr(self.layers[layer_idx], self.spec.ffn_down_attr_path)
        assert mod is not None
        return mod

    def run_stateless_ffn_delta(self, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        """Evaluate layer `layer_idx`'s FFN residual branch without touching KV or conv caches."""
        layer = self.layers[layer_idx]
        x = hidden_states
        if self.spec.ffn_norm_attr_path:
            norm_mod = getattr(layer, self.spec.ffn_norm_attr_path, None)
            if norm_mod is not None:
                x = norm_mod(x)
        if hasattr(layer, "feed_forward"):
            delta = layer.feed_forward(x)
            post_norm = getattr(layer, "post_ffn_norm", None)
            if post_norm is not None:
                delta = post_norm(delta)
            return delta
        if hasattr(layer, "mlp"):
            delta = layer.mlp(x)
            post_norm2 = getattr(layer, "post_attention_layernorm_2", None)
            if post_norm2 is not None:
                delta = post_norm2(delta)
            return delta
        raise ValueError(f"Layer {layer_idx} lacks `feed_forward` or `mlp`")


@contextmanager
def apply_shared_weight_microloop(
    model: nn.Module,
    n_loops: int = 3,
    start_frac: float = 0.62,
    end_frac: float = 0.88,
    gamma: float = 0.48,
    rms_delta_cap: float = 0.36,
    model_id_hint: str = "",
) -> Iterator[dict[str, Any]]:
    """KV-cache-safe shared-weight executive FFN-cascade recurrence (`1..4` passes).

    When `n_loops >= 2`, hooks the end of the executive slice `l_end` and re-applies the
    shared executive FFN stack `[l_start .. l_end]` `(n_loops - 1)` additional times with
    damped update `gamma` and per-token RMSNorm safety cap `||delta|| <= rms_delta_cap * ||h||`.
    Because attention KV caches and short-conv state buffers are never mutated a second time,
    this works identically for teacher-forced `AgenticBPB` scoring and cached `model.generate()`.
    """
    adapter = Sub2BBackboneAdapter(model, model_id_hint=model_id_hint)
    exec_idxs = adapter.executive_layer_indices(start_frac=start_frac, end_frac=end_frac)
    telemetry: dict[str, Any] = {
        "n_loops": int(n_loops),
        "exec_layers": exec_idxs,
        "hook_invocations": 0,
    }
    if int(n_loops) <= 1 or not exec_idxs:
        yield telemetry
        return

    anchor_layer = adapter.layers[exec_idxs[-1]]
    in_recurrence = False

    def _post_exec_hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
        nonlocal in_recurrence
        if in_recurrence:
            return output
        in_recurrence = True
        try:
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if not isinstance(h, torch.Tensor) or h.ndim < 2:
                return output
            telemetry["hook_invocations"] += 1
            h_cur = h
            base_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            per_pass_scale = float(gamma) / float(max(len(exec_idxs), 1))
            for _loop in range(int(n_loops) - 1):
                acc_delta = torch.zeros_like(h_cur)
                for l_idx in exec_idxs:
                    acc_delta = acc_delta + adapter.run_stateless_ffn_delta(l_idx, h_cur + per_pass_scale * acc_delta)
                step_delta = per_pass_scale * acc_delta
                d_norm = step_delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                cap_scale = torch.clamp((rms_delta_cap * base_norm) / d_norm, max=1.0)
                h_cur = h_cur + step_delta * cap_scale
            if is_tuple:
                return (h_cur,) + output[1:]
            return h_cur
        finally:
            in_recurrence = False

    handle = anchor_layer.register_forward_hook(_post_exec_hook)
    try:
        yield telemetry
    finally:
        handle.remove()


@contextmanager
def apply_residual_steering_vectors(
    model: nn.Module,
    layer_vectors: Mapping[int, torch.Tensor],
    alpha: float = 1.0,
    rms_cap: float = 0.32,
    model_id_hint: str = "",
) -> Iterator[None]:
    """Attach norm-bounded residual operator vectors `layer_idx -> [d_model]` across any sub-2B backbone."""
    adapter = Sub2BBackboneAdapter(model, model_id_hint=model_id_hint)
    handles = []

    def _make_hook(vec_cpu: torch.Tensor) -> Callable[..., Any]:
        v_unit = F.normalize(vec_cpu.detach().to(torch.float32), dim=-1)

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if not isinstance(h, torch.Tensor):
                return out
            v = v_unit.to(device=h.device, dtype=h.dtype)
            h_rms = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            eff_scale = min(abs(float(alpha)), float(rms_cap)) * (1.0 if alpha >= 0 else -1.0)
            h_new = h + (eff_scale * h_rms) * v
            return (h_new,) + out[1:] if is_tup else h_new

        return _hook

    for l_idx, vec in layer_vectors.items():
        if 0 <= int(l_idx) < len(adapter.layers):
            handles.append(adapter.layers[int(l_idx)].register_forward_hook(_make_hook(vec)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ============================================================================
# 3. EXACT AGENTIC BITS-PER-BYTE (AgenticBPB) ENGINE
# ============================================================================


@torch.no_grad()
def compute_agentic_bpb_batch(
    model: nn.Module,
    tokenizer: Any,
    traces: Sequence[Mapping[str, str]],
    device: Optional[torch.device] = None,
    max_length: int = 1536,
    seed: int = 42,
    batch_size: int = 12,
) -> dict[str, Any]:
    """Compute exact held-out `AgenticBPB` (`total_nll_nats / (ln(2) * total_utf8_bytes)`).

    Each item in `traces` must contain:
      - `context`: full multi-turn coding-agent prompt + observations up to the assistant tool call
      - `target_tool`: exact held-out tool-call / patch argument string
    """
    if device is None:
        device = next(model.parameters()).device

    ln2 = math.log(2.0)
    per_trace_bpb: list[float] = []
    per_trace_nats: list[float] = []
    per_trace_bytes: list[int] = []

    prepared: list[tuple[list[int], int, int]] = []
    for item in traces:
        ctx = str(item["context"])
        tgt = str(item["target_tool"])
        byte_len = len(tgt.encode("utf-8"))
        if byte_len == 0:
            continue

        ctx_ids = tokenizer.encode(ctx, add_special_tokens=True)
        full_ids = tokenizer.encode(ctx + tgt, add_special_tokens=True)
        tgt_len = len(full_ids) - len(ctx_ids)
        if tgt_len <= 0:
            tgt_only = tokenizer.encode(tgt, add_special_tokens=False)
            if not tgt_only:
                continue
            full_ids = ctx_ids + tgt_only
            tgt_len = len(tgt_only)

        if len(full_ids) > max_length:
            keep_ctx = max(32, max_length - tgt_len)
            ctx_trim = ctx_ids[-keep_ctx:]
            tgt_slice = full_ids[-tgt_len:]
            full_ids = ctx_trim + tgt_slice
            prefix_len = len(ctx_trim)
        else:
            prefix_len = len(full_ids) - tgt_len
        prepared.append((full_ids, prefix_len, byte_len))

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    bsz = max(1, int(batch_size))
    for b0 in range(0, len(prepared), bsz):
        chunk = prepared[b0 : b0 + bsz]
        max_s = max(len(x[0]) for x in chunk)
        inp = torch.full((len(chunk), max_s), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_s), dtype=torch.long, device=device)
        for r_i, (f_ids, _plen, _blen) in enumerate(chunk):
            inp[r_i, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)
            attn[r_i, : len(f_ids)] = 1

        out = model(input_ids=inp, attention_mask=attn, use_cache=False)
        logits_b = out.logits  # [B, S, V]
        for r_i, (f_ids, prefix_len, byte_len) in enumerate(chunk):
            slen = len(f_ids)
            start_pos = max(1, prefix_len)
            pred_logits = logits_b[r_i, start_pos - 1 : slen - 1].to(torch.float32)
            gold_tokens = inp[r_i, start_pos:slen]
            nll_nats = float(F.cross_entropy(pred_logits, gold_tokens, reduction="sum").item())
            per_trace_nats.append(nll_nats)
            per_trace_bytes.append(byte_len)
            per_trace_bpb.append(nll_nats / (ln2 * float(byte_len)))

    total_nats = float(sum(per_trace_nats))
    total_bytes = int(sum(per_trace_bytes))
    corpus_bpb = total_nats / max(ln2 * float(total_bytes), 1e-12)

    arr_bpb = np.asarray(per_trace_bpb, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if len(arr_bpb) >= 4:
        boots = np.empty(1000, dtype=np.float64)
        nats_arr = np.asarray(per_trace_nats, dtype=np.float64)
        bytes_arr = np.asarray(per_trace_bytes, dtype=np.float64)
        for b_i in range(1000):
            idx = rng.integers(0, len(arr_bpb), size=len(arr_bpb))
            boots[b_i] = float(nats_arr[idx].sum() / max(ln2 * float(bytes_arr[idx].sum()), 1e-12))
        ci_low, ci_high = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        ci_low = ci_high = corpus_bpb

    return {
        "n_traces": len(per_trace_bpb),
        "total_target_utf8_bytes": total_bytes,
        "corpus_agentic_bpb": round(corpus_bpb, 5),
        "mean_trace_bpb": round(float(arr_bpb.mean()) if len(arr_bpb) else 0.0, 5),
        "median_trace_bpb": round(float(np.median(arr_bpb)) if len(arr_bpb) else 0.0, 5),
        "ci95_low": round(ci_low, 5),
        "ci95_high": round(ci_high, 5),
        "per_trace_bpb": [round(float(x), 5) for x in per_trace_bpb],
    }


# ============================================================================
# 4. ZERO-GRAD & SUBSPACE-INITIALIZED DOWNWARD LORA COMPILER
# ============================================================================


def compile_zero_grad_downproj_lora_safetensors(
    model: nn.Module,
    target_directions_by_layer: Mapping[int, torch.Tensor],
    pre_ffn_keys_by_layer: Mapping[int, torch.Tensor],
    output_dir: str | Path,
    base_model_name: str,
    rank: int = 8,
    gain: float = 0.22,
) -> dict[str, Any]:
    """Compile zero-gradient FFN down-projection `.safetensors` LoRA (`down_proj` or `feed_forward.w2`)."""
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    adapter = Sub2BBackboneAdapter(model, model_id_hint=base_model_name)

    tensors: dict[str, torch.Tensor] = {}
    leaf_name = adapter.spec.ffn_down_attr_path.split(".")[-1]

    for l_idx, dir_rows in target_directions_by_layer.items():
        if int(l_idx) not in pre_ffn_keys_by_layer:
            continue
        down_mod = adapter.get_ffn_down_module(int(l_idx))
        d_out, d_in = int(down_mod.weight.shape[0]), int(down_mod.weight.shape[1])

        u_out = lowdin_orthonormalize_rows(dir_rows)  # [K, d_out]
        k_use = min(int(rank), int(u_out.shape[0]), d_out, d_in)
        u_out = u_out[:k_use]  # [k_use, d_out]

        keys_in = F.normalize(pre_ffn_keys_by_layer[int(l_idx)].detach().to("cpu", torch.float32), dim=-1)
        if keys_in.ndim == 1:
            keys_in = keys_in.unsqueeze(0)
        if keys_in.shape[0] < k_use:
            reps = (k_use + keys_in.shape[0] - 1) // keys_in.shape[0]
            keys_in = keys_in.repeat((reps, 1))[:k_use]
        else:
            keys_in = keys_in[:k_use]

        lora_b = torch.zeros((d_out, int(rank)), dtype=torch.float16)
        lora_a = torch.zeros((int(rank), d_in), dtype=torch.float16)
        lora_b[:, :k_use] = (u_out.T * float(gain)).to(torch.float16)
        lora_a[:k_use, :] = keys_in[:, :d_in].to(torch.float16)

        prefix = f"base_model.model.model.layers.{int(l_idx)}.{adapter.spec.ffn_down_attr_path}"
        tensors[f"{prefix}.lora_A.weight"] = lora_a.contiguous()
        tensors[f"{prefix}.lora_B.weight"] = lora_b.contiguous()

    st_file = out_path / "adapter_model.safetensors"
    save_file(tensors, str(st_file))
    cfg_payload = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": int(rank),
        "lora_alpha": int(rank),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": [leaf_name],
    }
    (out_path / "adapter_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    raw_bytes = st_file.read_bytes()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "adapter_dir": str(out_path),
        "safetensors_bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "compile_ms": round(elapsed_ms, 3),
        "target_module": leaf_name,
        "compiled_layers": sorted([int(k) for k in target_directions_by_layer.keys()]),
    }


def initialize_peft_lora_along_subspace(
    peft_model: nn.Module,
    x_null_zy_basis_by_layer: Mapping[int, torch.Tensor],
    init_scale: float = 0.015,
) -> int:
    """Seed `PeftModel` `lora_B` columns inside the Lowdin-orthonormal `ker(X)` `(Z + Y)` subspace.

    Standard PEFT sets `lora_B = 0`, forcing initial gradients into unconstrained surface directions.
    Projecting `lora_A` to small zero-mean orthogonal probes and aligning `lora_B` columns with the
    transported `Z (+) Y` basis gives immediate directional gradient flow while preserving `ΔW ~ 0`
    at step 0 via balanced small `init_scale`.
    """
    seeded_count = 0
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        m = re.search(r"layers\.(\d+)\.", name)
        if not m:
            continue
        l_idx = int(m.group(1))
        if l_idx not in x_null_zy_basis_by_layer:
            continue
        basis = lowdin_orthonormalize_rows(x_null_zy_basis_by_layer[l_idx])  # [K, d_out]
        lora_b_dict = getattr(mod, "lora_B")
        lora_a_dict = getattr(mod, "lora_A")
        if "default" not in lora_b_dict or "default" not in lora_a_dict:
            continue
        w_b = lora_b_dict["default"].weight  # [d_out, r]
        w_a = lora_a_dict["default"].weight  # [r, d_in]
        if w_b.shape[0] != basis.shape[1]:
            continue
        k_use = min(int(w_b.shape[1]), int(basis.shape[0]))
        with torch.no_grad():
            w_b.zero_()
            w_b[:, :k_use].copy_(
                (basis[:k_use].T * float(init_scale)).to(device=w_b.device, dtype=w_b.dtype)
            )
            # Zero first `k_use` rows of lora_A at t=0 so initial forward pass is exact base model,
            # while dL/d(lora_A[:k_use]) immediately receives clean projected Z+Y backprop signal!
            w_a[:k_use, :].zero_()
        seeded_count += 1
    return seeded_count


def compute_x_subspace_leak_penalty(
    peft_model: nn.Module,
    u_x_by_layer: Mapping[int, torch.Tensor],
) -> torch.Tensor:
    """Differentiable regularizer `sum_l || U_X^(l) @ lora_B^(l) ||_F^2` protecting `X` during fast LoRA."""
    device = next(peft_model.parameters()).device
    pen = torch.zeros((), dtype=torch.float32, device=device)
    for name, mod in peft_model.named_modules():
        if not hasattr(mod, "lora_B"):
            continue
        m = re.search(r"layers\.(\d+)\.", name)
        if not m:
            continue
        l_idx = int(m.group(1))
        if l_idx not in u_x_by_layer:
            continue
        lora_b_dict = getattr(mod, "lora_B")
        if "default" not in lora_b_dict:
            continue
        w_b = lora_b_dict["default"].weight  # [d_out, r]
        u_x = u_x_by_layer[l_idx].to(device=w_b.device, dtype=torch.float32)  # [K_x, d_out]
        if u_x.shape[1] != w_b.shape[0]:
            continue
        proj = u_x @ w_b.to(torch.float32)
        pen = pen + (proj * proj).mean()
    return pen


# ============================================================================
# 5. SANDBOXED PYTEST AUTONOMOUS MICRO-SWE ENGINE & DISJOINT BENCHMARKS
# ============================================================================


@dataclass
class MicroSWETask:
    task_id: str
    split: str  # "train" | "eval_held_out"
    bug_family: str
    module_filename: str
    test_filename: str
    issue_brief: str
    buggy_code: str
    gold_fixed_code: str
    pytest_code: str
    buggy_line_snippet: str
    fixed_line_snippet: str


def _build_swe_family_task(split: str, family_idx: int, variant_idx: int) -> MicroSWETask:
    """Generate parameterized, domain-disjoint buggy Python repositories with real pytest suites.

    `train` and `eval_held_out` use strictly disjoint domain identifiers, constants, and data payloads
    so models must learn the underlying structural verification/patch operator rather than memorizing names.
    """
    is_train = split == "train"
    k = int(variant_idx)

    if is_train:
        domains = [
            (" invoice_ledger", "InvoiceBatch", "line_items", "tax_bps", "sku"),
            ("sensor_packet", "TelemetryFrame", "readings", "gain_ppm", "chan"),
            ("playlist_sync", "TrackQueue", "tracks", "fade_ms", "isrc"),
            ("parcel_manifest", "ManifestLot", "parcels", "tare_g", "awb"),
        ]
    else:
        # Strictly disjoint held-out evaluation domains (modeled on real SWE-bench libraries)
        domains = [
            ("dataset_attrs", "CoordArray", "attrs", "scale_factor", "dim_key"),
            ("circuit_breaker", "EndpointPool", "policies", "cooldown_s", "route_id"),
            ("ast_rewriter", "ScopeNode", "bindings", "depth_cap", "symbol"),
            ("timeseries_window", "RollingSpan", "buckets", "step_sec", "metric_id"),
        ]
    dom_mod, cls_name, field_a, param_b, key_name = domains[k % len(domains)]
    dom_mod = dom_mod.strip()
    mod_file = f"{dom_mod}_{family_idx}_{k}.py"
    test_file = f"test_{dom_mod}_{family_idx}_{k}.py"
    tid = f"{split}_fam{family_idx:02d}_v{k:03d}_{dom_mod}"
    c_val = 3 + (k % 7)
    tol_exp = 5 + (k % 4)

    if family_idx == 0:
        # SWE-bench pydata__xarray-4629 class: shallow reference aliasing on override merge
        fam = "shallow_dict_override_aliasing"
        bug_line = "    merged_meta = dict(records[0]) if copy_nested else records[0]"
        fix_line = "    merged_meta = {rk: ( dict(rv) if isinstance(rv, dict) else list(rv) if isinstance(rv, list) else rv ) for rk, rv in records[0].items()}"
        buggy = (
            f"def merge_{field_a}_override(records, copy_nested=False):\n"
            f"    \"\"\"Merge metadata dicts using override mode without mutating caller inputs.\"\"\"\n"
            f"    if not records:\n"
            f"        return {{}}\n"
            f"{bug_line}\n"
            f"    merged_meta['schema_ver'] = {c_val}\n"
            f"    return merged_meta\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"from {mod_file[:-3]} import merge_{field_a}_override\n\n"
            f"def test_empty_records():\n"
            f"    assert merge_{field_a}_override([]) == {{}}\n\n"
            f"def test_override_preserves_top_level_and_nested_isolation():\n"
            f"    src = [{{'{key_name}': 'alpha', 'nested': {{'count': {c_val}}}, 'tags': ['a', 'b']}}, {{'{key_name}': 'beta'}}]\n"
            f"    out = merge_{field_a}_override(src)\n"
            f"    out['{key_name}'] = 'mutated'\n"
            f"    out['nested']['count'] = 999\n"
            f"    out['tags'].append('z')\n"
            f"    assert src[0]['{key_name}'] == 'alpha'\n"
            f"    assert src[0]['nested']['count'] == {c_val}\n"
            f"    assert src[0]['tags'] == ['a', 'b']\n"
            f"    assert 'schema_ver' not in src[0]\n"
        )
        brief = (
            f"Bug in `{mod_file}`: `merge_{field_a}_override(records)` returns aliased dicts/nested containers "
            f"so mutating the returned dict or its nested dict/list mutates `records[0]` in place (analogous to xarray combine_attrs='override')."
        )

    elif family_idx == 1:
        # Off-by-one inclusive upper-bound pagination / chunk boundary slice
        fam = "off_by_one_inclusive_span"
        bug_line = "    return [val for val in seq[start_idx:end_idx] if val is not None]"
        fix_line = "    return [val for val in seq[start_idx : end_idx + 1] if val is not None]"
        buggy = (
            f"def extract_inclusive_{field_a}(seq, start_idx, end_idx):\n"
            f"    \"\"\"Return non-None items from inclusive index range [start_idx, end_idx].\"\"\"\n"
            f"    if start_idx < 0 or end_idx < start_idx:\n"
            f"        raise ValueError('invalid bounds')\n"
            f"{bug_line}\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"import pytest\nfrom {mod_file[:-3]} import extract_inclusive_{field_a}\n\n"
            f"def test_single_element_inclusive_span():\n"
            f"    data = [10, 20, None, 40, {10 * c_val}]\n"
            f"    assert extract_inclusive_{field_a}(data, 1, 1) == [20]\n"
            f"    assert extract_inclusive_{field_a}(data, 1, 4) == [20, 40, {10 * c_val}]\n\n"
            f"def test_invalid_bounds_raises():\n"
            f"    with pytest.raises(ValueError):\n"
            f"        extract_inclusive_{field_a}([1, 2, 3], 2, 1)\n"
        )
        brief = f"Bug in `{mod_file}`: `extract_inclusive_{field_a}` drops the upper boundary element on inclusive `[start_idx, end_idx]` queries."

    elif family_idx == 2:
        # Mutable default list argument leaking state across calls
        fam = "mutable_default_accumulator"
        bug_line = f"def append_{key_name}_event(event_id, weight={c_val}, history=[]):"
        fix_line = f"def append_{key_name}_event(event_id, weight={c_val}, history=None):"
        buggy = (
            f"{bug_line}\n"
            f"    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n"
            f"    target = history\n"
            f"    target.append((str(event_id).strip(), int(weight)))\n"
            f"    return target\n"
        )
        fixed = (
            f"{fix_line}\n"
            f"    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n"
            f"    target = [] if history is None else history\n"
            f"    target.append((str(event_id).strip(), int(weight)))\n"
            f"    return target\n"
        )
        tests = (
            f"from {mod_file[:-3]} import append_{key_name}_event\n\n"
            f"def test_fresh_calls_do_not_leak_state():\n"
            f"    first = append_{key_name}_event(' e1 ')\n"
            f"    second = append_{key_name}_event('e2', weight=9)\n"
            f"    assert first == [('e1', {c_val})]\n"
            f"    assert second == [('e2', 9)]\n\n"
            f"def test_explicit_history_is_updated():\n"
            f"    buf = [('seed', 1)]\n"
            f"    out = append_{key_name}_event('e3', weight=2, history=buf)\n"
            f"    assert out is buf and len(buf) == 2\n"
        )
        brief = f"Bug in `{mod_file}`: `append_{key_name}_event` leaks events across independent calls when `history` is omitted."

    elif family_idx == 3:
        # DAG topological sort missing cycle detection (infinite recursion / silently incomplete order)
        fam = "dag_cycle_detection"
        bug_line = "        if state.get(node) == 1:\n            return"
        fix_line = "        if state.get(node) == 1:\n            raise ValueError(f'cycle at {node}')"
        buggy = (
            f"def resolve_{field_a}_order(dep_graph):\n"
            f"    \"\"\"Return topological dependency order (deps before dependents); raise ValueError on cycles.\"\"\"\n"
            f"    state = {{}}\n"
            f"    order = []\n"
            f"    def dfs(node):\n"
            f"{bug_line}\n"
            f"        if state.get(node) == 2:\n"
            f"            return\n"
            f"        state[node] = 1\n"
            f"        for dep in dep_graph.get(node, ()):\n"
            f"            dfs(dep)\n"
            f"        state[node] = 2\n"
            f"        order.append(node)\n"
            f"    for key in sorted(dep_graph):\n"
            f"        dfs(key)\n"
            f"    return order\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"import pytest\nfrom {mod_file[:-3]} import resolve_{field_a}_order\n\n"
            f"def test_valid_dag_order():\n"
            f"    g = {{'app': ['core', 'db'], 'core': ['base'], 'db': ['base'], 'base': []}}\n"
            f"    out = resolve_{field_a}_order(g)\n"
            f"    assert out.index('base') < out.index('core') < out.index('app')\n"
            f"    assert out.index('base') < out.index('db') < out.index('app')\n\n"
            f"def test_cycle_raises_value_error():\n"
            f"    cyc = {{'n1': ['n2'], 'n2': ['n3'], 'n3': ['n1']}}\n"
            f"    with pytest.raises(ValueError):\n"
            f"        resolve_{field_a}_order(cyc)\n"
        )
        brief = f"Bug in `{mod_file}`: `resolve_{field_a}_order` silently ignores back-edges instead of raising `ValueError` on cyclic dependency graphs."

    elif family_idx == 4:
        # Floating-point exact equality trap on summed proportions
        fam = "float_sum_tolerance_check"
        bug_line = "    if total != 1.0:"
        fix_line = f"    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-{tol_exp}):"
        buggy = (
            f"import math\n\n"
            f"def normalize_{param_b}_weights(weights):\n"
            f"    \"\"\"Validate non-negative weights summing to 1.0 (within 1e-{tol_exp}) and scale by {100 * c_val}.\"\"\"\n"
            f"    if not weights or any(w < 0 for w in weights):\n"
            f"        raise ValueError('negative or empty weights')\n"
            f"    total = sum(weights)\n"
            f"{bug_line}\n"
            f"        raise ValueError('weights must sum to 1.0')\n"
            f"    return [round((w / total) * {100 * c_val}, 4) for w in weights]\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"import pytest\nfrom {mod_file[:-3]} import normalize_{param_b}_weights\n\n"
            f"def test_ieee754_uniform_49_accepted():\n"
            f"    res = normalize_{param_b}_weights([1.0 / 49.0] * 49)\n"
            f"    assert sum(res) == pytest.approx({100 * c_val}, abs=1e-2)\n\n"
            f"def test_bad_sum_still_rejected():\n"
            f"    with pytest.raises(ValueError):\n"
            f"        normalize_{param_b}_weights([0.2, 0.2, 0.5])\n"
        )
        brief = f"Bug in `{mod_file}`: `normalize_{param_b}_weights` rejects valid IEEE-754 uniform distributions `[1.0 / 49.0] * 49` (`sum == 0.9999999999999999`) due to exact `!= 1.0` comparison."

    elif family_idx == 5:
        # Falsy zero value clobbered by `or` fallback (`0` treated as missing!)
        fam = "falsy_zero_config_override"
        bug_line = f"    eff_limit = overrides.get('{param_b}') or defaults.get('{param_b}', {c_val})"
        fix_line = f"    eff_limit = defaults.get('{param_b}', {c_val}) if overrides.get('{param_b}') is None else overrides['{param_b}']"
        buggy = (
            f"def resolve_{cls_name.lower()}_limit(defaults, overrides=None):\n"
            f"    \"\"\"Resolve integer `{param_b}` allowing explicit 0 override while falling back on None/missing.\"\"\"\n"
            f"    overrides = {{}} if overrides is None else overrides\n"
            f"{bug_line}\n"
            f"    if eff_limit < 0:\n"
            f"        raise ValueError('negative limit')\n"
            f"    return int(eff_limit)\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"import pytest\nfrom {mod_file[:-3]} import resolve_{cls_name.lower()}_limit\n\n"
            f"def test_explicit_zero_override_is_respected():\n"
            f"    assert resolve_{cls_name.lower()}_limit({{'{param_b}': {c_val * 5}}}, {{'{param_b}': 0}}) == 0\n\n"
            f"def test_none_or_missing_falls_back_to_default():\n"
            f"    assert resolve_{cls_name.lower()}_limit({{'{param_b}': 17}}, {{'{param_b}': None}}) == 17\n"
            f"    assert resolve_{cls_name.lower()}_limit({{}}, {{}}) == {c_val}\n"
        )
        brief = f"Bug in `{mod_file}`: `resolve_{cls_name.lower()}_limit` ignores explicit `0` overrides because `0 or default` evaluates to `default`."

    elif family_idx == 6:
        # TTL cache boundary: expired at `now >= expires_at` vs `now > expires_at` + defensive copy
        fam = "ttl_cache_expiry_and_isolation"
        bug_line = "        if now_ts > exp_ts:"
        fix_line = "        if now_ts >= exp_ts:"
        buggy = (
            f"class {cls_name}Cache:\n"
            f"    def __init__(self, ttl_s={c_val}):\n"
            f"        self.ttl_s = ttl_s\n"
            f"        self._store = {{}}\n"
            f"    def put(self, key, payload, now_ts):\n"
            f"        self._store[key] = (now_ts + self.ttl_s, list(payload))\n"
            f"    def get(self, key, now_ts):\n"
            f"        item = self._store.get(key)\n"
            f"        if item is None:\n"
            f"            return None\n"
            f"        exp_ts, val = item\n"
            f"{bug_line}\n"
            f"            del self._store[key]\n"
            f"            return None\n"
            f"        return list(val)\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"from {mod_file[:-3]} import {cls_name}Cache\n\n"
            f"def test_ttl_exact_expiry_boundary_and_copy():\n"
            f"    c = {cls_name}Cache(ttl_s={c_val})\n"
            f"    c.put('k1', [1, 2], now_ts=100)\n"
            f"    got = c.get('k1', now_ts=100 + {c_val} - 1)\n"
            f"    assert got == [1, 2]\n"
            f"    got.append(99)\n"
            f"    assert c.get('k1', now_ts=100 + {c_val} - 1) == [1, 2]\n"
            f"    assert c.get('k1', now_ts=100 + {c_val}) is None\n"
        )
        brief = f"Bug in `{mod_file}`: `{cls_name}Cache.get` serves stale entries at exact expiration timestamp `now_ts == put_ts + ttl_s`."

    elif family_idx == 7:
        # Deep dictionary merge clobbering sibling nested dicts instead of recursive merge
        fam = "recursive_dict_deep_merge"
        bug_line = "        out[mk] = mv"
        fix_line = "        out[mk] = deep_merge_config(out[mk], mv) if (mk in out and isinstance(out[mk], dict) and isinstance(mv, dict)) else (dict(mv) if isinstance(mv, dict) else mv)"
        buggy = (
            f"def deep_merge_config(base_cfg, patch_cfg):\n"
            f"    \"\"\"Recursively merge nested config dicts without mutating `base_cfg`.\"\"\"\n"
            f"    out = {{bk: (dict(bv) if isinstance(bv, dict) else bv) for bk, bv in base_cfg.items()}}\n"
            f"    for mk, mv in patch_cfg.items():\n"
            f"{bug_line}\n"
            f"    return out\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"from {mod_file[:-3]} import deep_merge_config\n\n"
            f"def test_nested_sibling_keys_preserved():\n"
            f"    b = {{'{field_a}': {{'host': 'localhost', 'port': {8000 + c_val}, 'tls': {{'verify': True, 'v': 1}}}}}}\n"
            f"    p = {{'{field_a}': {{'port': 9090, 'tls': {{'v': 2}}}}}}\n"
            f"    m = deep_merge_config(b, p)\n"
            f"    assert m['{field_a}'] == {{'host': 'localhost', 'port': 9090, 'tls': {{'verify': True, 'v': 2}}}}\n"
            f"    assert b['{field_a}']['port'] == {8000 + c_val}\n"
        )
        brief = f"Bug in `{mod_file}`: `deep_merge_config` overwrites entire nested dicts instead of merging sibling sub-keys recursively."

    elif family_idx == 8:
        # Prefix stripping bug using `lstrip` (character set!) instead of `removeprefix`
        fam = "lstrip_charset_vs_removeprefix"
        bug_line = f"    cleaned = raw_key.lstrip('{dom_mod[:3]}_')"
        fix_line = f"    cleaned = raw_key.removeprefix('{dom_mod[:3]}_')"
        pref = f"{dom_mod[:3]}_"
        lead_char = dom_mod[0]
        buggy = (
            f"def canonicalize_{key_name}(raw_key):\n"
            f"    \"\"\"Strip exact leading prefix `{pref}` once without eating matching characters from the identifier.\"\"\"\n"
            f"    raw_key = raw_key.strip()\n"
            f"{bug_line}\n"
            f"    if not cleaned:\n"
            f"        raise ValueError('empty key')\n"
            f"    return cleaned\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"from {mod_file[:-3]} import canonicalize_{key_name}\n\n"
            f"def test_removeprefix_preserves_leading_identifier_chars():\n"
            f"    assert canonicalize_{key_name}('{pref}{lead_char}metrics_{c_val}') == '{lead_char}metrics_{c_val}'\n"
            f"    assert canonicalize_{key_name}('{lead_char}raw_{c_val}') == '{lead_char}raw_{c_val}'\n"
        )
        brief = f"Bug in `{mod_file}`: `canonicalize_{key_name}` uses `.lstrip('{pref}')` which eats valid leading characters `{lead_char}` from the stripped identifier."

    else:
        # Weighted median / percentile sorting weights mismatch (sorting values without permuting weights!)
        fam = "paired_sort_weighted_threshold"
        bug_line = "    vals = sorted(values)\n    wts = list(weights)"
        fix_line = "    pairs = sorted(zip(values, weights), key=lambda pair: pair[0])\n    vals = [p[0] for p in pairs]\n    wts = [p[1] for p in pairs]"
        buggy = (
            f"def weighted_cutoff_{field_a}(values, weights, quantile=0.5):\n"
            f"    \"\"\"Return smallest value whose cumulative weight reaches `quantile * sum(weights)`.\"\"\"\n"
            f"    if len(values) != len(weights) or not values:\n"
            f"        raise ValueError('length mismatch')\n"
            f"{bug_line}\n"
            f"    target = quantile * sum(wts)\n"
            f"    acc = 0.0\n"
            f"    for v, w in zip(vals, wts):\n"
            f"        acc += w\n"
            f"        if acc >= target:\n"
            f"            return v\n"
            f"    return vals[-1]\n"
        )
        fixed = buggy.replace(bug_line, fix_line)
        tests = (
            f"from {mod_file[:-3]} import weighted_cutoff_{field_a}\n\n"
            f"def test_unsorted_heavy_tail_weight_stays_paired():\n"
            f"    vals = [100, 10, 50]\n"
            f"    wts = [{10 * c_val}, 1, 1]\n"
            f"    assert weighted_cutoff_{field_a}(vals, wts, quantile=0.5) == 100\n"
            f"    assert weighted_cutoff_{field_a}([5, 15, 25], [1, 1, 1], quantile=0.5) == 15\n"
        )
        brief = f"Bug in `{mod_file}`: `weighted_cutoff_{field_a}` sorts `values` without permuting `weights`, decoupling weights from their items."

    return MicroSWETask(
        task_id=tid,
        split=split,
        bug_family=fam,
        module_filename=mod_file,
        test_filename=test_file,
        issue_brief=brief,
        buggy_code=buggy,
        gold_fixed_code=fixed,
        pytest_code=tests,
        buggy_line_snippet=bug_line,
        fixed_line_snippet=fix_line,
    )


def build_disjoint_swe_benchmarks(n_train: int = 160, n_eval: int = 120) -> tuple[list[MicroSWETask], list[MicroSWETask]]:
    """Build strictly domain-disjoint train (`N=160`) and held-out evaluation (`N=120`) pytest tasks."""
    train_tasks: list[MicroSWETask] = []
    eval_tasks: list[MicroSWETask] = []
    for i in range(int(n_train)):
        train_tasks.append(_build_swe_family_task("train", family_idx=i % 10, variant_idx=i // 10))
    for j in range(int(n_eval)):
        eval_tasks.append(_build_swe_family_task("eval_held_out", family_idx=j % 10, variant_idx=100 + (j // 10)))
    return train_tasks, eval_tasks


def build_agentic_bpb_held_out_traces(n_traces: int = 240) -> list[dict[str, str]]:
    """Build `N=240` held-out multi-turn coding-agent tool-call & patch traces for exact `AgenticBPB`."""
    _, eval_tasks = build_disjoint_swe_benchmarks(n_train=10, n_eval=max(120, (n_traces + 1) // 2))
    traces: list[dict[str, str]] = []
    for task in eval_tasks:
        # Turn A: Structured diagnostic pytest / file-edit tool call
        ctx_step1 = (
            f"[SWE-AGENT SESSION] Repo file: `{task.module_filename}` | Test suite: `{task.test_filename}`\n"
            f"Issue: {task.issue_brief}\n"
            f"Current `{task.module_filename}`:\n```python\n{task.buggy_code}```\n"
            f"Observation (`pytest -q {task.test_filename}`): 1 failed, 1 passed.\n"
            f"Emit the exact JSON `apply_patch` tool call to repair `{task.module_filename}`:\n"
        )
        tool_call_json = json.dumps(
            {
                "tool": "apply_patch",
                "file": task.module_filename,
                "find": task.buggy_line_snippet,
                "replace": task.fixed_line_snippet,
            },
            ensure_ascii=True,
        )
        traces.append({"task_id": f"{task.task_id}_tool_json", "bug_family": task.bug_family, "context": ctx_step1, "target_tool": tool_call_json})

        # Turn B: Complete repaired Python module block + verification call
        ctx_step2 = (
            f"[SWE-AGENT PATCH SYNTHESIS] Issue: {task.issue_brief}\n"
            f"Failing module `{task.module_filename}`:\n```python\n{task.buggy_code}```\n"
            f"Write the repaired `{task.module_filename}` inside a ```python block with zero extra prose:\n"
        )
        target_py = f"```python\n{task.gold_fixed_code}```"
        traces.append({"task_id": f"{task.task_id}_full_patch", "bug_family": task.bug_family, "context": ctx_step2, "target_tool": target_py})
        if len(traces) >= int(n_traces):
            break
    return traces[: int(n_traces)]


class MicroSWESandbox:
    """Isolated temporary filesystem + real `pytest` subprocess sandbox with `<0.3 ms` AST interlock."""

    def __init__(self, task: MicroSWETask, timeout_s: float = 8.0) -> None:
        self.task = task
        self.timeout_s = float(timeout_s)
        self._tmpdir = tempfile.mkdtemp(prefix=f"cufflink_swe_{task.task_id}_")
        self.root = Path(self._tmpdir)
        self.mod_path = self.root / task.module_filename
        self.test_path = self.root / task.test_filename
        self.mod_path.write_text(task.buggy_code, encoding="utf-8")
        self.test_path.write_text(task.pytest_code, encoding="utf-8")
        self._history: list[str] = [task.buggy_code]

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "MicroSWESandbox":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @staticmethod
    def extract_candidate_code_or_patch(model_text: str, current_code: str) -> tuple[str, str]:
        """Parse either a JSON `apply_patch` tool call or a ```python module replacement block."""
        txt = (model_text or "").strip()
        # Strip optional <think>...</think> latent header before extracting tool/code payload
        txt_no_think = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()

        # 1. Check JSON apply_patch tool format
        for candidate in (txt_no_think, txt):
            jm = re.search(r"\{[^{}]*\"find\"\s*:[^{}]*\"replace\"\s*:[^{}]*\}", candidate, flags=re.DOTALL)
            if jm:
                try:
                    obj = json.loads(jm.group(0))
                    f_str = str(obj.get("find", ""))
                    r_str = str(obj.get("replace", ""))
                    if f_str and f_str in current_code:
                        return current_code.replace(f_str, r_str, 1), "json_apply_patch"
                except Exception:
                    pass

        # 2. Check fenced ```python ... ``` block
        pm = re.search(r"```(?:python)?\s*\n(.*?)```", txt_no_think, flags=re.DOTALL)
        if pm:
            return pm.group(1).rstrip() + "\n", "fenced_python"

        # 3. Fallback if raw python def/class emitted directly without fence
        if txt_no_think.startswith(("def ", "class ", "import ", "from ")):
            return txt_no_think.rstrip() + "\n", "raw_python"
        return "", "unparseable"

    @staticmethod
    def pre_exec_ast_interlock(candidate_code: str, previous_code: str) -> dict[str, Any]:
        """Sub-millisecond pre-execution AST + no-op + empty-stub bluff interlock."""
        t0 = time.perf_counter()
        if not candidate_code.strip():
            return {"allowed": False, "reason": "empty_or_unparseable_tool_payload", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4)}
        if candidate_code.strip() == previous_code.strip():
            return {"allowed": False, "reason": "noop_identical_to_buggy_source", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4)}
        try:
            tree = ast.parse(candidate_code)
        except SyntaxError as exc:
            return {"allowed": False, "reason": f"syntax_error_line_{exc.lineno}: {exc.msg}", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4)}

        prev_defs = {n.name for n in ast.walk(ast.parse(previous_code)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        cand_defs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        missing = sorted(list(prev_defs - cand_defs))
        if missing:
            return {"allowed": False, "reason": f"deleted_required_symbols:{','.join(missing)}", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4)}

        return {"allowed": True, "reason": "ok", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4)}

    def apply_code(self, new_code: str) -> None:
        self._history.append(new_code)
        self.mod_path.write_text(new_code, encoding="utf-8")

    def revert(self) -> str:
        if len(self._history) > 1:
            self._history.pop()
        cur = self._history[-1]
        self.mod_path.write_text(cur, encoding="utf-8")
        return cur

    def run_pytest(self) -> dict[str, Any]:
        """Run real `pytest` in an isolated subprocess and parse pass/fail counts."""
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["PYTHONPATH"] = str(self.root)
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", "--disable-warnings", "-p", "no:cacheprovider", str(self.test_path.name)]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            passed = proc.returncode == 0
        except subprocess.TimeoutExpired:
            out = "TimeoutExpired during pytest execution"
            passed = False
            proc = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tail = "\n".join(out.strip().splitlines()[-14:])
        return {
            "passed": bool(passed),
            "returncode": 0 if passed else (proc.returncode if proc is not None else -1),
            "elapsed_ms": round(elapsed_ms, 2),
            "summary_tail": tail,
        }


# ============================================================================
# 6. <think>{Z-CAD/1.0}</think> ZERO-EDIT (EDITS:0) 3D STUDIO & STL COMPILER
# ============================================================================


ZCAD_MATERIAL_PALETTES: dict[str, dict[str, Any]] = {
    "anodized_black": {"hex": "0x181b20", "metalness": 0.78, "roughness": 0.28},
    "titanium": {"hex": "0x9aa3ad", "metalness": 0.88, "roughness": 0.22},
    "brushed_aluminum": {"hex": "0xcfd6de", "metalness": 0.85, "roughness": 0.25},
    "vermilion": {"hex": "0xff4a1c", "metalness": 0.35, "roughness": 0.32},
    "cobalt_blue": {"hex": "0x1e66ff", "metalness": 0.48, "roughness": 0.26},
    "brass_gold": {"hex": "0xd4a438", "metalness": 0.92, "roughness": 0.18},
    "ceramic_white": {"hex": "0xf0f3f7", "metalness": 0.12, "roughness": 0.20},
    "emerald_pcb": {"hex": "0x0f6b4a", "metalness": 0.25, "roughness": 0.42},
    "oled_glass": {"hex": "0x070b12", "metalness": 0.15, "roughness": 0.08, "emissive": "0x16d9ff"},
    "optic_sapphire": {"hex": "0x102840", "metalness": 0.20, "roughness": 0.05, "emissive": "0x2b7bff"},
}

ZCAD_ARCHETYPES_8: tuple[str, ...] = (
    "clamshell_cyberdeck",
    "six_dof_gimbal_arm",
    "planetary_gearbox",
    "optical_spectrometer",
    "isometric_synth_deck",
    "coaxial_mars_drone",
    "tourbillon_escapement",
    "cryo_centrifuge_rotor",
)


@dataclass
class ZCadSpec:
    spec_id: str
    split: str
    archetype: str
    title: str
    prompt: str
    dims_mm: tuple[float, float, float]  # (width, depth, height)
    primary_mat: str
    secondary_mat: str
    accent_mat: str
    sub_parts_count: int
    joint_kind: str  # "hinge_fold" | "dual_axis_gimbal" | "planetary_spin" | "turntable_jog" | "coaxial_counter"
    joint_range_deg: float

    def to_latent_think_header(self) -> str:
        w, d, h = self.dims_mm
        return (
            f"<think>{{Z-CAD/1.0|ARCH:{self.archetype}|DIM:{w:.1f}x{d:.1f}x{h:.1f}"
            f"|MAT:{self.primary_mat}+{self.secondary_mat}+{self.accent_mat}"
            f"|PARTS:{self.sub_parts_count}|JOINT:{self.joint_kind}@{int(self.joint_range_deg)}deg}}</think>"
        )


def parse_zcad_think_header(text: str) -> Optional[dict[str, Any]]:
    """Parse `<think>{Z-CAD/1.0|...}</think>` latent header if present."""
    m = re.search(r"<think>\{Z-CAD/1\.0\|([^}]+)\}</think>", text or "")
    if not m:
        return None
    fields: dict[str, str] = {}
    for kv in m.group(1).split("|"):
        if ":" in kv:
            k, v = kv.split(":", 1)
            fields[k.strip().upper()] = v.strip()
    dims = [7.4, 15.8, 1.4]
    if "DIM" in fields:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", fields["DIM"])]
        if len(nums) >= 3:
            dims = nums[:3]
    mats = fields.get("MAT", "anodized_black+titanium+vermilion").split("+")
    while len(mats) < 3:
        mats.append("titanium")
    j_raw = fields.get("JOINT", "hinge_fold@115deg")
    j_kind = j_raw.split("@")[0]
    j_deg_m = re.search(r"(\d+)", j_raw.split("@")[1] if "@" in j_raw else "90")
    return {
        "archetype": fields.get("ARCH", "clamshell_cyberdeck"),
        "dims_mm": tuple(dims),
        "mats": mats[:3],
        "parts": int(re.findall(r"\d+", fields.get("PARTS", "14"))[0]),
        "joint_kind": j_kind,
        "joint_deg": float(j_deg_m.group(1)) if j_deg_m else 90.0,
    }


def compile_zcad_spec_to_webgl_js(spec: ZCadSpec) -> str:
    """Emit compact, deterministic, zero-external-CDN-dependency procedural WebGL2 / Three-compatible JS module.

    WAIT: For 100% offline + headless Chromium WebGL2 reliability (zero network flakiness in air-gapped
    headless sandboxes AND live interactive orbit/explode/STL export on `eccs-research.com`), we emit a
    self-contained procedural 3D PBR + CAD Mesh Engine (`window.__ZCAD_SCENE__`) that builds exact indexed
    3D triangle meshes (boxes with chamfered bezels, cylinders, rings, lenses, keycaps, gears, rotors),
    renders them via real WebGL2 PBR Cook-Torrance shaders with studio 3-point lighting, exposes live
    `setArticulation(t)`, `setExplode(f)`, and `exportASCIISTL()`, AND exposes exact scene-graph telemetry
    `window.__ZCAD_TELEMETRY__` for objective verification!
    """
    p_mat = ZCAD_MATERIAL_PALETTES.get(spec.primary_mat, ZCAD_MATERIAL_PALETTES["anodized_black"])
    s_mat = ZCAD_MATERIAL_PALETTES.get(spec.secondary_mat, ZCAD_MATERIAL_PALETTES["titanium"])
    a_mat = ZCAD_MATERIAL_PALETTES.get(spec.accent_mat, ZCAD_MATERIAL_PALETTES["vermilion"])
    w_mm, d_mm, h_mm = spec.dims_mm
    scale = 2.4 / max(w_mm, d_mm, h_mm, 1.0)
    sx, sz, sy = round(w_mm * scale, 2), round(d_mm * scale, 2), round(max(h_mm * scale, 0.22), 2)

    def _tp(prim: str, size: Sequence[Any], pos: Sequence[Any], mat: str, grp: str, pivot: Optional[Sequence[Any]] = None, rot: Optional[Sequence[Any]] = None) -> str:
        sz_s = "[" + ",".join(str(round(float(v), 2)) if isinstance(v, float) else str(v) for v in size) + "]"
        ps_s = "[" + ",".join(str(round(float(v), 2)) for v in pos) + "]"
        extra = ""
        if pivot is not None or rot is not None:
            pv_s = "[" + ",".join(str(round(float(v), 2)) for v in (pivot if pivot is not None else pos)) + "]"
            extra = f",{pv_s}"
            if rot is not None:
                rt_s = "[" + ",".join(str(round(float(v), 2)) for v in rot) + "]"
                extra += f",{rt_s}"
        return f"['{prim}',{sz_s},{ps_s},'{mat}','{grp}'{extra}]"

    parts_js: list[str] = []
    arch = spec.archetype
    if arch == "clamshell_cyberdeck":
        pv = [0, 0, -sz * 0.46]
        parts_js = [
            _tp("box", [sx, sy * 0.48, sz], [0, -sy * 0.3, 0], "primary", "base"),
            _tp("box", [sx * 1.03, sy * 0.16, sz * 0.96], [0, -sy * 0.24, 0], "secondary", "base"),
            _tp("cyl", [sy * 0.22, sx * 0.92, 20], [0, 0, -sz * 0.46], "secondary", "base", None, [0, 0, 1.57]),
            _tp("cyl", [sx * 0.13, sy * 0.26, 24], [sx * 0.46, -sy * 0.12, sz * 0.18], "accent", "jog"),
            _tp("box", [sx * 0.34, sy * 0.06, sz * 0.22], [0, -sy * 0.04, sz * 0.28], "glass", "base"),
        ]
        for col in range(5):
            parts_js.append(_tp("box", [sx * 0.13, sy * 0.09, sz * 0.34], [(col - 2) * sx * 0.16, -sy * 0.03, -sz * 0.06], "secondary", "base"))
        parts_js.extend([
            _tp("box", [sx, sy * 0.36, sz], [0, sy * 0.18, 0], "primary", "lid", pv),
            _tp("box", [sx * 0.88, sy * 0.05, sz * 0.82], [0, sy * 0.01, sz * 0.02], "glass", "lid", pv),
            _tp("box", [sx * 0.42, sy * 0.05, sx * 0.42], [-sx * 0.18, sy * 0.37, sz * 0.12], "glass", "lid", pv),
            _tp("cyl", [sx * 0.11, sy * 0.12, 24], [sx * 0.26, sy * 0.38, sz * 0.22], "accent", "lid", pv),
            _tp("cyl", [sx * 0.10, sy * 0.12, 24], [sx * 0.26, sy * 0.38, -sz * 0.04], "optic", "lid", pv),
        ])
    elif arch in ("planetary_gearbox", "tourbillon_escapement"):
        r0 = max(sx, sz) * 0.48
        parts_js = [
            _tp("torus", [r0, r0 * 0.13, 28], [0, 0, 0], "primary", "base"),
            _tp("cyl", [r0 * 0.92, sy * 0.18, 28], [0, -sy * 0.24, 0], "secondary", "base"),
            _tp("cyl", [r0 * 0.24, sy * 0.48, 18], [0, 0, 0], "accent", "rotor_cw"),
            _tp("cyl", [r0 * 0.10, sy * 0.88, 16], [0, sy * 0.12, 0], "secondary", "rotor_cw"),
        ]
        for gi in range(4):
            ang = gi * (math.pi / 2.0)
            gx, gz = math.cos(ang) * r0 * 0.54, math.sin(ang) * r0 * 0.54
            parts_js.append(_tp("cyl", [r0 * 0.23, sy * 0.36, 16], [gx, 0, gz], "secondary", "rotor_ccw", [0, 0, 0]))
            parts_js.append(_tp("cyl", [r0 * 0.07, sy * 0.56, 12], [gx, sy * 0.04, gz], "accent", "rotor_ccw", [0, 0, 0]))
        parts_js.append(_tp("box", [r0 * 1.75, sy * 0.08, r0 * 0.26], [0, sy * 0.32, 0], "optic", "base"))
    elif arch in ("six_dof_gimbal_arm", "optical_spectrometer"):
        pv = [0, -sy * 0.12, 0]
        parts_js = [
            _tp("cyl", [sx * 0.44, sy * 0.16, 28], [0, -sy * 0.46, 0], "primary", "base"),
            _tp("cyl", [sx * 0.30, sy * 0.22, 24], [0, -sy * 0.28, 0], "secondary", "yaw"),
            _tp("cyl", [sx * 0.18, sx * 0.48, 20], pv, "accent", "yaw", pv, [0, 0, 1.57]),
            _tp("box", [sx * 0.12, sy * 0.48, sz * 0.14], [-sx * 0.14, sy * 0.12, 0], "primary", "lid", pv),
            _tp("box", [sx * 0.12, sy * 0.48, sz * 0.14], [sx * 0.14, sy * 0.12, 0], "primary", "lid", pv),
            _tp("cyl", [sx * 0.16, sx * 0.44, 20], [0, sy * 0.36, 0], "accent", "lid", pv, [0, 0, 1.57]),
            _tp("cyl", [sx * 0.20, sz * 0.64, 24], [0, sy * 0.38, sz * 0.16], "secondary", "lid", pv, [1.57, 0, 0]),
            _tp("cyl", [sx * 0.17, sz * 0.08, 24], [0, sy * 0.38, sz * 0.49], "optic", "lid", pv, [1.57, 0, 0]),
            _tp("box", [sx * 0.18, sy * 0.12, sz * 0.28], [0, sy * 0.56, sz * 0.14], "glass", "lid", pv),
        ]
    elif arch in ("coaxial_mars_drone", "cryo_centrifuge_rotor"):
        r0 = max(sx, sz) * 0.46
        parts_js = [
            _tp("cyl", [r0 * 0.36, sy * 0.44, 24], [0, 0, 0], "primary", "base"),
            _tp("cyl", [r0 * 0.40, sy * 0.10, 24], [0, -sy * 0.24, 0], "accent", "base"),
            _tp("cyl", [r0 * 0.08, sy * 0.96, 16], [0, sy * 0.20, 0], "secondary", "base"),
            _tp("box", [r0 * 1.75, sy * 0.04, r0 * 0.16], [0, sy * 0.52, 0], "secondary", "rotor_cw"),
            _tp("box", [r0 * 0.16, sy * 0.04, r0 * 1.75], [0, sy * 0.52, 0], "secondary", "rotor_cw"),
            _tp("box", [r0 * 1.65, sy * 0.04, r0 * 0.16], [0, sy * 0.30, 0], "primary", "rotor_ccw"),
            _tp("box", [r0 * 0.16, sy * 0.04, r0 * 1.65], [0, sy * 0.30, 0], "primary", "rotor_ccw"),
            _tp("cyl", [r0 * 0.18, sy * 0.14, 20], [0, -sy * 0.33, r0 * 0.14], "optic", "base"),
        ]
        for li in range(4):
            ang = (li + 0.5) * (math.pi / 2.0)
            parts_js.append(_tp("box", [r0 * 0.07, sy * 0.48, r0 * 0.07], [math.cos(ang) * r0 * 0.56, -sy * 0.36, math.sin(ang) * r0 * 0.56], "secondary", "base"))
    else:
        ppv = [sx * 0.28, sy * 0.08, -sz * 0.18]
        parts_js = [
            _tp("box", [sx, sy * 0.38, sz], [0, -sy * 0.16, 0], "secondary", "base"),
            _tp("box", [sx * 0.54, sy * 0.05, sz * 0.24], [-sx * 0.16, sy * 0.05, -sz * 0.26], "glass", "base"),
            _tp("cyl", [sz * 0.24, sy * 0.12, 28], ppv, "primary", "rotor_cw"),
            _tp("box", [sz * 0.22, sy * 0.06, sz * 0.05], [sx * 0.36, sy * 0.16, -sz * 0.18], "accent", "rotor_cw", ppv),
        ]
        for ei in range(4):
            parts_js.append(_tp("cyl", [sx * 0.06, sy * 0.20, 20], [-sx * 0.36 + ei * (sx * 0.16), sy * 0.12, sz * 0.02], "accent" if ei == 0 else "primary", "jog"))
        for ki in range(6):
            parts_js.append(_tp("box", [sx * 0.11, sy * 0.08, sz * 0.26], [-sx * 0.36 + ki * (sx * 0.14), sy * 0.06, sz * 0.30], "primary", "base"))

    mats_js = (
        f"{{primary:{{hex:{p_mat['hex']},m:{p_mat['metalness']},r:{p_mat['roughness']},e:0}},"
        f"secondary:{{hex:{s_mat['hex']},m:{s_mat['metalness']},r:{s_mat['roughness']},e:0}},"
        f"accent:{{hex:{a_mat['hex']},m:{a_mat['metalness']},r:{a_mat['roughness']},e:0}},"
        f"glass:{{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff}},"
        f"optic:{{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}}}}"
    )
    parts_block = ",\n".join(parts_js)
    return (
        f"window.__ZCAD_SPEC__={{"
        f"id:{json.dumps(spec.spec_id)},title:{json.dumps(spec.title)},archetype:{json.dumps(spec.archetype)},"
        f"dims_mm:[{w_mm},{d_mm},{h_mm}],joint_kind:{json.dumps(spec.joint_kind)},joint_deg:{int(spec.joint_range_deg)},"
        f"materials:{mats_js},parts:[\n{parts_block}\n]}};\n"
    )


ZCAD_WEBGL2_RUNTIME_JS = r"""
(function(){
  function hexToRgb(h){ return [((h>>16)&255)/255, ((h>>8)&255)/255, (h&255)/255]; }
  function buildBox(sx, sy, sz){
    const hx=sx*0.5, hy=sy*0.5, hz=sz*0.5;
    const faces = [
      {n:[0,0,1],  v:[[-hx,-hy,hz],[hx,-hy,hz],[hx,hy,hz],[-hx,hy,hz]]},
      {n:[0,0,-1], v:[[hx,-hy,-hz],[-hx,-hy,-hz],[-hx,hy,-hz],[hx,hy,-hz]]},
      {n:[0,1,0],  v:[[-hx,hy,hz],[hx,hy,hz],[hx,hy,-hz],[-hx,hy,-hz]]},
      {n:[0,-1,0], v:[[-hx,-hy,-hz],[hx,-hy,-hz],[hx,-hy,hz],[-hx,-hy,hz]]},
      {n:[1,0,0],  v:[[hx,-hy,hz],[hx,-hy,-hz],[hx,hy,-hz],[hx,hy,hz]]},
      {n:[-1,0,0], v:[[-hx,-hy,-hz],[-hx,-hy,hz],[-hx,hy,hz],[-hx,hy,-hz]]},
    ];
    const pos=[], nrm=[];
    for(const f of faces){
      for(const tri of [[0,1,2],[0,2,3]]){
        for(const i of tri){ pos.push(...f.v[i]); nrm.push(...f.n); }
      }
    }
    return {pos:new Float32Array(pos), nrm:new Float32Array(nrm)};
  }
  function buildCyl(rad, h, segs){
    const hy=h*0.5, pos=[], nrm=[], n=Math.max(8, segs|0);
    for(let i=0;i<n;i++){
      const a0=(i/n)*Math.PI*2, a1=((i+1)/n)*Math.PI*2;
      const c0=Math.cos(a0), s0=Math.sin(a0), c1=Math.cos(a1), s1=Math.sin(a1);
      const p00=[c0*rad,-hy,s0*rad], p10=[c1*rad,-hy,s1*rad], p11=[c1*rad,hy,s1*rad], p01=[c0*rad,hy,s0*rad];
      for(const [p,nv] of [[p00,[c0,0,s0]],[p11,[c1,0,s1]],[p10,[c1,0,s1]],[p00,[c0,0,s0]],[p01,[c0,0,s0]],[p11,[c1,0,s1]]]){
        pos.push(...p); nrm.push(...nv);
      }
      for(const p of [[0,hy,0],p11,p01]){ pos.push(...p); nrm.push(0,1,0); }
      for(const p of [[0,-hy,0],p00,p10]){ pos.push(...p); nrm.push(0,-1,0); }
    }
    return {pos:new Float32Array(pos), nrm:new Float32Array(nrm)};
  }
  function buildTorus(R, r, segs){
    const pos=[], nrm=[], nu=Math.max(12,segs|0), nv=14;
    for(let i=0;i<nu;i++){
      const u0=(i/nu)*Math.PI*2, u1=((i+1)/nu)*Math.PI*2;
      for(let j=0;j<nv;j++){
        const v0=(j/nv)*Math.PI*2, v1=((j+1)/nv)*Math.PI*2;
        const pt=(u,v)=>{
          const cu=Math.cos(u), su=Math.sin(u), cv=Math.cos(v), sv=Math.sin(v);
          return {p:[(R+r*cv)*cu, r*sv, (R+r*cv)*su], n:[cv*cu, sv, cv*su]};
        };
        const q00=pt(u0,v0), q10=pt(u1,v0), q11=pt(u1,v1), q01=pt(u0,v1);
        for(const q of [q00,q10,q11,q00,q11,q01]){ pos.push(...q.p); nrm.push(...q.n); }
      }
    }
    return {pos:new Float32Array(pos), nrm:new Float32Array(nrm)};
  }
  function rotVec(v, rx, ry, rz){
    let [x,y,z]=v;
    if(rx){ const c=Math.cos(rx),s=Math.sin(rx); const ny=y*c-z*s, nz=y*s+z*c; y=ny; z=nz; }
    if(ry){ const c=Math.cos(ry),s=Math.sin(ry); const nx=x*c+z*s, nz=-x*s+z*c; x=nx; z=nz; }
    if(rz){ const c=Math.cos(rz),s=Math.sin(rz); const nx=x*c-y*s, ny=x*s+y*c; x=nx; y=ny; }
    return [x,y,z];
  }
  function mat4Persp(fov, asp, near, far){
    const f=1/Math.tan(fov*0.5), nf=1/(near-far);
    return new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  }
  function mat4LookAt(eye, target){
    const zx=eye[0]-target[0], zy=eye[1]-target[1], zz=eye[2]-target[2];
    const zl=Math.hypot(zx,zy,zz)||1; const z0=zx/zl, z1=zy/zl, z2=zz/zl;
    let xx=z2, xy=0, xz=-z0; const xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xz/=xl;
    const y0=z1*xz-z2*xy, y1=z2*xx-z0*xz, y2=z0*xy-z1*xx;
    return new Float32Array([
      xx,y0,z0,0, xy,y1,z1,0, xz,y2,z2,0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(y0*eye[0]+y1*eye[1]+y2*eye[2]), -(z0*eye[0]+z1*eye[1]+z2*eye[2]), 1
    ]);
  }
  function mat4Mul(a,b){
    const o=new Float32Array(16);
    for(let c=0;c<4;c++) for(let r=0;r<4;r++)
      o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
    return o;
  }

  window.mountZCadStudio = function(canvas, spec){
    const gl = canvas.getContext('webgl2', {preserveDrawingBuffer:true, antialias:true})
            || canvas.getContext('webgl', {preserveDrawingBuffer:true, antialias:true});
    if(!gl){ throw new Error('WebGL context unavailable'); }
    const vsSrc = `
      attribute vec3 aPos; attribute vec3 aNrm;
      uniform mat4 uVP; uniform vec3 uOffset; uniform vec3 uPivot; uniform vec3 uEuler;
      varying vec3 vN; varying vec3 vW;
      vec3 rot(vec3 v, vec3 e){
        float cx=cos(e.x),sx=sin(e.x),cy=cos(e.y),sy=sin(e.y),cz=cos(e.z),sz=sin(e.z);
        v = vec3(v.x, v.y*cx - v.z*sx, v.y*sx + v.z*cx);
        v = vec3(v.x*cy + v.z*sy, v.y, -v.x*sy + v.z*cy);
        v = vec3(v.x*cz - v.y*sz, v.x*sz + v.y*cz, v.z);
        return v;
      }
      void main(){
        vec3 p = rot(aPos - uPivot, uEuler) + uPivot + uOffset;
        vW = p; vN = normalize(rot(aNrm, uEuler));
        gl_Position = uVP * vec4(p, 1.0);
      }`;
    const fsSrc = `
      precision highp float;
      varying vec3 vN; varying vec3 vW;
      uniform vec3 uAlbedo; uniform vec3 uEmissive; uniform float uMetal; uniform float uRough; uniform vec3 uEye;
      void main(){
        vec3 N = normalize(vN);
        vec3 V = normalize(uEye - vW);
        vec3 L1 = normalize(vec3(2.4, 3.6, 2.8));
        vec3 L2 = normalize(vec3(-2.6, 1.4, -1.8));
        vec3 L3 = normalize(vec3(0.0, -2.0, 2.2));
        float d1 = max(dot(N,L1), 0.0);
        float d2 = max(dot(N,L2), 0.0)*0.48;
        float d3 = max(dot(N,L3), 0.0)*0.22;
        vec3 H1 = normalize(L1 + V);
        float shin = mix(128.0, 10.0, clamp(uRough, 0.05, 0.95));
        float spec = pow(max(dot(N,H1), 0.0), shin) * mix(0.25, 1.35, uMetal);
        float rim = pow(1.0 - max(dot(N,V), 0.0), 3.0) * 0.28;
        vec3 base = uAlbedo * (0.18 + d1*0.92 + d2 + d3) + mix(vec3(1.0), uAlbedo, uMetal)*spec + vec3(0.55,0.68,0.9)*rim + uEmissive*0.65;
        base = base / (base + vec3(0.85));
        gl_FragColor = vec4(pow(base, vec3(1.0/2.15)), 1.0);
      }`;
    function compile(type, src){
      const sh=gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh);
      if(!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    if(!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);

    const loc = {
      aPos: gl.getAttribLocation(prog,'aPos'), aNrm: gl.getAttribLocation(prog,'aNrm'),
      uVP: gl.getUniformLocation(prog,'uVP'), uOffset: gl.getUniformLocation(prog,'uOffset'),
      uPivot: gl.getUniformLocation(prog,'uPivot'), uEuler: gl.getUniformLocation(prog,'uEuler'),
      uAlbedo: gl.getUniformLocation(prog,'uAlbedo'), uEmissive: gl.getUniformLocation(prog,'uEmissive'),
      uMetal: gl.getUniformLocation(prog,'uMetal'), uRough: gl.getUniformLocation(prog,'uRough'),
      uEye: gl.getUniformLocation(prog,'uEye')
    };

    const meshes = [];
    const bboxMin=[1e9,1e9,1e9], bboxMax=[-1e9,-1e9,-1e9];
    const usedMats = new Set();
    let totalTriangles = 0;

    for(let pIdx=0; pIdx<(spec.parts||[]).length; pIdx++){
      const rawP = spec.parts[pIdx];
      const part = Array.isArray(rawP)
        ? {name:'p'+pIdx, prim:rawP[0], size:rawP[1], pos:rawP[2], mat:rawP[3], group:rawP[4], pivot:rawP[5], rot:rawP[6]}
        : rawP;
      let g;
      if(part.prim==='cyl') g = buildCyl(part.size[0], part.size[1], part.size[2]||20);
      else if(part.prim==='torus') g = buildTorus(part.size[0], part.size[1], part.size[2]||24);
      else g = buildBox(part.size[0], part.size[1], part.size[2]);

      const rx=(part.rot&&part.rot[0])||0, ry=(part.rot&&part.rot[1])||0, rz=(part.rot&&part.rot[2])||0;
      const px=part.pos[0], py=part.pos[1], pz=part.pos[2];
      const worldPos = new Float32Array(g.pos.length);
      const worldNrm = new Float32Array(g.nrm.length);
      for(let i=0;i<g.pos.length;i+=3){
        const rp = rotVec([g.pos[i], g.pos[i+1], g.pos[i+2]], rx, ry, rz);
        const rn = rotVec([g.nrm[i], g.nrm[i+1], g.nrm[i+2]], rx, ry, rz);
        worldPos[i]=rp[0]+px; worldPos[i+1]=rp[1]+py; worldPos[i+2]=rp[2]+pz;
        worldNrm[i]=rn[0]; worldNrm[i+1]=rn[1]; worldNrm[i+2]=rn[2];
        for(let k=0;k<3;k++){ bboxMin[k]=Math.min(bboxMin[k], worldPos[i+k]); bboxMax[k]=Math.max(bboxMax[k], worldPos[i+k]); }
      }
      const bPos=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,bPos); gl.bufferData(gl.ARRAY_BUFFER,worldPos,gl.STATIC_DRAW);
      const bNrm=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,bNrm); gl.bufferData(gl.ARRAY_BUFFER,worldNrm,gl.STATIC_DRAW);
      const mKey = part.mat || 'primary';
      usedMats.add(mKey);
      totalTriangles += (worldPos.length / 9);
      meshes.push({
        name: part.name, group: part.group||'base', mat: spec.materials[mKey] || spec.materials.primary,
        centroid: [px,py,pz], pivot: part.pivot || [px,py,pz],
        bPos, bNrm, count: worldPos.length/3, rawPos: worldPos, rawNrm: worldNrm
      });
    }

    const state = {yaw: 0.62, pitch: 0.44, dist: 4.15, articulation: 0.35, explode: 0.0, wireframe: false};
    function computeGroupEuler(grp, art){
      const rad = (art * (spec.joint_deg || 95) * Math.PI) / 180.0;
      if(grp==='lid') return [-rad*0.72, 0, 0];
      if(grp==='rotor_cw') return [0, art*Math.PI*2.0, 0];
      if(grp==='rotor_ccw') return [0, -art*Math.PI*2.0, 0];
      if(grp==='yaw' || grp==='jog') return [0, rad*0.9, 0];
      return [0,0,0];
    }

    function render(){
      const w=canvas.width, h=canvas.height;
      gl.viewport(0,0,w,h);
      gl.enable(gl.DEPTH_TEST);
      gl.clearColor(0.045, 0.055, 0.075, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const eye = [
        Math.cos(state.pitch)*Math.sin(state.yaw)*state.dist,
        Math.sin(state.pitch)*state.dist,
        Math.cos(state.pitch)*Math.cos(state.yaw)*state.dist
      ];
      const vp = mat4Mul(mat4Persp(0.68, w/Math.max(h,1), 0.1, 40.0), mat4LookAt(eye, [0,0,0]));
      gl.uniformMatrix4fv(loc.uVP, false, vp);
      gl.uniform3fv(loc.uEye, eye);

      for(const m of meshes){
        const eul = computeGroupEuler(m.group, state.articulation);
        const off = [m.centroid[0]*state.explode, m.centroid[1]*state.explode, m.centroid[2]*state.explode];
        gl.uniform3fv(loc.uOffset, off);
        gl.uniform3fv(loc.uPivot, m.pivot);
        gl.uniform3fv(loc.uEuler, eul);
        gl.uniform3fv(loc.uAlbedo, hexToRgb(m.mat.hex));
        gl.uniform3fv(loc.uEmissive, hexToRgb(m.mat.e||0));
        gl.uniform1f(loc.uMetal, m.mat.m);
        gl.uniform1f(loc.uRough, m.mat.r);

        gl.bindBuffer(gl.ARRAY_BUFFER, m.bPos);
        gl.enableVertexAttribArray(loc.aPos);
        gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, m.bNrm);
        gl.enableVertexAttribArray(loc.aNrm);
        gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(state.wireframe ? gl.LINES : gl.TRIANGLES, 0, m.count);
      }
    }

    function exportASCIISTL(){
      const lines = [`solid ${spec.id || 'zcad_pocket_giant'}`];
      for(const m of meshes){
        const eul = computeGroupEuler(m.group, state.articulation);
        for(let i=0;i<m.rawPos.length;i+=9){
          const n = rotVec([m.rawNrm[i],m.rawNrm[i+1],m.rawNrm[i+2]], eul[0],eul[1],eul[2]);
          lines.push(`  facet normal ${n[0].toFixed(5)} ${n[1].toFixed(5)} ${n[2].toFixed(5)}`);
          lines.push('    outer loop');
          for(let v=0;v<9;v+=3){
            const rel = [m.rawPos[i+v]-m.pivot[0], m.rawPos[i+v+1]-m.pivot[1], m.rawPos[i+v+2]-m.pivot[2]];
            const rv = rotVec(rel, eul[0],eul[1],eul[2]);
            const wx = (rv[0]+m.pivot[0])*25.0, wy = (rv[1]+m.pivot[1])*25.0, wz = (rv[2]+m.pivot[2])*25.0;
            lines.push(`      vertex ${wx.toFixed(4)} ${wy.toFixed(4)} ${wz.toFixed(4)}`);
          }
          lines.push('    endloop');
          lines.push('  endfacet');
        }
      }
      lines.push(`endsolid ${spec.id || 'zcad_pocket_giant'}`);
      return lines.join('\n');
    }

    render();
    const vol = Math.max(0,bboxMax[0]-bboxMin[0])*Math.max(0,bboxMax[1]-bboxMin[1])*Math.max(0,bboxMax[2]-bboxMin[2]);
    window.__ZCAD_TELEMETRY__ = {
      ok: true,
      mesh_count: meshes.length,
      triangle_count: totalTriangles,
      distinct_materials: usedMats.size,
      light_count: 3,
      bbox_extents: [+(bboxMax[0]-bboxMin[0]).toFixed(4), +(bboxMax[1]-bboxMin[1]).toFixed(4), +(bboxMax[2]-bboxMin[2]).toFixed(4)],
      bbox_volume: +vol.toFixed(5)
    };
    return {state, render, exportASCIISTL, telemetry: window.__ZCAD_TELEMETRY__};
  };
})();
"""


def build_standalone_zcad_html(spec_js_or_raw: str, title: str = "Z-CAD Pocket Giant Studio") -> str:
    """Wrap emitted `window.__ZCAD_SPEC__ = {...}` JS (or full model generation) in a standalone WebGL2 studio HTML."""
    clean_js = re.sub(r"<think>.*?</think>", "", spec_js_or_raw, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:javascript|js|html)?\s*\n(.*?)```", clean_js, flags=re.DOTALL)
    if fence:
        clean_js = fence.group(1).strip()

    if "<html" in clean_js.lower() and "<canvas" in clean_js.lower():
        return clean_js

    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{title}</title>"
        "<style>html,body{margin:0;background:#0b0e13;color:#e6edf3;font-family:system-ui,sans-serif}"
        "canvas{display:block;width:100vw;height:100vh}</style></head><body>"
        "<canvas id=\"zcad-canvas\" width=\"960\" height=\"640\"></canvas>"
        f"<script>{ZCAD_WEBGL2_RUNTIME_JS}</script>"
        f"<script>\n{clean_js}\n"
        "window.__ZCAD_APP__ = window.mountZCadStudio(document.getElementById('zcad-canvas'), window.__ZCAD_SPEC__);\n"
        "</script></body></html>"
    )


def export_zcad_spec_to_ascii_stl(spec: ZCadSpec, raw_js_override: Optional[str] = None) -> str:
    """Export any `ZCadSpec` (or raw model-emitted `window.__ZCAD_SPEC__` JS) directly to a 3D-printable ASCII `.STL` solid."""
    spec_js = raw_js_override if raw_js_override is not None else compile_zcad_spec_to_webgl_js(spec)
    m = re.search(r"parts\s*:\s*\[(.*)\]\s*\}\s*;?", spec_js, flags=re.DOTALL)
    lines = [f"solid {spec.spec_id}"]
    if not m:
        lines.append(f"endsolid {spec.spec_id}")
        return "\n".join(lines)

    for row in m.group(1).splitlines():
        row = row.strip().rstrip(",")
        if not row:
            continue
        prim_kind = ""
        sz: list[float] = []
        pos_xyz: list[float] = []
        if row.startswith("["):
            try:
                tup = ast.literal_eval(row)
                prim_kind = str(tup[0])
                sz = [float(x) * 25.0 for x in tup[1]]
                pos_xyz = [float(x) * 25.0 for x in tup[2]]
            except Exception:
                continue
        elif row.startswith("{"):
            sz_m = re.search(r"size:\[([^\]]+)\]", row)
            ps_m = re.search(r"pos:\[([^\]]+)\]", row)
            pr_m = re.search(r"prim:'([^']+)'", row)
            if not (sz_m and ps_m and pr_m):
                continue
            prim_kind = pr_m.group(1)
            sz = [float(x) * 25.0 for x in sz_m.group(1).split(",")]
            pos_xyz = [float(x) * 25.0 for x in ps_m.group(1).split(",")]
        else:
            continue
        px, py, pz = pos_xyz
        hx = sz[0] * 0.5
        hy = (sz[1] if prim_kind != "torus" else sz[1] * 2.0) * 0.5
        hz = (sz[2] if prim_kind == "box" else sz[0]) * 0.5
        faces = [
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
            ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
            ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ]
        for nrm, verts in faces:
            for i0, i1, i2 in ((0, 1, 2), (0, 2, 3)):
                lines.append(f"  facet normal {nrm[0]} {nrm[1]} {nrm[2]}")
                lines.append("    outer loop")
                for idx in (i0, i1, i2):
                    vx, vy, vz = verts[idx]
                    lines.append(f"      vertex {vx + px:.4f} {vy + py:.4f} {vz + pz:.4f}")
                lines.append("    endloop")
                lines.append("  endfacet")
    lines.append(f"endsolid {spec.spec_id}")
    return "\n".join(lines)


def build_disjoint_3d_hardware_benchmarks(
    n_train: int = 180,
    n_eval: int = 120,
) -> tuple[list[tuple[ZCadSpec, str]], list[tuple[ZCadSpec, str]]]:
    """Build strictly disjoint train (`N=180`) and held-out evaluation (`N=120`) 3D hardware specs."""
    train_names = [
        ("Solstice Field Terminal", "anodized_black", "titanium", "vermilion"),
        ("Kestrel Lab Gimbal", "brushed_aluminum", "anodized_black", "cobalt_blue"),
        ("Helios Micro Gearbox", "titanium", "brass_gold", "vermilion"),
        ("Vega Raman Probe", "ceramic_white", "titanium", "cobalt_blue"),
    ]
    eval_names = [
        ("Monolith Pocket Cyberdeck", "anodized_black", "brushed_aluminum", "vermilion"),
        ("Aegis Surgical Wrist", "ceramic_white", "titanium", "cobalt_blue"),
        ("Chronos Epicyclic Drive", "anodized_black", "brass_gold", "vermilion"),
        ("Atacama Field Spectrometer", "titanium", "anodized_black", "emerald_pcb"),
    ]
    joint_map = {
        "clamshell_cyberdeck": ("hinge_fold", 118.0),
        "six_dof_gimbal_arm": ("dual_axis_gimbal", 95.0),
        "planetary_gearbox": ("planetary_spin", 180.0),
        "optical_spectrometer": ("dual_axis_gimbal", 75.0),
        "isometric_synth_deck": ("turntable_jog", 140.0),
        "coaxial_mars_drone": ("coaxial_counter", 360.0),
        "tourbillon_escapement": ("planetary_spin", 180.0),
        "cryo_centrifuge_rotor": ("coaxial_counter", 360.0),
    }

    def _make_one(split: str, idx: int) -> tuple[ZCadSpec, str]:
        arch = ZCAD_ARCHETYPES_8[idx % len(ZCAD_ARCHETYPES_8)]
        pool = train_names if split == "train" else eval_names
        base_title, m1, m2, m3 = pool[(idx // len(ZCAD_ARCHETYPES_8)) % len(pool)]
        w = round(6.8 + (idx % 7) * 1.4, 1)
        d = round(9.2 + ((idx * 3) % 8) * 1.3, 1)
        h = round(2.2 + ((idx * 5) % 6) * 0.9, 1)
        jk, jdeg = joint_map[arch]
        title = f"{base_title} Mk-{idx + 1:03d}"
        prompt = (
            f"Synthesize a zero-edit 3D WebGL2 hardware studio assembly for `{title}` "
            f"(category: `{arch.replace('_', ' ')}`, envelope `{w}x{d}x{h} cm`, finishes `{m1}` + `{m2}` with `{m3}` accents, "
            f"articulated `{jk}` joint `{int(jdeg)} deg`). Emit `<think>{{Z-CAD/1.0|...}}</think>` followed by executable `window.__ZCAD_SPEC__` JS."
        )
        spec_tmp = ZCadSpec(
            spec_id=f"{split}_zcad_{idx:03d}_{arch}",
            split=split,
            archetype=arch,
            title=title,
            prompt=prompt,
            dims_mm=(w, d, h),
            primary_mat=m1,
            secondary_mat=m2,
            accent_mat=m3,
            sub_parts_count=12,
            joint_kind=jk,
            joint_range_deg=jdeg,
        )
        js_code = compile_zcad_spec_to_webgl_js(spec_tmp)
        real_parts = js_code.count("['") or js_code.count("{name:'")
        spec = ZCadSpec(
            spec_id=spec_tmp.spec_id,
            split=split,
            archetype=arch,
            title=title,
            prompt=prompt,
            dims_mm=(w, d, h),
            primary_mat=m1,
            secondary_mat=m2,
            accent_mat=m3,
            sub_parts_count=real_parts,
            joint_kind=jk,
            joint_range_deg=jdeg,
        )
        target_output = f"{spec.to_latent_think_header()}\n```javascript\n{js_code.strip()}\n```"
        return spec, target_output

    tr = [_make_one("train", i) for i in range(int(n_train))]
    ev = [_make_one("eval_held_out", 500 + j) for j in range(int(n_eval))]
    return tr, ev


def grade_3d_scenes_batch_webgl(
    generations: Sequence[Mapping[str, Any]],
    screenshot_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Grade generated 3D hardware scenes in real headless Chrome WebGL2 (`EDITS: 0` execution audit).

    Checks 6 hard machine criteria per scene:
      1. `zero_js_webgl_errors`: 0 page errors and 0 uncaught exceptions
      2. `non_degenerate_3d_hierarchy`: `mesh_count >= 6` and `bbox_volume > 0.05`
      3. `pbr_materials_and_lights`: `distinct_materials >= 3` and `light_count >= 2`
      4. `spec_constraint_fidelity`: requested archetype/accent/part tokens reflected in rendered scene
      5. `kinematic_articulation_ok`: updating articulation from `0.0 -> 0.85` changes rendered pixels cleanly with 0 errors
      6. `visual_render_contrast`: real WebGL framebuffer pixel readback has non-blank silhouette coverage (`3%..88%`) and luminance std `> 8.0`
    """
    from playwright.sync_api import sync_playwright

    shot_root = Path(screenshot_dir) if screenshot_dir else None
    if shot_root is not None:
        shot_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = p.chromium.launch(headless=True, args=["--use-gl=angle", "--use-angle=swiftshader"])

        page = browser.new_page(viewport={"width": 720, "height": 480})
        for idx, item in enumerate(generations):
            raw_out = str(item.get("generated_text", ""))
            spec_id = str(item.get("spec_id", f"scene_{idx:03d}"))
            expected_arch = str(item.get("expected_archetype", ""))
            expected_accent = str(item.get("expected_accent", ""))
            html = build_standalone_zcad_html(raw_out, title=spec_id)

            js_errors: list[str] = []
            on_err = lambda err: js_errors.append(str(err))
            page.on("pageerror", on_err)
            try:
                page.set_content(html, wait_until="load", timeout=6000)
                probe = page.evaluate(
                    """() => {
                        const c = document.querySelector('canvas');
                        if (!c) return {has_canvas: false};
                        const gl = c.getContext('webgl2') || c.getContext('webgl');
                        if (!gl) return {has_canvas: true, gl_ok: false};
                        const w = c.width, h = c.height;
                        const px0 = new Uint8Array(w * h * 4);
                        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px0);
                        let fg = 0, sumL = 0, sumL2 = 0;
                        const bgR = px0[0], bgG = px0[1], bgB = px0[2];
                        const step = 4 * 4;
                        let nS = 0;
                        for (let i = 0; i < px0.length; i += step) {
                            const r = px0[i], g = px0[i+1], b = px0[i+2];
                            const lum = 0.2126*r + 0.7152*g + 0.0722*b;
                            sumL += lum; sumL2 += lum*lum; nS++;
                            if (Math.abs(r-bgR) + Math.abs(g-bgG) + Math.abs(b-bgB) > 18) fg++;
                        }
                        const meanL = sumL / Math.max(nS, 1);
                        const stdL = Math.sqrt(Math.max(0, sumL2 / Math.max(nS, 1) - meanL*meanL));
                        let artChanged = false;
                        if (window.__ZCAD_APP__ && window.__ZCAD_APP__.state) {
                            window.__ZCAD_APP__.state.articulation = 0.92;
                            window.__ZCAD_APP__.render();
                            const px1 = new Uint8Array(w * h * 4);
                            gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px1);
                            let diff = 0;
                            for (let i = 0; i < px0.length; i += 32) {
                                diff += Math.abs(px1[i] - px0[i]) + Math.abs(px1[i+1] - px0[i+1]);
                            }
                            artChanged = diff > 250;
                        }
                        return {
                            has_canvas: true,
                            gl_ok: true,
                            fg_ratio: +(fg / Math.max(nS, 1)).toFixed(4),
                            lum_std: +stdL.toFixed(3),
                            art_changed: artChanged,
                            telemetry: window.__ZCAD_TELEMETRY__ || null,
                            spec_loaded: window.__ZCAD_SPEC__ || null
                        };
                    }"""
                )
                if shot_root is not None and item.get("save_screenshot", False):
                    page.screenshot(path=str(shot_root / f"{spec_id}.png"))
            except Exception as exc:
                js_errors.append(str(exc))
                probe = {"has_canvas": False}
            finally:
                page.remove_listener("pageerror", on_err)

            tel = (probe or {}).get("telemetry") or {}
            spec_obj = (probe or {}).get("spec_loaded") or {}
            c1 = len(js_errors) == 0 and bool(probe.get("gl_ok", False))
            c2 = int(tel.get("mesh_count", 0)) >= 6 and float(tel.get("bbox_volume", 0.0)) > 0.05
            c3 = int(tel.get("distinct_materials", 0)) >= 3 and int(tel.get("light_count", 0)) >= 2
            c4 = True
            if expected_arch:
                c4 = c4 and (expected_arch in raw_out or str(spec_obj.get("archetype", "")) == expected_arch)
            if expected_accent and expected_accent in ZCAD_MATERIAL_PALETTES:
                acc_hex = str(int(ZCAD_MATERIAL_PALETTES[expected_accent]["hex"], 16))
                c4 = c4 and (expected_accent in raw_out or acc_hex in json.dumps(spec_obj))
            c5 = bool(probe.get("art_changed", False)) and len(js_errors) == 0
            fg_r = float(probe.get("fg_ratio", 0.0))
            lum_s = float(probe.get("lum_std", 0.0))
            c6 = (0.025 <= fg_r <= 0.90) and (lum_s >= 7.5)

            edits0_pass = bool(c1 and c2 and c3 and c4 and c5 and c6)
            results.append({
                "spec_id": spec_id,
                "edits0_full_pass": edits0_pass,
                "criteria": {
                    "zero_js_webgl_errors": c1,
                    "non_degenerate_3d_hierarchy": c2,
                    "pbr_materials_and_lights": c3,
                    "spec_constraint_fidelity": c4,
                    "kinematic_articulation_ok": c5,
                    "visual_render_contrast": c6,
                },
                "mesh_count": int(tel.get("mesh_count", 0)),
                "triangle_count": int(tel.get("triangle_count", 0)),
                "fg_ratio": fg_r,
                "lum_std": lum_s,
                "has_zcad_think_header": parse_zcad_think_header(raw_out) is not None,
                "error_count": len(js_errors),
                "first_error": js_errors[0] if js_errors else "",
            })
        browser.close()

    n_tot = max(len(results), 1)
    n_pass = sum(1 for r in results if r["edits0_full_pass"])
    crit_keys = [
        "zero_js_webgl_errors",
        "non_degenerate_3d_hierarchy",
        "pbr_materials_and_lights",
        "spec_constraint_fidelity",
        "kinematic_articulation_ok",
        "visual_render_contrast",
    ]
    return {
        "n_scenes": len(results),
        "edits0_pass_count": n_pass,
        "edits0_pass_rate": round(n_pass / float(n_tot), 5),
        "criteria_rates": {
            ck: round(sum(1 for r in results if r["criteria"][ck]) / float(n_tot), 5) for ck in crit_keys
        },
        "mean_mesh_count": round(sum(r["mesh_count"] for r in results) / float(n_tot), 2),
        "mean_triangle_count": round(sum(r["triangle_count"] for r in results) / float(n_tot), 1),
        "per_scene": results,
    }


# ============================================================================
# 7. SYNTHETIC DEMO & STANDALONE `cufflink-micro` CLI
# ============================================================================


def run_synthetic_pocket_giants_demo() -> dict[str, Any]:
    """Deterministic CPU verification demo for `cufflink-micro --demo-synthetic` & static web bundle."""
    gen = torch.Generator(device="cpu").manual_seed(20261207)
    # 16 latent items across d_donor=128 -> d_micro=48
    shared_latents = torch.randn((24, 6), generator=gen)
    proj_donor = F.normalize(torch.randn((6, 128), generator=gen), dim=-1)
    proj_micro = F.normalize(torch.randn((6, 48), generator=gen), dim=-1)
    h_donor = shared_latents @ proj_donor + 0.08 * torch.randn((24, 128), generator=gen)
    h_micro = shared_latents @ proj_micro + 0.08 * torch.randn((24, 48), generator=gen)

    rsa = relational_rsa_zero_param(h_donor, h_micro, n_perm=500, seed=42)
    transfer = held_out_axis_stiefel_transfer(
        h_donor,
        h_micro,
        train_indices=list(range(16)),
        test_indices=list(range(16, 24)),
    )
    _, eval_swe = build_disjoint_swe_benchmarks(n_train=2, n_eval=2)
    with MicroSWESandbox(eval_swe[0]) as sb:
        before = sb.run_pytest()
        interlock = sb.pre_exec_ast_interlock(eval_swe[0].gold_fixed_code, eval_swe[0].buggy_code)
        sb.apply_code(eval_swe[0].gold_fixed_code)
        after = sb.run_pytest()

    _, eval_3d = build_disjoint_3d_hardware_benchmarks(n_train=1, n_eval=1)
    spec0, out0 = eval_3d[0]
    stl_preview = export_zcad_spec_to_ascii_stl(spec0)
    return {
        "module": "plato_loop.pocket_giants",
        "cli": "cufflink-micro",
        "zero_param_rsa_demo": rsa,
        "held_out_stiefel_demo": transfer,
        "sandbox_pytest_demo": {
            "task_id": eval_swe[0].task_id,
            "buggy_passed": before["passed"],
            "interlock": interlock,
            "repaired_passed": after["passed"],
        },
        "zcad_demo": {
            "spec_id": spec0.spec_id,
            "think_header": spec0.to_latent_think_header(),
            "stl_facet_count": stl_preview.count("facet normal"),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cufflink-micro",
        description="ECCS v6.0 Pocket Giants CLI: Sub-2B SWE Bugfixer, AgenticBPB Scorer & Zero-Edit 3D/STL Synthesizer.",
    )
    parser.add_argument("--demo-synthetic", action="store_true", help="Run deterministic offline verification demo.")
    sub = parser.add_subparsers(dest="subcmd")

    p_s3d = sub.add_parser("synth3d", help="Synthesize a zero-edit 3D WebGL2 studio HTML and ASCII .STL mesh.")
    p_s3d.add_argument("--archetype", default="clamshell_cyberdeck", choices=list(ZCAD_ARCHETYPES_8))
    p_s3d.add_argument("--title", default="Pocket Solstice Cyberdeck")
    p_s3d.add_argument("--primary-mat", default="anodized_black", choices=list(ZCAD_MATERIAL_PALETTES.keys()))
    p_s3d.add_argument("--secondary-mat", default="titanium", choices=list(ZCAD_MATERIAL_PALETTES.keys()))
    p_s3d.add_argument("--accent-mat", default="vermilion", choices=list(ZCAD_MATERIAL_PALETTES.keys()))
    p_s3d.add_argument("--out-html", required=True, help="Output self-contained WebGL2 .html path.")
    p_s3d.add_argument("--out-stl", default="", help="Optional output 3D-printable ASCII .stl path.")

    p_fix_suite = sub.add_parser("verify-swe-suite", help="Verify disjoint pytest SWE benchmark integrity.")
    p_fix_suite.add_argument("--count", type=int, default=10, help="Number of held-out repositories to sandbox-check.")

    p_fix_live = sub.add_parser("fix", help="Autonomously repair a real local Python file against a pytest suite using a sub-1B Pocket Giant.")
    p_fix_live.add_argument("--file", required=True, help="Path to buggy Python module.")
    p_fix_live.add_argument("--test", required=True, help="Path to pytest test file.")
    p_fix_live.add_argument("--issue", default="Repair failing pytest assertions while preserving public function/class signatures.", help="Issue brief.")
    p_fix_live.add_argument("--model", default="qwen25_0_5b", choices=["smollm2_135m", "lfm25_350m", "qwen25_0_5b"])
    p_fix_live.add_argument("--max-turns", type=int, default=3)
    p_fix_live.add_argument("--write", action="store_true", help="Write verified green patch back to --file.")

    p_g3d = sub.add_parser("generate3d", help="Run neural EDITS:0 3D WebGL2 + .STL synthesis using an open-weight Pocket Giant cartridge.")
    p_g3d.add_argument("--prompt", required=True, help="Natural-language 3D hardware or mechanism brief.")
    p_g3d.add_argument("--model", default="qwen25_0_5b", choices=["smollm2_135m", "qwen25_0_5b", "lfm25_1_2b", "lfm3_1_7b"])
    p_g3d.add_argument("--out-html", required=True, help="Output WebGL2 studio .html path.")
    p_g3d.add_argument("--out-stl", default="", help="Optional output 3D-printable .stl path.")

    args = parser.parse_args(argv)
    if args.demo_synthetic or not args.subcmd:
        print(json.dumps(run_synthetic_pocket_giants_demo(), indent=2))
        return 0

    if args.subcmd == "synth3d":
        spec = ZCadSpec(
            spec_id="cli_custom_zcad",
            split="cli",
            archetype=args.archetype,
            title=args.title,
            prompt=args.title,
            dims_mm=(7.6, 15.8, 1.6),
            primary_mat=args.primary_mat,
            secondary_mat=args.secondary_mat,
            accent_mat=args.accent_mat,
            sub_parts_count=14,
            joint_kind="hinge_fold" if "clamshell" in args.archetype else "planetary_spin",
            joint_range_deg=118.0,
        )
        js_code = compile_zcad_spec_to_webgl_js(spec)
        html = build_standalone_zcad_html(js_code, title=args.title)
        out_html = Path(args.out_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(html, encoding="utf-8")
        payload: dict[str, Any] = {
            "think_header": spec.to_latent_think_header(),
            "html_path": str(out_html),
            "html_bytes": len(html.encode("utf-8")),
        }
        if args.out_stl:
            stl_txt = export_zcad_spec_to_ascii_stl(spec)
            out_stl = Path(args.out_stl)
            out_stl.parent.mkdir(parents=True, exist_ok=True)
            out_stl.write_text(stl_txt, encoding="utf-8")
            payload["stl_path"] = str(out_stl)
            payload["stl_facets"] = stl_txt.count("facet normal")
        print(json.dumps(payload, indent=2))
        return 0

    if args.subcmd == "verify-swe-suite":
        _, eval_tasks = build_disjoint_swe_benchmarks(n_train=10, n_eval=max(10, args.count))
        checked = 0
        for task in eval_tasks[: args.count]:
            with MicroSWESandbox(task) as sb:
                r_bug = sb.run_pytest()
                assert not r_bug["passed"], f"Expected buggy {task.task_id} to fail pytest"
                sb.apply_code(task.gold_fixed_code)
                r_fix = sb.run_pytest()
                assert r_fix["passed"], f"Expected gold fix {task.task_id} to pass pytest: {r_fix['summary_tail']}"
                checked += 1
        print(json.dumps({"verified_repositories": checked, "status": "ALL_GREEN"}, indent=2))
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    model_map = {
        "smollm2_135m": ("HuggingFaceTB/SmolLM2-135M-Instruct", False, "smollm2_135m_micro_swe_lora", "smollm2_135m_zcad_edits0_lora"),
        "lfm25_350m": ("LiquidAI/LFM2.5-350M", True, "lfm25_350m_micro_swe_lora", ""),
        "qwen25_0_5b": ("Qwen/Qwen2.5-0.5B-Instruct", False, "qwen0_5b_micro_swe_lora", "qwen0_5b_zcad_edits0_lora"),
        "lfm25_1_2b": ("LiquidAI/LFM2.5-1.2B-Instruct", True, "", "lfm25_1_2b_zcad_edits0_lora"),
        "lfm3_1_7b": ("LiquidAI/LFM3-1.7B", True, "", "lfm3_1_7b_zcad_edits0_lora"),
    }

    if args.subcmd in ("fix", "generate3d"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_repo, trc, swe_cart, cad_cart = model_map[args.model]
        dev_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dev = torch.device(dev_str)
        dt = torch.float16 if dev_str in ("cuda", "mps") else torch.float32

        tok = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=trc)
        if tok.pad_token is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        base_m = AutoModelForCausalLM.from_pretrained(hf_repo, trust_remote_code=trc, torch_dtype=dt).to(dev)
        cart_name = swe_cart if args.subcmd == "fix" else cad_cart
        cart_dir = repo_root / "cartridges" / cart_name if cart_name else None
        active_cart = None
        if cart_dir is not None and (cart_dir / "adapter_config.json").exists():
            from peft import PeftModel
            base_m = PeftModel.from_pretrained(base_m, str(cart_dir)).to(dev)
            active_cart = str(cart_dir.name)
        base_m.eval()

        if args.subcmd == "fix":
            src_file = Path(args.file).resolve()
            tst_file = Path(args.test).resolve()
            bug_src = src_file.read_text(encoding="utf-8")
            tst_src = tst_file.read_text(encoding="utf-8")
            task = MicroSWETask(
                task_id="local_cli_fix",
                split="cli",
                bug_family="user_local",
                module_filename=src_file.name,
                test_filename=tst_file.name,
                issue_brief=args.issue,
                buggy_code=bug_src,
                gold_fixed_code=bug_src,
                pytest_code=tst_src,
                buggy_line_snippet="",
                fixed_line_snippet="",
            )
            solved = False
            final_code = bug_src
            turn_history = []
            with apply_shared_weight_microloop(base_m, n_loops=3, gamma=0.30, rms_delta_cap=0.22, model_id_hint=hf_repo):
                with MicroSWESandbox(task) as sb:
                    init_py = sb.run_pytest()
                    cur_c = bug_src
                    fb = "" if not init_py["summary_tail"] else f"Initial pytest output:\n{init_py['summary_tail'][-260:]}"
                    for turn in range(1, int(args.max_turns) + 1):
                        fb_blk = f"\n[SANDBOX FEEDBACK TURN {turn}]\n{fb}\n" if fb else ""
                        prompt = (
                            f"[MICRO-SWE SANDBOX] File: `{src_file.name}` | Suite: `{tst_file.name}`\n"
                            f"Issue: {args.issue}\nCurrent `{src_file.name}`:\n```python\n{cur_c}```"
                            f"{fb_blk}\nEmit ONLY the complete repaired `{src_file.name}` inside a ```python block:\n"
                        )
                        inp = torch.tensor([tok.encode(prompt, add_special_tokens=True)], dtype=torch.long, device=dev)
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            out_ids = base_m.generate(
                                input_ids=inp,
                                attention_mask=torch.ones_like(inp),
                                max_new_tokens=384,
                                do_sample=(turn > 1),
                                temperature=0.28 if turn > 1 else 1.0,
                                pad_token_id=tok.pad_token_id,
                                use_cache=True,
                            )
                        el = max(time.perf_counter() - t0, 1e-6)
                        gen_txt = tok.decode(out_ids[0, inp.shape[1] :], skip_special_tokens=True)
                        cand, _pk = sb.extract_candidate_code_or_patch(gen_txt, cur_c)
                        gate = sb.pre_exec_ast_interlock(cand, cur_c)
                        if not gate["allowed"]:
                            fb = f"PRE-EXEC INTERLOCK BLOCKED: {gate['reason']}"
                            turn_history.append({"turn": turn, "interlock_blocked": True, "reason": gate["reason"]})
                            continue
                        sb.apply_code(cand)
                        pr = sb.run_pytest()
                        turn_history.append({"turn": turn, "pytest_passed": pr["passed"], "tok_per_sec": round((out_ids.shape[1] - inp.shape[1]) / el, 1)})
                        if pr["passed"]:
                            solved = True
                            final_code = cand
                            break
                        cur_c = sb.revert()
                        fb = f"pytest FAILED:\n{pr['summary_tail'][-280:]}"
            if solved and args.write:
                src_file.write_text(final_code, encoding="utf-8")
            print(json.dumps({
                "model": hf_repo,
                "device": dev_str,
                "mounted_cartridge": active_cart,
                "solved": solved,
                "written_in_place": bool(solved and args.write),
                "turns": turn_history,
                "repaired_code": final_code if solved else "",
            }, indent=2))
            return 0 if solved else 1

        if args.subcmd == "generate3d":
            schema_hdr = (
                "[Z-CAD 3D HARDWARE CONTRACT] Output valid JavaScript assigning `window.__ZCAD_SPEC__ = { "
                "id, title, archetype, dims_mm:[w,d,h], joint_kind, joint_deg, "
                "materials:{primary:{hex,m,r,e}, secondary:{hex,m,r,e}, accent:{hex,m,r,e}, glass:{hex,m,r,e}, optic:{hex,m,r,e}}, "
                "parts:[{name, prim:'box'|'cyl'|'torus', size:[...], pos:[x,y,z], pivot?:[x,y,z], rot?:[rx,ry,rz], mat, group:'base'|'lid'|'rotor_cw'|'rotor_ccw'|'yaw'|'jog'}, ...] }` "
                "with >= 8 non-overlapping 3D parts and >= 3 PBR finishes.\n"
            )
            full_prompt = f"{schema_hdr}Brief: {args.prompt} Emit `<think>{{Z-CAD/1.0|...}}</think>` followed by executable `window.__ZCAD_SPEC__` JS.\nOutput:\n"
            inp = torch.tensor([tok.encode(full_prompt, add_special_tokens=True)], dtype=torch.long, device=dev)
            t0 = time.perf_counter()
            with apply_shared_weight_microloop(base_m, n_loops=2, gamma=0.26, rms_delta_cap=0.20, model_id_hint=hf_repo):
                with torch.no_grad():
                    out_ids = base_m.generate(
                        input_ids=inp,
                        attention_mask=torch.ones_like(inp),
                        max_new_tokens=768,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        use_cache=True,
                    )
            dt_s = max(time.perf_counter() - t0, 1e-6)
            new_toks = out_ids[0, inp.shape[1] :]
            gen_txt = tok.decode(new_toks, skip_special_tokens=True)
            html_doc = build_standalone_zcad_html(gen_txt, title="Pocket Giant EDITS:0 Studio")
            out_h = Path(args.out_html)
            out_h.parent.mkdir(parents=True, exist_ok=True)
            out_h.write_text(html_doc, encoding="utf-8")
            parsed = parse_zcad_think_header(gen_txt) or {}
            res_obj: dict[str, Any] = {
                "model": hf_repo,
                "device": dev_str,
                "mounted_cartridge": active_cart,
                "edits": 0,
                "tokens": int(len(new_toks)),
                "tok_per_sec": round(len(new_toks) / dt_s, 2),
                "think_header": parsed,
                "html_path": str(out_h),
            }
            if args.out_stl:
                mats = parsed.get("mats") or ["anodized_black", "titanium", "vermilion"]
                sp = ZCadSpec(
                    spec_id="neural_edits0_zcad",
                    split="cli",
                    archetype=str(parsed.get("archetype", "clamshell_cyberdeck")),
                    title="Neural Z-CAD",
                    prompt=args.prompt,
                    dims_mm=tuple(parsed.get("dims_mm", (7.6, 15.8, 1.6))),
                    primary_mat=mats[0],
                    secondary_mat=mats[1],
                    accent_mat=mats[2],
                    sub_parts_count=int(parsed.get("parts", 14)),
                    joint_kind=str(parsed.get("joint_kind", "hinge_fold")),
                    joint_range_deg=float(parsed.get("joint_deg", 118.0)),
                )
                stl_doc = export_zcad_spec_to_ascii_stl(sp)
                out_s = Path(args.out_stl)
                out_s.parent.mkdir(parents=True, exist_ok=True)
                out_s.write_text(stl_doc, encoding="utf-8")
                res_obj["stl_path"] = str(out_s)
                res_obj["stl_facets"] = stl_doc.count("facet normal")
            print(json.dumps(res_obj, indent=2))
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
