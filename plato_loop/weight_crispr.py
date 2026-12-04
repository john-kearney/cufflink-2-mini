"""Zero-Hook Weight CRISPR & Cross-Architecture PEFT LoRA Apothecary (`plato_loop.weight_crispr`).

Compiles portable `.behavior` cartridges extracted on a small donor model (e.g. 3B, d=2048)
directly into standard HuggingFace PEFT LoRA adapters (`adapter_model.safetensors` + `adapter_config.json`)
for a frozen large recipient model (e.g. 24B d=5120 or 70B d=8192) in milliseconds using closed-form
subspace ridge regression: ZERO gradients, ZERO target behavior training data, and ZERO runtime hooks.

Core Linear Algebra (`mlp.down_proj` Rank-K Associative LoRA):
  In any decoder block `l`, `mlp.down_proj` maps intermediate activation `a in R^{d_ff}` into the
  residual stream `h_out = h_mid + W_down @ a + B @ (A @ a)`.
  For each prescribed `.behavior` drug `i = 1..K`:
    - Column `i` of `lora_B` (`[d_model, K]`) is the executive-gain-calibrated Cas9 vector:
        `v_Cas9_i = dose_i * span_i * normalize(u_src_i @ W_delta)`
    - Row `i` of `lora_A` (`[K, d_ff]`) is the associative Guide-RNA readout key `k_ff_i^T` solved in closed
      form over the top-m principal MLP subspace (`m <= 28 << N_cal`) such that:
        `k_ff_i^T a  ~  1.0`  on assistant-turn boundary tokens matching drug `i`'s context (`u_cond @ W_raw`)
        `k_ff_i^T a  ~  0.0`  on mid-prompt content tokens AND closed-form neutral math/fact prompts!
  Result: A tiny standard PEFT `.safetensors` LoRA file that runs natively in `peft`, `vLLM`, `llama.cpp`,
  or `Transformers` with ZERO Python forward hooks while preserving prompt KV states and neutral accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from .portable import get_decoder_layers
from .traits import gram_schmidt_columns


@dataclass
class DrugPrescription:
    """Single behavioral cartridge entry inside a multi-drug CRISPR-Rx prescription."""

    name: str
    dose: float  # e.g. 1.0 = full native shift, -1.0 = inverted shift
    u_edit_tgt: dict[int, torch.Tensor]   # layer_idx -> unit vector [d_model] in recipient space
    u_cond_tgt: dict[int, torch.Tensor]   # layer_idx -> unit context vector [d_model] in recipient space
    calibrated_span: dict[int, float]     # layer_idx -> 1.0x executive-gain-calibrated step magnitude


@dataclass
class CompiledLoRALayer:
    """Rank-K zero-training LoRA factors for `mlp.down_proj` at a single recipient layer."""

    layer_idx: int
    lora_A: torch.Tensor                  # [K, d_ff]
    lora_B: torch.Tensor                  # [d_model, K]
    loo_pos_readout: list[float]          # Per-drug leave-one-out positive boundary readout (~1.0)
    loo_null_readout: list[float]         # Per-drug leave-one-out null (mid-prompt + math) readout (~0.0)


def solve_associative_mlp_gate(
    a_pos_boundary: torch.Tensor,
    a_null_tokens: torch.Tensor,
    a_pos_early_resp: Optional[torch.Tensor] = None,
    early_resp_target: float = 0.65,
    subspace_rank: int = 24,
    ridge_frac: float = 0.20,
) -> tuple[torch.Tensor, float, float]:
    """Solve overdetermined principal-subspace ridge regression for `k_ff in R^{d_ff}`.

    Ensures `a_pos_boundary @ k_ff ~ 1.0`, optional `a_pos_early_resp @ k_ff ~ 0.65`,
    and `a_null_tokens @ k_ff ~ 0.0` with `subspace_rank << N_total` so the MLP key
    never overfits calibration noise.
    """
    ap = torch.nan_to_num(a_pos_boundary.float(), nan=0.0, posinf=50000.0, neginf=-50000.0)
    an = torch.nan_to_num(a_null_tokens.float(), nan=0.0, posinf=50000.0, neginf=-50000.0)
    n_pos = ap.shape[0]
    n_null = an.shape[0]
    if n_pos < 2:
        raise ValueError(f"Need at least 2 positive boundary examples, got {n_pos}")

    if a_pos_early_resp is not None and a_pos_early_resp.shape[0] > 0:
        ae = torch.nan_to_num(a_pos_early_resp.float(), nan=0.0, posinf=50000.0, neginf=-50000.0)
        n_early = ae.shape[0]
        X = torch.cat([ap, ae, an], dim=0)
        sample_w = torch.cat([
            torch.full((n_pos,), 0.70 / n_pos, device=X.device, dtype=torch.float32),
            torch.full((n_early,), 0.30 / n_early, device=X.device, dtype=torch.float32),
            torch.full((n_null,), 1.00 / max(n_null, 1), device=X.device, dtype=torch.float32),
        ])
        y = torch.cat([
            torch.ones(n_pos, device=X.device, dtype=torch.float32),
            torch.full((n_early,), early_resp_target, device=X.device, dtype=torch.float32),
            torch.zeros(n_null, device=X.device, dtype=torch.float32),
        ])
        null_start = n_pos + n_early
    else:
        X = torch.cat([ap, an], dim=0)
        sample_w = torch.cat([
            torch.full((n_pos,), 1.0 / n_pos, device=X.device, dtype=torch.float32),
            torch.full((n_null,), 1.0 / max(n_null, 1), device=X.device, dtype=torch.float32),
        ])
        y = torch.cat([
            torch.ones(n_pos, device=X.device, dtype=torch.float32),
            torch.zeros(n_null, device=X.device, dtype=torch.float32),
        ])
        null_start = n_pos

    sqrt_w = sample_w.sqrt().unsqueeze(-1)
    _, _, Vt = torch.linalg.svd(X, full_matrices=False)
    m = min(subspace_rank, max(2, X.shape[0] // 3), Vt.shape[0])
    V_m = Vt[:m].T  # [d_ff, m]

    Z = X @ V_m  # [N_tot, m]
    Zw = Z * sqrt_w
    yw = y * sqrt_w.squeeze(-1)

    gram = Zw.T @ Zw  # [m, m]
    lam = max(ridge_frac * float(torch.trace(gram).item()) / m, 1e-5)
    reg_gram = gram + lam * torch.eye(m, device=X.device, dtype=torch.float32)
    rhs = Zw.T @ yw
    z_sol = torch.linalg.solve(reg_gram, rhs)  # [m]

    hat_diag = (Zw * torch.linalg.solve(reg_gram, Zw.T).T).sum(dim=-1).clamp_max(0.95)
    preds_raw = Z @ z_sol
    loo_preds = y - (y - preds_raw) / (1.0 - hat_diag)

    pos_scale = float(preds_raw[:n_pos].median().clamp_min(0.15).item())
    z_cal = z_sol / pos_scale
    k_ff = (V_m @ z_cal).detach().cpu()

    loo_pos = float((loo_preds[:n_pos] / pos_scale).median().item())
    loo_null = float((loo_preds[null_start:] / pos_scale).abs().median().item())
    return k_ff, round(loo_pos, 4), round(loo_null, 4)


def compile_prescription_to_lora_layers(
    prescriptions: Sequence[DrugPrescription],
    layer_indices: Sequence[int],
    mlp_calib_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    orthogonalize_edits: bool = True,
) -> dict[int, CompiledLoRALayer]:
    """Compile K `DrugPrescription` modules into Rank-K `mlp.down_proj` LoRA matrices.

    `mlp_calib_by_layer[l]` expects:
      - `"h_open_last"`:  `[N_open, d_model]` residual state before/after block on open-ended calibration prompts
      - `"a_open_last"`:  `[N_open, d_ff]` MLP `down_proj` input at final prompt token (`-1`)
      - `"a_mid_prompt"`: `[N_mid, d_ff]` MLP `down_proj` input sampled from interior prompt tokens (`:-2`)
      - `"a_closed_last"`:`[N_closed, d_ff]` MLP `down_proj` input on closed-form math/lookup anchors
      - `"mu_raw"`:       `[d_model]` mean residual vector across unlabeled prompts
    """
    compiled: dict[int, CompiledLoRALayer] = {}
    for l_idx in layer_indices:
        cal = mlp_calib_by_layer[l_idx]
        h_open = cal["h_open_last"].float()
        a_open = cal["a_open_last"].float()
        a_null_base = torch.cat([cal["a_mid_prompt"].float(), cal["a_closed_last"].float()], dim=0)
        mu_raw = cal["mu_raw"].float()

        active_rx = [rx for rx in prescriptions if l_idx in rx.u_edit_tgt and abs(rx.dose) > 1e-6]
        if not active_rx:
            continue

        raw_edit_dirs = [rx.u_edit_tgt[l_idx].float() for rx in active_rx]
        if orthogonalize_edits and len(raw_edit_dirs) > 1:
            edit_dirs = gram_schmidt_columns(raw_edit_dirs)
        else:
            edit_dirs = [F.normalize(u, dim=-1) for u in raw_edit_dirs]

        rows_A: list[torch.Tensor] = []
        cols_B: list[torch.Tensor] = []
        loo_p_list: list[float] = []
        loo_n_list: list[float] = []

        for rx, u_dir in zip(active_rx, edit_dirs):
            u_c = rx.u_cond_tgt[l_idx].float()
            # Select domain-matching open prompts (positive projection on u_cond, fallback to top half)
            cond_scores = (h_open - mu_raw.unsqueeze(0)) @ u_c
            pos_mask = cond_scores > 0.0
            if int(pos_mask.sum().item()) < 6:
                pos_mask = cond_scores >= float(cond_scores.median().item())

            a_pos = a_open[pos_mask]
            a_early_opt = cal["a_open_early_resp"].float() if "a_open_early_resp" in cal else None
            # Strongly opposing open prompts (clearly negative context score) join null set
            neg_open_mask = cond_scores < -0.25 * float(cond_scores.std().clamp_min(1e-4).item())
            a_null = torch.cat([a_null_base, a_open[neg_open_mask]], dim=0) if bool(neg_open_mask.any()) else a_null_base

            k_ff, lp, ln = solve_associative_mlp_gate(a_pos, a_null, a_pos_early_resp=a_early_opt)
            v_cas9 = (u_dir.cpu() * (rx.dose * rx.calibrated_span[l_idx])).detach()

            rows_A.append(k_ff)
            cols_B.append(v_cas9)
            loo_p_list.append(lp)
            loo_n_list.append(ln)

        lora_A = torch.stack(rows_A, dim=0).contiguous()   # [K, d_ff]
        lora_B = torch.stack(cols_B, dim=1).contiguous()   # [d_model, K]
        compiled[l_idx] = CompiledLoRALayer(
            layer_idx=l_idx,
            lora_A=lora_A,
            lora_B=lora_B,
            loo_pos_readout=loo_p_list,
            loo_null_readout=loo_n_list,
        )
    return compiled


def export_peft_lora_adapter(
    compiled_layers: Mapping[int, CompiledLoRALayer],
    output_dir: str | Path,
    base_model_name_or_path: str,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Save a 100% standard HuggingFace PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not compiled_layers:
        raise ValueError("compiled_layers cannot be empty")

    ranks = {cl.lora_A.shape[0] for cl in compiled_layers.values()}
    if len(ranks) != 1:
        raise ValueError(f"All compiled layers must share identical LoRA rank K, got {ranks}")
    r_val = next(iter(ranks))
    layer_list = sorted(int(k) for k in compiled_layers.keys())

    tensors: dict[str, torch.Tensor] = {}
    for l_idx in layer_list:
        cl = compiled_layers[l_idx]
        prefix = f"base_model.model.model.layers.{l_idx}.mlp.down_proj"
        tensors[f"{prefix}.lora_A.weight"] = cl.lora_A.to(dtype=dtype).contiguous()
        tensors[f"{prefix}.lora_B.weight"] = cl.lora_B.to(dtype=dtype).contiguous()

    safetensors.torch.save_file(tensors, str(out / "adapter_model.safetensors"))

    adapter_cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name_or_path,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": "layers",
        "layers_to_transform": layer_list,
        "loftq_config": {},
        "lora_alpha": r_val,  # scaling = lora_alpha / r == 1.0 exact!
        "lora_bias": False,
        "lora_dropout": 0.0,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": r_val,
        "rank_pattern": {},
        "revision": None,
        "target_modules": ["down_proj"],
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    (out / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2))
    return out


def fold_lora_permanently_into_linear_weights(
    model: nn.Module,
    compiled_layers: Mapping[int, CompiledLoRALayer],
) -> None:
    """Fold `B @ A` directly into unquantized `mlp.down_proj.weight` (`0` extra params, `0` hooks!)."""
    layers = get_decoder_layers(model)
    with torch.no_grad():
        for l_idx, cl in compiled_layers.items():
            down_lin = layers[l_idx].mlp.down_proj
            w = down_lin.weight
            delta_w = (cl.lora_B.to(device=w.device, dtype=torch.float32) @ cl.lora_A.to(device=w.device, dtype=torch.float32))
            w.data.add_(delta_w.to(dtype=w.dtype))


def compute_pharmacology_atlas(
    unit_vectors_by_drug: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute pairwise N x N behavioral interaction cosines and classify synergies vs collisions."""
    names = list(unit_vectors_by_drug.keys())
    mat = torch.stack([F.normalize(unit_vectors_by_drug[n].float(), dim=-1) for n in names], dim=0)
    cos_grid = (mat @ mat.T).clamp(-1.0, 1.0)

    pairs: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = float(cos_grid[i, j].item())
            if c <= -0.25:
                rel = "antagonistic_collision"
            elif c >= 0.25:
                rel = "co_aligned_reinforcing"
            else:
                rel = "orthogonal_compatible"
            pairs.append({
                "drug_a": names[i],
                "drug_b": names[j],
                "cosine": round(c, 4),
                "classification": rel,
            })

    return {
        "drug_names": names,
        "cosine_matrix": [[round(float(cos_grid[i, j].item()), 4) for j in range(len(names))] for i in range(len(names))],
        "pairwise_interactions": pairs,
    }
