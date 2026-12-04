"""Space-Time Platonic Distillation & Single-GPU Normal-to-Looped LLM Folding.

Provides two core capabilities:
  1. Tool 2 (`upgrade` mode): Supervise intermediate silent loops r in {1..R} of a
     recurrent-depth transformer (e.g. Huginn-3.5B) directly against Procrustes-rotated
     spatial layers l(r) of a strong teacher (e.g. Qwen2.5-3B) + Token-Selective Gate.
  2. Tool 1 (`fold` mode): Replace middle layers [l_start : l_end] of any standard LLM
     with a single shared recurrent core looped R times (+ tiny step-conditioned LoRA
     adapters), recovering reasoning on 1 GPU via Space-Time Procrustes targets.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .keys import PlatonicKey


class LoRALinear(nn.Module):
    """Zero-initialized low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        dtype = base_linear.weight.dtype
        device = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f = self.drop(x.float())
        delta = (x_f @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + delta.to(base_out.dtype)


class TokenSelectiveGate(nn.Module):
    """Learnable per-token, per-step recurrent prelude gate resolving the Sycophancy vs. Drift dilemma.

    In Huginn-3.5B, `adapter(cat([x_s, e_prelude]))` injects `e_prelude` at weight 1.0 on every step:
      - Constant 1.0 amplifies misleading prompt hints into 78% sycophancy at r=64.
      - Global 0.0 cutoff cures sycophancy on MCQA but loses open-vocab entities (`Fact52`).

    TokenSelectiveGate computes a lightweight per-token retention weight g_{t,s} in [floor, 1.0]
    from token prelude features + normalized step embeddings so entity tokens stay anchored (~1.0)
    while misleading framing/hint tokens smoothly anneal toward `min_gate` as loop s deepens!
    """

    def __init__(self, d_model: int, max_steps: int = 64, bottleneck: int = 64, min_gate: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps
        self.min_gate = min_gate
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck)
        self.step_emb = nn.Embedding(max_steps, bottleneck)
        self.up = nn.Linear(bottleneck, 1)
        # Initialize near identity (gate ~ 0.92 at step 0, gently learnable)
        nn.init.zeros_(self.step_emb.weight)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, 2.2)

    def forward(self, x_state: torch.Tensor, e_prelude: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Return gated prelude representation e_tilde [B, T, d_model] for recurrent step `step_idx`."""
        s_clamped = min(max(int(step_idx), 0), self.max_steps - 1)
        # Step-0..1 keep strong initial lexical grounding; gating engages smoothly for s >= 2
        if s_clamped < 2:
            return e_prelude
        orig_dtype = e_prelude.dtype
        feat = self.norm(e_prelude.float() + 0.25 * x_state.float())
        s_vec = self.step_emb.weight[s_clamped].view(1, 1, -1)
        h = F.silu(self.down(feat) + s_vec)
        raw_g = torch.sigmoid(self.up(h))  # [B, T, 1] in (0, 1)
        g = self.min_gate + (1.0 - self.min_gate) * raw_g
        # Blend excluded (1 - g) energy with norm-matched x_state carry ("Ouro-ized" carry)
        e_rms = (e_prelude.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        x_rms = (x_state.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        x_norm_matched = x_state.float() * (e_rms / x_rms)
        blended = g * e_prelude.float() + (1.0 - g) * x_norm_matched
        return blended.to(orig_dtype)


def spacetime_alignment_loss(
    student_state: torch.Tensor,
    teacher_state: torch.Tensor,
    key: PlatonicKey,
    attention_mask: Optional[torch.Tensor] = None,
    final_token_weight: float = 2.0,
) -> torch.Tensor:
    """Compute Space-Time Platonic Alignment Loss between loop state h_r and rotated teacher layer l(r).

    Combines centered directional cosine alignment + normalized L2 matching in recipient space,
    upweighting the final reasoning token (`pos = -1`) where active query+entity composition happens.
    """
    with torch.no_grad():
        target_mapped = key.translate_state(teacher_state.detach()).float()

    pred = student_state.float()
    # Center per-token around target key mean so directional cosine measures true semantic offset
    mu = key.mean_tgt.to(device=pred.device, dtype=torch.float32)
    rms = max(key.rms_tgt, 1e-6)

    p_c = (pred - mu) / rms
    t_c = (target_mapped - mu) / rms

    p_n = p_c / (p_c.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    t_n = t_c / (t_c.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    cos_loss = 1.0 - (p_n * t_n).sum(dim=-1)  # [B, T]
    l2_loss = F.smooth_l1_loss(p_c, t_c, reduction="none").mean(dim=-1)  # [B, T]
    tok_loss = cos_loss + 0.35 * l2_loss

    B, T = tok_loss.shape
    weights = torch.ones_like(tok_loss)
    if attention_mask is not None:
        weights = weights * attention_mask.float()
        # Locate last valid token per sequence and boost its weight
        last_idx = attention_mask.long().sum(dim=-1).clamp_min(1) - 1
        weights[torch.arange(B, device=pred.device), last_idx] *= final_token_weight
    else:
        weights[:, -1] *= final_token_weight

    return (tok_loss * weights).sum() / weights.sum().clamp_min(1.0)


class StepConditionedAdapter(nn.Module):
    """Lightweight per-loop residual adapter for folded standard LLMs (`fold` mode)."""

    def __init__(self, d_model: int, max_loops: int = 12, rank: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.step_scale = nn.Parameter(torch.ones(max_loops, rank))
        self.step_bias = nn.Parameter(torch.zeros(max_loops, rank))
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)  # Exact identity at initialization!

    def forward(self, h: torch.Tensor, loop_idx: int) -> torch.Tensor:
        orig_dtype = h.dtype
        idx = min(max(int(loop_idx), 0), self.step_scale.shape[0] - 1)
        z = self.down(self.norm(h.float()))
        z = F.silu(z * self.step_scale[idx].view(1, 1, -1) + self.step_bias[idx].view(1, 1, -1))
        delta = self.up(z)
        return (h.float() + delta).to(orig_dtype)


class FoldedRecurrentCore(nn.Module):
    """Replaces [l_start : l_end] of a standard Transformer with a shared block looped R times."""

    def __init__(
        self,
        shared_layers: nn.ModuleList,
        d_model: int,
        default_loops: int = 4,
        max_loops: int = 12,
        adapter_rank: int = 48,
    ) -> None:
        super().__init__()
        self.shared_layers = shared_layers
        self.default_loops = default_loops
        self.entry_proj = nn.Linear(d_model * 2, d_model, bias=False)
        # Initialize entry_proj as pure carry of current state [I, 0] so loop 0 starts clean!
        with torch.no_grad():
            w = torch.zeros(d_model, d_model * 2)
            w[:, :d_model] = torch.eye(d_model)
            self.entry_proj.weight.copy_(w)
        self.step_adapter = StepConditionedAdapter(d_model, max_loops=max_loops, adapter_rank=adapter_rank) if False else StepConditionedAdapter(d_model, max_loops=max_loops, rank=adapter_rank)
        self.gate = TokenSelectiveGate(d_model, max_steps=max_loops, bottleneck=48, min_gate=0.20)
        self.last_loop_states: List[torch.Tensor] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_loops: Optional[int] = None,
        record_loops: bool = False,
        **layer_kwargs,
    ) -> torch.Tensor:
        R = num_loops if num_loops is not None else self.default_loops
        e_prelude = hidden_states
        x = hidden_states
        self.last_loop_states = []

        for r in range(R):
            e_gated = self.gate(x, e_prelude, step_idx=r)
            cat_in = torch.cat([x.float(), e_gated.float()], dim=-1).to(self.entry_proj.weight.dtype)
            x = self.entry_proj(cat_in).to(hidden_states.dtype)
            for layer in self.shared_layers:
                out = layer(x, **layer_kwargs)
                x = out[0] if isinstance(out, tuple) else out
            x = self.step_adapter(x, loop_idx=r)
            if record_loops:
                self.last_loop_states.append(x)

        return x


def fold_standard_llm_layers(
    layers_list: nn.ModuleList,
    l_start: int,
    l_end: int,
    block_size: int = 4,
    d_model: int = 1536,
    adapter_rank: int = 48,
) -> tuple[nn.ModuleList, FoldedRecurrentCore, Dict[str, int]]:
    """Collapse layers [l_start : l_end] into a single `block_size`-layer FoldedRecurrentCore.

    Uses stride-selected middle layers from [l_start : l_end] as the initial shared recurrent core
    so feature scales match smoothly across the folded span from Step 0!
    """
    span = l_end - l_start
    if span <= block_size or span % block_size != 0:
        raise ValueError(f"Expected (l_end - l_start)={span} to be a multiple > block_size={block_size}")
    default_loops = span // block_size

    # Pick evenly spaced representative layers across [l_start : l_end] as the shared recurrent core
    stride = span // block_size
    chosen_indices = [l_start + i * stride for i in range(block_size)]
    shared = nn.ModuleList([layers_list[idx] for idx in chosen_indices])

    core = FoldedRecurrentCore(
        shared_layers=shared,
        d_model=d_model,
        default_loops=default_loops,
        max_loops=max(12, default_loops * 2),
        adapter_rank=adapter_rank,
    )

    prelude_layers = [layers_list[i] for i in range(0, l_start)]
    coda_layers = [layers_list[i] for i in range(l_end, len(layers_list))]
    info = {
        "original_layers": len(layers_list),
        "folded_span_layers": span,
        "shared_core_layers": block_size,
        "default_loops": default_loops,
        "effective_depth_at_default": len(prelude_layers) + block_size * default_loops + len(coda_layers),
        "unique_layer_count": len(prelude_layers) + block_size + len(coda_layers),
    }
    return nn.ModuleList(prelude_layers), core, nn.ModuleList(coda_layers), info
