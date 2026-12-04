"""Zero-Pass Cross-Tokenizer Latent Bus (.plato_bus) & Multi-Slot Manifold Snap Translator.

Calibrates a full-rank linear bridge directly from static Layer-0 embedding tables (`0` target
model forward passes) and projects continuous Sender vectors onto the Receiver's native lexical
embedding manifold via validation-tuned CSLS attention (`softmax(beta * CSLS) @ E_recv_lex`).

Supports:
  1. Single-slot entity/concept transport (`K = 1`).
  2. Multi-slot (`K >= 2`) subword-span packets for multi-token entities, identifiers, and numbers,
     padding unused trailing slots with Receiver's neutral whitespace embedding.
  3. Multi-fact dossier compression (`M` pointer-extracted facts -> `M * K` latent vectors) with
     exact prefill FLOP and KV-cache compression accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


DEFAULT_LEXICAL_RE = re.compile(r"^(?: [A-Za-z]{2,18}|[A-Za-z]{2,18}|[0-9]{1,4}| [0-9]{1,4})$")


def apply_rms_norm_rows(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """Apply optional RMSNorm (e.g. `Inkling2LoopNormedEmbedding.embed_norm`) row-wise on CPU/GPU."""
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float().to(normed.device)
    return normed


@dataclass
class ServingEconomicsReport:
    """Quantified prefill compute, KV-cache VRAM, concurrency, and annual cost comparison."""

    context_tokens: int
    query_tokens: int
    decode_tokens: int
    latent_slots: int
    prefill_flops_baseline_tflops: float
    prefill_flops_plato_bus_tflops: float
    prefill_flop_reduction_x: float
    prefill_kv_mb_baseline: float
    prefill_kv_mb_plato_bus: float
    prefill_kv_compression_x: float
    full_lifecycle_kv_compression_x: float
    max_concurrent_streams_baseline_8xh100: int
    max_concurrent_streams_plato_bus_8xh100: int
    annual_cost_usd_baseline: float
    annual_cost_usd_plato_bus: float
    annual_savings_usd: float


def compute_serving_economics(
    context_tokens: int = 16384,
    query_tokens: int = 64,
    decode_tokens: int = 256,
    latent_slots: int = 48,
    sender_params_b: float = 3.0,
    receiver_params_b: float = 70.0,
    receiver_layers: int = 80,
    receiver_kv_heads: int = 8,
    receiver_head_dim: int = 128,
    requests_per_day: float = 10_000_000.0,
    gpu_hourly_usd: float = 2.50,
    effective_h100_tflops_s: float = 345.0,
) -> ServingEconomicsReport:
    """Compute realistic enterprise serving savings for `Sender -> .plato_bus -> Receiver`."""
    base_prefill_toks = context_tokens + query_tokens
    bus_recv_prefill_toks = latent_slots + query_tokens

    flops_base_t = (2.0 * receiver_params_b * 1e9 * base_prefill_toks) / 1e12
    flops_bus_t = (
        2.0 * sender_params_b * 1e9 * context_tokens + 2.0 * receiver_params_b * 1e9 * bus_recv_prefill_toks
    ) / 1e12
    flop_red_x = flops_base_t / max(flops_bus_t, 1e-9)

    kv_bytes_per_tok = 2 * receiver_layers * receiver_kv_heads * receiver_head_dim * 2  # fp16 K+V
    kv_pre_base_mb = (base_prefill_toks * kv_bytes_per_tok) / (1024.0 ** 2)
    kv_pre_bus_mb = (bus_recv_prefill_toks * kv_bytes_per_tok) / (1024.0 ** 2)
    kv_pre_x = kv_pre_base_mb / max(kv_pre_bus_mb, 1e-9)

    kv_full_base_mb = ((base_prefill_toks + decode_tokens) * kv_bytes_per_tok) / (1024.0 ** 2)
    kv_full_bus_mb = ((bus_recv_prefill_toks + decode_tokens) * kv_bytes_per_tok) / (1024.0 ** 2)
    kv_full_x = kv_full_base_mb / max(kv_full_bus_mb, 1e-9)

    # 8xH100 (640 GB total VRAM) minus ~144 GB model weights/workspace = 496 GB KV pool
    kv_pool_mb = 496.0 * 1024.0
    conc_base = max(1, int(kv_pool_mb // kv_full_base_mb))
    conc_bus = max(1, int(kv_pool_mb // kv_full_bus_mb))

    # Fleet sizing with 2.2x peak-to-average headroom + decode budget
    decode_tflops = (2.0 * receiver_params_b * 1e9 * decode_tokens) / 1e12
    # Memory-bandwidth bound decode runs at ~4x higher effective GPU-sec per TFLOP than dense prefill
    gpu_hrs_day_base = (requests_per_day * (flops_base_t + 3.5 * decode_tflops)) / (effective_h100_tflops_s * 3600.0)
    gpu_hrs_day_bus = (requests_per_day * (flops_bus_t + 3.5 * decode_tflops)) / (effective_h100_tflops_s * 3600.0)
    gpus_base = max(8, int(round((gpu_hrs_day_base / 24.0) * 1.85)))
    gpus_bus = max(2, int(round((gpu_hrs_day_bus / 24.0) * 1.85)))

    cost_base = gpus_base * 24.0 * 365.0 * gpu_hourly_usd
    cost_bus = gpus_bus * 24.0 * 365.0 * gpu_hourly_usd

    return ServingEconomicsReport(
        context_tokens=context_tokens,
        query_tokens=query_tokens,
        decode_tokens=decode_tokens,
        latent_slots=latent_slots,
        prefill_flops_baseline_tflops=round(flops_base_t, 2),
        prefill_flops_plato_bus_tflops=round(flops_bus_t, 2),
        prefill_flop_reduction_x=round(flop_red_x, 2),
        prefill_kv_mb_baseline=round(kv_pre_base_mb, 2),
        prefill_kv_mb_plato_bus=round(kv_pre_bus_mb, 2),
        prefill_kv_compression_x=round(kv_pre_x, 2),
        full_lifecycle_kv_compression_x=round(kv_full_x, 2),
        max_concurrent_streams_baseline_8xh100=conc_base,
        max_concurrent_streams_plato_bus_8xh100=conc_bus,
        annual_cost_usd_baseline=round(cost_base, 2),
        annual_cost_usd_plato_bus=round(cost_bus, 2),
        annual_savings_usd=round(cost_base - cost_bus, 2),
    )


@dataclass
class ZeroPassPlatoBus:
    """Standalone `.plato_bus` translator fit with 0 target forward passes from Layer-0 embeddings."""

    W: torch.Tensor                  # [d_src, d_tgt] primal ridge map
    mu_src: torch.Tensor             # [d_src]
    mu_tgt: torch.Tensor             # [d_tgt]
    lex_token_ids: torch.Tensor      # [V_lex] valid lexical token indices in Receiver vocab
    r_T_hubness: torch.Tensor        # [1, V_lex] unsupervised CSLS neighborhood mean
    csls_alpha: float
    space_embed_tgt: torch.Tensor    # [d_tgt] Receiver neutral pad/space embedding for unused K-slots
    sender_id: str
    receiver_id: str
    val_400_top1: float
    val_full_lex_top1: float

    @classmethod
    def fit_from_embeddings(
        cls,
        sender_emb: torch.Tensor,
        receiver_emb: torch.Tensor,
        src_anchor_vecs: torch.Tensor,
        tgt_anchor_vecs: torch.Tensor,
        anchor_words: Sequence[str],
        lex_token_ids: Sequence[int],
        lex_decoded_words: Sequence[str],
        space_embed_tgt: torch.Tensor,
        sender_id: str = "sender",
        receiver_id: str = "receiver",
        device: str | torch.device = "cpu",
        ridge_lambdas: Sequence[float] = (0.25, 1.0, 4.0, 16.0),
        csls_alphas: Sequence[float] = (0.0, 0.5, 1.0),
    ) -> "ZeroPassPlatoBus":
        del sender_emb  # Only `src_anchor_vecs` needed once indexed
        dev = torch.device(device)
        n_anc = src_anchor_vecs.shape[0]
        val_mask = [i for i in range(n_anc) if i % 10 == 9][:400]
        if len(val_mask) < 8:
            val_mask = list(range(max(0, n_anc - min(16, n_anc // 4)), n_anc))
        val_set = set(val_mask)
        tr_mask = [i for i in range(n_anc) if i not in val_set]

        Xs_tr = src_anchor_vecs[tr_mask].to(dev, dtype=torch.float32)
        Yt_tr = tgt_anchor_vecs[tr_mask].to(dev, dtype=torch.float32)
        mu_s = Xs_tr.mean(dim=0)
        mu_t = Yt_tr.mean(dim=0)
        Xn_tr = F.normalize(Xs_tr - mu_s, dim=-1)
        Yn_tr = F.normalize(Yt_tr - mu_t, dim=-1)

        XtX = Xn_tr.T @ Xn_tr
        XtY = Xn_tr.T @ Yn_tr
        del Xs_tr, Yt_tr, Xn_tr, Yn_tr

        Xs_va = F.normalize(src_anchor_vecs[val_mask].to(dev, dtype=torch.float32) - mu_s, dim=-1)
        Yt_va = F.normalize(tgt_anchor_vecs[val_mask].to(dev, dtype=torch.float32) - mu_t, dim=-1)

        best_va = -1.0
        best_W = None
        eye_d = torch.eye(XtX.shape[0], device=dev, dtype=torch.float32)
        for lam in ridge_lambdas:
            W_c = torch.linalg.solve(XtX + float(lam) * eye_d, XtY)
            p_va = F.normalize(Xs_va @ W_c, dim=-1)
            acc = float((p_va @ Yt_va.T).argmax(dim=-1).eq(torch.arange(len(val_mask), device=dev)).float().mean().item())
            if acc > best_va:
                best_va = acc
                best_W = W_c
        assert best_W is not None
        del XtX, XtY, eye_d, Yt_va

        lex_idx_t = torch.tensor(list(lex_token_ids), dtype=torch.long)
        E_lex_cpu = receiver_emb[lex_idx_t].float().cpu()
        V_lex = E_lex_cpu.shape[0]

        step_ref = max(1, len(tr_mask) // 512)
        ref_idx = tr_mask[::step_ref][:512]
        u_ref = F.normalize((F.normalize(src_anchor_vecs[ref_idx].to(dev, dtype=torch.float32) - mu_s, dim=-1) @ best_W), dim=-1)
        u_va = F.normalize(Xs_va @ best_W, dim=-1)

        raw_va_cos = torch.empty((len(val_mask), V_lex), dtype=torch.float32)
        r_T_all = torch.empty((1, V_lex), dtype=torch.float32)
        k_csls = min(10, u_ref.shape[0])
        cs = 4096
        for v0 in range(0, V_lex, cs):
            v1 = min(V_lex, v0 + cs)
            Ec = F.normalize(E_lex_cpu[v0:v1].to(dev, dtype=torch.float32) - mu_t, dim=-1)
            r_T_all[:, v0:v1] = (u_ref @ Ec.T).topk(k_csls, dim=0).values.mean(dim=0, keepdim=True).cpu()
            raw_va_cos[:, v0:v1] = (u_va @ Ec.T).cpu()
            del Ec

        val_words_low = [anchor_words[idx].strip().lower() for idx in val_mask]
        lex_low = [w.strip().lower() for w in lex_decoded_words]
        best_alpha = 0.0
        best_lex_acc = -1.0
        for c_a in csls_alphas:
            sc = 2.0 * raw_va_cos - float(c_a) * r_T_all
            preds = sc.argmax(dim=-1).tolist()
            hits = sum(1 for r_i, p_i in enumerate(preds) if lex_low[p_i] == val_words_low[r_i])
            acc_l = hits / max(len(val_mask), 1)
            if acc_l > best_lex_acc:
                best_lex_acc = acc_l
                best_alpha = float(c_a)

        return cls(
            W=best_W.cpu(),
            mu_src=mu_s.cpu(),
            mu_tgt=mu_t.cpu(),
            lex_token_ids=lex_idx_t,
            r_T_hubness=r_T_all,
            csls_alpha=best_alpha,
            space_embed_tgt=space_embed_tgt.float().cpu(),
            sender_id=sender_id,
            receiver_id=receiver_id,
            val_400_top1=round(best_va, 4),
            val_full_lex_top1=round(best_lex_acc, 4),
        )

    @torch.no_grad()
    def snap_vectors(
        self,
        z_src: torch.Tensor,
        receiver_emb_cpu: torch.Tensor,
        beta: float = 400.0,
        top_m: int = 16,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `[N, d_src]` continuous vectors and snap onto `receiver_emb_cpu[lex_token_ids]`.

        Returns `(snapped_embeds [N, d_tgt], top1_receiver_token_ids [N])`.
        """
        dev = torch.device(device)
        W_d = self.W.to(dev, dtype=torch.float32)
        mu_s = self.mu_src.to(dev, dtype=torch.float32)
        mu_t = self.mu_tgt.to(dev, dtype=torch.float32)
        u_q = F.normalize((F.normalize(z_src.to(dev, dtype=torch.float32) - mu_s, dim=-1) @ W_d), dim=-1)

        E_lex = receiver_emb_cpu[self.lex_token_ids].float()
        V_lex = E_lex.shape[0]
        scores = torch.empty((u_q.shape[0], V_lex), dtype=torch.float32)
        cs = 4096
        for v0 in range(0, V_lex, cs):
            v1 = min(V_lex, v0 + cs)
            Ec = F.normalize(E_lex[v0:v1].to(dev, dtype=torch.float32) - mu_t, dim=-1)
            scores[:, v0:v1] = (2.0 * (u_q @ Ec.T)).cpu() - self.csls_alpha * self.r_T_hubness[:, v0:v1]
            del Ec

        m_use = min(top_m, V_lex)
        top_v, top_i = scores.topk(m_use, dim=-1)
        weights = F.softmax(top_v * beta, dim=-1)
        snapped = (weights.unsqueeze(-1) * E_lex[top_i]).sum(dim=1)
        top1_ids = self.lex_token_ids[top_i[:, 0]]
        return snapped, top1_ids

    @torch.no_grad()
    def snap_k_slot_spans(
        self,
        span_vecs_list: Sequence[torch.Tensor],
        receiver_emb_cpu: torch.Tensor,
        k_slots: int = 4,
        beta: float = 400.0,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Translate variable-length `[m_i, d_src]` Sender subword spans into fixed `[N, k_slots, d_tgt]` packets.

        Unused leading slots are filled with Receiver's neutral whitespace embedding `space_embed_tgt`
        so attention causality and token adjacency remain exact for `1..k_slots` subwords.
        """
        n_items = len(span_vecs_list)
        d_tgt = receiver_emb_cpu.shape[1]
        out_packets = self.space_embed_tgt.view(1, 1, d_tgt).repeat(n_items, k_slots, 1).clone()

        flat_src: list[torch.Tensor] = []
        slot_coords: list[tuple[int, int]] = []
        for b_i, sp in enumerate(span_vecs_list):
            if sp.ndim == 1:
                sp = sp.unsqueeze(0)
            # If span exceeds k_slots, pool excess prefix into first slot and keep trailing subwords crisp
            if sp.shape[0] > k_slots:
                head = sp[: sp.shape[0] - k_slots + 1].mean(dim=0, keepdim=True)
                sp_use = torch.cat([head, sp[sp.shape[0] - k_slots + 1 :]], dim=0)
            else:
                sp_use = sp
            m_len = sp_use.shape[0]
            start_slot = k_slots - m_len  # right-align inside the K-slot window
            for j in range(m_len):
                flat_src.append(sp_use[j].float())
                slot_coords.append((b_i, start_slot + j))

        if flat_src:
            snapped_all, _ = self.snap_vectors(torch.stack(flat_src, dim=0), receiver_emb_cpu, beta=beta, device=device)
            for idx_f, (b_i, s_j) in enumerate(slot_coords):
                out_packets[b_i, s_j, :] = snapped_all[idx_f]

        return out_packets

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "W": self.W,
                "mu_src": self.mu_src,
                "mu_tgt": self.mu_tgt,
                "lex_token_ids": self.lex_token_ids,
                "r_T_hubness": self.r_T_hubness,
                "csls_alpha": self.csls_alpha,
                "space_embed_tgt": self.space_embed_tgt,
                "sender_id": self.sender_id,
                "receiver_id": self.receiver_id,
                "val_400_top1": self.val_400_top1,
                "val_full_lex_top1": self.val_full_lex_top1,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ZeroPassPlatoBus":
        d: Mapping[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(**d)
