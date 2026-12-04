"""Unit tests for plato_loop.translator_bus (.plato_bus zero-pass translator & serving economics)."""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn.functional as F

from plato_loop.translator_bus import (
    ZeroPassPlatoBus,
    apply_rms_norm_rows,
    compute_serving_economics,
)


def test_zero_pass_plato_bus_single_and_k_slot_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    n_vocab = 600
    d_src, d_tgt = 64, 96

    # Ground-truth latent manifold shared up to an unknown orthogonal transform + offset
    latent = F.normalize(torch.randn(n_vocab, d_src), dim=-1)
    q_orth, _ = torch.linalg.qr(torch.randn(d_tgt, d_src))  # [d_tgt, d_src]
    src_emb = latent * 3.0 + torch.randn(1, d_src) * 0.4
    tgt_emb = apply_rms_norm_rows(latent @ q_orth.T + 0.03 * torch.randn(n_vocab, d_tgt))

    words = [f"Word{i}" for i in range(n_vocab)]
    train_cal_n = 520  # Hold out 520..599 strictly unseen!
    bus = ZeroPassPlatoBus.fit_from_embeddings(
        sender_emb=src_emb,
        receiver_emb=tgt_emb,
        src_anchor_vecs=src_emb[:train_cal_n],
        tgt_anchor_vecs=tgt_emb[:train_cal_n],
        anchor_words=words[:train_cal_n],
        lex_token_ids=list(range(n_vocab)),
        lex_decoded_words=words,
        space_embed_tgt=tgt_emb[0],
        sender_id="mock-qwen",
        receiver_id="mock-inkling",
    )
    assert bus.val_400_top1 > 0.95
    assert bus.val_full_lex_top1 > 0.90

    # Strictly unseen items 540..579
    unseen_ids = list(range(540, 580))
    snapped, pred_ids = bus.snap_vectors(src_emb[unseen_ids], tgt_emb, beta=400.0)
    exact_acc = (pred_ids == torch.tensor(unseen_ids)).float().mean().item()
    assert exact_acc > 0.92, f"Expected >92% exact unseen snap, got {exact_acc}"
    cos_to_native = F.cosine_similarity(snapped, tgt_emb[unseen_ids], dim=-1).mean().item()
    assert cos_to_native > 0.98

    # K=4 multi-slot subword span packet test (1-token, 2-token, and 4-token entities)
    spans = [src_emb[[545]], src_emb[[550, 551]], src_emb[[560, 561, 562, 563]]]
    packets = bus.snap_k_slot_spans(spans, tgt_emb, k_slots=4, beta=400.0)
    assert packets.shape == (3, 4, d_tgt)
    # Leading unused slots on 1-token span equal `space_embed_tgt`
    assert torch.allclose(packets[0, 0], tgt_emb[0], atol=1e-5)
    assert F.cosine_similarity(packets[0, 3].unsqueeze(0), tgt_emb[[545]]).item() > 0.98
    assert F.cosine_similarity(packets[1, 2:], tgt_emb[[550, 551]], dim=-1).min().item() > 0.98

    saved = bus.save(tmp_path / "qwen_to_inkling.plato_bus")
    reloaded = ZeroPassPlatoBus.load(saved)
    assert reloaded.receiver_id == "mock-inkling"


def test_serving_economics_invariants() -> None:
    rep = compute_serving_economics(context_tokens=16384, query_tokens=64, decode_tokens=256, latent_slots=48)
    assert rep.prefill_flop_reduction_x > 18.0
    assert rep.prefill_kv_compression_x > 140.0
    assert rep.full_lifecycle_kv_compression_x > 40.0
    assert rep.max_concurrent_streams_plato_bus_8xh100 > 30 * rep.max_concurrent_streams_baseline_8xh100
    assert rep.annual_savings_usd > 1_000_000.0
