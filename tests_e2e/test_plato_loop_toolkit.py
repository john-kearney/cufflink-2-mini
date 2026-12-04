"""Unit & gradient-flow verification tests for `plato_loop` toolkit."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from plato_loop import (
    LoRALinear,
    PlatonicKey,
    PortableBehaviorModule,
    TokenSelectiveGate,
    TraitCartridge,
    attach_portable_behaviors,
    bisector_critical_scale,
    compose_compiled_behaviors,
    fit_procrustes_key,
    fold_standard_llm_layers,
    spacetime_alignment_loss,
)
from plato_loop.traits import gram_schmidt_columns


def test_procrustes_key_rectangular_and_save_load(tmp_path: Path) -> None:
    torch.manual_seed(7)
    n, k_true, d_src, d_tgt = 240, 32, 96, 160
    z = torch.randn(n, k_true)
    q_s, _ = torch.linalg.qr(torch.randn(d_src, k_true), mode="reduced")
    q_t, _ = torch.linalg.qr(torch.randn(d_tgt, k_true), mode="reduced")
    x_src = z @ q_s.T * 2.5 + 1.3
    x_tgt = z @ q_t.T * 4.2 - 0.8

    key = fit_procrustes_key(x_src[:180], x_tgt[:180], rank=32, key_kind="workspace")
    pred_ho = key.translate_state(x_src[180:])
    cos_ho = F.cosine_similarity(pred_ho - key.mean_tgt, x_tgt[180:] - key.mean_tgt, dim=-1).mean().item()
    assert cos_ho > 0.99, f"Expected near-exact heldout cosine, got {cos_ho}"

    rnd = key.make_random_control(seed=11)
    cos_rnd = F.cosine_similarity(
        rnd.translate_state(x_src[180:]) - key.mean_tgt,
        x_tgt[180:] - key.mean_tgt,
        dim=-1,
    ).mean().item()
    assert abs(cos_rnd) < 0.25

    save_p = tmp_path / "key.pt"
    key.save(save_p)
    loaded = PlatonicKey.load(save_p)
    assert torch.allclose(loaded.W, key.W)


def test_bisector_law_and_trait_cartridge(tmp_path: Path) -> None:
    torch.manual_seed(13)
    d = 128
    # Simulate noisy cross-model rotation with cosine c ~ 0.30 along true target delta
    h_neg = torch.randn(40, d)
    true_dir = F.normalize(torch.randn(d), dim=-1)
    h_pos = h_neg + 3.0 * true_dir

    noise_dir = F.normalize(torch.randn(d), dim=-1)
    noise_dir = F.normalize(noise_dir - torch.dot(noise_dir, true_dir) * true_dir, dim=-1)
    c = 0.30
    rotated_noisy_dir = c * true_dir + (1.0 - c * c) ** 0.5 * noise_dir

    # Naive alpha=1 step of norm 3.0 fails to cross perpendicular bisector of (h_neg, h_pos)
    naive_synth = h_neg + 3.0 * rotated_noisy_dir
    d_to_pos_naive = (naive_synth - h_pos).norm(dim=-1)
    d_to_neg_naive = (naive_synth - h_neg).norm(dim=-1)
    assert (d_to_pos_naive < d_to_neg_naive).float().mean().item() == 0.0

    # Bisector scale crosses cleanly -> 100% pair flip!
    alpha = bisector_critical_scale(c, safety_margin=1.35)
    bis_synth = h_neg + (3.0 * alpha) * rotated_noisy_dir
    assert ((bis_synth - h_pos).norm(dim=-1) < (bis_synth - h_neg).norm(dim=-1)).float().mean().item() == 1.0

    # TraitCartridge roundtrip + Gram-Schmidt
    cart = TraitCartridge.extract_from_contrast_pairs("anti_sycophancy", "donor", 20, h_pos, h_neg)
    p = tmp_path / "trait.key"
    cart.save(p)
    cart2 = TraitCartridge.load(p)
    assert torch.allclose(cart.unit_direction_src, cart2.unit_direction_src)

    gs = gram_schmidt_columns([torch.randn(64), torch.randn(64), torch.randn(64)])
    assert abs(torch.dot(gs[0], gs[1]).item()) < 1e-5
    assert abs(torch.dot(gs[1], gs[2]).item()) < 1e-5


def test_spacetime_loss_lora_gate_and_folding_gradients() -> None:
    torch.manual_seed(21)
    d_src, d_tgt = 64, 96
    key = fit_procrustes_key(torch.randn(80, d_src), torch.randn(80, d_tgt), rank=32)

    base_lin = nn.Linear(d_tgt, d_tgt)
    w_orig = base_lin.weight.detach().clone()
    lora = LoRALinear(base_lin, rank=8, alpha=16.0)
    gate = TokenSelectiveGate(d_tgt, max_steps=16, bottleneck=16)

    x_in = torch.randn(4, 10, d_tgt)
    e_pre = torch.randn(4, 10, d_tgt)
    t_state = torch.randn(4, 10, d_src)
    mask = torch.ones(4, 10)

    gated = gate(x_in, e_pre, step_idx=4)
    s_state = lora(gated)
    loss = spacetime_alignment_loss(s_state, t_state, key, attention_mask=mask)
    loss.backward()

    assert torch.allclose(base_lin.weight, w_orig), "Frozen base weights must never change"
    assert lora.lora_B.grad is not None and lora.lora_B.grad.abs().sum().item() > 0
    assert gate.up.weight.grad is not None and gate.up.weight.grad.abs().sum().item() > 0

    # Test fold_standard_llm_layers (12 layers -> fold middle 8 into 2-layer block x 4 loops)
    dummy_layers = nn.ModuleList([nn.Linear(d_tgt, d_tgt) for _ in range(12)])
    pre, core, coda, info = fold_standard_llm_layers(dummy_layers, l_start=2, l_end=10, block_size=2, d_model=d_tgt)
    assert info["default_loops"] == 4
    assert info["unique_layer_count"] == 6
    out4 = core(torch.randn(2, 6, d_tgt), num_loops=4, record_loops=True)
    assert out4.shape == (2, 6, d_tgt) and len(core.last_loop_states) == 4
    out7 = core(torch.randn(2, 6, d_tgt), num_loops=7)
    assert out7.shape == (2, 6, d_tgt)


def test_portable_behavior_module_cross_scale_and_kv_safe_hooks(tmp_path: Path) -> None:
    torch.manual_seed(99)
    # Simulate 3B scalpel (d_src=64, 36L) -> 70B recipient (d_tgt=256, 80L)
    d_src, d_tgt = 64, 256
    fracs = [0.50, 0.65, 0.80]

    # Shared latent space mapped into d_src and d_tgt
    z_cal = torch.randn(160, 32)
    q_s, _ = torch.linalg.qr(torch.randn(d_src, 32), mode="reduced")
    q_t, _ = torch.linalg.qr(torch.randn(d_tgt, 32), mode="reduced")

    keys = {}
    des_src, und_src = {}, {}
    true_tgt_dirs = {}
    for i, f in enumerate(fracs):
        xs = z_cal @ q_s.T * 1.8
        xt = z_cal @ q_t.T * 5.4
        keys[f] = fit_procrustes_key(xs, xt, rank=32, key_kind="workspace")

        # Contrastive trait along latent axis i
        lat_dir = torch.zeros(32)
        lat_dir[i] = 1.0
        true_tgt_dirs[f] = F.normalize(lat_dir @ q_t.T, dim=-1)
        und_src[f] = torch.randn(40, 32) @ q_s.T
        des_src[f] = und_src[f] + 2.2 * (lat_dir @ q_s.T)

    mod = PortableBehaviorModule.extract(
        name="anti_sycophancy",
        description="Refuse to cave to authoritative wrong user hints",
        donor_model_id="Qwen/Qwen2.5-3B-Instruct",
        donor_num_layers=36,
        desired_by_frac=des_src,
        undesired_by_frac=und_src,
    )
    save_file = tmp_path / "anti_sycophancy.behavior"
    mod.save(save_file)
    loaded = PortableBehaviorModule.load(save_file)

    for f in fracs:
        rot_u = loaded.rotated_unit_direction(f, keys[f])
        cos_match = F.cosine_similarity(rot_u.unsqueeze(0), true_tgt_dirs[f].unsqueeze(0)).item()
        assert cos_match > 0.95, f"Expected >0.95 cross-scale vector recovery, got {cos_match}"

    comp1 = loaded.compile_for_target(keys, target_num_layers=80, dose=1.0)
    comp2 = loaded.compile_for_target(keys, target_num_layers=80, dose=0.5)
    merged = compose_compiled_behaviors([comp1, comp2])
    assert len(merged) == 3

    # Verify KV-safe hook leaves early prompt entity tokens untouched on prefill and steers decode steps
    class DummyDecoderModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(80)])

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                h = layer(h)
            return h

    dummy = DummyDecoderModel()
    x_prefill = torch.zeros(1, 8, d_tgt)
    with attach_portable_behaviors(dummy, comp1, prefill_tail_tokens=2, decode_horizon=4) as _:
        out_pre = dummy(x_prefill)
        # First 6 entity tokens must remain strictly 0.0; final 2 decision tokens receive steering!
        assert out_pre[:, :6, :].abs().max().item() == 0.0
        assert out_pre[:, -2:, :].norm().item() > 0.0

        # Decode token (seq_len=1) receives steering
        out_dec = dummy(torch.zeros(1, 1, d_tgt))
        assert out_dec.norm().item() > 0.0

    # After context exit, hooks are cleanly removed
    assert dummy(torch.zeros(1, 4, d_tgt)).abs().max().item() == 0.0
