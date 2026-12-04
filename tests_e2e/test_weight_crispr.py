"""End-to-end tests for Zero-Hook Weight CRISPR PEFT LoRA compilation & Pharmacology Atlas."""

from __future__ import annotations

import copy
from pathlib import Path

from peft import PeftModel
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from plato_loop import (
    DrugPrescription,
    compile_prescription_to_lora_layers,
    compute_pharmacology_atlas,
    export_peft_lora_adapter,
    fold_lora_permanently_into_linear_weights,
)


def test_zero_hook_peft_lora_and_permanent_fold(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base_model = LlamaForCausalLM(cfg).eval()
    folded_copy = copy.deepcopy(base_model).eval()

    # Build synthetic structured calibration set where boundary, mid-prompt, and closed-form activate distinct SwiGLU features
    d_m, d_ff = 64, 160
    sig_boundary = F.normalize(torch.randn(d_ff), dim=-1)
    sig_mid = F.normalize(torch.randn(d_ff), dim=-1)
    sig_closed = F.normalize(torch.randn(d_ff), dim=-1)
    sig_domain = F.normalize(torch.randn(d_m), dim=-1)

    h_open = 0.25 * torch.randn(48, d_m) + 1.5 * sig_domain.unsqueeze(0)
    a_open = 0.20 * torch.randn(48, d_ff) + 2.5 * sig_boundary.unsqueeze(0)
    a_mid = 0.20 * torch.randn(96, d_ff) + 2.0 * sig_mid.unsqueeze(0)
    a_closed = 0.20 * torch.randn(24, d_ff) + 2.0 * sig_closed.unsqueeze(0)
    mu_raw = torch.zeros(d_m)

    calib = {
        1: {
            "h_open_last": h_open,
            "a_open_last": a_open,
            "a_mid_prompt": a_mid,
            "a_closed_last": a_closed,
            "mu_raw": mu_raw,
        },
        2: {
            "h_open_last": h_open,
            "a_open_last": a_open,
            "a_mid_prompt": a_mid,
            "a_closed_last": a_closed,
            "mu_raw": mu_raw,
        },
    }

    rx = [
        DrugPrescription(
            name="brutal_critic",
            dose=1.0,
            u_edit_tgt={1: F.normalize(torch.randn(d_m), dim=-1), 2: F.normalize(torch.randn(d_m), dim=-1)},
            u_cond_tgt={1: sig_domain, 2: sig_domain},
            calibrated_span={1: 1.8, 2: 1.8},
        ),
        DrugPrescription(
            name="terse_expert",
            dose=0.8,
            u_edit_tgt={1: F.normalize(torch.randn(d_m), dim=-1), 2: F.normalize(torch.randn(d_m), dim=-1)},
            u_cond_tgt={1: sig_domain, 2: sig_domain},
            calibrated_span={1: 1.5, 2: 1.5},
        ),
    ]

    compiled = compile_prescription_to_lora_layers(rx, [1, 2], calib, orthogonalize_edits=True)
    assert set(compiled.keys()) == {1, 2}
    for cl in compiled.values():
        assert cl.lora_A.shape == (2, d_ff)
        assert cl.lora_B.shape == (d_m, 2)
        assert all(lp > 0.75 for lp in cl.loo_pos_readout)
        assert all(ln < 0.20 for ln in cl.loo_null_readout)

    # Export to standard PEFT directory (float32 for exact numerical comparison against permanent fold)
    lora_dir = export_peft_lora_adapter(compiled, tmp_path / "rx_lora", "dummy/tiny-llama", dtype=torch.float32)
    assert (lora_dir / "adapter_model.safetensors").exists()
    assert (lora_dir / "adapter_config.json").exists()

    # Load via 100% vanilla HuggingFace PEFT with ZERO forward hooks!
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir)).eval()
    total_hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in peft_model.modules())
    assert total_hooks == 0, f"Expected 0 hooks on PeftModel, got {total_hooks}"

    # Fold permanently into `folded_copy` weights and verify bit-level match!
    fold_lora_permanently_into_linear_weights(folded_copy, compiled)
    inp = torch.randint(1, 200, (2, 10))
    with torch.no_grad():
        logits_peft = peft_model(inp).logits
        logits_fold = folded_copy(inp).logits
    max_diff = float((logits_peft - logits_fold).abs().max().item())
    assert max_diff < 1e-4, f"PEFT vs permanent weight fold mismatch: {max_diff}"


def test_pharmacology_atlas_classifications() -> None:
    u1 = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0]), dim=-1)
    u2 = F.normalize(torch.tensor([0.0, 1.0, 0.0, 0.0]), dim=-1)
    u3 = F.normalize(torch.tensor([-0.85, 0.1, 0.0, 0.0]), dim=-1)
    atlas = compute_pharmacology_atlas({"brutal_critic": u1, "terse_expert": u2, "diplomatic_empathy": u3})
    by_pair = {(p["drug_a"], p["drug_b"]): p["classification"] for p in atlas["pairwise_interactions"]}
    assert by_pair[("brutal_critic", "terse_expert")] == "orthogonal_compatible"
    assert by_pair[("brutal_critic", "diplomatic_empathy")] == "antagonistic_collision"
