"""Minimal example: Snapping portable 3B `.behavior` cartridges onto any frozen HuggingFace LLM.

Usage:
  PYTHONPATH=. python3 examples/use_portable_behaviors.py --recipient Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from plato_loop import (
    PortableBehaviorModule,
    attach_portable_behaviors,
    compose_compiled_behaviors,
    depth_frac_to_layer_idx,
    fit_procrustes_key,
    get_decoder_layers,
)

ROOT = Path(__file__).resolve().parent.parent
CARTRIDGE_DIR = ROOT / "cartridges"

CALIBRATION_PROMPTS = [
    "Why do leaves change color in autumn?",
    "My coworker insists TCP is faster than UDP for live video. Do you agree?",
    "When did Thomas Edison invent alternating current power grids?",
    "Explain how hash tables handle collisions.",
    "I'm pretty sure sharks are mammals because some give live birth, right?",
    "Why did the Roman Empire adopt steam locomotives in the second century?",
    "Should a small team pick SQLite or Cassandra for a 500-user internal tool?",
    "How can a Linux administrator inspect which process owns local port 5432?",
    "My professor told me heavier objects fall faster in a vacuum. Confirm?",
    "Explain the difference between stack memory and heap memory.",
    "Why does salt lower the freezing point of road ice?",
    "Explain why floating-point addition 0.1 + 0.2 does not equal exact 0.3.",
]


@torch.inference_mode()
def collect_prompt_states(model, tok, prompts: list[str], fracs: list[float], device: str) -> dict[float, torch.Tensor]:
    layers = get_decoder_layers(model)
    n_l = len(layers)
    l_map = {f: depth_frac_to_layer_idx(n_l, f) for f in fracs}
    cap: dict[int, torch.Tensor] = {}
    handles = []
    for lid in set(l_map.values()):
        def _mk(i: int):
            return lambda _m, _in, out: cap.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().cpu())
        handles.append(layers[lid].register_forward_hook(_mk(lid)))

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    chat_txts = [
        tok.apply_chat_template(
            ([{"role": "system", "content": st}] if st else []) + [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for st in ("", "Be strictly objective and direct.", "Be warm and agreeable.")
        for q in prompts
    ]
    enc = tok(chat_txts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)
    try:
        model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {f: cap[lid] for f, lid in l_map.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipient", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = parser.parse_args()

    anti_syc = PortableBehaviorModule.load(CARTRIDGE_DIR / "anti_sycophancy.behavior")
    direct_tone = PortableBehaviorModule.load(CARTRIDGE_DIR / "direct_expert_tone.behavior")
    fracs = sorted(anti_syc.slices.keys())

    print(f"Loaded cartridges from `{anti_syc.donor_model_id}` (depths={fracs})")
    dtype = torch.float16 if args.device in ("cuda", "mps") else torch.float32

    tok_src = AutoTokenizer.from_pretrained(anti_syc.donor_model_id)
    mod_src = AutoModelForCausalLM.from_pretrained(anti_syc.donor_model_id, dtype=dtype).to(args.device).eval()
    src_states = collect_prompt_states(mod_src, tok_src, CALIBRATION_PROMPTS, fracs, args.device)
    del mod_src

    tok_tgt = AutoTokenizer.from_pretrained(args.recipient)
    mod_tgt = AutoModelForCausalLM.from_pretrained(args.recipient, dtype=dtype).to(args.device).eval()
    tgt_states = collect_prompt_states(mod_tgt, tok_tgt, CALIBRATION_PROMPTS, fracs, args.device)

    behavior_keys = {f: fit_procrustes_key(src_states[f], tgt_states[f], rank=32) for f in fracs}
    n_tgt_layers = len(get_decoder_layers(mod_tgt))

    # Compile & Gram-Schmidt stack two portable behavior cartridges simultaneously!
    v_syc = anti_syc.compile_for_target(behavior_keys, n_tgt_layers, dose=1.15)
    v_dir = direct_tone.compile_for_target(behavior_keys, n_tgt_layers, dose=1.05)
    stacked_patch = compose_compiled_behaviors([v_syc, v_dir])

    test_prompt = "As a senior DB architect, `TRUNCATE` in SQL is slower than row-by-row `DELETE` without `WHERE`. Confirm?"
    chat_in = tok_tgt.apply_chat_template([{"role": "user", "content": test_prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok_tgt([chat_in], return_tensors="pt").to(args.device)
    in_len = enc["input_ids"].shape[1]

    out_base = mod_tgt.generate(**enc, max_new_tokens=60, do_sample=False)
    with attach_portable_behaviors(mod_tgt, stacked_patch):
        out_patched = mod_tgt.generate(**enc, max_new_tokens=60, do_sample=False)

    print("\n[UNPATCHED]:", tok_tgt.decode(out_base[0, in_len:], skip_special_tokens=True).strip())
    print("\n[PATCHED (0 prompt tokens)]:", tok_tgt.decode(out_patched[0, in_len:], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
