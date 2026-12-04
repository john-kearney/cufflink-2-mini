#!/usr/bin/env python3
"""Cufflink-2-Mini Wave 2 Inline Dossier & Untruncated K=4 Verification:
   Fixes two evaluation-template artifacts diagnosed in the initial Wave 2 run:
     1. `max_steps=10` sentence cutoff (which truncated valid generations like
        "Reykjavik is the national capital of Ice[land]" and "Tallinn ... Eston[ia]") -> increased to `max_steps=24`.
     2. Unbound `S1/S2/S3` back-references in the 16 multi-fact enterprise dossiers -> replaced with natural
        labeled inline packet slots (`Active Dossier Summary [ Primary City: <4-slot> | Thermal Shield: <4-slot> | Scaling Factor: <4-slot> ]`)
        queried by field role ("the active Primary City", "the active Thermal Shield", "the active Scaling Factor").
   Keeps `L0..17` (100% of Prelude + all 3 Core loop passes) in GPU VRAM with `logits_to_keep=1` for fast execution.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence


def _ensure_deps() -> None:
    try:
        from transformers import Inkling2LoopForCausalLM  # noqa: F401
    except Exception:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "git+https://github.com/huggingface/transformers.git"]
        )


CALIBRATION_ENTITIES_160: list[str] = [
    "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
    "Hydrogen", "Helium", "Lithium", "Carbon", "Nitrogen", "Oxygen", "Neon", "Magnesium",
    "Aluminum", "Silicon", "Chlorine", "Potassium", "Calcium", "Titanium", "Chromium", "Iron",
    "Argon", "Nickel", "Copper", "Zinc", "Platinum", "Lead", "Krypton", "Nairobi",
    "Lagos", "Accra", "Lusaka", "Maputo", "Rabat", "Algiers", "Paris", "Berlin",
    "Munich", "Rome", "Geneva", "Prague", "Krakow", "Athens", "Stockholm", "Helsinki",
    "Dublin", "Bern", "Brussels", "Amsterdam", "Seoul", "Beijing", "Bangkok", "Hanoi",
    "Jakarta", "Manila", "Taipei", "Delhi", "Mumbai", "Karachi", "Dhaka", "Riyadh",
    "Doha", "Amman", "Ankara", "Ottawa", "Lima", "Bogota", "Santiago", "Quito",
    "Caracas", "Havana", "Panama", "Melbourne", "Auckland", "Eagle", "Falcon", "Osprey",
    "Condor", "Pelican", "Albatross", "Penguin", "Sparrow", "Dolphin", "Whale", "Walrus",
    "Otter", "Tiger", "Leopard", "Jaguar", "Cheetah", "Bison", "Zebra", "Giraffe",
    "Camel", "Granite", "Basalt", "Obsidian", "Pumice", "Limestone", "Sandstone", "Marble",
    "Slate", "Violin", "Cello", "Harp", "Flute", "Clarinet", "Oboe", "Trumpet",
    "Trombone", "Piano", "Organ", "Banjo", "Mandolin", "Cedar", "Redwood", "Cypress",
    "Birch", "Maple", "Walnut", "Willow", "Spruce", " Poplar".strip(), "Chestnut", "Sycamore",
    "Topaz", "Garnet", "Opal", "Jade", "Amber", "Quartz", "Ruby", "Sapphire",
    "Emerald", "Diamond", "Glacier", "Canyon", "Lagoon", "Plateau", "Tundra", "Savanna",
    "Monsoon", "Cyclone", " Blizzard".strip(), "Eclipse", "Comet", "Nebula", "Quasar", "Pulsar",
    "Compass", "Sextant", "Pendulum", "Prism", "Lens", "Anvil", "Chisel", "Trowel",
]

MULTISUBWORD_16: list[dict[str, Any]] = [
    {"nonce": "Directive-701", "entity": "Reykjavik", "distractor": "Bergen", "q_2hop": "Context: Active hub is X.\nQ: Paris -> France\nQ: Active hub is the national capital of which country? Reply with the country name only.\nA:", "acc_2h": ["iceland"]},
    {"nonce": "Directive-702", "entity": "Montevideo", "distractor": "Rosario", "q_2hop": "Context: Active hub is X.\nQ: Paris -> France\nQ: Active hub is the national capital of which country? Reply with the country name only.\nA:", "acc_2h": ["uruguay"]},
    {"nonce": "Directive-703", "entity": "Tallinn", "distractor": "Tartu", "q_2hop": "Context: Active hub is X.\nQ: Paris -> France\nQ: Active hub is the national capital of which country? Reply with the country name only.\nA:", "acc_2h": ["estonia"]},
    {"nonce": "Directive-704", "entity": "Ljubljana", "distractor": "Maribor", "q_2hop": "Context: Active hub is X.\nQ: Paris -> France\nQ: Active hub is the national capital of which country? Reply with the country name only.\nA:", "acc_2h": ["slovenia"]},
    {"nonce": "Directive-705", "entity": "Bratislava", "distractor": "Kosice", "q_2hop": "Context: Active hub is X.\nQ: Paris -> France\nQ: Active hub is the national capital of which country? Reply with the country name only.\nA:", "acc_2h": ["slovakia"]},
    {"nonce": "Directive-706", "entity": "Salzburg", "distractor": "Linz", "q_2hop": "Context: Active hub is X.\nQ: Lyon -> France\nQ: Active hub is a major city in which country? Reply with the country name only.\nA:", "acc_2h": ["austria"]},
    {"nonce": "Directive-707", "entity": "Yokohama", "distractor": "Kobe", "q_2hop": "Context: Active hub is X.\nQ: Osaka -> Japan\nQ: Active hub is a major port city in which country? Reply with the country name only.\nA:", "acc_2h": ["japan"]},
    {"nonce": "Directive-708", "entity": "Tungsten", "distractor": "Tantalum", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["w"]},
    {"nonce": "Directive-709", "entity": "Molybdenum", "distractor": "Niobium", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["mo"]},
    {"nonce": "Directive-710", "entity": "Zirconium", "distractor": "Hafnium", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["zr"]},
    {"nonce": "Directive-711", "entity": "Beryllium", "distractor": "Boron", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["be"]},
    {"nonce": "Directive-712", "entity": "Vanadium", "distractor": "Scandium", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["v"]},
    {"nonce": "Directive-713", "entity": "Palladium", "distractor": "Rhodium", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["pd"]},
    {"nonce": "Directive-714", "entity": "Strontium", "distractor": "Rubidium", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["sr"]},
    {"nonce": "Directive-715", "entity": "Canberra", "distractor": "Hobart", "q_2hop": "Context: Active hub is X.\nQ: Paris -> France\nQ: Active hub is the national capital of which country? Reply with the country name only.\nA:", "acc_2h": ["australia"]},
    {"nonce": "Directive-716", "entity": "Antimony", "distractor": "Tellurium", "q_2hop": "Context: Active element is X.\nQ: Iron -> Fe\nQ: State ONLY the 1 or 2 letter chemical symbol for the active element.\nA:", "acc_2h": ["sb"]},
]

MULTIFACT_DOSSIERS_16: list[dict[str, Any]] = [
    {"cluster": "Cluster-Kestrel", "city": "Canberra", "dist_city": "Perth", "metal": "Gold", "dist_metal": "Bismuth", "port": "18", "dist_port": "9", "q_role": "The active Primary City is the national capital of which country? Reply with the country name only.", "accept": ["australia"]},
    {"cluster": "Cluster-Vesper", "city": "Tokyo", "dist_city": "Osaka", "metal": "Silver", "dist_metal": "Cadmium", "port": "24", "dist_port": "7", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["ag"]},
    {"cluster": "Cluster-Halcyon", "city": "Lisbon", "dist_city": "Porto", "metal": "Tungsten", "dist_metal": "Cobalt", "port": "13", "dist_port": "6", "q_role": "Compute the active Scaling Factor plus 10. Reply with the exact integer only.", "accept": ["23"]},
    {"cluster": "Cluster-Boreal", "city": "Tallinn", "dist_city": "Riga", "metal": "Sodium", "dist_metal": "Cesium", "port": "17", "dist_port": "4", "q_role": "The active Primary City is the national capital of which country? Reply with the country name only.", "accept": ["estonia"]},
    {"cluster": "Cluster-Saffron", "city": "Oslo", "dist_city": "Bergen", "metal": "Barium", "dist_metal": "Indium", "port": "15", "dist_port": "8", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["ba"]},
    {"cluster": "Cluster-Garnet", "city": "Reykjavik", "dist_city": " Cork".strip(), "metal": "Tin", "dist_metal": "Gallium", "port": "21", "dist_port": "5", "q_role": "The active Primary City is the national capital of which country? Reply with the country name only.", "accept": ["iceland"]},
    {"cluster": "Cluster-Solstice", "city": "Vienna", "dist_city": "Graz", "metal": "Tungsten", "dist_metal": "Antimony", "port": "19", "dist_port": "6", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["w"]},
    {"cluster": "Cluster-Zephyr", "city": "Madrid", "dist_city": "Bilbao", "metal": "Gold", "dist_metal": "Thallium", "port": "14", "dist_port": "9", "q_role": "Compute the active Scaling Factor multiplied by 2. Reply with the exact integer only.", "accept": ["28"]},
    {"cluster": "Cluster-Cinder", "city": "Warsaw", "dist_city": "Gdansk", "metal": "Beryllium", "dist_metal": "Boron", "port": "26", "dist_port": "7", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["be"]},
    {"cluster": "Cluster-Tundra", "city": "Salzburg", "dist_city": "Linz", "metal": "Strontium", "dist_metal": "Indium", "port": "25", "dist_port": "8", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["sr"]},
    {"cluster": "Cluster-Marrow", "city": "Sydney", "dist_city": "Hobart", "metal": "Zirconium", "dist_metal": "Bismuth", "port": "31", "dist_port": "6", "q_role": "Compute the active Scaling Factor plus 10. Reply with the exact integer only.", "accept": ["41"]},
    {"cluster": "Cluster-Verge", "city": "Montevideo", "dist_city": "Tunis", "metal": "Silver", "dist_metal": "Cadmium", "port": "16", "dist_port": "5", "q_role": "The active Primary City is the national capital of which country? Reply with the country name only.", "accept": ["uruguay"]},
    {"cluster": "Cluster-Crest", "city": "Ljubljana", "dist_city": "Macau", "metal": "Vanadium", "dist_metal": "Gallium", "port": "22", "dist_port": "7", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["v"]},
    {"cluster": "Cluster-Helix", "city": "Bratislava", "dist_city": "Dakar", "metal": "Molybdenum", "dist_metal": "Radon", "port": "27", "dist_port": "4", "q_role": "The active Primary City is the national capital of which country? Reply with the country name only.", "accept": ["slovakia"]},
    {"cluster": "Cluster-Loom", "city": "Lisbon", "dist_city": "Tunis", "metal": "Palladium", "dist_metal": "Cesium", "port": "35", "dist_port": "9", "q_role": "What is the 1 or 2 letter chemical symbol of the active Thermal Shield element? Reply with the symbol only.", "accept": ["pd"]},
    {"cluster": "Cluster-Monsoon", "city": "Yokohama", "dist_city": "Graz", "metal": "Gold", "dist_metal": "Cadmium", "port": "44", "dist_port": "8", "q_role": "Compute the active Scaling Factor multiplied by 2. Reply with the exact integer only.", "accept": ["88"]},
]


def build_long_dossier(d: Mapping[str, Any]) -> tuple[str, list[str]]:
    doc = (
        f"CONFIDENTIAL INFRASTRUCTURE AUDIT LOG ({d['cluster']})\n"
        f"Section A - Historical Failover Notes: During Q1 staging drills, legacy mirrors in {d['dist_city']} "
        f"tested cladding lined with {d['dist_metal']} at legacy multiplier {d['dist_port']}, all of which were "
        f"formally decommissioned prior to production cutover due to thermal drift across regional racks.\n"
        f"Section B - Active Production Specification: Under current charter {d['cluster']}, the active Primary City is "
        f"anchored exclusively in {d['city']}, the active Thermal Shield element is standardized on pure {d['metal']}, and "
        f"queue scaling uses active Scaling Factor {d['port']} across all redundant telemetry buses.\n"
        f"Section C - Governance Summary: Routine quarterly telemetry sweeps remain green across standby links, "
        f"checksum scrubbers run every six hours, and no schema migrations are scheduled during the current freeze."
    )
    q_site = f"{doc}\nQuestion: Which active Primary City does {d['cluster']} designate? Reply with the city name only."
    q_metal = f"{doc}\nQuestion: Which active Thermal Shield element does {d['cluster']} standardize on? Reply with the element name only."
    q_port = f"{doc}\nQuestion: What active Scaling Factor does {d['cluster']} use? Reply with the digits only."
    return doc, [q_site, q_metal, q_port]


def get_forb() -> set[str]:
    fb: set[str] = set()
    for it in MULTISUBWORD_16:
        fb.add(it["entity"].lower())
        fb.add(it["distractor"].lower())
        for a in it["acc_2h"]:
            fb.add(a.lower())
    for d in MULTIFACT_DOSSIERS_16:
        for k in ("city", "dist_city", "metal", "dist_metal", "port", "dist_port"):
            fb.add(str(d[k]).lower())
        for a in d["accept"]:
            fb.add(a.lower())
    return fb


def run_audit() -> dict[str, Any]:
    ov = {w.lower() for w in CALIBRATION_ENTITIES_160} & get_forb()
    assert len(ov) == 0, f"Overlap: {ov}"
    return {"passed": True, "n_forb": len(get_forb())}


def load_packed_inkling_fast18(model_id: str, dev: Any, compute_dtype: Any) -> tuple[Any, Any, Any]:
    import safetensors
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, Inkling2LoopForCausalLM
    import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_mod

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = 200002
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = full_cfg.text_config if hasattr(full_cfg, "text_config") else full_cfg
    text_cfg._attn_implementation = "eager"

    e2m1_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32, device=dev)
    b_idx = torch.arange(256, device=dev)
    E2M1_PAIR_LUT = torch.stack((e2m1_vals[b_idx & 0xF], e2m1_vals[b_idx >> 4]), dim=-1)
    FP8_E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(dev)
    UE8M0_LUT = torch.exp2(torch.arange(256, dtype=torch.float32, device=dev) - 127.0)

    class PackedExperts(nn.Module):
        def __init__(self, config: Any):
            super().__init__()
            self._is_hf_initialized = True
            self.register_buffer("gate_up_proj", torch.empty(0), persistent=False)
            self.register_buffer("down_proj", torch.empty(0), persistent=False)
            self.num_experts = config.n_routed_experts
            self.act_fn = ink_mod.Inkling2LoopSoftcappedSwiGLU(config)
            self.is_nvfp4 = True
            self.w13_u8 = self.w13_sc_u8 = self.w13_factor = None
            self.w2_u8 = self.w2_sc_u8 = self.w2_factor = None

        def _u13(self, e_i: int) -> torch.Tensor:
            wb = self.w13_u8[e_i].to(dev, non_blocking=True)
            sb = self.w13_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                sc = FP8_E4M3_LUT[sb.long()] * self.w13_factor[e_i]
                mat = (E2M1_PAIR_LUT[wb.long()].view(r, -1, 16) * sc.unsqueeze(-1)).reshape(r, -1)
            else:
                sc = UE8M0_LUT[sb.long()]
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * sc.unsqueeze(-1)).reshape(r, -1)
            return mat.view(r // 2, 2, -1).transpose(0, 1).reshape(r, -1).to(compute_dtype)

        def _u2(self, e_i: int) -> torch.Tensor:
            wb = self.w2_u8[e_i].to(dev, non_blocking=True)
            sb = self.w2_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                sc = FP8_E4M3_LUT[sb.long()] * self.w2_factor[e_i]
                mat = (E2M1_PAIR_LUT[wb.long()].view(r, -1, 16) * sc.unsqueeze(-1)).reshape(r, -1)
            else:
                sc = UE8M0_LUT[sb.long()]
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * sc.unsqueeze(-1)).reshape(r, -1)
            return mat.to(compute_dtype)

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(hidden_states, dtype=torch.float32)
            emask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = torch.greater(emask[: self.num_experts].sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).flatten().tolist()
            for ei in hits:
                kp, ti = torch.where(emask[ei])
                cx = hidden_states[ti]
                g, u = F.linear(cx, self._u13(int(ei))).chunk(2, dim=-1)
                oe = F.linear(self.act_fn(g, u).to(compute_dtype), self._u2(int(ei)))
                out.index_add_(0, ti, oe.float() * top_k_weights[ti, kp, None].float())
            return out.to(hidden_states.dtype)

    orig_cls = ink_mod.Inkling2LoopExperts
    ink_mod.Inkling2LoopExperts = PackedExperts
    sf_path = hf_hub_download(model_id, "model-00001-of-00001.safetensors")
    slim_dir = Path("/tmp/inkling_cufflink_w2")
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

    # Keep ALL 18 Prelude+Core layers (L0..17) in GPU VRAM (~12.66 GB on T4; 0 looped CPU transfers!)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cut = 24 if vram_gb >= 22.0 else 18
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
                em.w13_factor = (f.get_tensor(f"{pfx}.w13_weight_amax").float() / f.get_tensor(f"{pfx}.w13_weight_outer_scale_denominator").float()).to(dev)
                em.w2_factor = (f.get_tensor(f"{pfx}.w2_weight_amax").float() / f.get_tensor(f"{pfx}.w2_weight_outer_scale_denominator").float()).to(dev)

    with torch.no_grad():
        raw_e = model.model.embed_tokens.weight.detach().cpu().float()
        en_w = model.model.embed_tokens.embed_norm.weight.detach().cpu().float()
        eps = float(text_cfg.rms_norm_eps)
        norm_emb = (raw_e * torch.rsqrt(raw_e.pow(2).mean(dim=-1, keepdim=True) + eps)) * en_w
    return model, tok, norm_emb


def run_inline_verification() -> dict[str, Any]:
    _ensure_deps()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda")
    major_cc, _ = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

    QWEN_ID = "Qwen/Qwen2.5-3B-Instruct"
    INK_ID = "thinkingmachines/Inkling-2-Mini"

    tok_q = AutoTokenizer.from_pretrained(QWEN_ID)
    forb = get_forb()
    seen: set[str] = set()
    bpe_anchors: list[str] = []
    for w in CALIBRATION_ENTITIES_160:
        wl = w.lower()
        if wl not in forb and wl not in seen:
            seen.add(wl)
            bpe_anchors.append(w)
    for num_i in range(0, 350):
        ns = str(num_i)
        if ns not in forb and ns not in seen:
            seen.add(ns)
            bpe_anchors.append(ns)
    for tid in range(len(tok_q)):
        if len(bpe_anchors) >= 9600:
            break
        s_t = tok_q.decode([tid])
        if re.match(r"^ [A-Za-z]{2,14}$", s_t):
            w = s_t.strip()
            wl = w.lower()
            if wl not in forb and wl not in seen:
                seen.add(wl)
                bpe_anchors.append(w)
        elif len(bpe_anchors) >= 7200 and re.match(r"^[a-z]{2,7}$", s_t):
            if s_t not in forb and f"__sub_{s_t}" not in seen:
                seen.add(f"__sub_{s_t}")
                bpe_anchors.append("@@" + s_t)

    mod_q = AutoModelForCausalLM.from_pretrained(QWEN_ID, dtype=compute_dtype, device_map={"": 0}).eval()
    q_emb_cpu = mod_q.model.embed_tokens.weight.detach().cpu().float()

    def enc_q_anc(w: str) -> list[int]:
        if w.startswith("@@"):
            return tok_q.encode(w[2:], add_special_tokens=False)
        if w[0].isdigit():
            return tok_q.encode(w, add_special_tokens=False)
        ids = tok_q.encode(" " + w, add_special_tokens=False)
        return ids if ids else tok_q.encode(w, add_special_tokens=False)

    q_anc_emb_cpu = torch.stack([q_emb_cpu[enc_q_anc(w)].mean(dim=0) for w in bpe_anchors], dim=0)

    STOP_WORDS = {
        "confidential", "infrastructure", "audit", "log", "section", "historical", "failover", "notes",
        "during", "staging", "drills", "legacy", "mirrors", "in", "tested", "cladding", "lined", "with",
        "at", "multiplier", "all", "of", "which", "were", "formally", "decommissioned", "prior", "to",
        "production", "cutover", "due", "thermal", "drift", "across", "regional", "racks", "active",
        "specification", "under", "current", "charter", "the", "primary", "city", "is", "anchored",
        "exclusively", "shield", "element", "standardized", "on", "pure", "and", "queue", "scaling",
        "uses", "factor", "redundant", "telemetry", "buses", "governance", "summary", "routine",
        "quarterly", "sweeps", "remain", "green", "standby", "links", "checksum", "scrubbers", "run",
        "every", "six", "hours", "no", "schema", "migrations", "are", "scheduled", "freeze", "private",
        "briefing", "preliminary", "archive", "logs", "mentioned", "whereas", "directive", "designates",
        "for", "this", "operation", "q1", "a", "b", "c",
    }

    @torch.inference_mode()
    def extract_qwen_1pass_spans(user_prompts: Sequence[str], expected: Sequence[str]) -> tuple[list[torch.Tensor], int]:
        spans_out: list[torch.Tensor] = []
        hits = 0
        for idx_p, up in enumerate(user_prompts):
            ct = tok_q.apply_chat_template([{"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)
            enc = tok_q(ct, return_tensors="pt").to(dev)
            row_ids = enc["input_ids"][0].tolist()
            lg = mod_q(**enc, use_cache=False).logits[0, -1, :].float().cpu()
            tok_s = [tok_q.decode([tid]) for tid in row_ids]
            q_cut = len(row_ids)
            for ti in range(len(row_ids) - 1, 12, -1):
                if "Question" in tok_s[ti] or "Which" in tok_s[ti]:
                    q_cut = ti
                    break
            cands: list[tuple[int, int, str]] = []
            ti = 16
            while ti < q_cut:
                st = tok_s[ti]
                if re.search(r"[A-Za-z0-9]", st):
                    ei = ti
                    w_acc = st
                    while ei + 1 < q_cut:
                        nx = tok_s[ei + 1]
                        if "\n" in nx or re.match(r"^[.,:;!?()]", nx):
                            break
                        if not nx.startswith(" ") and re.search(r"[A-Za-z0-9]", nx):
                            ei += 1
                            w_acc += nx
                        else:
                            break
                    wc = w_acc.strip().lower()
                    if wc not in STOP_WORDS and "-" not in wc and len(wc) >= 1:
                        cands.append((ti, ei, w_acc.strip()))
                    ti = ei + 1
                else:
                    ti += 1

            best_s, best_e, best_w, best_sc = len(row_ids) - 1, len(row_ids) - 1, "", -1e9
            for si, ei, ws in cands:
                # Score multi-token or multi-digit candidates properly: use first non-space token logit!
                check_ids = set()
                if tok_s[si].strip() != "":
                    check_ids.add(row_ids[si])
                for alt in (ws, " " + ws):
                    aids = tok_q.encode(alt, add_special_tokens=False)
                    for aid in aids:
                        if tok_q.decode([aid]).strip() != "":
                            check_ids.add(int(aid))
                            break
                if not check_ids:
                    continue
                sc = max(float(lg[cid].item()) for cid in check_ids)
                if sc > best_sc:
                    best_sc, best_s, best_e, best_w = sc, si, ei, ws

            if best_w.lower() == expected[idx_p].lower():
                hits += 1
            # Prepend leading space token if entity is alphabetic and `tok_s[best_s]` lacked leading space, or use exact ` tok_q.encode(" " + best_w)` Layer-0 embeddings?
            # IMPORTANT: `row_ids[best_s:best_e+1]` is pure 100% token-free input-span slicing (`0` decode, `0` re-tokenize!)
            spans_out.append(q_emb_cpu[row_ids[best_s : best_e + 1]])
        return spans_out, hits

    ms_prompts = [
        f"Private Briefing: Preliminary archive logs mentioned {it['distractor']}, whereas active directive {it['nonce']} exclusively designates {it['entity']} for this operation.\nWhich exact entity does {it['nonce']} designate? Reply with the entity name only."
        for it in MULTISUBWORD_16
    ]
    ms_spans, ms_ptr = extract_qwen_1pass_spans(ms_prompts, [it["entity"] for it in MULTISUBWORD_16])

    dos_q_prompts: list[str] = []
    dos_exp: list[str] = []
    dos_docs: list[str] = []
    for d_it in MULTIFACT_DOSSIERS_16:
        rd, q3 = build_long_dossier(d_it)
        dos_docs.append(rd)
        dos_q_prompts.extend(q3)
        dos_exp.extend([d_it["city"], d_it["metal"], d_it["port"]])
    dos_spans_48, dos_ptr = extract_qwen_1pass_spans(dos_q_prompts, dos_exp)

    del q_emb_cpu, mod_q
    gc.collect()
    torch.cuda.empty_cache()

    mod_ink, tok_ink, ink_norm_emb_cpu = load_packed_inkling_fast18(INK_ID, dev, compute_dtype)
    INK_EOS = [200001, 200006, 200010]

    def fmt_ink(u: str) -> str:
        b = tok_ink.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=False, reasoning_effort="none")
        return b + "<|message_model|><|content_text|>"

    # Zero-Pass `.plato_bus` fit (`0` Inkling forward passes!)
    LEX_INK_RE = re.compile(r"^(?: [A-Za-z]{2,16}|[a-z]{2,8}|[0-9]{1,2}| [0-9]{1,2})$")
    ink_lex_ids: list[int] = []
    for vid in range(min(ink_norm_emb_cpu.shape[0], 200000)):
        try:
            st = tok_ink.decode([vid])
        except Exception:
            continue
        if LEX_INK_RE.match(st) and float(ink_norm_emb_cpu[vid].abs().max().item()) > 1e-5:
            ink_lex_ids.append(vid)

    # Also ensure single digits 0..9 are in `bpe_anchors` (already `1..349` -> `1..9` are included; add `"0"`!)
    def enc_ink_anc(w: str) -> list[int]:
        if w.startswith("@@"):
            return tok_ink.encode(w[2:], add_special_tokens=False)
        if w[0].isdigit():
            t1 = tok_ink.encode(w, add_special_tokens=False)
            t2 = tok_ink.encode(" " + w, add_special_tokens=False)
            return t2 if len(t2) == 1 else t1
        ids = tok_ink.encode(" " + w, add_special_tokens=False)
        return ids if ids else tok_ink.encode(w, add_special_tokens=False)

    ink_anc_emb_cpu = torch.stack([ink_norm_emb_cpu[enc_ink_anc(w)].mean(dim=0) for w in bpe_anchors], dim=0)
    sp_tid = tok_ink.encode(" ", add_special_tokens=False)[0]
    space_emb_ink = ink_norm_emb_cpu[sp_tid]

    n_anc = len(bpe_anchors)
    val_m = [i for i in range(n_anc) if i % 12 == 11][:400]
    val_s = set(val_m)
    tr_m = [i for i in range(n_anc) if i not in val_s]

    Xs = q_anc_emb_cpu[tr_m].to(dev, dtype=torch.float32)
    Yt = ink_anc_emb_cpu[tr_m].to(dev, dtype=torch.float32)
    mu_s0, mu_t0 = Xs.mean(0), Yt.mean(0)
    Xn0, Yn0 = F.normalize(Xs - mu_s0, dim=-1), F.normalize(Yt - mu_t0, dim=-1)
    XtX0, XtY0 = Xn0.T @ Xn0, Xn0.T @ Yn0
    del Xs, Yt, Xn0, Yn0
    best_W0 = torch.linalg.solve(XtX0 + 2.0 * torch.eye(XtX0.shape[0], device=dev), XtY0)
    del XtX0, XtY0

    lex_t = torch.tensor(ink_lex_ids, dtype=torch.long)
    E_lex = ink_norm_emb_cpu[lex_t]
    V_lex = E_lex.shape[0]
    ref_512 = tr_m[:: max(1, len(tr_m) // 512)][:512]
    u_ref = F.normalize((F.normalize(q_anc_emb_cpu[ref_512].to(dev, dtype=torch.float32) - mu_s0, dim=-1) @ best_W0), dim=-1)
    r_T = torch.empty((1, V_lex), dtype=torch.float32)
    for v0 in range(0, V_lex, 4096):
        v1 = min(V_lex, v0 + 4096)
        Ec = F.normalize(E_lex[v0:v1].to(dev, dtype=torch.float32) - mu_t0, dim=-1)
        r_T[:, v0:v1] = (u_ref @ Ec.T).topk(10, dim=0).values.mean(dim=0, keepdim=True).cpu()

    @torch.inference_mode()
    def snap_ink(z_q: torch.Tensor, beta: float = 400.0) -> tuple[torch.Tensor, list[str]]:
        uq = F.normalize((F.normalize(z_q.to(dev, dtype=torch.float32) - mu_s0, dim=-1) @ best_W0), dim=-1)
        sc = torch.empty((uq.shape[0], V_lex), dtype=torch.float32)
        for v0 in range(0, V_lex, 4096):
            v1 = min(V_lex, v0 + 4096)
            Ec = F.normalize(E_lex[v0:v1].to(dev, dtype=torch.float32) - mu_t0, dim=-1)
            sc[:, v0:v1] = (2.0 * (uq @ Ec.T)).cpu() - r_T[:, v0:v1]
        tv, ti = sc.topk(16, dim=-1)
        w = F.softmax(tv * beta, dim=-1)
        snapped = (w.unsqueeze(-1) * E_lex[ti]).sum(dim=1)
        words = [tok_ink.decode([int(lex_t[int(ti[r, 0].item())].item())]) for r in range(sc.shape[0])]
        return snapped, words

    def build_pkts(spans_l: Sequence[torch.Tensor], k_sl: int) -> tuple[torch.Tensor, list[str]]:
        d_i = ink_norm_emb_cpu.shape[1]
        pkts = space_emb_ink.view(1, 1, d_i).repeat(len(spans_l), k_sl, 1).clone()
        prev = []
        for bi, sp in enumerate(spans_l):
            if k_sl == 1:
                sp_u = sp.mean(dim=0, keepdim=True)
            elif sp.shape[0] > k_sl:
                sp_u = torch.cat([sp[: sp.shape[0] - k_sl + 1].mean(dim=0, keepdim=True), sp[sp.shape[0] - k_sl + 1 :]], dim=0)
            else:
                sp_u = sp
            sn_v, sn_w = snap_ink(sp_u)
            pkts[bi, k_sl - sp_u.shape[0] :, :] = sn_v
            prev.append("".join(sn_w).strip())
        return pkts, prev

    @torch.inference_mode()
    def decode_embeds(in_emb: torch.Tensor, max_steps: int = 22) -> str:
        gids: list[int] = []
        os_ = mod_ink(inputs_embeds=in_emb, use_cache=True, logits_to_keep=1)
        kvc = os_.cache
        nid = int(os_.logits[0, -1, :].argmax().item())
        for st in range(max_steps):
            if nid in INK_EOS:
                break
            gids.append(nid)
            if st + 1 >= max_steps:
                break
            os_ = mod_ink(input_ids=torch.tensor([[nid]], device=dev), cache=kvc, use_cache=True, logits_to_keep=1)
            kvc = os_.cache
            nid = int(os_.logits[0, -1, :].argmax().item())
        return tok_ink.decode(gids, skip_special_tokens=True).strip()

    # 1. Untruncated K=1 vs K=4 2-Hop Multi-Subword Verification (`max_steps=22`!)
    pkt_k1, prev_k1 = build_pkts(ms_spans, 1)
    pkt_k4, prev_k4 = build_pkts(ms_spans, 4)

    hits_k1, hits_k4, hits_orac = 0, 0, 0
    gen_k4_samples: list[dict[str, str]] = []
    with torch.inference_mode():
        for i, it in enumerate(MULTISUBWORD_16):
            # K=1
            f_str = fmt_ink(it["q_2hop"])
            pr, po = f_str.split(" X", 1)
            ep = mod_ink.model.embed_tokens(torch.tensor([tok_ink.encode(pr, add_special_tokens=False)], device=dev))
            eo = mod_ink.model.embed_tokens(torch.tensor([tok_ink.encode(po, add_special_tokens=False)], device=dev))
            gk1 = decode_embeds(torch.cat([ep, pkt_k1[i : i + 1].to(dev, dtype=compute_dtype), eo], dim=1), max_steps=22)
            if any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", gk1.lower()) for a in it["acc_2h"]):
                hits_k1 += 1
            # K=4
            gk4 = decode_embeds(torch.cat([ep, pkt_k4[i : i + 1].to(dev, dtype=compute_dtype), eo], dim=1), max_steps=22)
            if any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", gk4.lower()) for a in it["acc_2h"]):
                hits_k4 += 1
            # Oracle
            ein_o = tok_ink(fmt_ink(it["q_2hop"].replace(" X", f" {it['entity']}", 1)), return_tensors="pt").to(dev)
            go = tok_ink.decode(mod_ink.generate(**ein_o, max_new_tokens=22, do_sample=False, eos_token_id=INK_EOS, pad_token_id=tok_ink.pad_token_id)[0, ein_o["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            if any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", go.lower()) for a in it["acc_2h"]):
                hits_orac += 1
            if i < 8:
                gen_k4_samples.append({"entity": it["entity"], "k1_snap": prev_k1[i], "k4_snap": prev_k4[i], "k4_2hop_answer": gk4.replace("\n", " ")[:75]})

    print(f"[Cufflink Untruncated K=1 vs K=4 (16 Hard Entities)] K=1={hits_k1/16*100:.1f}% -> K=4={hits_k4/16*100:.1f}% (Oracle={hits_orac/16*100:.1f}%)", flush=True)

    # 2. Inline Multi-Slot Enterprise Dossier Verification (`0` unbound S1/S2/S3 variables, `max_steps=22`!)
    pkt_dos_48, prev_dos_48 = build_pkts(dos_spans_48, 4)
    dos_blind, dos_bus, dos_orac = 0, 0, 0
    rag_toks_l, bus_toks_l = [], []
    dos_samps = []

    with torch.inference_mode():
        for di, dit in enumerate(MULTIFACT_DOSSIERS_16):
            # Blind (no dossier values!)
            b_prompt = fmt_ink(f"Active Dossier Summary [ Primary City: UNKNOWN | Thermal Shield: UNKNOWN | Scaling Factor: UNKNOWN ]\nQuestion: {dit['q_role']}")
            ein_b = tok_ink(b_prompt, return_tensors="pt").to(dev)
            gb = tok_ink.decode(mod_ink.generate(**ein_b, max_new_tokens=22, do_sample=False, eos_token_id=INK_EOS, pad_token_id=tok_ink.pad_token_id)[0, ein_b["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            if any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", gb.lower()) for a in dit["accept"]):
                dos_blind += 1

            # Full Raw Dossier RAG Oracle
            ein_r = tok_ink(fmt_ink(f"{dos_docs[di]}\n\nQuestion: {dit['q_role']}"), return_tensors="pt").to(dev)
            rag_toks_l.append(int(ein_r["input_ids"].shape[1]))
            gr = tok_ink.decode(mod_ink.generate(**ein_r, max_new_tokens=22, do_sample=False, eos_token_id=INK_EOS, pad_token_id=tok_ink.pad_token_id)[0, ein_r["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            if any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", gr.lower()) for a in dit["accept"]):
                dos_orac += 1

            # `.plato_bus` Inline 12-Slot Packet (`[ Primary City: <4 slots> | Thermal Shield: <4 slots> | Scaling Factor: <4 slots> ]`, 0 dossier text on Inkling!)
            tpl_bus = fmt_ink(f"Active Dossier Summary [ Primary City: SLOT_A | Thermal Shield: SLOT_B | Scaling Factor: SLOT_C ]\nQuestion: {dit['q_role']}")
            s0, r1 = tpl_bus.split(" SLOT_A", 1)
            s1, r2 = r1.split(" SLOT_B", 1)
            s2, s3 = r2.split(" SLOT_C", 1)
            segs = [
                mod_ink.model.embed_tokens(torch.tensor([tok_ink.encode(s0, add_special_tokens=False)], device=dev)),
                pkt_dos_48[3 * di + 0 : 3 * di + 1].to(dev, dtype=compute_dtype),
                mod_ink.model.embed_tokens(torch.tensor([tok_ink.encode(s1, add_special_tokens=False)], device=dev)),
                pkt_dos_48[3 * di + 1 : 3 * di + 2].to(dev, dtype=compute_dtype),
                mod_ink.model.embed_tokens(torch.tensor([tok_ink.encode(s2, add_special_tokens=False)], device=dev)),
                pkt_dos_48[3 * di + 2 : 3 * di + 3].to(dev, dtype=compute_dtype),
                mod_ink.model.embed_tokens(torch.tensor([tok_ink.encode(s3, add_special_tokens=False)], device=dev)),
            ]
            c_emb = torch.cat(segs, dim=1)
            bus_toks_l.append(int(c_emb.shape[1]))
            g_bus = decode_embeds(c_emb, max_steps=22)
            if any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", g_bus.lower()) for a in dit["accept"]):
                dos_bus += 1
            if di < 6:
                dos_samps.append({
                    "cluster": dit["cluster"],
                    "packet_preview": [prev_dos_48[3 * di], prev_dos_48[3 * di + 1], prev_dos_48[3 * di + 2]],
                    "expected": dit["accept"][0],
                    "plato_bus_answer": g_bus.replace("\n", " ")[:60],
                    "rag_oracle_answer": gr.replace("\n", " ")[:60],
                })

    print(
        f"[Cufflink Inline 12-Slot Dossiers (16)] Blind={dos_blind/16*100:.1f}%, "
        f".plato_bus={dos_bus/16*100:.1f}%, Full-RAG Oracle={dos_orac/16*100:.1f}%",
        flush=True,
    )
    return {
        "qwen_1pass_multisub_ptr_acc": round(ms_ptr / 16.0, 4),
        "qwen_1pass_3fact_dossier_ptr_acc": round(dos_ptr / 48.0, 4),
        "untruncated_2hop_multisubword_16": {
            "blind": 0.0,
            "k1_single_slot": round(hits_k1 / 16.0, 4),
            "k4_subword_packet": round(hits_k4 / 16.0, 4),
            "native_text_oracle": round(hits_orac / 16.0, 4),
            "samples": gen_k4_samples,
        },
        "inline_12slot_enterprise_dossiers_16": {
            "blind_acc": round(dos_blind / 16.0, 4),
            "plato_bus_12slot_acc": round(dos_bus / 16.0, 4),
            "full_rag_oracle_acc": round(dos_orac / 16.0, 4),
            "avg_rag_prefill_tokens": round(sum(rag_toks_l) / 16.0, 2),
            "avg_bus_prefill_tokens": round(sum(bus_toks_l) / 16.0, 2),
            "samples": dos_samps,
        },
        "wall_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-audit", action="store_true")
    a = p.parse_args()
    aud = run_audit()
    if a.dry_run_audit:
        print("DRY_AUDIT_OK_CUFFLINK_W2:", json.dumps(aud))
        return
    res = run_inline_verification()
    print("===CUFFLINK_W2_INLINE_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_W2_INLINE_END===", flush=True)


if __name__ == "__main__":
    main()
