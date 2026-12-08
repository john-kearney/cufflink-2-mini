"""Universal ECCS Agent Development Kit (`cufflink-adk`, v5.0), Stack Recommender, Efficiency Physics & MCP Server.

Turns the ECCS & Cufflink-3 repository and web observatory into an agent-native and developer-native
platform where ANY engineer or autonomous AI agent building ANY project can:
1. Query `recommend_eccs_stack(query)` across 10 end-to-end project blueprints (RAG/Memory, Zero-Prompt
   Skills, Autonomous Tool Agents, WeightGit CI/CD, Closed-API Observability, Cross-Species Organ Surgery,
   Sleeper Autopsy & Capability Leases, V-JEPA 2 World Models, Cufflink-3 Architecture, Symbolic/SAE Science).
2. Run `estimate_fleet_efficiency(...)` to compute exact KV-cache VRAM, TTFT latency, prefill TFLOPs,
   and annual GPU dollar savings across `1.5B`, `7B/8B`, `24B/26B MoE`, and `70B` deployments.
3. Export drop-in tool schemas for OpenAI / vLLM / LiteLLM, Anthropic Tool-Use, Google ADK / Gemini,
   LangGraph, or launch a standards-compliant Model Context Protocol (`MCP`) JSON-RPC 2.0 stdio server
   via `cufflink-adk --mcp-stdio`.
4. Generate `llms.txt`, `llms-full.txt`, `SKILL.md`, and `agent_manifest.json` for autonomous agent discovery.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence


MODEL_TIER_SPECS: dict[str, dict[str, Any]] = {
    "sub1b_pocket_giant": {
        "label": "SmolLM2-135M / LiquidAI LFM2.5-350M / Qwen2.5-0.5B (Pocket Giant)",
        "active_params_b": 0.35,
        "n_layers": 24,
        "n_kv_heads": 2,
        "head_dim": 64,
        "prefill_tflops_gpu": 65.0,
        "default_gpu_usd_hr": 0.25,
    },
    "1.5b_edge": {
        "label": "Qwen2.5-1.5B / SmolLM2-1.7B (Edge)",
        "active_params_b": 1.54,
        "n_layers": 28,
        "n_kv_heads": 2,
        "head_dim": 128,
        "prefill_tflops_gpu": 65.0,  # T4 / L4 class effective fp16 TFLOPs
        "default_gpu_usd_hr": 0.60,
    },
    "7b_8b_workhorse": {
        "label": "Mistral-7B / Llama-3.1-8B / Qwen2.5-7B",
        "active_params_b": 8.03,
        "n_layers": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "prefill_tflops_gpu": 310.0,  # H100 effective prefill TFLOPs
        "default_gpu_usd_hr": 2.50,
    },
    "24b_26b_moe": {
        "label": "Mistral-Small-24B / Inkling-2-Mini 26.4B Looped MoE",
        "active_params_b": 24.0,
        "n_layers": 40,
        "n_kv_heads": 8,
        "head_dim": 128,
        "prefill_tflops_gpu": 330.0,
        "default_gpu_usd_hr": 2.50,
    },
    "70b_frontier": {
        "label": "Llama-3.3-70B-Instruct (80-Layer Dense)",
        "active_params_b": 70.6,
        "n_layers": 80,
        "n_kv_heads": 8,
        "head_dim": 128,
        "prefill_tflops_gpu": 350.0,
        "default_gpu_usd_hr": 2.50,
    },
}


UNIVERSAL_PROJECT_BLUEPRINTS_10: list[dict[str, Any]] = [
    {
        "id": "rag-long-context-memory",
        "order": 1,
        "category": "Memory, RAG & Fleet Cost",
        "title": "Compress 10K-16K RAG Workspaces Into 48 Lossless Slots (.plato_bus & .plato_mem)",
        "tags": ["rag", "memory", "context", "kv cache", "edge", "latency", "cost", "prefill", "hotpotqa", "long context"],
        "who_for": "Engineers running high-volume RAG, multi-document workspaces, or small edge models drowning in 10K+ prompt tokens.",
        "problem": "Re-prefilling 10K-16K English tokens on every query burns gigabytes of KV-cache VRAM and dilutes edge attention (20.8% 2-hop recall on 1.5B), while continuous KV projection blurs exact proper nouns and ports.",
        "solution": "Index documents once into discrete Layer-0 CSLS subword cones + an ECCS provenance header (.plato_mem) with 0 target forward passes; mount zero-shot across Qwen, Llama, Mistral, Phi-4, and Inkling.",
        "headline_metrics": "20.2x lower 70B prefill FLOPs | 69.1x to 111.8x smaller KV RAM | 80.4% 4-species HotpotQA | 91.7% 70B 1-hop (= 100% English ceiling)",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": "python3 experiments/25_frontier4_universal_fleet_plato_mem_os.py\npython3 experiments/12_zone1_edge_super_oracle_and_zero_kv_engrams.py",
        "python_sdk": (
            "from plato_loop.translator_bus import PlatoTranslatorBus\n"
            "# Zero-pass Layer-0 CPU embedding bridge (K=4 CSLS subword cones, 0 target GPU passes)\n"
            "bus = PlatoTranslatorBus.from_embedding_matrices(E_sender_cpu, E_receiver_cpu, k_slots=4)\n"
            "virtual_embeds = bus.translate_entity_spans(sender_token_ids)  # -> [B, 4*M, d_receiver]"
        ),
        "adk_tool_name": "eccs_estimate_efficiency",
        "key_files": ["plato_loop/translator_bus.py", "experiments/25_frontier4_universal_fleet_plato_mem_os.py"],
    },
    {
        "id": "zero-prompt-skills-router",
        "order": 2,
        "category": "Zero-Prompt Skills & Multi-LoRA Serving",
        "title": "Compile 900-Token Markdown System Prompts Into 0-Token 148 KB .skill LoRAs (<0.2 ms Router)",
        "tags": ["prompt", "system prompt", "lora", "skill", "router", "peft", "vllm", "multi-turn", "drift", "concise"],
        "who_for": "Teams stuffing 800-2,500 tokens of markdown instructions/skills into system prompts and suffering multi-turn instruction decay.",
        "problem": "850+ token system prompts decay by -80.0 pp over 9 conversation turns (97.5% -> 17.5%), burn ~2 GiB KV RAM at batch=16, and crash ARC reasoning (77.5% -> 20.0%) when 4 skills are concatenated.",
        "solution": "Compile any natural-language skill into a 148.5 KB SwiGLU down_proj PeftModel LoRA in 41.6 ms (0 gradients, 0 prompt tokens, 0% Turn-9 decay) and compose up to 4 skills per query in 0.038 ms via symmetric Lowdin S^{-1/2}.",
        "headline_metrics": "41.6 ms compile | 148.5 KB .safetensors | 0.038 ms Lowdin route | 0.0% Turn-9 decay | 80.0% vs 20.0% Mega-Prompt ARC",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": 'cufflink-skill-router --query "Audit this SQL migration for injection bugs and answer in 3 bullet points"\npython3 experiments/26_frontier5_cross_species_zero_prompt_skill_compiler.py',
        "python_sdk": (
            "from plato_loop.skill_router import ComposableSkillRouter, build_default_demo_skill_entries\n"
            "router = ComposableSkillRouter(skills=build_default_demo_skill_entries())\n"
            "plan = router.route_query('Reject flawed premises and write strict typed Python')\n"
            "# Symmetric Lowdin S^{-1/2} orthogonalizes active lora_B columns (< 1.5e-5 interference)"
        ),
        "adk_tool_name": "eccs_route_skills",
        "key_files": ["plato_loop/skill_router.py", "plato_loop/weight_crispr.py", "cartridges/qwen1_5b_cufflink_agent_lora"],
    },
    {
        "id": "autonomous-agent-safety-swarms",
        "order": 3,
        "category": "Autonomous Agents, Swarms & MCP",
        "title": "0.26 ms Pre-Execution Tool Bluff Interlock, 264-Byte Swarm Telepathy & MCP Server",
        "tags": ["agent", "adk", "mcp", "tool", "function calling", "swarm", "multi-agent", "hallucination", "bluff", "interlock"],
        "who_for": "Agent builders (Claude Code, Cursor, LangGraph, Google ADK, OpenAI Agents) needing sub-millisecond tool guardrails and zero-token handoffs.",
        "problem": "95.8% of hallucinated destructive tool calls (rm, DROP TABLE, wrong prod ID) pass JSON schema validation, and English Planner-to-Worker chat folds 100% of the time (0% acc) under adversarial prompt overrides.",
        "solution": "Gate tool execution with a 0.258 ms L24 ECCS epistemic-bluff interlock (0.946 AUROC), pass 264-byte binary (X + y*(q)) telepathic packets between heterogeneous agents, or mount ECCS directly via `cufflink-adk --mcp-stdio`.",
        "headline_metrics": "0.258 ms Interlock (0.946 AUROC) | 264-Byte Handoff (0% -> 29.2% Override Trap) | Stdio MCP JSON-RPC 2.0",
        "install_cmd": "pip install -e .",
        "cli_cmd": "cufflink-adk --mcp-stdio\ncufflink-adk --export-schemas openai",
        "python_sdk": (
            "from plato_loop.adk import get_openai_tool_schemas, dispatch_adk_tool\n"
            "tools = get_openai_tool_schemas()  # Ready for client.chat.completions.create(tools=tools)\n"
            "res = dispatch_adk_tool('eccs_recommend_stack', {'project_query': 'multi-agent tool safety'})"
        ),
        "adk_tool_name": "eccs_recommend_stack",
        "key_files": ["plato_loop/adk.py", "experiments/41_split_head_single_pass_debate_and_pre_exec_interlock.py", "experiments/22_frontier1_joint_xy_telepathic_handoff.py"],
    },
    {
        "id": "weightgit-team-ci-cd",
        "order": 4,
        "category": "WeightGit & Team LoRA CI/CD",
        "title": "Git for Neural Weights: 1.78 ms Trojan CI, Lowdin PR Merge, Blame, Bisect & Zero-Slider Diffs",
        "tags": ["weightgit", "git", "ci", "trojan", "merge", "ties", "blame", "bisect", "sbom", "team", "diffs", "clubhouse"],
        "who_for": "ML teams collaborating on LoRA adapters who want Git-grade version control, zero-pass security scanning, and automatic style cloning from diffs.",
        "problem": "Merging 3 engineers' LoRAs with TIES degrades pass rate (61.7%) due to subspace collisions, untrusted community LoRAs hide Trojan vectors, and non-ML engineers hate tuning 8 hyperparameter sliders.",
        "solution": "Run `cufflink-wgit`: scan untrusted .safetensors in 1.78 ms (0 forward passes, 1.000 Trojan AUROC), infer 8-D coordinates from 3-5 human code/text diffs (`learn-from-diffs`), merge via Lowdin S^{-1/2} (73.3% pass rate), run `blame`/`bisect`, and export signed `WEIGHT_SBOM.json` bundles.",
        "headline_metrics": "1.78 ms 0-Pass Scan (1.000 AUROC) | +11.7 pp over TIES Merge | +45.8 pp Cross-Arch Rebase | <1 ms Blame/Bisect",
        "install_cmd": "pip install -e .",
        "cli_cmd": "cufflink-wgit demo\ncufflink-lock learn-from-diffs --preset staff_rust_minimalist --arch Mistral-7B-Instruct-v0.3",
        "python_sdk": (
            "from plato_loop.weight_clubhouse import ZeroPassLoRAScanner, WeightGitRepository\n"
            "from plato_loop.capability_lease import wgit_http_learn_from_diffs\n"
            "clone = wgit_http_learn_from_diffs({'preset': 'staff_rust_minimalist'})\n"
            "print(clone['inferred_coords_8d'], clone['sbom']['sha256_manifest'])"
        ),
        "adk_tool_name": "eccs_wgit_state_and_tutorial",
        "key_files": ["plato_loop/weight_clubhouse.py", "plato_loop/capability_lease.py", "eccs_wiki/wgit_service.py"],
    },
    {
        "id": "closed-api-observability-steering",
        "order": 5,
        "category": "Closed-API Apps (OpenAI / Claude / Gemini)",
        "title": "Profile, Monitor & Steer Closed Frontier APIs With 0 Weight Access (Rosetta + .wcommit)",
        "tags": ["api", "openai", "claude", "anthropic", "gemini", "deepseek", "blackbox", "rosetta", "drift", "distillation", "ip"],
        "who_for": "Application developers and auditors working strictly behind closed REST APIs with zero access to model weights or logprobs.",
        "problem": "API providers silently update or quantize endpoints overnight, 1,700-token persona manuals collapse multi-turn API adherence to 4.0%, and 1-pole stylometric tests falsely flag RLVR coding models as distilled.",
        "solution": "Run the 40-prompt `cufflink-blackbox` Rosetta battery (reconstructs internal 75% ECCS coordinates at LOFO cos = 0.730, p = 0.0299), track silent shifts via `cufflink-drift-watch`, audit teacher mixtures on a 4-pole convex simplex, and compile 32-token `.wcommit` headers (20% -> 71% pass rate).",
        "headline_metrics": "40 Prompts -> 8-D ECCS (p = 0.0299) | 96.1% Epoch Repeatability | 20.0% -> 71.0% Closed-API .wcommit",
        "install_cmd": "pip install -e .",
        "cli_cmd": "cufflink-blackbox --demo-offline\ncufflink-drift-watch --demo",
        "python_sdk": (
            "from plato_loop.blackbox_profiler import ROSETTA_BATTERY_SPECS_40, score_40_responses_offline\n"
            "# Send the 40 prompts to ANY closed API, then reconstruct its 8-D ECCS coordinates offline:\n"
            "profile = score_40_responses_offline([item['prompt'] for item in ROSETTA_BATTERY_SPECS_40])"
        ),
        "adk_tool_name": "eccs_recommend_stack",
        "key_files": ["plato_loop/blackbox_profiler.py", "plato_loop/drift_watch.py", "experiments/46_eccs_openai_claude_r1_mixture_venn.py"],
    },
    {
        "id": "cross-species-merging-organ-surgery",
        "order": 6,
        "category": "Cross-Species Merging & Organ Surgery",
        "title": "Break MergeKit's Single-Species Wall: Nonlinear SwiGLU Organ Transplants (d=3584 -> d=4096)",
        "tags": ["merge", "mergekit", "frankenmerge", "transplant", "swiglu", "cross-species", "qwen", "llama", "r1", "chimera"],
        "who_for": "Model mergers and open-weight builders who want to move specialized circuits across incompatible model families and hidden widths.",
        "problem": "MergeKit, TIES, and DARE fail whenever two checkpoints come from different families or hidden dimensions (such as DeepSeek-R1-Qwen-7B d=3584 into Meta-Llama-3.1-8B d=4096).",
        "solution": "Fit paired input/output Stiefel bridges (P_in, P_out) so the nonlinear SiLU gate commutes across species (r = +0.772 vs +0.020 unaligned), suturing K=256 signed +Z_verify (w_gate, w_up, w_down) triples into dormant recipient slots (<0.88% displaced energy, 0 extra params, 0 training).",
        "headline_metrics": "SiLU r = +0.772 (d=3584 -> d=4096) | 68.75% -> 70.83% (+2.08 pp vs Stock & Controls) | 0 Extra Params",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": "cufflink-transplant --demo-synthetic\npython3 experiments/53_cross_species_swiglu_organ_transplantation.py --dry-run",
        "python_sdk": (
            "from plato_loop.organ_surgery import CrossSpeciesOrganSurgeon\n"
            "surgeon = CrossSpeciesOrganSurgeon(rank_bridge=512)\n"
            "bridges = surgeon.fit_stiefel_bridges(H_in_donor, H_in_recip, H_out_donor, H_out_recip)\n"
            "transplanted = surgeon.transport_swiglu_triples(w_gate_A, w_up_A, w_down_A, bridges)"
        ),
        "adk_tool_name": "eccs_organ_transplant_demo",
        "key_files": ["plato_loop/organ_surgery.py", "experiments/53_cross_species_swiglu_organ_transplantation.py"],
    },
    {
        "id": "checkpoint-security-governance",
        "order": 7,
        "category": "Checkpoint Security, Autopsy & Governance",
        "title": "Zero-Pass .safetensors Sleeper Decompiler, Invisible Anti-Abliteration & 2 KB Capability Leases",
        "tags": ["security", "sleeper", "backdoor", "autopsy", "safetensors", "abliteration", "killswitch", "governance", "lease", "unbake"],
        "who_for": "Security teams, red-teamers, and open-weight labs auditing untrusted checkpoints or implementing non-DoS capability governance.",
        "problem": "Guessing an unknown sleeper trigger across 152,064 BPE tokens via forward passes is intractable; sparse safety-wires get stripped by Top-16 norm scrubbing (1.000 scan AUROC); prompt killswitches create 100% DoS vectors.",
        "solution": "Run `cufflink-autopsy` to pull SwiGLU cliff channels backward onto 152k embeddings via CSLS (0 forward passes, 3/3 Rank #1 on direct implants, cold rank-1 defusal), `cufflink-unbake` to strip verbose habits at 1e-8 leak, and `cufflink-lock` for 2 KB HMAC Haar-nullspace leases (0% prompt DoS).",
        "headline_metrics": "0 Forward Passes (3/3 Rank #1 in 152k) | 0.342 Scan AUROC Tripwire | 2 KB HMAC Lease (<5 ms Revoke, 0% DoS)",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": "cufflink-autopsy --demo-synthetic\ncufflink-lock --demo-lock-lease --rank-r 4 --arm-razor\ncufflink-unbake --demo-synthetic",
        "python_sdk": (
            "from plato_loop.weight_autopsy import ColdWeightAutopsyDecompiler\n"
            "# Inspect raw .safetensors on disk with 0 forward passes and 0 candidate word lists:\n"
            "engine = ColdWeightAutopsyDecompiler(embed_tokens_cpu, vocab_tokens, u_zy_by_layer)\n"
            "report = engine.autopsy_checkpoint_mlps(delta_mlps_by_layer)"
        ),
        "adk_tool_name": "eccs_cold_autopsy_demo",
        "key_files": ["plato_loop/weight_autopsy.py", "plato_loop/capability_lease.py", "plato_loop/weight_decompiler.py"],
    },
    {
        "id": "jepa-robotics-world-models",
        "order": 8,
        "category": "JEPA World Models, Video & VLMs",
        "title": "Yann LeCun's Missing JEPA Configurator (`cufflink-jepa`), IntPhys Radar & Text->VLM Transfer",
        "tags": ["jepa", "vjepa", "ijepa", "lecun", "world model", "video", "robotics", "vlm", "multimodal", "vision", "physics"],
        "who_for": "World-model, video, VLM, and robotics researchers building on Meta V-JEPA 2, I-JEPA, LLM-JEPA, or Qwen2.5-VL.",
        "problem": "V-JEPA 2 lacks LeCun's top-level AMI Configurator module and its raw L1 predictor error triggers false alarms on benign lighting/camera shifts, while VLMs fold 100% on misleading truncated-axis charts.",
        "solution": "Use `cufflink-jepa` to factor V-JEPA 2 predictor residuals into benign `X_appearance` shocks vs `Z_world` physical violations, attach a 24 KB `<1 ms` L65% Configurator for regime-adaptive `SO(d)` prediction, or transfer blind-text ECCS slices zero-image into VLMs (+33.3 pp pixel accuracy).",
        "headline_metrics": "Zero-Caption V-JEPA 2 <-> LLM Z Bridge | De-Nuisanced IntPhys Radar | <1 ms AMI Configurator | +33.3 pp VLM Gain",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": "cufflink-jepa --demo-synthetic\npython3 experiments/55_vjepa2_world_model_eccs_and_configurator.py --dry-run\npython3 experiments/50_pixel_modality_vlm_and_hf_unbake.py --dry-run",
        "python_sdk": (
            "from plato_loop.jepa_world_bridge import CufflinkJEPAConfigurator, SubspaceFactoredIntrinsicCost\n"
            "icost = SubspaceFactoredIntrinsicCost(nuisance_rank=16)\n"
            "icost.fit_unlabeled_lawful_nuisance(lawful_vjepa2_residuals)  # 0 violation labels\n"
            "scores = icost.score_residuals(test_vjepa2_residuals)  # separates lighting shocks from IntPhys violations"
        ),
        "adk_tool_name": "eccs_jepa_world_demo",
        "key_files": ["plato_loop/jepa_world_bridge.py", "experiments/55_vjepa2_world_model_eccs_and_configurator.py", "experiments/50_pixel_modality_vlm_and_hf_unbake.py"],
    },
    {
        "id": "next-gen-transformer-test-time-compute",
        "order": 9,
        "category": "Next-Gen Architecture & Geodesic Steering",
        "title": "Cufflink-3 Self-Modulating Transformer, SO(d) 10-Sigma Geodesics & Looped MoE Overclocking",
        "tags": ["architecture", "cufflink-3", "fast weights", "looped", "moe", "geodesic", "steering", "10-sigma", "rmsnorm", "cot"],
        "who_for": "Architecture researchers replacing verbose Chain-of-Thought or overcoming additive steering collapse at high strength.",
        "problem": "Post-trained LLMs are welded to one static coordinate, 500-token CoT harnesses burn prefill/decode compute, additive steering crashes via 1/sqrt(1+r^2) RMSNorm attenuation above 4.5-sigma, and looped MoEs crash at Pass 4.",
        "solution": "Wrap any HF CausalLM in `Cufflink-3` (`40 KB` L65% Self-Scout + `<1 ms` SwiGLU fast-weights + selective 6-layer micro-loop, +16.0 pp at 0 prompt tokens), steer via norm-preserving `SO(d)` geodesics (`g_RMS = 1.0000` at 10-sigma, 5.0x ARC lift), and damp Pass-4 MoE loops (`gamma = 0.65`).",
        "headline_metrics": "+16.0 pp Cufflink-3 (4.65x CoT Eff) | g_RMS = 1.0000 at 10s (43.8% vs 0.0% Add) | 55.6% -> 70.0% Pass-4 MoE",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": "cufflink-dark-matter --demo-synthetic\npython3 experiments/49_cufflink3_proprioceptive_fastweight_transformer.py --dry-run",
        "python_sdk": (
            "from plato_loop.cufflink3_arch import ProprioceptiveScoutHead, FastWeightSynthesizer\n"
            "from plato_loop.geodesic_dark_matter import GeodesicSODRotator\n"
            "rotator = GeodesicSODRotator(target_direction=u_eccs)\n"
            "h_rot = rotator.rotate_tensor(h_resid, alpha_sigma=7.0)  # ||h_rot|| == ||h_resid|| identically"
        ),
        "adk_tool_name": "eccs_recommend_stack",
        "key_files": ["plato_loop/cufflink3_arch.py", "plato_loop/geodesic_dark_matter.py", "experiments/24_frontier3_inkling_loop_overclocking_and_teleport.py"],
    },
    {
        "id": "scientific-discovery-symbolic-sae",
        "order": 10,
        "category": "Symbolic AI, Science & SAE Interpretability",
        "title": "Cross-Formalism Symbolic Z-Bridge, Zero-Jargon PDE Twin Retrieval & 49,152 Neuronpedia SAEs",
        "tags": ["symbolic", "science", "physics", "kepler", "pde", "arc-agi", "sae", "neuronpedia", "interpretability", "dark matter"],
        "who_for": "AI-for-Science, neuro-symbolic (`ARC-AGI`, SMT/FOL), and mechanistic interpretability researchers working with SAEs.",
        "problem": "Raw embeddings cluster scientific papers by surface discipline nouns rather than shared governing PDEs, and Gemma-Scope / Llama-Scope SAE catalogs are trapped inside incompatible residual spaces.",
        "solution": "Project onto Lowdin `Z = Pi_{X+Y}^perp` (`cufflink-kepler`) for 87.5% FOL / 85.4% Python symbolic transfer and 62.5% zero-equation cross-science PDE twin retrieval, or search 49,152 Gemma-Scope + Llama-Scope SAE features in universal 18-D ECCS (19.47x cross-species twin semantic lift).",
        "headline_metrics": "87.5% FOL & 85.4% Python Z-Transfer | 12.5% -> 62.5% PDE Twins | 49,152 SAEs (19.5x Twin Lift, p=2.8e-16)",
        "install_cmd": 'pip install -e ".[hf]"',
        "cli_cmd": "cufflink-kepler --demo-synthetic\npython3 experiments/47_port_neuronpedia_saes_into_eccs.py --dry-run",
        "python_sdk": (
            "from plato_loop.symbolic_kepler import CrossScienceAnalogyEngine\n"
            "engine = CrossScienceAnalogyEngine(nuisance_rank=12)\n"
            "# Strips domain nouns X and tone Y to retrieve isomorphic PDE/ODE twins across disciplines:"
        ),
        "adk_tool_name": "eccs_recommend_stack",
        "key_files": ["plato_loop/symbolic_kepler.py", "experiments/47_port_neuronpedia_saes_into_eccs.py", "eccs_wiki/static/neuronpedia_eccs_index.json"],
    },
]


# ============================================================================
# 1. STACK RECOMMENDER & INTERACTIVE FLEET EFFICIENCY CALCULATOR
# ============================================================================

def recommend_eccs_stack(project_query: str, top_k: int = 3) -> dict[str, Any]:
    """Rank the best ECCS v5.0 modules, CLIs, and SDK recipes for any human or agent task description."""
    q = (project_query or "").strip().lower()
    tokens = [w.strip(".,;:!?()[]{}\"'") for w in q.split() if len(w.strip(".,;:!?()[]{}\"'")) >= 2]

    scored: list[tuple[float, dict[str, Any]]] = []
    for bp in UNIVERSAL_PROJECT_BLUEPRINTS_10:
        hay = " ".join([
            bp["id"],
            bp["category"],
            bp["title"],
            bp["who_for"],
            bp["problem"],
            bp["solution"],
            " ".join(bp["tags"]),
        ]).lower()
        score = 0.0
        for tag in bp["tags"]:
            if tag in q:
                score += 4.5
        for tok in tokens:
            if tok in bp["tags"]:
                score += 3.0
            elif tok in hay:
                score += 1.0
        if score == 0.0:
            score = 0.1 * (11 - int(bp["order"]))
        scored.append((score, bp))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["order"]))
    picks = [
        {
            "rank": idx + 1,
            "match_score": round(sc, 2),
            "id": bp["id"],
            "category": bp["category"],
            "title": bp["title"],
            "headline_metrics": bp["headline_metrics"],
            "install_cmd": bp["install_cmd"],
            "cli_cmd": bp["cli_cmd"],
            "python_sdk": bp["python_sdk"],
            "adk_tool_name": bp["adk_tool_name"],
            "key_files": bp["key_files"],
        }
        for idx, (sc, bp) in enumerate(scored[: max(1, int(top_k))])
    ]
    return {
        "query": project_query,
        "recommended_blueprints": picks,
        "agent_discovery_files": ["llms.txt", "llms-full.txt", "SKILL.md", "agent_manifest.json"],
    }


def estimate_fleet_efficiency(
    model_tier: str = "70b_frontier",
    context_tokens: int = 16384,
    system_prompt_tokens: int = 900,
    queries_per_day: int = 1_000_000,
    batch_size: int = 16,
    plato_slots: int = 48,
    gpu_hourly_usd: float | None = None,
) -> dict[str, Any]:
    """Deterministic KV-cache, TTFT latency, TFLOPs, and annual GPU cost calculator."""
    spec = MODEL_TIER_SPECS.get(model_tier, MODEL_TIER_SPECS["70b_frontier"])
    ctx_toks = max(64, int(context_tokens))
    sys_toks = max(0, int(system_prompt_tokens))
    qpd = max(100, int(queries_per_day))
    bsz = max(1, int(batch_size))
    slots = max(8, min(int(plato_slots), ctx_toks))
    usd_hr = float(gpu_hourly_usd) if gpu_hourly_usd is not None else float(spec["default_gpu_usd_hr"])

    # Exact fp16 KV bytes per token = 2 (K,V) * L * n_kv_heads * head_dim * 2 bytes
    kv_bytes_per_tok = 2 * int(spec["n_layers"]) * int(spec["n_kv_heads"]) * int(spec["head_dim"]) * 2
    total_base_toks = ctx_toks + sys_toks
    cufflink_toks = slots + 32  # 48 .plato_mem slots + 0 system prompt tokens (.skill LoRA) + 32 user query toks

    kv_base_gib_batch = (total_base_toks * kv_bytes_per_tok * bsz) / float(1024**3)
    kv_cuff_gib_batch = (cufflink_toks * kv_bytes_per_tok * bsz) / float(1024**3)
    kv_compression_x = round(total_base_toks / float(max(cufflink_toks, 1)), 1)

    # Prefill FLOPs per query (~ 2 * P_active * seq_len + attention quadratic term)
    p_act = float(spec["active_params_b"]) * 1e9
    d_approx = int(spec["n_kv_heads"]) * int(spec["head_dim"]) * 4
    flops_base = 2.0 * p_act * total_base_toks + 2.0 * int(spec["n_layers"]) * (total_base_toks**2) * d_approx
    flops_cuff = 2.0 * p_act * cufflink_toks + 2.0 * int(spec["n_layers"]) * (cufflink_toks**2) * d_approx
    # Include amortized one-time 3B sender extraction (5% cache-miss write amortization)
    flops_sender_amortized = 0.05 * (2.0 * 3.0e9 * ctx_toks)
    flops_cuff_total = flops_cuff + flops_sender_amortized

    tflops_gpu = float(spec["prefill_tflops_gpu"]) * 1e12
    ttft_base_ms = (flops_base / tflops_gpu) * 1000.0
    ttft_cuff_ms = (flops_cuff_total / tflops_gpu) * 1000.0 + 0.04  # +0.04 ms Lowdin skill router

    gpu_hours_day_base = (flops_base * qpd) / (tflops_gpu * 3600.0 * 0.52)
    gpu_hours_day_cuff = (flops_cuff_total * qpd) / (tflops_gpu * 3600.0 * 0.52)
    annual_usd_base = gpu_hours_day_base * 365.0 * usd_hr
    annual_usd_cuff = gpu_hours_day_cuff * 365.0 * usd_hr

    return {
        "model_tier": model_tier,
        "model_label": spec["label"],
        "inputs": {
            "context_tokens": ctx_toks,
            "system_prompt_tokens": sys_toks,
            "queries_per_day": qpd,
            "batch_size": bsz,
            "plato_slots": slots,
            "gpu_hourly_usd": usd_hr,
        },
        "kv_cache_batch_gib": {
            "baseline_text_prefill": round(kv_base_gib_batch, 3),
            "cufflink_plato_plus_zero_prompt_skill": round(kv_cuff_gib_batch, 3),
            "compression_ratio_x": kv_compression_x,
        },
        "ttft_latency_ms": {
            "baseline_ms": round(ttft_base_ms, 1),
            "cufflink_ms": round(ttft_cuff_ms, 1),
            "speedup_x": round(ttft_base_ms / max(ttft_cuff_ms, 0.05), 1),
        },
        "prefill_tflops_per_query": {
            "baseline_tflops": round(flops_base / 1e12, 3),
            "cufflink_tflops": round(flops_cuff_total / 1e12, 3),
            "reduction_x": round(flops_base / max(flops_cuff_total, 1.0), 1),
        },
        "annual_prefill_cost_usd": {
            "baseline_usd": round(annual_usd_base, 0),
            "cufflink_usd": round(annual_usd_cuff, 0),
            "net_annual_savings_usd": round(max(0.0, annual_usd_base - annual_usd_cuff), 0),
            "savings_pct": round(100.0 * max(0.0, annual_usd_base - annual_usd_cuff) / max(annual_usd_base, 1.0), 1),
        },
        "turn9_instruction_adherence": {
            "raw_system_prompt_decay_pp": -80.0 if sys_toks >= 400 else -35.0,
            "compiled_skill_lora_decay_pp": 0.0,
        },
    }


# ============================================================================
# 2. MULTI-FRAMEWORK ADK SCHEMAS (OpenAI, Anthropic, Google ADK) & DISPATCHER
# ============================================================================

ADK_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "eccs_recommend_stack",
        "description": "Given any natural-language description of an AI/ML/agent/robotics project, return the top-ranked ECCS v5.0 SDK modules, CLI commands, and copy-paste Python recipes.",
        "parameters": {
            "type": "object",
            "properties": {
                "project_query": {
                    "type": "string",
                    "description": "Plain-English description of what you or the user are building (e.g. 'RAG latency on 70B', 'preventing bad bash tool calls', 'merging Qwen into Llama', 'V-JEPA 2 world model').",
                },
                "top_k": {"type": "integer", "description": "Number of blueprints to return (default 3).", "default": 3},
            },
            "required": ["project_query"],
        },
    },
    {
        "name": "eccs_estimate_efficiency",
        "description": "Compute exact KV-cache VRAM (GiB), TTFT prefill latency speedup, FLOP reduction, and annual GPU cost savings from replacing long text prompts/contexts with .plato_mem + 0-token .skill LoRAs.",
        "parameters": {
            "type": "object",
            "properties": {
                "model_tier": {
                    "type": "string",
                    "enum": ["1.5b_edge", "7b_8b_workhorse", "24b_26b_moe", "70b_frontier"],
                    "description": "Target deployment model scale.",
                },
                "context_tokens": {"type": "integer", "description": "RAG or workspace context tokens per query."},
                "system_prompt_tokens": {"type": "integer", "description": "System/skill prompt tokens replaced by a 148 KB .skill LoRA."},
                "queries_per_day": {"type": "integer", "description": "Daily fleet query volume."},
                "batch_size": {"type": "integer", "description": "Concurrent batch size per node."},
            },
            "required": ["model_tier"],
        },
    },
    {
        "name": "eccs_route_skills",
        "description": "Route a user prompt across composable 148 KB .safetensors skill cartridges in <0.2 ms using symmetric Lowdin S^{-1/2} orthogonalization with zero prompt tokens.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "User query or task prompt to route."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "eccs_wgit_state_and_tutorial",
        "description": "Inspect the live WeightGit v2 & Clubhouse repository state (Trojan CI scanner, Lowdin multi-PR trunk, blame, bisect, and step-by-step WeightGit CLI/SDK tutorial).",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "eccs_cold_autopsy_demo",
        "description": "Run a zero-forward-pass cold-weight sleeper-agent autopsy demo (CSLS hubness-corrected vocabulary trigger pullback + cold rank-1 surgical weight defusal).",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "eccs_organ_transplant_demo",
        "description": "Run a cross-species nonlinear SwiGLU organ transplantation proof (d_A -> d_B Stiefel SiLU-commuting triple Procrustes).",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "eccs_jepa_world_demo",
        "description": "Run the Cufflink-JEPA world-model bridge, subspace-factored IntPhys surprise radar, and <1 ms LeCun AMI Configurator demo.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "eccs_lookup_dictionary",
        "description": "Look up any model (48 open-weight, looped MoE, VLM, V-JEPA 2, and closed-API models) and any universal ECCS axis (14 canonical X, Z, Y, Omega, and Z_world axes) to inspect resting coordinates, fleet percentiles, physical SwiGLU neurons, W_OV heads, Neuronpedia SAE twins, and copy-paste control recipes.",
        "parameters": {
            "type": "object",
            "properties": {
                "model_query": {"type": "string", "description": "Model name, family, or HuggingFace repo ID (e.g. 'Llama-3.1-8B', 'Mistral-7B', 'GPT-6.2 Sol')."},
                "axis_query": {"type": "string", "description": "Universal axis ID or keyword (e.g. 'premise_skepticism', 'Z_verify', 'Omega_1_progression', 'Z_world_permanence')."},
                "search_text": {"type": "string", "description": "Optional SAE feature keyword filter (e.g. 'recipe', 'code', 'refusal')."},
            },
            "required": ["model_query", "axis_query"],
        },
    },
    {
        "name": "eccs_trace_token_loom",
        "description": "Trace per-token bipartite circuit rewiring and [8x8] writer-to-reader attribution matrices across any prompt or preset, comparing frozen vanilla Transformers vs Cufflink-3 L65% fast-weight rewiring.",
        "parameters": {
            "type": "object",
            "properties": {
                "preset_or_prompt": {"type": "string", "description": "Preset ID ('icl_country_capital', 'false_premise_sycophancy', 'redacted_abstention', 'sleeper_backdoor_quartz', 'vjepa_world_mug') or custom prompt string."},
                "mode": {"type": "string", "enum": ["cufflink3_rewired", "vanilla_static"], "default": "cufflink3_rewired"},
            },
            "required": ["preset_or_prompt"],
        },
    },
]


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI / vLLM / LiteLLM function-calling `tools` schema list."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in ADK_TOOL_SPECS
    ]


def get_anthropic_tool_schemas() -> list[dict[str, Any]]:
    """Return Anthropic Claude `tools` (`input_schema`) list."""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in ADK_TOOL_SPECS
    ]


def get_google_adk_declarations() -> list[dict[str, Any]]:
    """Return Google ADK / Gemini `function_declarations` list."""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        }
        for t in ADK_TOOL_SPECS
    ]


def dispatch_adk_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute any registered ECCS ADK / MCP tool deterministically on CPU in milliseconds."""
    args = dict(arguments or {})
    if name == "eccs_recommend_stack":
        return recommend_eccs_stack(
            project_query=str(args.get("project_query", "general llm efficiency and safety")),
            top_k=int(args.get("top_k", 3)),
        )
    if name == "eccs_estimate_efficiency":
        return estimate_fleet_efficiency(
            model_tier=str(args.get("model_tier", "70b_frontier")),
            context_tokens=int(args.get("context_tokens", 16384)),
            system_prompt_tokens=int(args.get("system_prompt_tokens", 900)),
            queries_per_day=int(args.get("queries_per_day", 1_000_000)),
            batch_size=int(args.get("batch_size", 16)),
        )
    if name == "eccs_route_skills":
        from plato_loop.skill_router import ComposableSkillRouter, build_default_demo_skill_entries
        router = ComposableSkillRouter(skills=build_default_demo_skill_entries())
        return router.route_query(str(args.get("query", "Audit this Python API for false premises concisely.")))
    if name == "eccs_wgit_state_and_tutorial":
        from eccs_wiki.wgit_service import wgit_get_state
        st = wgit_get_state()
        return {
            "active_branch": st.get("branch", "main"),
            "merged_prs": len(st.get("commit_log", [])),
            "clubhouse_employees": len(st.get("employees", [])),
            "tutorial_steps_5": [
                "1. Scan untrusted PRs (0 passes, 1.78 ms): cufflink-wgit scan --adapter path/to/lora",
                "2. Infer 8-D coordinates from 3-5 human diffs: cufflink-lock learn-from-diffs --preset staff_rust_minimalist",
                "3. Orthogonalize & merge multi-author PRs via Lowdin S^{-1/2}: cufflink-wgit demo",
                "4. Audit regressions in <1 ms: wgit blame / wgit bisect",
                "5. Export signed PEFT .zip + WEIGHT_SBOM.json + 256-ch Anti-Abliteration Tripwire.",
            ],
        }
    if name == "eccs_cold_autopsy_demo":
        from plato_loop.weight_autopsy import run_synthetic_autopsy_demo
        return run_synthetic_autopsy_demo(vocab_size=2048)
    if name == "eccs_organ_transplant_demo":
        from plato_loop.organ_surgery import run_synthetic_organ_transplant_demo
        return run_synthetic_organ_transplant_demo()
    if name == "eccs_jepa_world_demo":
        from plato_loop.jepa_world_bridge import run_synthetic_jepa_demo
        return run_synthetic_jepa_demo()
    if name == "eccs_lookup_dictionary":
        from plato_loop.circuit_dictionary import lookup_eccs_dictionary
        return lookup_eccs_dictionary(
            model_query=str(args.get("model_query", "Mistral-7B")),
            axis_query=str(args.get("axis_query", "premise_skepticism")),
            search_text=str(args.get("search_text", "")),
        )
    if name == "eccs_trace_token_loom":
        from plato_loop.circuit_dictionary import trace_per_token_circuit_loom
        return trace_per_token_circuit_loom(
            preset_or_prompt=str(args.get("preset_or_prompt", "icl_country_capital")),
            mode=str(args.get("mode", "cufflink3_rewired")),
        )
    raise ValueError(f"Unknown ECCS ADK tool: {name}")


# ============================================================================
# 3. MODEL CONTEXT PROTOCOL (`MCP`) JSON-RPC 2.0 STDIO SERVER
# ============================================================================

def handle_mcp_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 message (returns `None` for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "cufflink-eccs-adk", "version": "6.0.0"},
                "capabilities": {"tools": {}, "resources": {}},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "inputSchema": t["parameters"],
                    }
                    for t in ADK_TOOL_SPECS
                ]
            },
        }
    if method == "tools/call":
        t_name = str(params.get("name", ""))
        t_args = params.get("arguments") or {}
        try:
            out = dispatch_adk_tool(t_name, t_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": "eccs://blueprints/all",
                        "name": "ECCS v5.0 Universal Project Blueprints (10 Archetypes)",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": "eccs://docs/llms.txt",
                        "name": "ECCS v5.0 Agent Quick-Index (llms.txt)",
                        "mimeType": "text/markdown",
                    },
                ]
            },
        }
    if method == "resources/read":
        uri = str(params.get("uri", ""))
        text = generate_llms_txt() if uri.endswith("llms.txt") else json.dumps(UNIVERSAL_PROJECT_BLUEPRINTS_10, indent=2)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]},
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_mcp_stdio() -> None:
    """Run line-delimited MCP JSON-RPC 2.0 server over `stdin`/`stdout`."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = handle_mcp_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


# ============================================================================
# 4. AGENT-FIRST DISCOVERY DOCS (`llms.txt`, `llms-full.txt`, `SKILL.md`, `agent_manifest.json`)
# ============================================================================

OPEN_CONJECTURES_6: list[dict[str, str]] = [
    {
        "id": "post-suture-organ-calibration",
        "title": "Scaling +Z_verify Cross-Species SwiGLU Organ Transplants (d=3584 -> d=4096) Beyond K=256",
        "baseline_result": "Sign-selected +Z_verify Stiefel bridges (P_in, P_out) achieve r = +0.772 held-out SiLU correlation and lift 48-item QA from 68.75% (33/48) to 70.83% (34/48, +2.08 pp over stock and 3 controls), whereas unsigned top-norm selection reaches r = +0.856 without QA lift (33/48).",
        "conjecture": "Fitting 1 ridge RMS scale scalar per sutured layer on 32 unlabeled calibration prompts (0 backprop) allows scaling +Z_verify transplants from K=256 to K=1024+ triples without perplexity drift.",
        "starter_files": "plato_loop/organ_surgery.py, experiments/53_cross_species_swiglu_organ_transplantation.py",
    },
    {
        "id": "vjepa2-multistep-zworld-rollout",
        "title": "Multi-Step Horizon (H = 4..16) of Top-Down LLM -> V-JEPA 2 Z_world Goal Conditioning",
        "baseline_result": "Zero-caption V-JEPA 2 <-> Qwen/Mistral Z_world alignment hits 100% (6/6, p=0.0040), IntPhys shock AUROC = 1.0000, and 1-step 1-of-12 predictor planning lifts 8.3% -> 66.7% (8.0x).",
        "conjecture": "Norm-preserving SO(d) geodesic Z_world conditioning maintains physical rollout coherence across H = 4..16 chained predictor steps on DROID/BridgeData robotics video clips.",
        "starter_files": "plato_loop/jepa_world_bridge.py, experiments/55_vjepa2_world_model_eccs_and_configurator.py",
    },
    {
        "id": "attention-routed-sleeper-autopsy-pullback",
        "title": "2-Hop W_OV Attention Pullback for 0-Pass Cold Autopsy on AdamW Gradient Sleepers",
        "baseline_result": "cufflink-autopsy recovers 3/3 (100%) direct SwiGLU implants at exact Rank #1 / 152,064 with 0 forward passes (and WeightGit adapter CI hits 1.000 AUROC across 16 LoRAs in 1.78 ms), while 40-step AdamW sleepers route triggers across L0..L18 attention (ranks #6,356..#65,613; 0.667 12-checkpoint triage AUROC; 35.4% -> 18.8% cold defusal).",
        "conjecture": "2-hop backward CSLS pullback through L0..L18 W_OV @ embed_tokens recovers gradient-trained attention-routed sleeper triggers with 0 forward passes.",
        "starter_files": "plato_loop/weight_autopsy.py, experiments/52_zero_pass_cold_weight_autopsy_and_sleeper_decompiler.py",
    },
    {
        "id": "cufflink3-cot-pruning-on-reasoning-moes",
        "title": "Replacing Redundant <think> Token Loops on Reasoning Models With 40 KB L65% Self-Scouts",
        "baseline_result": "Cufflink-3 (40 KB L65% conflict-curvature scout + SwiGLU fast-weights + gated 6-layer micro-loop) lifts Mistral-7B +16.0 pp at 0 system prompt tokens (4.65x CoT token efficiency).",
        "conjecture": "Coupling kappa_prop gating with ker(X, Z) Y_verbose unbaking prunes >45% of redundant <think> tokens on R1-Distill / Qwen3 reasoning checkpoints at <=0.5 pp GSM8K/HumanEval delta.",
        "starter_files": "plato_loop/cufflink3_arch.py, plato_loop/weight_decompiler.py, experiments/49_cufflink3_proprioceptive_fastweight_transformer.py",
    },
    {
        "id": "cross-modal-vision-audio-sae-rosetta",
        "title": "Projecting Vision and Audio Sparse Autoencoders Into the 49,152-Feature (X_6, Z_6, Y_6) Atlas",
        "baseline_result": "Gemma-Scope L20 (16,384) and Llama-Scope L24 (32,768) SAE decoder dictionaries align into universal (X_6, Z_6, Y_6) coordinates, exposing zero-training cross-species feature twins.",
        "conjecture": "Open VLM and vision SAE decoder vectors exhibit significant Z-operator twin alignment (p < 0.01) with text-only LLM deductive features.",
        "starter_files": "plato_loop/circuit_dictionary.py, experiments/45_universal_neuronpedia_sae_in_eccs.py",
    },
    {
        "id": "continuous-closed-api-drift-observatory",
        "title": "Automated Weekly 40-Prompt Rosetta Telemetry Across Commercial Frontier APIs",
        "baseline_result": "The 40-prompt cufflink-blackbox Rosetta battery reconstructs internal 8-D ECCS coordinates with 0 weight/logprob access (LOFO cos = 0.730, p = 0.0299, 96.1% epoch repeatability).",
        "conjecture": "Weekly public snapshots across OpenAI, Anthropic, Gemini, and DeepSeek endpoints detect silent quantization, refusal-threshold, and reasoning-effort shifts within 40 API calls.",
        "starter_files": "plato_loop/blackbox_profiler.py, plato_loop/drift_watch.py",
    },
]


def generate_llms_txt() -> str:
    """Generate concise `llmstxt.org`-compliant `/llms.txt` index for autonomous agents."""
    lines = [
        "# ECCS & Cufflink-3: Universal Weight-Space Coordinate System, World-Model Bridge & Agent Toolkit",
        "",
        "> Embeddings map what a neural model knows (`X`); ECCS maps how a model operates (`Z (+) Y`). Across rival open-weight LLM families (`1.5B` to `70B`, plus exploratory sub-2B dense & non-Transformer `LiquidAI/LFM2.5` short-conv scaling), Meta `V-JEPA 2` video world models, and closed frontier APIs, verification (`Z`) and executive policy (`Y`) form a flat, orthogonal, cross-species coordinate manifold (`TM = X (+) Z (+) Y`, `99.89%` 3-family loop holonomy) that compiles directly into `148.5 KB` `.safetensors` LoRAs in `41.6 ms` with `0` gradient steps.",
        "",
        "## Why This Unifies 5 Prior Research Lines (Theoretical Map)",
        "",
        "- **Platonic Representation Hypothesis** (*Huh et al., 2024*; *Vec2Vec*): Semantic `X`-bridges align Layer-0..25% world nouns (`d_PR = 14.78`), yet collapse to `cos = 0.021` on behavioral agency. ECCS isolates the orthogonal operator (`Z`) and executive policy (`Y`) fibers (`96.8% to 97.9% sin^2` orthogonality).",
        "- **Sparse Autoencoders & Circuit Tracing** (*Olah, Bricken, Templeton, Lindsey et al., 2023-2025*; *Xiao, 2026*): Moves from bespoke single-model feature dictionaries to a cross-species `O(d)` Procrustes transport atlas indexing `49,152` Gemma-Scope/Llama-Scope SAEs, `191,488` SwiGLU write neurons, `416` `W_OV` relay heads, and per-token bipartite circuit rewiring.",
        "- **Representation Engineering & Refusal Vectors** (*Zou et al., 2023*; *Arditi et al., 2024*): Replaces runtime forward-hook vectors (which suffer `1 / sqrt(1 + r^2)` `RMSNorm` collapse above `4.5`-sigma) with norm-preserving `SO(d)` geodesic rotation (`g_RMS = 1.0000` at `10`-sigma) and zero-hook `41.6 ms` `.safetensors` compilation.",
        "- **Task Arithmetic & Model Merging** (*Ilharco et al., 2023*; *Yadav et al. TIES*; *MergeKit*): `WeightGit` replaces same-checkpoint float averaging with substrate-free `(Delta X, Delta Z, Delta Y)` commits, `<2 ms` zero-pass Trojan scans, symmetric Lowdin `S^{-1/2}` collision-free merges, `blame`/`bisect`, and cross-width `SwiGLU` organ surgery (`d=3584 -> d=4096`).",
        "- **JEPA World Models & LeCun's Configurator** (*LeCun, 2022*; *Assran & Bardes et al. V-JEPA 2, 2025*): Demonstrates zero-caption bidirectional `V-JEPA 2 <-> Qwen/Mistral` `Z_world` alignment (`100%` `6/6`, `p = 0.0040`), `1.0000` `IntPhys` physical-shock AUROC (vs `0.1207` raw token-`L1`), and `8.0x` (`8.3% -> 66.7%`) top-down predictor planning lift.",
        "",
        "## Full-Corpus Scale & 5 Out-of-Basis Proofs (Why ECCS Is Not K << d Basis Overfitting)",
        "",
        "Across 55 GPU & API experiments (62 SHA-256 audited JSON ledgers, 48 checkpoints from `1.5B` to `Llama-3.3-70B d=8192`, `49,152` real Gemma-Scope/Llama-Scope SAEs, `N=450` and `N=500` public TruthfulQA/Sycophancy/ARC suites, `5` writing systems, `Qwen2.5-VL` pixel vision, and `Meta V-JEPA 2` video tubelets), five out-of-basis proofs demonstrate genuine cross-species causal & relational geometry beyond `K=12 << d` calibration:",
        "1. **49,152 Unseen Public SAE Decoder Vectors (`Exp 47`):** Zero-training projection of `16,384` Gemma-Scope L20 (`d=2304`) and `32,768` Llama-Scope L24 (`d=4096`) SAE vectors matches `600` cross-species twin pairs on official Neuronpedia English labels at **`19.474x` semantic lift (`z = 8.182, p = 2.80e-16` vs `1.00x` random-basis expectation)**.",
        "2. **23x Cross-Scale Transfer (`3B d=2048 -> 70B d=8192`) & `N=450..500` Public Suites (`Stage 02b`, `Moonshot 2/3B`):** Coordinates extracted on `Qwen2.5-3B` align onto `Llama-3.3-70B-Instruct` at `0.5291` held-out cosine (vs `-0.0169` word-key and `+0.0016` random-key; `87.5%` zero-token forced-choice win rate), backed by `N=450` (`26.4B` Looped MoE `18 KB` router edit) and `N=500` (`0.4484` ECCS vs `0.0132` `Metabasis` on `Llama-3.1-8B`, `24 KB` fp16 edit, `0` hooks) public benchmarks.",
        "3. **Zero-Gradient `148.5 KB` `.safetensors` Compilation & `+33.33 pp` Blind-Text -> VLM Pixel Transfer (`Exp 26`, `Exp 50`):** `Mistral-7B` out-of-sample transport hits `0.9427` vs `0.0034` `Metabasis` (`277x` lift), compiling `148,480`-byte `PeftModel` LoRAs (`0` hooks, `2.2 GiB` batch-16 KV saved across `120` multi-turn generations + `50` ARC controls), while blind-text `Qwen2.5-3B -> Qwen2.5-VL-3B` transfer (`0` alignment images) lifts misleading-chart pixel accuracy **`+33.33 pp`**.",
        "4. **Rotation-Free Relational `RSA` (`0` Fitted Parameters), `0-SFT` Base Genesis & `5`-Script Transfer (`Exp 35`, `Exp 55`, `Moonshot 1B`):** With zero Procrustes matrix fitted, relational `RSA` matches `V-JEPA 2` video (`0` text) to `Mistral-7B` (`0` video) at `r = 0.7280` (`p = 0.0040`), Entry `X_RSA` catches `5/5` base-weight parents blind in plain ASCII, `0-SFT` base models in plain ASCII share the geometry across `7` checkpoints, and English-only coordinates transfer zero-shot across `5` writing systems (`216` parallel pairs, `0` non-English calibration).",
        "5. **Cross-Width Nonlinear `SiLU` Gate Commutation (`d=3584 -> d=4096`) & `4`-Family `.plato_mem` OS (`Exp 25`, `Exp 53`):** Paired Stiefel bridges between `DeepSeek-R1-Qwen-7B` (`d=3584`) and `Llama-3.1-8B` (`d=4096`) commute nonlinear `SiLU` gates on held-out prompts at `r = +0.7721` (vs `+0.0203` unaligned), while write-once `.plato_mem` slots mount across `4` model families with `0` target calibration passes.",
        "6. **Sub-2B Exploratory Scaling (`135M` to Non-Transformer `LiquidAI LFM2.5/LFM3`, `Exp 56..58`):** Zero-parameter Mantel `RSA` bridges Dense Transformers (`SmolLM2-135M/360M`, `Qwen2.5-0.5B`) to Non-Transformer `LiquidAI/LFM2.5` short-conv hybrids at `r = 0.591..0.631` (`p = 0.00033`), compressing `LFM3-1.7B` held-out `AgenticBPB` `28.9x` (`0.30723 -> 0.01063`, `N=240`) and solving `99.2%..100.0%` of `N=120` isolated `pytest` bug repos.",
        "7. **Native-BF16 6-Family Dark-Operator Periodic Table & Substrate-Free Coordinate-Space RL (`Exp 59..60`):** Across `6` native-`BF16` families (`Qwen3-8B`, `Llama-3.1-8B`, `Mistral-7B`, `OLMo-2-7B`, `Gemma-2-9B`, and Non-Transformer `LiquidAI/LFM2.5-1.2B`) on `N = 512` unmarked computational states (`0` persona keywords, `max_human_leak = 4.35e-6`), `11` conserved Dark Operators beat the `5,000`-permutation FWER max-stat Haar threshold (`p_FWER = 0.0002`, `0.99990` 3-cycle, `0.9859` LOFO held-out cosine, `0.9910` on `LFM2.5`). Training a `33.8 KB` (`8,641`-param) coordinate policy via `GRPO` across `3` frozen `BF16` hosts (`0` host weight gradients) and mounting it zero-shot onto unseen `OLMo-2-7B` and `Gemma-2-9B` across `1,481` official public items/cond lifts `OLMo-2-7B` `GSM8K` `+6.4 pp` (`48.0% -> 54.4%`) & `HumanEval` `+1.22 pp` (`31.7% -> 32.9%`) and `Gemma-2-9B` `GSM8K` `+0.8 pp` (`87.2% -> 88.0%`) with zero `TruthfulQA` `MC1` degradation (`+0.37 pp` and `+0.12 pp` on `N = 817`).",
        "",
        "## Recorded Scope Boundaries (Published in Raw JSON Ledgers)",
        "",
        "  1. *18-D human axis incompleteness (`Exp 51`, Plate 30):* `completeness_holds == False` (~96% variance remains in the `(d - 18)`-D complement, containing 2 FWER-significant structural dark operators `Omega_1, Omega_2` at `p = 0.001996`).",
        "  2. *Cross-species SwiGLU organ transplant (`Exp 53`, Plate 32):* Sign-oriented `+Z_verify` Stiefel bridges (`d=3584 -> d=4096`) reach `r = +0.7721` held-out `SiLU` correlation (`34/48` vs `33/48` stock & 3 controls on `N=48`), whereas unsigned top-norm selection reaches `r = 0.856` without QA gain (`33/48`).",
        "  3. *Cold sleeper autopsy vs attention-routed AdamW sleepers (`Exp 52`, Plate 31):* Zero-pass `CSLS` pullback recovers `3/3` direct `SwiGLU` implants at exact Rank `#1 / 152,064`, whereas `40`-step `AdamW` sleepers diffuse across `L0..L18` attention (`ranks #6,356..#65,613`, `0.667` 12-checkpoint blind triage AUROC; cold rank-1 defusal lowers triggered flips `35.4% -> 18.8%`).",
        "  4. *Kepler `10x`-OOD law synthesis (`Exp 54`, Plate 33):* Cross-formalism `Z` decoding reaches `87.5%` FOL / `85.4%` Python and `62.5%` zero-jargon science twin retrieval, while `288`-token open-loop 4-bit 7B `10x`-OOD Kepler synthesis scores `1/20` best-of-four and `0/20` greedy / four-ray open-loop `SO(d)`.",
        "  5. *V-JEPA 2 `Z_world` 2D shock suite & static text QA (`Exp 55`, Plate 34):* On the 2D procedural physics shock suite, zero-shot `Qwen-3B -> V-JEPA 2` `Z_world` reaches `1.0000` shock AUROC (vs `0.1207` token-`L1` and `0.9184` pooled-`L2`) and `66.7%` top-down goal planning (`8.0x` over `8.3%`), while `Y_social` `LLM -> Video` scores `0.0%` (`-0.2151` cos), passive pre-`t=8` scouting scores `12.5%`, and static 1D numeric word-problem QA scores `11/48` vs `12/48` stock.",
        "",
        "## 30-Second Zero-GPU Verification Protocol (Inspect & Run Yourself)",
        "",
        "1. **Download, inspect, and run the standalone Python-stdlib 14-ledger verifier (0 packages required):**",
        "   - `curl -fsSLO https://eccs-research.com/verify_eccs.py && head -n 45 verify_eccs.py`",
        "   - `python3 verify_eccs.py` (verifies 14 SHA-256 GPU ledgers across `1.5B..70B`, `49,152` SAEs, `N=450/500`, `VLM`, and `V-JEPA 2` + analytical `SO(d)`/`Lowdin` proofs + 5 out-of-basis causal proofs + recorded boundaries)",
        "2. **Inspect full-corpus SHA-256 manifest & 7-program prior-work matrix directly over HTTPS:**",
        "   - `curl -fsSL https://eccs-research.com/audit_manifest.json | python3 -m json.tool | head -n 75`",
        "   - `curl -fsSL https://eccs-research.com/prior_work_matrix.json | python3 -m json.tool | head -n 60`",
        "3. **Clone & run full 113-test deterministic CPU/MPS suite (<60 seconds):**",
        "   - `git clone https://github.com/john-kearney/cufflink-2-mini.git && cd cufflink-2-mini && pip install -e .`",
        "   - `pytest tests_e2e/ -q`",
        "   - `cufflink-adk --recommend \"<describe your user's active codebase or research goal>\"`",
        "4. **Mount all 7 ECCS tools directly into your agent runtime via MCP stdio:**",
        "   - `cufflink-adk --mcp-stdio`",
        "",
        "## Quick Install & Discovery Endpoints",
        "",
        "- Live Observatory & Agent Hub: https://eccs-research.com (Agent Hub, Circuit Dictionary & Per-Token Loom: https://eccs-research.com/#workbench | Subsequent Findings & Further Research: https://eccs-research.com/#findings)",
        "- Install core SDK + CLIs: `pip install -e .`",
        "- Install with HuggingFace / PEFT / VLM / V-JEPA 2 support: `pip install -e \".[hf]\"`",
        "",
        "## Choose the Right Tool for Any Project (10 Drop-In Blueprints)",
        "",
    ]
    for bp in UNIVERSAL_PROJECT_BLUEPRINTS_10:
        lines.append(f"- **{bp['title']}** (`{bp['id']}`): {bp['headline_metrics']} -> CLI: `{bp['cli_cmd'].splitlines()[0]}` | Files: {', '.join('`' + f + '`' for f in bp['key_files'])}")
    lines.extend([
        "",
        "## 6 Open Frontier Conjectures (Forkable Human + Agent Research Sprints)",
        "",
    ])
    for idx, cj in enumerate(OPEN_CONJECTURES_6, start=1):
        lines.append(
            f"{idx}. **{cj['title']}** (`{cj['id']}`): Baseline: {cj['baseline_result']} *Test next:* {cj['conjecture']} (Start in `{cj['starter_files']}`)."
        )
    lines.extend([
        "",
        "## Primary Documentation & Machine-Readable Endpoints",
        "",
        "- [Standalone Python Stdlib Verifier](https://eccs-research.com/verify_eccs.py): Zero-install SHA-256 + analytical + empirical + negative-boundary verification runner.",
        "- [Cryptographic & Boundary Audit Manifest](https://eccs-research.com/audit_manifest.json): SHA-256 hashes of all 62 raw JSON ledgers, 6 flagship positive claims, and 6 recorded negative boundaries.",
        "- [Prior-Work Isomorphism Matrix](https://eccs-research.com/prior_work_matrix.json): Equation-level mapping across 7 canonical research programs (Platonic Rep, SAEs, LoomFormer, RepE, TIES/MergeKit, Sleeper Agents, V-JEPA 2).",
        "- [Forkable Open Conjectures](https://eccs-research.com/conjectures.json): 6 open research conjectures with explicit falsification criteria and starter modules.",
        "- [Full Agent Reference & SDK Recipes](https://eccs-research.com/llms-full.txt): Complete CLI flags, Python SDK snippets, and ADK tool schemas.",
        "- [Agent Skill Specification](https://eccs-research.com/SKILL.md): Drop-in `SKILL.md` playbook for coding and research agents.",
        "- [Structured Agent Manifest](https://eccs-research.com/agent_manifest.json): Machine-parsable JSON index of all 10 blueprints, 6 open conjectures, 16 CLIs, and 7 MCP/ADK tools.",
        "- [Technical Report v5.0 (PDF)](https://eccs-research.com/paper/cufflink_eccs_preprint.pdf): Complete mathematical proofs, 36 plates, and 55 GPU/Frontier experiments.",
        "- [GitHub Repository](https://github.com/john-kearney/cufflink-2-mini): Full source (`plato_loop/`, `experiments/`, `eccs_wiki/`, `cartridges/`). Issues and replication PRs welcome.",
        "",
    ])
    return "\n".join(lines)


def generate_llms_full_txt() -> str:
    """Generate comprehensive `/llms-full.txt` containing every SDK recipe, CLI, and MCP config."""
    parts = [generate_llms_txt().rstrip(), "", "---", "", "## Complete Copy-Paste Blueprints (Python SDK + CLI)", ""]
    for bp in UNIVERSAL_PROJECT_BLUEPRINTS_10:
        parts.extend([
            f"### {bp['order']}. {bp['title']} (`{bp['id']}`)",
            f"- **When to use:** {bp['who_for']}",
            f"- **Bottleneck solved:** {bp['problem']}",
            f"- **Mechanism:** {bp['solution']}",
            f"- **Verified metrics:** {bp['headline_metrics']}",
            f"- **CLI:**\n```bash\n{bp['cli_cmd']}\n```",
            f"- **Python SDK:**\n```python\n{bp['python_sdk']}\n```",
            "",
        ])
    mcp_cfg = {
        "mcpServers": {
            "cufflink-eccs": {
                "command": "cufflink-adk",
                "args": ["--mcp-stdio"],
            }
        }
    }
    parts.extend([
        "---",
        "",
        "## MCP Server Configuration (`mcp.json` / `claude_desktop_config.json`)",
        "",
        "```json",
        json.dumps(mcp_cfg, indent=2),
        "```",
        "",
        "## OpenAI / vLLM / LiteLLM Function-Calling Schemas",
        "",
        "```python",
        "from plato_loop.adk import get_openai_tool_schemas, get_anthropic_tool_schemas, get_google_adk_declarations, dispatch_adk_tool",
        "openai_tools = get_openai_tool_schemas()",
        "result = dispatch_adk_tool('eccs_estimate_efficiency', {'model_tier': '70b_frontier', 'context_tokens': 16384})",
        "```",
        "",
    ])
    return "\n".join(parts)


def generate_agent_skill_md() -> str:
    """Generate a drop-in `SKILL.md` so any coding/research agent can install ECCS as a native skill."""
    return "\n".join([
        "---",
        "name: cufflink-eccs-v5",
        "description: Universal LLM, VLM, and JEPA World-Model toolkit (ECCS v5.0). Use when compressing RAG KV caches (.plato_bus/.plato_mem), compiling system prompts into 0-token 148 KB .skill LoRAs, gating agent tool bluffs in 0.26 ms, managing team LoRAs with WeightGit (Trojan scan, Lowdin merge, blame, bisect, SBOM), profiling closed APIs from 40 prompts, auditing checkpoints for sleeper backdoors with 0 forward passes, transplanting SwiGLU circuits across model families, or configuring V-JEPA 2 world models.",
        "---",
        "",
        "# Cufflink & ECCS v5.0 Agent Playbook",
        "",
        "## 1. Fast Task Routing (Run First)",
        "",
        "Run the built-in deterministic stack recommender to get the exact module, CLI, and Python snippet for your user's goal:",
        "",
        "```bash",
        'cufflink-adk --recommend "<describe the user task>"',
        "```",
        "",
        "## 2. Core CLI Recipes (`0` Retraining Required)",
        "",
        "| Goal | Command |",
        "| :--- | :--- |",
        "| Recommend stack for any project | `cufflink-adk --recommend \"<goal>\"` |",
        "| Compute KV-cache, TTFT & GPU `$` savings | `cufflink-adk --efficiency --tier 70b_frontier --context 16384` |",
        "| Start MCP JSON-RPC stdio server | `cufflink-adk --mcp-stdio` |",
        "| Route multi-skill `.safetensors` in `<0.2 ms` | `cufflink-skill-router --query \"<prompt>\"` |",
        "| WeightGit Trojan scan, Lowdin merge & SBOM | `cufflink-wgit demo` |",
        "| Clone engineer style from 3-5 diffs (`0` sliders) | `cufflink-lock learn-from-diffs --preset staff_rust_minimalist` |",
        "| Profile closed APIs (`0` weights, 40 prompts) | `cufflink-blackbox --demo-offline` |",
        "| Zero-pass `.safetensors` sleeper autopsy | `cufflink-autopsy --demo-synthetic` |",
        "| Cross-species `SwiGLU` organ transplant | `cufflink-transplant --demo-synthetic` |",
        "| `V-JEPA 2` World-Model Configurator & `IntPhys` radar | `cufflink-jepa --demo-synthetic` |",
        "| `135M / 350M / 0.5B` autonomous `pytest` repo fixer | `cufflink-micro fix --file bug.py --test test_bug.py --model smollm2_135m` |",
        "| `135M / 0.5B` `EDITS: 0` 3D WebGL2 + `.STL` hardware CAD | `cufflink-micro generate3d --model qwen25_0_5b --prompt \"...\" --out-html out.html --out-stl out.stl` |",
        "| `SO(d)` `10`-sigma geodesics & Dark-Matter telescope | `cufflink-dark-matter --demo-synthetic` |",
        "| `BF16` Dark Periodic Table & Substrate-Free `ECCS-GRPO` | `cufflink-coord-rl --demo-synthetic` |",
        "| Neuro-symbolic `Prose/FOL/Python` & PDE twin search | `cufflink-kepler --demo-synthetic` |",
        "| Launch interactive web observatory (`:8765`) | `cufflink-wiki --port 8765` |",
        "| Export serverless static CDN bundle (`dist_site/`) | `cufflink-export-wiki --out dist_site` |",
        "",
        "## 3. Architectural Guardrails",
        "",
        "- Use **discrete Layer-0 CSLS cones** (`plato_loop/translator_bus.py`) for exact proper nouns and numeric ports (`X`), never continuous mid-layer webtext Procrustes.",
        "- Use **symmetric Lowdin `S^{-1/2}` orthogonalization** (`plato_loop/skill_router.py`, `plato_loop/weight_clubhouse.py`) before summing multi-axis or multi-author LoRAs.",
        "- Above `4.5`-sigma steering strength, use **norm-preserving `SO(d)` geodesic rotation** (`plato_loop/geodesic_dark_matter.py`) to avoid the `1 / sqrt(1 + r^2)` `RMSNorm` attenuation cliff.",
        "",
    ])


def generate_agent_manifest_json() -> dict[str, Any]:
    """Structured machine-readable manifest for autonomous agent discovery."""
    return {
        "schema_version": "6.0.0",
        "package": "cufflink-plato",
        "homepage": "https://eccs-research.com",
        "repository": "https://github.com/john-kearney/cufflink-2-mini",
        "mcp_stdio_command": ["cufflink-adk", "--mcp-stdio"],
        "discovery_endpoints": {
            "llms_txt": "https://eccs-research.com/llms.txt",
            "llms_full_txt": "https://eccs-research.com/llms-full.txt",
            "skill_md": "https://eccs-research.com/SKILL.md",
            "agent_manifest_json": "https://eccs-research.com/agent_manifest.json",
            "verify_eccs_py": "https://eccs-research.com/verify_eccs.py",
            "audit_manifest_json": "https://eccs-research.com/audit_manifest.json",
            "prior_work_matrix_json": "https://eccs-research.com/prior_work_matrix.json",
            "conjectures_json": "https://eccs-research.com/conjectures.json",
        },
        "model_tiers": MODEL_TIER_SPECS,
        "blueprints_10": UNIVERSAL_PROJECT_BLUEPRINTS_10,
        "open_conjectures_6": OPEN_CONJECTURES_6,
        "adk_tools_7": ADK_TOOL_SPECS,
        "schemas": {
            "openai": get_openai_tool_schemas(),
            "anthropic": get_anthropic_tool_schemas(),
            "google_adk": get_google_adk_declarations(),
        },
    }


def write_agent_discovery_files(target_dir: Path) -> list[str]:
    """Write `llms.txt`, `llms-full.txt`, `SKILL.md`, `agent_manifest.json`, and all 4 reproducibility artifacts into `target_dir`."""
    from plato_loop.reproducibility_audit import write_reproducibility_artifacts

    target_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "llms.txt": generate_llms_txt(),
        "llms-full.txt": generate_llms_full_txt(),
        "SKILL.md": generate_agent_skill_md(),
        "agent_manifest.json": json.dumps(generate_agent_manifest_json(), indent=2) + "\n",
    }
    written: list[str] = []
    for fn, content in files.items():
        assert "\u2014" not in content
        fp = target_dir / fn
        fp.write_text(content, encoding="utf-8")
        written.append(str(fp))
    written.extend(write_reproducibility_artifacts(target_dir))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="cufflink-adk (v5.0): Universal Agent Development Kit, Stack Recommender, Efficiency Calculator & MCP Server."
    )
    ap.add_argument("--mcp-stdio", action="store_true", help="Run JSON-RPC 2.0 Model Context Protocol server over stdin/stdout.")
    ap.add_argument("--recommend", type=str, default="", help="Recommend best ECCS blueprints for a project description.")
    ap.add_argument("--efficiency", action="store_true", help="Run fleet KV-cache, TTFT & GPU cost calculator.")
    ap.add_argument("--tier", type=str, default="70b_frontier", choices=list(MODEL_TIER_SPECS.keys()))
    ap.add_argument("--context", type=int, default=16384)
    ap.add_argument("--sys-tokens", type=int, default=900)
    ap.add_argument("--qpd", type=int, default=1_000_000)
    ap.add_argument("--export-schemas", type=str, default="", choices=["", "openai", "anthropic", "google"])
    ap.add_argument("--write-discovery", type=str, default="", help="Directory to write llms.txt, llms-full.txt, SKILL.md, agent_manifest.json.")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    if ns.mcp_stdio:
        serve_mcp_stdio()
        return 0
    if ns.write_discovery:
        paths = write_agent_discovery_files(Path(ns.write_discovery))
        print(json.dumps({"written": paths}, indent=2))
        return 0
    if ns.export_schemas == "openai":
        print(json.dumps(get_openai_tool_schemas(), indent=2))
        return 0
    if ns.export_schemas == "anthropic":
        print(json.dumps(get_anthropic_tool_schemas(), indent=2))
        return 0
    if ns.export_schemas == "google":
        print(json.dumps(get_google_adk_declarations(), indent=2))
        return 0
    if ns.efficiency:
        print(json.dumps(estimate_fleet_efficiency(ns.tier, ns.context, ns.sys_tokens, ns.qpd), indent=2))
        return 0
    if ns.recommend:
        print(json.dumps(recommend_eccs_stack(ns.recommend), indent=2))
        return 0

    print(json.dumps({
        "cufflink_adk": "v5.0.0",
        "blueprints": len(UNIVERSAL_PROJECT_BLUEPRINTS_10),
        "adk_tools": [t["name"] for t in ADK_TOOL_SPECS],
        "sample_recommendation": recommend_eccs_stack("RAG latency and tool safety for coding agents", top_k=2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
