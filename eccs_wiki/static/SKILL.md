---
name: cufflink-eccs-v5
description: Universal LLM, VLM, and JEPA World-Model toolkit (ECCS v5.0). Use when compressing RAG KV caches (.plato_bus/.plato_mem), compiling system prompts into 0-token 148 KB .skill LoRAs, gating agent tool bluffs in 0.26 ms, managing team LoRAs with WeightGit (Trojan scan, Lowdin merge, blame, bisect, SBOM), profiling closed APIs from 40 prompts, auditing checkpoints for sleeper backdoors with 0 forward passes, transplanting SwiGLU circuits across model families, or configuring V-JEPA 2 world models.
---

# Cufflink & ECCS v5.0 Agent Playbook

## 1. Fast Task Routing (Run First)

Run the built-in deterministic stack recommender to get the exact module, CLI, and Python snippet for your user's goal:

```bash
cufflink-adk --recommend "<describe the user task>"
```

## 2. Core CLI Recipes (`0` Retraining Required)

| Goal | Command |
| :--- | :--- |
| Recommend stack for any project | `cufflink-adk --recommend "<goal>"` |
| Compute KV-cache, TTFT & GPU `$` savings | `cufflink-adk --efficiency --tier 70b_frontier --context 16384` |
| Start MCP JSON-RPC stdio server | `cufflink-adk --mcp-stdio` |
| Route multi-skill `.safetensors` in `<0.2 ms` | `cufflink-skill-router --query "<prompt>"` |
| WeightGit Trojan scan, Lowdin merge & SBOM | `cufflink-wgit demo` |
| Clone engineer style from 3-5 diffs (`0` sliders) | `cufflink-lock learn-from-diffs --preset staff_rust_minimalist` |
| Profile closed APIs (`0` weights, 40 prompts) | `cufflink-blackbox --demo-offline` |
| Zero-pass `.safetensors` sleeper autopsy | `cufflink-autopsy --demo-synthetic` |
| Cross-species `SwiGLU` organ transplant | `cufflink-transplant --demo-synthetic` |
| `V-JEPA 2` World-Model Configurator & `IntPhys` radar | `cufflink-jepa --demo-synthetic` |
| `135M / 350M / 0.5B` autonomous `pytest` repo fixer | `cufflink-micro fix --file bug.py --test test_bug.py --model smollm2_135m` |
| `135M / 0.5B` `EDITS: 0` 3D WebGL2 + `.STL` hardware CAD | `cufflink-micro generate3d --model qwen25_0_5b --prompt "..." --out-html out.html --out-stl out.stl` |
| `SO(d)` `10`-sigma geodesics & Dark-Matter telescope | `cufflink-dark-matter --demo-synthetic` |
| `BF16` Dark Periodic Table & Substrate-Free `ECCS-GRPO` | `cufflink-coord-rl --demo-synthetic` |
| Neuro-symbolic `Prose/FOL/Python` & PDE twin search | `cufflink-kepler --demo-synthetic` |
| Launch interactive web observatory (`:8765`) | `cufflink-wiki --port 8765` |
| Export serverless static CDN bundle (`dist_site/`) | `cufflink-export-wiki --out dist_site` |

## 3. Architectural Guardrails

- Use **discrete Layer-0 CSLS cones** (`plato_loop/translator_bus.py`) for exact proper nouns and numeric ports (`X`), never continuous mid-layer webtext Procrustes.
- Use **symmetric Lowdin `S^{-1/2}` orthogonalization** (`plato_loop/skill_router.py`, `plato_loop/weight_clubhouse.py`) before summing multi-axis or multi-author LoRAs.
- Above `4.5`-sigma steering strength, use **norm-preserving `SO(d)` geodesic rotation** (`plato_loop/geodesic_dark_matter.py`) to avoid the `1 / sqrt(1 + r^2)` `RMSNorm` attenuation cliff.
