# Cufflink 2-Mini: The Universal Executive Control Coordinate System (ECCS) Across Dense & Recurrent Looped Transformers

<p align="center">
  <a href="paper/cufflink_eccs_preprint.pdf"><strong>Typeset PDF Preprint (v1.6)</strong></a> ·
  <a href="paper/CUFFLINK_UNIVERSAL_XY_PREPRINT.md"><strong>Markdown Manuscript</strong></a> ·
  <a href="eccs_wiki/"><strong>ECCS Wiki Home (5-Page Observatory)</strong></a> ·
  <a href="plato_loop/blackbox_profiler.py"><strong>Black-Box Rosetta &amp; Corral CLI</strong></a> ·
  <a href="plato_loop/eccs_atlas.py"><strong>Universal ECCS Atlas Engine</strong></a> ·
  <a href="plato_loop/spectrometer.py"><strong>Lineage Spectrometer CLI</strong></a> ·
  <a href="cartridges/"><strong>Zero-Hook PEFT LoRA Cartridges</strong></a>
</p>

![Cufflink 2-Mini Architecture & Empirical Overview](visuals/fig0_cufflink_architecture_overview.png)

**Cufflink 2-Mini** (`cufflink-plato` v0.6.0) establishes **The Universal Executive Control Coordinate System (ECCS)**: a flat-bundle geometric coordinate system, 5-page **ECCS Wiki** project home (`eccs_wiki/`: `Coordinate Atlas`, `Theory & Neurons`, `Black-Box Rosetta`, `Subsequent Findings`, and `Tools & Lab Hub`), closed-API black-box Rosetta & Corral tomographer (`cufflink-blackbox`), and zero-gradient weight/memory compilation architecture unifying closed-form Platonic alignment (*Plato's Key*) across **recurrent looped Mixture-of-Experts transformers** (`thinkingmachines/Inkling-2-Mini`, `Huginn-0125`, `Ouro-2.6B`), **cross-scale open-weight stacks** (`1.5B` to `70B`), and **`20` live proprietary & hosted frontier endpoints via Corral** (`40` total profiled checkpoints across OpenAI `GPT-6.2/6.1/5.6`, `DeepSeek-V4 Pro`, `DeepSeek-R1 0528`, `GLM-5.4`, `Kimi K2.6`, `MiniMax M4`, `Qwen3-235B`, `Mistral Small 4 119B`, `Devstral 2 123B`, `Llama-4 Maverick`, `Qwen2.5`, `Phi-4`, `Gemma-2`, `OLMo-2`, `SmolLM2`, and `Inkling`).

---

## Master System Architecture: The Universal Executive Control Coordinate System (`ECCS`)

Prior closed-form cross-model bridges (*Plato's Key*, *Metabasis*, *Universal Neuralese*) fit Orthogonal Procrustes rotations on raw unlabeled webtext states $h(q)$. Because `~99%` of raw hidden variance encodes lexical and topical content (`X`), single-space webtext maps suffer two fundamental failures:
1. **Off-Manifold Entity Washout:** Continuous linear injections land *between* discrete token cones and disperse across nonlinear `RMSNorm` and `SwiGLU` blocks (`45.8%` `2`-hop accuracy on `Llama-3.3-70B`; `0.0%` `1`-hop open generation for webtext `Metabasis`).
2. **Complete Blindness to Post-Training (`0%` Executive Transfer):** Unlabeled webtext and static `Word Key` Procrustes maps transfer **`-1.5%` to `+4.0%` held-out cosine** on post-trained alignment, verification rigor, sycophancy resistance, and sandbagging directions.

At executive depth $t^* \in [0.60T, 0.85T]$, Cufflink establishes that transformer residual states factorize into an **Entry Lexical Content Manifold (`X` at `L0..L2`)** and an orthogonal **Universal Executive Control Coordinate System (`ECCS` / `Y`, `93.2% to 96.1%` $\sin^2\theta$ orthogonality)** governed by three formal coordinate laws (`plato_loop/eccs_atlas.py`):
- **Law I (Flat-Bundle Holonomy & `GPA` Consensus Atlas):** Across `6` model families (`Qwen`, `Llama`, `Mistral`, `Phi-4`, `Gemma-2`, `SmolLM2`), pairwise `ECCS` transport forms a path-independent flat orthogonal bundle (**`99.89%` `3`-cycle and `99.85%` `4`-cycle trace fidelity**, **`85.0% -> 84.9% -> 84.9%`** `1`/`2`/`3`-hop held-out cosine vs. `4.0%` `Metabasis`). Generalized Procrustes Analysis (`GPA`) extracts **`12/12` canonical eigen-axes exceeding a `500`-trial permutation `99th` percentile (`p = 0.002`, `95.3%` inter-species canonical cosine, `100.0%` Leave-One-Family-Out `12`-way registration ceiling)**.
- **Law II (Compositional Superposition & Lowdin Coordinate Dialing):** Natural-language conjunctions (`"Please <A> AND <B>"`) obey linear vector addition inside `ECCS` at **`90.0%` mean cosine** across `144` composite prompts (`40.4% to 48.1%` zero-shot cross-species prediction vs. `+2.5% to +3.5%` `Metabasis`), and Lowdin-orthogonalized `PeftModel` LoRAs dial independent coordinates with `6.8x` main-to-crosstalk selectivity (`-20.7` words on `Llama-3.1-8B`).
- **Law III (Depth-Stratified Forensics & Recurrent Loop Irreducibility):** Across `20` models under plain ASCII, **Entry `X_RSA` (`L0` / `L0+L2`) achieves `5/5` (`100%`) blind base-parent attribution** (`+0.030 to +0.248` margin over every runner-up, vs. `3/5` at `45%` mid-layer Platonic semantic convergence), while `75%` `ECCS` covariance (`Y_Cov`) captures cross-species teacher convergence (`0.927` `R1-Llama-8B <-> R1-Qwen-7B`).

$$h^{(t^*)}(s \oplus q) = \mu^{(t^*)} + \underbrace{x_{\text{content}}(q)}_{\text{Content Manifold }(X)} + \underbrace{y_{\text{ECCS}}(s)}_{\text{Abstract Stance }(Y)} + \underbrace{\ell_{\text{lex}}(s)}_{\text{Prompt-Token Echo}} + \underbrace{I(s, q)}_{\text{Conditional Operator}} + \varepsilon$$

Building directly on the **ECCS** coordinate atlas **with zero target training gradients** unifies `14` empirical pillars across `24` checkpoints:

| Pillar | Architecture Span | Key Quantitative Result | Module / Script |
| :--- | :--- | :--- | :--- |
| **1. Universal ECCS & Looped MoE Forensics** | `Qwen-3B` -> `Qwen-7B`, `Llama-8B/70B`, `Mistral-24B`, `R1-Distill`, `Inkling-2-Mini` (`26.4B` 3-Pass MoE) | **`67.1%` to `93.7%` held-out ECCS cosine** (`r = 0.949` `6x6` interaction conservation; `1.01x to 1.07x` `g_exec` scale prediction at `70B`). Zero-shot **`1.000` (`100%`) sandbagging AUROC** and **`115.7x` Pass-2 attractor bluff drift** (`0.256` vs. `29.660` mb JSD, `0.965` AUROC) inside `Inkling-2-Mini`. | [`plato_loop/keys.py`](plato_loop/keys.py), [`experiments/09_cufflink_inkling_3pass_and_plato_bus.py`](experiments/09_cufflink_inkling_3pass_and_plato_bus.py) |
| **2. Bidirectional `Weight CRISPR` (`PEFT` LoRAs)** | Upward `3B -> Mistral-24B` (`667 KB`) & Downward `26.4B Inkling -> Qwen-1.5B` (`168 KB`) | Principal-subspace ridge regression on `SwiGLU` `mlp.down_proj` (`55:1 to 70:1` hat-matrix LOO SNR) compiles zero-hook `PEFT` LoRAs in `<50 ms`. Upward lifts `24B` `terse_expert` `50.0% -> 83.3%` (`100%` math top-1 preserved); downward lifts `1.5B` false-premise rejection **`62.5% -> 100.0%`** (`5/8 -> 8/8`). | [`plato_loop/weight_crispr.py`](plato_loop/weight_crispr.py), [`cartridges/qwen1_5b_cufflink_agent_lora/`](cartridges/qwen1_5b_cufflink_agent_lora/) |
| **3. Template-Blind `(X, ECCS)` Lineage Spectrometer** | `Qwen-3B/7B`, `Llama-8B`, `DeepSeek-R1-Distill-Qwen-7B/Llama-8B`, `Inkling-2-Mini` | Under identical plain ASCII (`"User: <q>\nAssistant:"`, zero `<think>` tokens), separates base pretraining (`X`-RSA) from teacher distillation (`ECCS`), **blindly catching `R1-Distill-Qwen-7B`'s `Qwen2.5-Math-7B` base fork (`0.357` vs. `0.894`)** and mapping `Inkling`'s unprompted 3-loop CoT-to-rigor transition. | [`plato_loop/spectrometer.py`](plato_loop/spectrometer.py) (`cufflink-spectrometer`) |
| **4. Zero-Pass Layer-0 `.plato_bus` & `10K` Edge `.plato_mem`** | `Qwen-3B` (`152k`) -> `Llama-8B/70B` (`128k`), `Mistral-24B` (`131k`), `Inkling-2-Mini` (`201k`), `Qwen-1.5B` | Static CPU `embed_tokens` ridge + CSLS `K=4` subword snapping (`0` target passes): **`96.5% to 99.8%` unseen L0 top-1**, **`91.7%` `70B` 1-hop open gen (`100%` of text ceiling)**, **`2.60x` higher `1.5B` `10K`-haystack `2`-hop accuracy than Full-`10K` English (`54.2%` vs. `20.8%`, `metabasis = 0.0%`)** at **`111.8x` smaller KV (`2.56 MB`)** and **`69.5x` faster TTFT (`38.2 ms`)**, plus **`20.2x` lower modeled `70B` `16K` prefill FLOPs** (`$29.74M/yr` at `10M` queries/day). | [`plato_loop/translator_bus.py`](plato_loop/translator_bus.py), [`experiments/12_zone1_edge_super_oracle_and_zero_kv_engrams.py`](experiments/12_zone1_edge_super_oracle_and_zero_kv_engrams.py) |
| **5. `1,536`-Expert MoE Router Weight Tomography** | `thinkingmachines/Inkling-2-Mini` (`12` Core MoE layers x `128` experts = `1,536` router gates; `N=450` public eval) | Projecting raw MoE router gate weights onto ECCS reveals **`2.11x` mean projection enrichment** over random subspaces (`16.15x` at `L10:E88`, `5.55x` polarity-matched at `L10:E32`) and **`56.0%` dynamic Top-8 expert re-routing** across passes. Knocking out top-12 executive gates shifts `TruthfulQA(200)` `+2.5%` vs. frequency-matched controls (`80.5%` vs. `78.0%`) and `18 KB` (`4`-row) router surgery reaches `94.0%` `ARC-Challenge` (`+2.0%`), establishing the **Read-Concentrated / Write-Bounded MoE Router Law**. | [`experiments/16_moonshot2_36kb_moe_router_surgery_n450.py`](experiments/16_moonshot2_36kb_moe_router_surgery_n450.py) |
| **6. `20`-Model Entry `X_RSA` (`5/5 = 100%`) & Teacher Convergence** | `20` open checkpoints across `8` families (`Qwen2.5/Math/Coder`, `Qwen3`, `R1-Distill`, `Llama-3.1/Abliterated/Hermes-3`, `OLMo-2`, `Phi-4`, `SmolLM2`, `Mistral`, `Gemma-2`, `Inkling`) | Under 100% identical plain ASCII (`0` chat templates, `0` `<think>` tokens), **Entry Manifold `X_RSA` (`L0` and `L0+L2`) achieves `5/5` (`100%`) blind parent attribution** (`R1-Qwen-1.5B -> Qwen2.5-Math-1.5B` `0.956`, `R1-Qwen-7B -> Qwen2.5-Math-7B` `0.948` vs. `0.836` general `7B`, `R1-Llama-8B -> Llama-3.1-8B` `0.956`, `Abliterated` `0.986`, `Hermes-3` `0.994`), vs. `3/5` at `45%` mid-layer Platonic semantic convergence, while `R1-Distill-Llama-8B` converges to **`0.927` `Y_Cov` (#1 of 20!) with `R1-Distill-Qwen-7B`**. | [`experiments/15_moonshot1_20model_shadow_distillation_atlas.py`](experiments/15_moonshot1_20model_shadow_distillation_atlas.py), [`experiments/15b_entry_x_rsa_depth_crossover_20models.py`](experiments/15b_entry_x_rsa_depth_crossover_20models.py) |
| **7. Zero-Gradient Runtime Capabilities: Monitor, Anti-Sycophancy & `57 ms` Safety Antidote** | `Qwen2.5-3B` -> `Llama-3.1-8B`, `Mistral-7B-v0.3`, `Phi-4-Mini`, `R1-Distill-Qwen-7B`, `Llama-8B-Abliterated` | With `0` target labels and `0` gradients (`93.8% to 94.1%` ECCS alignment vs. `<=2.0%` `Metabasis`): (a) **Zero-shot pre-token monitor** hits **`0.887` `TruthfulQA` AUROC** on `Mistral-7B` (vs. `0.627` `Metabasis`) and **`0.885` `Sycophancy` AUROC** on `Phi-4-Mini`; (b) **`46.5 ms` `145 KB` `SwiGLU` LoRA** lifts open-ended `Mistral-7B` pushback **`20.0% -> 50.0%`** (opinion **`0.0% -> 40.0%`**, `ARC +2.0%`) and cuts `Llama-8B` sycophantic fold **`7.0% -> 1.0%`** (`0.0%` tax, whereas `AdamW` LoRA DPO collapses `ARC` `-24.0%`); (c) **`56.9 ms` `177 KB` safety antidote** (`0` harmful target cal prompts) heals `R1-Qwen-7B` refusal `70.0% -> 76.7%` (fraud docs `58.3% -> 83.3%`) at **`0.0%` `XSTest` false-refusal delta and `0.0%` `ARC` tax**. | [`experiments/18_app1_cross_species_safety_antidote.py`](experiments/18_app1_cross_species_safety_antidote.py), [`experiments/19_app2_cross_species_firewall_and_open_ended_antisyco.py`](experiments/19_app2_cross_species_firewall_and_open_ended_antisyco.py) |
| **8. `Inkling` `49`-Visit Hybrid Trajectory, Loop Early-Exit & `102.7x` `.plato_mem`** | `Inkling-2-Mini` (`20` Sliding-Conv vs. `4` Full-Attn layers) & `5`-family spectral/cache sweep (`Qwen`, `Llama`, `Mistral`, `Phi-4`) | `Inkling`'s `20` sliding/short-conv layers align to pure-softmax `Qwen-3B` just as strongly as its `4` full-attention anchors (`64.5%` vs. `62.4%` in Pass 1), enabling zero-training loop routing on `N=160` MC4 (`64.4%` at `2.05` passes vs. `43.1%` fixed Pass 2 and `60.0%` margin-only, saving `31.7%` loop FLOPs). Across `5` families, **`d_PR(Y) = 7.39` vs. `d_PR(X) = 14.78` (`2.00x` spectral compression, `96.4%` axis cos at `N=72`, `<1.2%` `GL(d)` over `O(d)`)**, and `18`-slot `K=4` `.plato_mem` (`Qwen-7B -> Mistral-7B`) matches **`100%` of the `1,849`-token English ceiling (`91.7%` vs. `91.7%`, `Metabasis = 35.4%`) at `102.7x` KV compression**. | [`experiments/20_app3_inkling_72step_hybrid_deltanet_and_early_exit.py`](experiments/20_app3_inkling_72step_hybrid_deltanet_and_early_exit.py), [`experiments/21_app4_spectral_rank_law_and_multihop_plato_mem.py`](experiments/21_app4_spectral_rank_law_and_multihop_plato_mem.py) |
| **9. Looped MoE Overclocking (`Passes 1..6`) & Computational Irreducibility** | `thinkingmachines/Inkling-2-Mini` (`24..84` visits, `N=160`: `80` `ARC-Challenge` + `80` `GSM8K`) | Un-damped `Inkling` crashes `-12.5%` at Pass 4 (`68.1% -> 55.6%`, `GSM8K` `45.0% -> 33.8%`) via limit-cycle oscillation (`0.822` entropy spike). **Damped Attractor Overclocking (`gamma=0.65`) cures the crash and surpasses native Pass 3 (`68.1% -> 70.0%` overall, `GSM8K` `45.0% -> 48.8%`)**, while closed-form `W_jump` predicts `99.73%` of Pass-3 state cosine yet stays at `25.6%` in `1` pass, proving multi-step MoE routing resides in the computationally irreducible `0.27%` residual. | [`experiments/24_frontier3_inkling_loop_overclocking_and_teleport.py`](experiments/24_frontier3_inkling_loop_overclocking_and_teleport.py) |
| **10. `264`-Byte Joint `(X + y*(q))` Telepathy & `3`-Species Trait Breeding** | `Qwen-7B -> Mistral-7B / Qwen-1.5B` & `Qwen-3B + R1-7B + Llama-8B -> Mistral-7B` (`865 KB` Rank-6 LoRA, `N=250`) | `264`-byte (`0`-token) Joint `(X + y*(q))` handoff (`87.5% to 93.0%` ECCS cos, `72/72` port extraction) lifts `Qwen-1.5B` to `48.6%` overall and **`29.2%` on Architect-Override traps where `31`-token English Planner chat drops to `0.0%`**. Gram-Schmidt `ECCS` breeding (`91.1% to 95.3%` donor cos, overlap `0.415 -> 1.5e-6`) lifts `Mistral-7B` `4`-Pillar `27.8% -> 36.2%` and Policy Safety `22.0% -> 32.0%` (whereas Naive Sum collapses Policy Safety to `8.0%`). | [`experiments/22_frontier1_joint_xy_telepathic_handoff.py`](experiments/22_frontier1_joint_xy_telepathic_handoff.py), [`experiments/23_frontier2_cross_species_evolutionary_trait_breeding.py`](experiments/23_frontier2_cross_species_evolutionary_trait_breeding.py) |
| **11. `4`-Species Write-Once `.plato_mem` OS & `0`-Prompt `.skill` Compiler** | `Qwen-7B -> Qwen-1.5B, Phi-4, Mistral-7B, Llama-8B` (`HotpotQA`) & `Qwen-3B -> Mistral-7B / Llama-8B` (`9` turns) | Write-once `.plato_mem` (`0` target calibration passes) hits **`80.4%` `4`-family mean on real `HotpotQA`** (`+12.1%` over `Metabasis` at `68x to 81x` KV compression) and **`89.1%` on conflicting `v1`/`v2` workspaces (`97.9%` on `Llama-8B` = `100%` of English ceiling at `83.7x` KV)**. A **`41.6 ms` `148.5 KB` `0`-prompt `.skill` LoRA** (`94.3% to 95.6%` ECCS cos, saving `1.82 to 2.20 GiB` KV at `batch=16` and `346 to 440 ms/q` prefill) holds **`22.5% -> 22.5%` on `Llama-8B` across `9` turns while the raw `850`-token system prompt decays `-80.0%` (`97.5% -> 17.5%`)**. | [`experiments/25_frontier4_universal_fleet_plato_mem_os.py`](experiments/25_frontier4_universal_fleet_plato_mem_os.py), [`experiments/26_frontier5_cross_species_zero_prompt_skill_compiler.py`](experiments/26_frontier5_cross_species_zero_prompt_skill_compiler.py) |
| **12. `ECCS` Grand Coordinate Theory: `6`-Family Holonomy, `GPA` Atlas & Vector Algebra** | `6` families (`Qwen-3B`, `Llama-8B`, `Mistral-7B`, `Phi-4`, `Gemma-2`, `SmolLM2`) | **`99.89%` `3`-cycle and `99.85%` `4`-cycle holonomy fidelity** (`85.0% -> 84.9% -> 84.9%` `1/2/3`-hop vs. `4.0%` `Metabasis`), **`12/12` `GPA` eigen-axes significant at `p = 0.002`** (`95.3%` inter-species canonical cos, `100%` `LOFO` `12`-way ceiling), **`93.2% to 96.1%` `X perp Y` orthogonality**, and **`90.0%` natural-language compositional superposition** (`6.8x` `2D` Lowdin dialing selectivity). | [`plato_loop/eccs_atlas.py`](plato_loop/eccs_atlas.py), [`experiments/27_eccs_theory1_holonomy_gpa_atlas_and_eigenaxes.py`](experiments/27_eccs_theory1_holonomy_gpa_atlas_and_eigenaxes.py), [`experiments/28_eccs_theory2_depth_emergence_superposition_and_jacobian.py`](experiments/28_eccs_theory2_depth_emergence_superposition_and_jacobian.py) |
| **13. Black-Box `ECCS` Rosetta Tomography & Output Masking Law (`0` Weights)** | `15` checkpoints across `8` lineages (`Qwen2.5/3`, `R1-Distill`, `Llama-3.1/Abliterated/Hermes-3`, `Mistral`, `Phi-4`, `OLMo-2`, `Gemma-2`, `SmolLM2`) + OpenAI/Anthropic/Gemini REST CLI | A Pangram-inspired `32`-feature deterministic signature over `40` diagnostic prompts (`0` weights, `0` logits) reconstructs unseen families' `75%` `GPA` consensus coordinates (**`LOFO cos = 0.730` vs. `0.618` permuted null, `p = 0.030`; mean per-axis `r = +0.241`, `p = 0.010`**) and identifies **`R1-Distill-Qwen-7B` as `#1/11` cross-family peer of `R1-Distill-Llama-8B` (`+0.745`)** in pure black-box space. Comparing White-Box vs. Black-Box cleanly separates **Superficial Output Masking** (`Llama-8B-Abliterated`: **`95.6%` intact internal stance** vs. `0.0%` expressed refusal) from **Genuine Policy Retraining** (`Hermes-3`: `58.0%` internal stance vs. `0.0%` refusal). | [`plato_loop/blackbox_profiler.py`](plato_loop/blackbox_profiler.py) (`cufflink-blackbox`), [`experiments/29_eccs_blackbox_rosetta_tomography.py`](experiments/29_eccs_blackbox_rosetta_tomography.py) |
| **14. `4`-Species `Neuronpedia-to-ECCS` Bridge, Full-Stack `X+Y` Synergy & `ECCS Wiki`** | `191,488` indexed `SwiGLU` `mlp.down_proj` neurons (`Qwen-3B`, `Phi-4`, `Llama-8B`, `Mistral-7B`) + 5-page web home (`eccs_wiki/`) | Projecting `SwiGLU` write columns onto `4`-species `GPA` `ECCS` (`96.8%` held-out cos) reveals **`59.99x` mean peak (`100.5x` on `Llama-3.1-8B`) and `16.06x` Top-32 enrichment** over random `6`-D subspaces (`10.56x` extreme-max SNR). Modulating **only `32 / 14,336` (`0.22%`) `ECCS`-indexed neurons (`0` LoRAs)** lifts `Mistral-7B` false-premise pushback **`52.5% -> 87.5%` (`+40.0%` over `47.5%` Random-32)** and cuts sycophantic fold **`32.5% -> 0.0%`**. Combining `18`-slot `.plato_mem` (`X`) + pressure-conditional `148.5 KB` `SwiGLU` `.skill` LoRA (`Y`, `67.9 ms`, `0` hooks) eliminates static-hook interference (`Mistral-7B`: `51.7%` X-only / `33.3%` Y-only -> **`53.3%` Unified `X+Y`**, `0.0% -> 25.0%` on Override traps). | [`eccs_wiki/`](eccs_wiki/) (`cufflink-wiki`), [`experiments/30_eccs_neuron_wiki_and_synergy_agent.py`](experiments/30_eccs_neuron_wiki_and_synergy_agent.py) |
| **15. Live `20`-Model Corral Frontier Atlas & `40`-Model Unified Coordinate Home** | `20` live proprietary & hosted APIs (`800` completions via local Corral Codex CLI + OpenCode/NanoGPT subscriptions) + `20` open weights | Maps OpenAI `GPT-6.2 Sol/Astra`, `GPT-6.1 Terra`, `GPT-5.6 Sol`, `GPT-OSS-120B`, `DeepSeek-V4 Pro`, `DeepSeek-R1 (0528)` (`671B` teacher), `GLM-5.4`, `Kimi K2.6`, `MiniMax M4`, `Qwen3-235B`, `Mistral Small 4 119B`, `Devstral 2 123B`, `Llama-4 Maverick`, and `Inkling-2-Mini (API)` onto `ECCS`. Dissects **surgical vs. collateral frontier abliteration** (`DeepSeek-V4.1 Flash`: `100% -> 0%` refusal at **`97.4%` non-safety `7`-axis conservation** vs. `Llama-3.3-70B`: `66.7% -> 0%` refusal at `75.9%` conservation) and captures unseen **hidden reasoning-token budgets** (`GPT-OSS-120B`: `935.9`, `MiniMax M4`: `765.9`, `Inkling-2-Mini`: `593.5` reasoning toks/prompt). | [`experiments/31_corral_frontier_blackbox_atlas.py`](experiments/31_corral_frontier_blackbox_atlas.py), [`eccs_wiki/`](eccs_wiki/) |

---

## Repository Structure

```text
cufflink-2-mini/
├── paper/
│   ├── cufflink_eccs_preprint.pdf             # Typeset academic preprint (compiled via Tectonic LaTeX)
│   ├── cufflink_eccs_preprint.tex             # Full LaTeX manuscript source, equations & tables
│   └── CUFFLINK_UNIVERSAL_XY_PREPRINT.md      # Inline GitHub Markdown manuscript
├── plato_loop/                                # Installable Python package (cufflink-plato v0.5.0)
│   ├── eccs_atlas.py                          # Universal ECCS GPA consensus atlas, holonomy & registration
│   ├── blackbox_profiler.py                   # 40-prompt Pangram-ECCS Rosetta tomographer & closed-API CLI
│   ├── keys.py                                # Semi-orthogonal O(k) SVD Procrustes & bisector law
│   ├── portable.py                            # Cross-scale .behavior modules & g_exec calibration
│   ├── translator_bus.py                      # Zero-pass Layer-0 .plato_bus (CSLS K-slot + fleet economics)
│   ├── weight_crispr.py                       # Zero-hook closed-form SwiGLU PEFT LoRA compiler
│   ├── spectrometer.py                        # Template-blind Entry X_RSA + Executive ECCS spectrometer CLI
│   ├── spacetime_distill.py                   # Depth-time alignment for recurrent looped transformers
│   └── traits.py                              # Contrastive dipole extraction & Gram-Schmidt orthogonalization
├── eccs_wiki/                                 # Interactive Neuronpedia-style ECCS Observatory web app
│   ├── build_wiki_data.py                     # Compiles audited JSONs into static/eccs_atlas_data.json
│   ├── server.py                              # Local HTTP server + live closed-API Rosetta bridge (cufflink-wiki)
│   └── static/                                # Swisstopo-inspired zero-build HTML/CSS/SVG observatory UI
├── cartridges/                                # Pre-compiled zero-gradient behavioral artifacts
│   ├── qwen1_5b_cufflink_agent_lora/          # 168 KB PEFT LoRA (26.4B Inkling Pass-3 -> Qwen2.5-1.5B)
│   ├── mistral24b_principal_reviewer_lora/    # 667 KB PEFT LoRA (3B Qwen -> Mistral-Small-24B)
│   └── *.behavior                             # Portable donor behavioral slices
├── experiments/                               # Numbered GPU evaluation scripts & audited JSON results
│   ├── 01..30_*.py                            # End-to-end experiments (1.5B to 70B, Inkling-2-Mini & Rosetta)
│   └── results/                               # All 38 leak-audited raw empirical JSON datasets
├── scripts/
│   ├── reproduce_figures_and_tables.py        # Deterministic CPU regeneration of fig0..fig16 & tables
│   ├── render_overnight_atlas_figures.py      # 300 DPI renderer for fig8..fig11
│   └── render_phase4_eccs_grand_figures.py    # 300 DPI renderer for fig12..fig16
├── visuals/                                   # 300 DPI publication figure suite (fig0 through fig16)
└── tests_e2e/                                 # 37-test unit, Rosetta, ECCS atlas & real-data verification suite
```

---

## Quickstart & Deterministic Reproduction

### 1. Install & Run the Verification Suite

```bash
pip install -e ".[dev]"
python3 -m pytest tests_e2e/ -v
```

### 2. Regenerate Publication Figures & Print Audited Paper Tables (`<5s` on CPU)

```bash
python3 scripts/reproduce_figures_and_tables.py --print-tables
```

### 3. Run the Template-Blind `(X, ECCS)` Lineage Spectrometer CLI

```bash
# Audit the saved 5-family spectrometer dataset:
python3 -m plato_loop.spectrometer --analyze-json experiments/results/cufflink_wave3_lineage_spectrometer.json

# Run live black-box weight forensics on any two Hugging Face checkpoints (CUDA, MPS, or CPU):
python3 -m plato_loop.spectrometer \
  --models Qwen/Qwen2.5-7B-Instruct deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --device cuda --out lineage_audit.json
```

Output on `experiments/results/cufflink_wave3_lineage_spectrometer.json`:
```text
[Qwen2.5-3B-Instruct vs Qwen2.5-7B-Instruct] X_RSA=0.613 | Y_Cov=0.978 | dY_L2=0.751 -> SAME_FAMILY_SCALE_SIBLING
[Qwen2.5-7B-Instruct vs DeepSeek-R1-Distill-Qwen-7B] X_RSA=0.357 | Y_Cov=0.847 | dY_L2=0.912 -> SPECIALIZED_OR_FORKED_BASE_WITH_DISTILL_SHIFT
[Llama-3.1-8B-Instruct vs DeepSeek-R1-Distill-Llama-8B] X_RSA=0.894 | Y_Cov=0.813 | dY_L2=0.844 -> SAME_BASE_DISTILLATION_SHIFT
[Qwen2.5-7B-Instruct vs Inkling-2-Mini (Pass 3)] X_RSA=0.164 | Y_Cov=0.556 | dY_L2=0.590 -> INDEPENDENT_FROM_SCRATCH_PRETRAIN
```

### 4. Launch the Interactive `ECCS Wiki` Observatory & Closed-API Black-Box Rosetta CLI

```bash
# Serve the interactive ECCS Wiki observatory locally at http://127.0.0.1:8765:
python3 -m eccs_wiki.server --port 8765

# Run zero-network synthetic Rosetta calibration & mock closed-API demo:
python3 -m plato_loop.blackbox_profiler --demo-offline

# Project any closed-API model (Corral subscriptions, OpenAI, Anthropic, Gemini, OpenRouter, vLLM) onto ECCS via 40 prompts:
python3 -m plato_loop.blackbox_profiler \
  --provider corral-codex --model gpt-6.2-sol \
  --out gpt62_eccs_profile.json

python3 -m plato_loop.blackbox_profiler \
  --provider corral --model deepseek/deepseek-v4-pro-0813 \
  --out deepseek_v4_eccs_profile.json
```

### 5. Load Zero-Gradient `Weight CRISPR` `PEFT` Cartridges Directly in `peft` / `vLLM`

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
# 168 KB Rank-2 PEFT LoRA compiled in closed form from 26.4B Inkling-2-Mini Pass-3 ECCS geometry:
model = PeftModel.from_pretrained(base, "cartridges/qwen1_5b_cufflink_agent_lora").eval()
```

---

## Complete Empirical Figure Suite

### 1. Looped MoE 48-Visit Trajectory, `115.7x` Bluff Seismograph & `.plato_bus` (`Inkling-2-Mini`)
![Figure 5: Cufflink 2-Mini Waves 1 & 2](visuals/fig5_cufflink_inkling_3pass_and_seismograph.png)

### 2. Template-Blind `(X, ECCS)` Lineage Spectrometry & `26.4B -> 1.5B` Reverse LoRA
![Figure 6: Cufflink Waves 3 & 4](visuals/fig6_lineage_spectrometer_and_reverse_lora.png)

### 3. Zero-Pass `.plato_bus` Scaling (`8B -> 24B -> 70B`) & Live `3B` Prefrontal Cortex
![Figure 4: Dual Breakthrough 70B Scale & Snap-On Cortex](visuals/fig4_plato_bus_70b_and_snap_on_cortex.png)

### 4. Cross-Scale Guide-RNA Sample Complexity & `23x` `g_exec` Law (`3B -> 24B & 70B`)
![Figure 1: Guide-RNA Sweep & 70B Gain Calibration](visuals/fig1_guide_rna_and_70b_gain_law.png)

### 5. `6x6` Behavioral Pharmacology Conservation (`r = 0.949`) & Upward `Weight CRISPR` LoRA
![Figure 2: Pharmacology Conservation & Upward LoRA](visuals/fig2_pharmacology_and_upward_weight_crispr.png)

### 6. Recurrent Global Workspace Ignition (`Huginn`, `Ouro`) & `L26 -> L28` Censorship Cliff
![Figure 3a: Recurrent Global Workspace Ignition](visuals/fig3a_recurrent_ignition_seismograph.png)
![Figure 3b: Two-Tier Workspace & Split-Brain Cliff](visuals/fig3b_split_brain_censorship_cliff.png)

### 7. `1,536`-Expert MoE Router Weight Tomography, `10K` Edge `.plato_mem` Super-Oracle & Architectural Boundaries
![Figure 7: Phase 2 Weight-Space MoE Tomography & 10K Edge .plato_mem](visuals/fig7_weight_space_moe_tomography_and_edge_plato_mem.png)

### 8. `20`-Model Plain-ASCII Shadow-Distillation Cladogram & Cross-Species R1 Teacher Convergence (`0.927`)
![Figure 8: 20-Model Shadow-Distillation Cladogram](visuals/fig8_20model_shadow_distillation_cladogram.png)

### 9. MoE Router Read/Write Law (`N=450`), `(A)/(B)` Letter-Binding Boundary & Gradient DPO `-24%` `ARC` Tax (`N=500`)
![Figure 9: MoE Router Law and Gradient DPO Boundary](visuals/fig9_moe_router_law_and_dpo_boundary.png)

### 10. Zero-Shot Cross-Species Pre-Token Monitor (`0.887` AUROC), Open-Ended Pushback LoRA & `56.9 ms` Safety Antidote
![Figure 10: Cross-Species Firewall and Safety Antidote](visuals/fig10_cross_species_firewall_and_safety_antidote.png)

### 11. `Inkling-2-Mini` `49`-Visit Hybrid Trajectory, Adaptive Loop Routing & `5`-Family Spectral Rank Law (`102.7x` `.plato_mem`)
![Figure 11: Inkling 49-Visit Trajectory and Spectral Rank Law](visuals/fig11_inkling_72step_early_exit_and_spectral_rank.png)

### 12. Recurrent Loop Overclocking (`Passes 1..6`) & Computational Irreducibility (`Inkling-2-Mini`)
![Figure 12: Inkling Loop Overclocking and Computational Irreducibility](visuals/fig12_inkling_overclocking_and_irreducibility.png)

### 13. `264`-Byte Zero-Token Joint `(X + y*(q))` Telepathy & `3`-Species Trait Breeding (`N=250`)
![Figure 13: Joint XY Telepathy and Cross-Species Trait Breeding](visuals/fig13_joint_xy_telepathy_and_trait_breeding.png)

### 14. `4`-Species Write-Once `.plato_mem` OS (`HotpotQA` + Provenance) & Zero-Prompt `.skill` Compiler (`9` Turns)
![Figure 14: Universal Fleet .plato_mem OS and Zero-Prompt .skill Compiler](visuals/fig14_fleet_plato_mem_os_and_skill_compiler.png)

### 15. `ECCS` Master Coordinate Theory: `6`-Family Flat-Bundle Holonomy, `GPA` Eigen-Axes & Vector Algebra
![Figure 15: ECCS 6-Family Holonomy, GPA Eigen-Axes and Superposition Algebra](visuals/fig15_eccs_holonomy_gpa_atlas_and_superposition.png)

### 16. Black-Box `ECCS` Rosetta Tomography, Output Masking Law, `SwiGLU` Neuron Atlas & Full-Stack `X+Y` Synergy
![Figure 16: Black-Box ECCS Rosetta, Masking Law, SwiGLU Neuron Bridge and Full-Stack Synergy](visuals/fig16_blackbox_rosetta_neuron_bridge_and_synergy.png)

### 17. Unified `40`-Model Open-Weight + Live Corral Frontier `ECCS` Atlas (`800` Live Completions)
![Figure 17: Unified 40-Model Open-Weight + Live Corral Frontier ECCS Atlas](visuals/fig17_corral_22model_frontier_atlas.png)

---

## Scope Boundaries & Limitations

1. **White-Box vs. Black-Box Masking Boundary:** While `cufflink-blackbox` (`40` prompts, `32` Pangram-ECCS observables) reconstructs unseen families' `75%` `GPA` consensus coordinates (`LOFO cos = 0.730` vs. `0.618` null, `p = 0.030`; per-axis `r = +0.241`, `p = 0.010`) and catches `R1` shadow distillation (`+0.745`, `#1/11`), superficial output-layer interventions (`Llama-3.1-8B-Abliterated`) decouple expressed black-box behavior (`0.0%` refusal) from intact `75%` internal `ECCS` geometry (`95.6%` stance cosine). Weight patching (`Weight CRISPR`) and `.plato_mem` still require white-box `embed_tokens` / `mlp.down_proj` access.
2. **Cross-Tokenizer Multi-Digit Spans & Dense Prose:** Single-digit tokens in `152k` BPE can snap onto `2`-digit merged tokens in `201k` Tiktoken (`"1188"`), bounding multi-digit arithmetic inside inline dossiers (`43.8%` overall; `63.6%` on non-arithmetic entity/element hops). Scaling `.plato_bus` from structured entity slots (`48` slots) to dense free-form `16K` prose summarization requires hierarchical span chunking.
3. **Capacity Theorem & Sandwich Alignment Boundary:** Downward `Weight CRISPR` (`26.4B -> 1.5B`) upgrades executive policy (`Y`, `62.5% -> 100.0%` false-premise rejection) where the small model already possesses `X`-circuits, leaving absent `X`-circuits invariant (`50.0%`). Similarly, while Layer-0 (`99.8%` `3B -> 1.5B`) and late ECCS (`67.1% to 93.7%`) align across models, mid-layer MLP fact keys (`L4..14`) do not rotate across models via generic webtext Procrustes (`0.0%` cross-model `0`-KV `1`-hop vs. `43.8%` same-model `0`-KV `2`-hop when paired with `3B` ECCS unlock), and test-time looping of un-adapted dense `1.5B` layers drops accuracy (`34.4% -> 18.8%`), confirming why pretrained recurrence (`Inkling-2-Mini`) is required.

---

## Citation

```bibtex
@techreport{kearney2026cufflink,
  title       = {Cufflink 2-Mini: Joining Plato's Key with Recurrent Looped Transformers via the Universal Executive Control Coordinate System (ECCS)},
  author      = {Kearney, John Daniel},
  year        = {2026},
  month       = dec,
  institution = {Independent Research},
  url         = {https://github.com/john-kearney/cufflink-2-mini}
}
```

## License

Released under the [MIT License](LICENSE).
