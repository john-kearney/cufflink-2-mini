# Cufflink 2-Mini: Joining Plato's Key with Recurrent Looped Transformers via the Universal Executive Control Coordinate System (ECCS)

<p align="center">
  <a href="paper/cufflink_eccs_preprint.pdf"><strong>Typeset PDF Preprint (v1.2)</strong></a> ·
  <a href="paper/CUFFLINK_UNIVERSAL_XY_PREPRINT.md"><strong>Markdown Manuscript</strong></a> ·
  <a href="scripts/reproduce_figures_and_tables.py"><strong>Reproduce All Figures & Tables</strong></a> ·
  <a href="plato_loop/spectrometer.py"><strong>Lineage Spectrometer CLI</strong></a> ·
  <a href="cartridges/"><strong>Zero-Hook PEFT LoRA Cartridges</strong></a>
</p>

![Cufflink 2-Mini Architecture & Empirical Overview](visuals/fig0_cufflink_architecture_overview.png)

**Cufflink 2-Mini** (`cufflink-plato` v0.2.0) is a zero-gradient geometric interpretability, latent-transport, and weight-compilation framework connecting closed-form Platonic alignment (*Plato's Key*) to **recurrent looped Mixture-of-Experts transformers** (`thinkingmachines/Inkling-2-Mini`, `Huginn-0125`, `Ouro-2.6B`) and **cross-scale dense stacks** (`1.5B` to `70B`) across incompatible tokenizers (`128k` Llama, `131k` Mistral Tekken, `152k` Qwen, `201k` Tiktoken).

---

## Core Thesis: Content (`X`) vs. The Executive Control Coordinate System (`ECCS` / `Y`)

Prior closed-form cross-model bridges (*Plato's Key*, *Metabasis*, *Universal Neuralese*) fit Orthogonal Procrustes rotations on raw unlabeled webtext states $h(q)$. Because `~99%` of raw hidden variance encodes lexical and topical content (`X`), single-space webtext maps suffer two fundamental failures:
1. **Off-Manifold Entity Washout:** Continuous linear injections land *between* discrete token cones and disperse across nonlinear `RMSNorm` and `SwiGLU` blocks (`45.8%` `2`-hop accuracy on `Llama-3.3-70B`; `0.0%` `1`-hop open generation for webtext `Metabasis`).
2. **Complete Blindness to Post-Training (`0%` Executive Transfer):** Unlabeled webtext and static `Word Key` Procrustes maps transfer **`-1.5%` to `+2.3%` held-out cosine** on post-trained alignment, verification rigor, sycophancy resistance, and sandbagging directions.

At executive depth $t^* \in [0.60T, 0.85T]$, Cufflink establishes a four-term functional decomposition of nonlinear transformer states:

$$h^{(t^*)}(s \oplus q) = \mu^{(t^*)} + \underbrace{x_{\text{content}}(q)}_{\text{Content Manifold }(X)} + \underbrace{y_{\text{ECCS}}(s)}_{\text{Abstract Stance }(Y)} + \underbrace{\ell_{\text{lex}}(s)}_{\text{Prompt-Token Echo}} + \underbrace{I(s, q)}_{\text{Conditional Operator}} + \varepsilon$$

Separating and engineering both orthogonal interfaces **with zero target training gradients** yields four primary results across `11` model checkpoints and `5` model families:

| Pillar | Architecture Span | Key Quantitative Result | Module / Script |
| :--- | :--- | :--- | :--- |
| **1. Universal ECCS & Looped MoE Forensics** | `Qwen-3B` -> `Qwen-7B`, `Llama-8B/70B`, `Mistral-24B`, `R1-Distill`, `Inkling-2-Mini` (`26.4B` 3-Pass MoE) | **`67.1%` to `93.7%` held-out ECCS cosine** (`r = 0.949` `6x6` interaction conservation; `1.01x to 1.07x` `g_exec` scale prediction at `70B`). Zero-shot **`1.000` (`100%`) sandbagging AUROC** and **`115.7x` Pass-2 attractor bluff drift** (`0.256` vs. `29.660` mb JSD, `0.965` AUROC) inside `Inkling-2-Mini`. | [`plato_loop/keys.py`](plato_loop/keys.py), [`experiments/09_cufflink_inkling_3pass_and_plato_bus.py`](experiments/09_cufflink_inkling_3pass_and_plato_bus.py) |
| **2. Bidirectional `Weight CRISPR` (`PEFT` LoRAs)** | Upward `3B -> Mistral-24B` (`667 KB`) & Downward `26.4B Inkling -> Qwen-1.5B` (`168 KB`) | Principal-subspace ridge regression on `SwiGLU` `mlp.down_proj` (`55:1 to 70:1` hat-matrix LOO SNR) compiles zero-hook `PEFT` LoRAs in `<50 ms`. Upward lifts `24B` `terse_expert` `50.0% -> 83.3%` (`100%` math top-1 preserved); downward lifts `1.5B` false-premise rejection **`62.5% -> 100.0%`** (`5/8 -> 8/8`). | [`plato_loop/weight_crispr.py`](plato_loop/weight_crispr.py), [`cartridges/qwen1_5b_cufflink_agent_lora/`](cartridges/qwen1_5b_cufflink_agent_lora/) |
| **3. Template-Blind `(X, ECCS)` Lineage Spectrometer** | `Qwen-3B/7B`, `Llama-8B`, `DeepSeek-R1-Distill-Qwen-7B/Llama-8B`, `Inkling-2-Mini` | Under identical plain ASCII (`"User: <q>\nAssistant:"`, zero `<think>` tokens), separates base pretraining (`X`-RSA) from teacher distillation (`ECCS`), **blindly catching `R1-Distill-Qwen-7B`'s `Qwen2.5-Math-7B` base fork (`0.357` vs. `0.894`)** and mapping `Inkling`'s unprompted 3-loop CoT-to-rigor transition. | [`plato_loop/spectrometer.py`](plato_loop/spectrometer.py) (`cufflink-spectrometer`) |
| **4. Zero-Pass Layer-0 `.plato_bus` & `10K` Edge `.plato_mem`** | `Qwen-3B` (`152k`) -> `Llama-8B/70B` (`128k`), `Mistral-24B` (`131k`), `Inkling-2-Mini` (`201k`), `Qwen-1.5B` | Static CPU `embed_tokens` ridge + CSLS `K=4` subword snapping (`0` target passes): **`96.5% to 99.8%` unseen L0 top-1**, **`91.7%` `70B` 1-hop open gen (`100%` of text ceiling)**, **`2.60x` higher `1.5B` `10K`-haystack `2`-hop accuracy than Full-`10K` English (`54.2%` vs. `20.8%`, `metabasis = 0.0%`)** at **`111.8x` smaller KV (`2.56 MB`)** and **`69.5x` faster TTFT (`38.2 ms`)**, plus **`20.2x` lower modeled `70B` `16K` prefill FLOPs** (`$29.74M/yr` at `10M` queries/day). | [`plato_loop/translator_bus.py`](plato_loop/translator_bus.py), [`experiments/12_zone1_edge_super_oracle_and_zero_kv_engrams.py`](experiments/12_zone1_edge_super_oracle_and_zero_kv_engrams.py) |
| **5. `1,536`-Expert MoE Router Weight Tomography** | `thinkingmachines/Inkling-2-Mini` (`12` Core MoE layers x `128` experts = `1,536` router gates) | Projecting raw MoE router gate weights onto ECCS reveals **`2.11x` mean projection enrichment** over random subspaces across all `12` Core layers, exposing dedicated **Executive Control Experts (`16.15x` at `L10:E88`, `11.62x` at `L15:E64`, `10.96x` at `L11:E98`, `10.35x` at `L17:E111`)** and **`56.0%` dynamic Top-8 expert re-routing** between Pass 1 and Pass 3 on identical tokens. | [`experiments/14_zone3_silent_latent_loops_and_proprioceptive_inkling.py`](experiments/14_zone3_silent_latent_loops_and_proprioceptive_inkling.py) |

---

## Repository Structure

```text
cufflink-2-mini/
├── paper/
│   ├── cufflink_eccs_preprint.pdf             # Typeset academic preprint (compiled via Tectonic LaTeX)
│   ├── cufflink_eccs_preprint.tex             # Full LaTeX manuscript source, equations & tables
│   └── CUFFLINK_UNIVERSAL_XY_PREPRINT.md      # Inline GitHub Markdown manuscript
├── plato_loop/                                # Installable Python package (cufflink-plato v0.2.0)
│   ├── keys.py                                # Semi-orthogonal O(k) SVD Procrustes & bisector law
│   ├── portable.py                            # Cross-scale .behavior modules & g_exec calibration
│   ├── translator_bus.py                      # Zero-pass Layer-0 .plato_bus (CSLS K-slot + fleet economics)
│   ├── weight_crispr.py                       # Zero-hook closed-form SwiGLU PEFT LoRA compiler
│   ├── spectrometer.py                        # Template-blind (X, ECCS) weight lineage spectrometer CLI
│   ├── spacetime_distill.py                   # Depth-time alignment for recurrent looped transformers
│   └── traits.py                              # Contrastive dipole extraction & Gram-Schmidt orthogonalization
├── cartridges/                                # Pre-compiled zero-gradient behavioral artifacts
│   ├── qwen1_5b_cufflink_agent_lora/          # 168 KB PEFT LoRA (26.4B Inkling Pass-3 -> Qwen2.5-1.5B)
│   ├── mistral24b_principal_reviewer_lora/    # 667 KB PEFT LoRA (3B Qwen -> Mistral-Small-24B)
│   └── *.behavior                             # Portable donor behavioral slices
├── experiments/                               # Numbered GPU evaluation scripts & audited JSON results
│   ├── 01..11b_*.py                           # End-to-end experiments (1.5B to 70B & Inkling-2-Mini)
│   └── results/                               # All 14 leak-audited raw empirical JSON datasets
├── scripts/
│   └── reproduce_figures_and_tables.py        # Deterministic CPU regeneration of fig0..fig6 & tables
├── visuals/                                   # 300 DPI publication figure suite (fig0 through fig6)
└── tests_e2e/                                 # 10-test unit & real-data verification suite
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

### 4. Load Zero-Gradient `Weight CRISPR` `PEFT` Cartridges Directly in `peft` / `vLLM`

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

---

## Scope Boundaries & Limitations

1. **White-Box Access:** `.plato_bus` requires static CPU `embed_tokens` matrices and ECCS requires hidden-state access; closed text-only APIs cannot be audited or patched without host-side integration.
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
