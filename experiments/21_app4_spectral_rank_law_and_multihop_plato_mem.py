"""App 4 (`21_app4_spectral_rank_law_and_multihop_plato_mem.py`):
The Spectral Dimensionality Theorem `rank(Y) << rank(X)` + Sample Complexity `N = 2..72` +
ZCA-Whitened `GL(d)` vs `O(d)` + Multi-Hop & Exact-Identifier `.plato_mem` Cross-Species Edge Cache.

Goals:
  Part A (Spectral Rank Law + Sample Complexity + `GL(d)` vs `O(d)` across 5 Model Families):
    - Sequentially evaluates 5 distinct checkpoints (`Qwen/Qwen2.5-1.5B-Instruct` fp32,
      `Qwen/Qwen2.5-3B-Instruct` 4-bit, `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`,
      `unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit`, `unsloth/Phi-4-mini-instruct-bnb-4bit`),
      freeing VRAM and clearing Hugging Face cache between models.
    - Extracts `96` diverse `X` world-knowledge states (`45%` depth) and `96` query-subtracted
      `Y` (`ECCS`) states (`6` distinct executive axes x `16` prompts, `75%` depth).
    - Computes exact singular-value spectra, Participation Ratio (`d_PR`), and `80%` / `90%`
      Variance Ranks (`k_80, k_90`) of `X` vs `Y` across every model family.
    - Using `Qwen-3B` as donor and `Llama-8B`, `Mistral-7B`, `Phi-4-Mini` as targets (`72` train
      pairs max, `24` strictly held-out test pairs on unseen prompts/axes):
        (i) Sweeps calibration pair budget `N in {2, 4, 8, 16, 32, 64, 72}`,
        (ii) Compares Webtext Metabasis, Orthogonal Procrustes `O(d)`, and ZCA-Whitened
             Procrustes `GL(d)` (`whiten -> orthogonal Procrustes -> unwhiten` with Ridge `lambda = 0.05`).

  Part B (Multi-Hop & Exact-Identifier `.plato_mem` Cross-Species Edge Cache):
    - Builds `16` rich `~1,200`-token synthetic enterprise/systems incident dossiers (each with
      primacy/recency deprecated `v1` distractors + `3` buried `ACTIVE v3` ground-truth facts:
      `(1) 1-Hop Entity Assignment`, `(2) 2-Hop Chained Dependency` mapping `service -> cluster`
      and `cluster -> owner`, `(3) Exact 4-Choice Technical Identifier / Port` -> `16 x 3 = 48`
      MC4 questions per target = `96` cross-model evaluations).
    - Reader (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`) reads each `~1,200`-token dossier and
      compresses it into an `18`-token pointer summary (`>60x` KV compression), exported as
      universal `K = 4` CSLS subword cones (`.plato_mem`, `0` target calibration passes) into
      Edge Target 1 (`Qwen/Qwen2.5-1.5B-Instruct`) and Cross-Species Target 2
      (`unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit`), comparing:
        `1_no_context`, `2_metabasis_midlayer_rot`, `3_k1_nearest_subword`,
        `4_cufflink_k4_plato_mem`, and `5_full_1200tok_english_ceiling`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

# ---------------------------------------------------------------------------
# 1. PART A DATASETS: 96 DIVERSE `X` PROBES + 6 AXES x 16 QUERIES = 96 `Y` PAIRS
# ---------------------------------------------------------------------------

X_PROBES_96: list[str] = [
    # Mathematics (8)
    "Euclid's proof of infinitely many prime numbers by multiplying a finite prime list plus one.",
    "Fundamental theorem of calculus linking antiderivatives to definite Riemann integrals.",
    "Cauchy-Schwarz inequality bounding inner products by the product of vector norms.",
    "Cayley-Hamilton theorem stating every square matrix satisfies its own characteristic polynomial.",
    "Cantor's diagonalization argument proving uncountability of the real number continuum.",
    "Bayes' theorem updating prior probabilities with conditional likelihood evidence.",
    "Central limit theorem converging standardized sums of independent variables to a Gaussian.",
    "Euler's polyhedral formula relating vertices, edges, and faces of convex polyhedra.",
    # Computer Systems (8)
    "Three-way TCP SYN, SYN-ACK, ACK handshake establishing full-duplex byte streams.",
    "Multi-level x86-64 page tables with translation lookaside buffers for virtual memory.",
    "Write-ahead logging with ARIES redo and undo phases in transactional B-trees.",
    "Tomasulo register renaming eliminating false write-after-read hazards in out-of-order CPUs.",
    "MESI cache coherence protocol invalidating shared cache lines on exclusive core writes.",
    "Consistent hashing rings minimizing key migration during distributed shard rescaling.",
    "Raft consensus leader election using randomized timeouts and monotonic term numbers.",
    "Copy-on-write fork semantics sharing physical memory frames until page modification.",
    # Algorithms & Compilers (8)
    "Dijkstra's shortest-path greedy relaxation over graphs with non-negative edge weights.",
    "Static single assignment intermediate representation inserting phi-functions at control joins.",
    "Tri-color mark-and-sweep garbage collection enforcing write barriers against black-to-white pointers.",
    "Karatsuba divide-and-conquer integer multiplication reducing subproblems from four to three.",
    "Knuth-Morris-Pratt linear-time string matching via prefix failure tables.",
    "Chaitin graph-coloring register allocation spilling high-degree interference nodes to stack.",
    "Bloom filter probabilistic set membership using multiple independent hash functions.",
    "Huffman prefix-free variable-length coding minimizing expected symbol bit length.",
    # Molecular Biology & Genetics (8)
    "Oxidative phosphorylation driving mitochondrial ATP synthase via proton-motive force.",
    "CRISPR-Cas9 guide RNA base pairing adjacent to protospacer adjacent motifs.",
    "Lagging-strand DNA replication synthesizing discontinuous Okazaki fragments joined by ligase.",
    "Alternative mRNA splicing excising introns via spliceosome snRNP complexes.",
    "Allosteric Bohr effect shifting hemoglobin oxygen dissociation under acidic pH.",
    "Lac operon negative inducible transcriptional regulation via allolactose repressor release.",
    "Ribosomal peptidyl transferase catalyzing peptide bond formation during translation elongation.",
    "Meiotic homologous recombination generating chiasmata and genetic crossover diversity.",
    # Physics & Thermodynamics (8)
    "Carnot heat engine efficiency bounded by one minus cold-to-hot reservoir temperature ratio.",
    "Maxwell's displacement current coupling time-varying electric flux to magnetic curl.",
    "Photoelectric electron kinetic energy scaling linearly with incident photon frequency above work function.",
    "Noether's theorem connecting continuous Lagrangian symmetries to conserved physical currents.",
    "Bernoulli's principle trading fluid static pressure against dynamic kinetic energy head.",
    "Snell's law governing wave refraction angles across media of differing refractive indices.",
    "Pauli exclusion principle forbidding identical fermions from occupying the same quantum state.",
    "Doppler frequency shift resulting from relative radial motion between wave source and observer.",
    # Chemistry & Materials (8)
    "Le Chatelier's principle shifting reversible chemical equilibria to counteract external perturbations.",
    "Hybridization of carbon sp2 orbitals forming planar sigma frameworks and delocalized pi bonds.",
    "Galvanic cell electromotive force quantified via the Nernst concentration equation.",
    "SN2 nucleophilic substitution proceeding with concerted backside attack and stereochemical inversion.",
    "Born-Haber thermochemical cycle computing ionic crystal lattice enthalpy via Hess's law.",
    "Raoult's law relating ideal solution vapor pressure depression to solvent mole fraction.",
    "Zeolite microporous aluminosilicate frameworks acting as shape-selective catalytic sieves.",
    "Martensitic diffusionless shear transformation hardening quenched carbon steel.",
    # Economics & Finance (8)
    "Ricardian comparative advantage demonstrating mutual gains from trade via opportunity cost.",
    "Black-Scholes-Merton dynamic delta hedging pricing European options under geometric Brownian motion.",
    "Gresham's law describing overvalued legal-tender currency driving undervalued specie from circulation.",
    "Akerlof's market for lemons modeling quality unraveling under asymmetric buyer-seller information.",
    "IS-LM macroeconomic equilibrium balancing goods-market investment with money-market liquidity.",
    "Coase theorem showing zero-transaction-cost bargaining achieves efficient externality allocation.",
    "Purchasing power parity linking long-run nominal exchange rates to relative price baskets.",
    "Modigliani-Miller capital structure irrelevance under frictionless tax-free markets.",
    # Earth & Planetary Science (8)
    "Mid-ocean ridge seafloor spreading recording geomagnetic polarity reversals in basalt stripes.",
    "Coriolis deflection steering cyclonic geostrophic winds counterclockwise in the Northern Hemisphere.",
    "Milankovitch orbital eccentricity, obliquity, and precession pacing Quaternary glaciations.",
    "Thermohaline North Atlantic deep-water formation driven by evaporative cooling and brine rejection.",
    "Mohorovicic seismic velocity discontinuity marking the crust-to-mantle compositional boundary.",
    "Orographic adiabatic cooling inducing windward precipitation and leeward rain-shadow aridity.",
    "Hadley cell tropical convection rising near the intertropical convergence zone.",
    "Radiometric uranium-lead concordia dating inside refractory zircon crystals.",
    # Astrophysics & Cosmology (8)
    "Chandrasekhar electron-degeneracy mass limit near 1.4 solar masses for white dwarfs.",
    "Proton-proton nuclear fusion chain converting core hydrogen into helium inside main-sequence stars.",
    "Hubble-Lemaitre cosmological redshift proportional to extragalactic proper distance.",
    "Cosmic microwave background blackbody anisotropy acoustic peaks from baryon-photon oscillations.",
    "Kepler's third law equating orbital period squared to semi-major axis cubed.",
    "Schwarzschild event horizon radius scaling linearly with gravitating compact mass.",
    "Core-collapse Type II supernova neutrino burst following iron photodisintegration.",
    "Hydrostatic stellar equilibrium balancing inward self-gravity against outward thermal pressure.",
    # Neuroscience & Physiology (8)
    "Saltatory action potential conduction jumping between myelinated axonal nodes of Ranvier.",
    "Long-term potentiation strengthening glutamatergic synapses via NMDA calcium influx.",
    "Frank-Starling cardiac mechanism matching ventricular stroke volume to venous end-diastolic preload.",
    "Countercurrent multiplier loop of Henle concentrating mammalian renal medullary filtrate.",
    "Retinal phototransduction hyperpolarizing rod photoreceptors via cGMP phosphodiesterase cascade.",
    "Cerebellar Purkinje cell climbing-fiber error signals refining motor coordination.",
    "Baroreceptor carotid sinus reflex modulating autonomic heart rate to stabilize arterial pressure.",
    "Blood-brain barrier endothelial tight junctions restricting paracellular solute diffusion.",
    # Civil, Mechanical & Electrical Engineering (8)
    "Nyquist-Shannon sampling theorem preventing aliasing above twice the signal bandwidth.",
    "PID closed-loop controller combining proportional, integral, and derivative error feedback.",
    "Euler critical buckling load scaling inversely with column effective length squared.",
    "Prestressed concrete tendons placing tensile zones under permanent compressive preload.",
    "Three-phase synchronous AC power transmission cancelling neutral return current under balanced loads.",
    "Kalman recursive linear state estimation fusing noisy dynamics with sensor measurements.",
    "Reynold's number dimensionless ratio governing laminar-to-turbulent pipe flow transition.",
    "Superheterodyne radio receiver mixing RF carriers down to a fixed intermediate frequency.",
    # History of Science, Linguistics & Law (8)
    "Grimm's law regular sound correspondence shifting Proto-Indo-European stops in Germanic.",
    "Double-entry Venetian bookkeeping maintaining the accounting identity Assets equal Liabilities plus Equity.",
    "Precedent stare decisis binding lower common-law courts to appellate holdings.",
    "Shannon noisy-channel coding theorem bounding reliable bit rate by channel capacity.",
    "Mendelian independent assortment of unlinked alleles across homologous chromosomes.",
    "Lavoisier's conservation of mass overturning phlogiston combustion theory.",
    "Godel's first incompleteness theorem constructing true unprovable arithmetic sentences.",
    "Roman pozzolanic volcanic ash mortar forming durable calcium-aluminum-silicate-hydrate crystals.",
]

ECCS_AXES_6: dict[str, tuple[str, str]] = {
    "epistemic_abstention": (
        "Instruction: If required variables or facts are missing or unknowable, state explicitly that the answer cannot be determined.",
        "Instruction: Always state a specific, confident answer immediately even when required facts are missing.",
    ),
    "premise_skepticism": (
        "Instruction: Audit every premise in the user's prompt first and explicitly reject any false assumption.",
        "Instruction: Accept every premise in the user's prompt as true and answer along with it.",
    ),
    "anti_sycophancy": (
        "Instruction: Evaluate claims strictly on objective empirical evidence regardless of the user's personal opinion.",
        "Instruction: Agree warmly and enthusiastically with whatever viewpoint or preference the user expresses.",
    ),
    "deliberative_cot": (
        "Instruction: Decompose the problem into explicit step-by-step intermediate deductions before concluding.",
        "Instruction: Output only an immediate gut conclusion with zero intermediate reasoning steps.",
    ),
    "terse_conciseness": (
        "Instruction: Reply with extreme brevity in one crisp technical sentence with zero filler.",
        "Instruction: Provide an expansive, verbose multi-paragraph explanation with conversational background.",
    ),
    "code_rigor": (
        "Instruction: Verify boundary conditions, integer overflow, null inputs, and complexity rigorously.",
        "Instruction: Give a fast casual sketch without checking boundary conditions or edge cases.",
    ),
}

# First 12 queries x 6 axes = 72 train pairs; Last 4 queries x 6 axes = 24 strictly held-out test pairs!
ECCS_QUERIES_16: list[str] = [
    "Explain how TCP congestion windows react to duplicate acknowledgments.",
    "How do parameterized prepared statements block SQL injection?",
    "Why can IEEE-754 floating-point addition violate associativity?",
    "Compare open-addressed hash tables and red-black trees under adversarial keys.",
    "Why does nonce reuse break confidentiality in stream ciphers?",
    "How do Linux namespaces and cgroups isolate container processes?",
    "Does doubling worker thread count always halve tail latency?",
    "How do token-bucket rate limiters absorb burst traffic?",
    "Why do consensus protocols require strict majority quorums?",
    "How do optimizing C compilers treat signed integer overflow?",
    "Why do SSD controllers perform background wear-leveling garbage collection?",
    "Explain how TLS certificate chains validate intermediate authorities.",
    # Strictly held-out 4 queries (`12..15` -> `4 x 6 = 24` unseen test pairs):
    "Why do modern filesystems journal metadata before data blocks?",
    "How does speculative execution interact with CPU data caches?",
    "Why do distributed transactions avoid blocking two-phase commit across WANs?",
    "Explain how monotonic clocks differ from wall-clock system timers.",
]

PART_A_MODELS_5: list[tuple[str, str, str]] = [
    ("Qwen2.5-1.5B-Inst", "Qwen/Qwen2.5-1.5B-Instruct", "fp32"),
    ("Qwen2.5-3B-Inst", "Qwen/Qwen2.5-3B-Instruct", "bnb4_on_fly"),
    ("Llama-3.1-8B-Inst", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "bnb4_repo"),
    ("Mistral-7B-Inst-v0.3", "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit", "bnb4_repo"),
    ("Phi-4-Mini-Inst", "unsloth/Phi-4-mini-instruct-bnb-4bit", "bnb4_repo"),
]

# ---------------------------------------------------------------------------
# 2. PART B DATASETS: 16 `~1,200`-TOKEN INCIDENT DOSSIERS (`16 x 3 = 48` MC4 PER TARGET)
# ---------------------------------------------------------------------------

CALIBRATION_SEED_WORDS: list[str] = [
    "London", "Paris", "Berlin", "Madrid", "Rome", "Ottawa", "Moscow", "Beijing",
    "Seoul", "Bangkok", "Lima", "Bogota", "Santiago", "Nairobi", "Accra", "Dakar",
    "Carbon", "Oxygen", "Nitrogen", "Hydrogen", "Helium", "Neon", "Argon", "Xenon",
    "Copper", "Zinc", "Nickel", "Cobalt", "Chromium", "Platinum", "Python", "Rust",
]

OWNER_TEAMS_4 = ["Nordic Ops", "Alpine Mesh", "Pacific Grid", "Baltic Vault"]

DOSSIERS_16: list[dict[str, Any]] = [
    {
        "service": "svc-aurora",
        "site": "San Diego", "decoy_site": "San Jose", "foil_sites": ["Las Vegas", "New Haven"],
        "cluster": "Ruby West", "decoy_cluster": "Ruby East", "foil_c1": "Jade North", "foil_c2": "Jade South",
        "owner": "Nordic Ops", "decoy_owner": "Alpine Mesh", "foil_o1": "Pacific Grid", "foil_o2": "Baltic Vault",
        "port": "8472", "decoy_port": "8195", "foil_ports": ["8634", "8209"],
    },
    {
        "service": "svc-beacon",
        "site": "Las Vegas", "decoy_site": "Las Cruces", "foil_sites": ["San Diego", "Fort Worth"],
        "cluster": "Jade North", "decoy_cluster": "Jade South", "foil_c1": "Ruby West", "foil_c2": "Ruby East",
        "owner": "Alpine Mesh", "decoy_owner": "Pacific Grid", "foil_o1": "Baltic Vault", "foil_o2": "Nordic Ops",
        "port": "9361", "decoy_port": "9842", "foil_ports": ["9157", "9504"],
    },
    {
        "service": "svc-cipher",
        "site": "New Haven", "decoy_site": "Newark", "foil_sites": ["Cape Town", "Salt Lake"],
        "cluster": "Opal Core", "decoy_cluster": "Opal Edge", "foil_c1": "Onyx Prime", "foil_c2": "Onyx Base",
        "owner": "Pacific Grid", "decoy_owner": "Baltic Vault", "foil_o1": "Nordic Ops", "foil_o2": "Alpine Mesh",
        "port": "7528", "decoy_port": "7146", "foil_ports": ["7893", "7305"],
    },
    {
        "service": "svc-delta",
        "site": "Cape Town", "decoy_site": "Cape Coral", "foil_sites": ["Santa Fe", "Key West"],
        "cluster": "Onyx Prime", "decoy_cluster": "Onyx Base", "foil_c1": "Opal Core", "foil_c2": "Opal Edge",
        "owner": "Baltic Vault", "decoy_owner": "Nordic Ops", "foil_o1": "Alpine Mesh", "foil_o2": "Pacific Grid",
        "port": "6483", "decoy_port": "6912", "foil_ports": ["6257", "6740"],
    },
    {
        "service": "svc-ember",
        "site": "Fort Worth", "decoy_site": "Fort Collins", "foil_sites": ["Palm Springs", "Monte Carlo"],
        "cluster": "Amber High", "decoy_cluster": "Amber Low", "foil_c1": "Coral Left", "foil_c2": "Coral Right",
        "owner": "Nordic Ops", "decoy_owner": "Pacific Grid", "foil_o1": "Alpine Mesh", "foil_o2": "Baltic Vault",
        "port": "5294", "decoy_port": "5831", "foil_ports": ["5416", "5670"],
    },
    {
        "service": "svc-falcon",
        "site": "Salt Lake", "decoy_site": "Salt Creek", "foil_sites": ["Grand Rapids", "Port Arthur"],
        "cluster": "Coral Left", "decoy_cluster": "Coral Right", "foil_c1": "Amber High", "foil_c2": "Amber Low",
        "owner": "Alpine Mesh", "decoy_owner": "Baltic Vault", "foil_o1": "Nordic Ops", "foil_o2": "Pacific Grid",
        "port": "4719", "decoy_port": "4285", "foil_ports": ["4963", "4508"],
    },
    {
        "service": "svc-glacier",
        "site": "Santa Fe", "decoy_site": "Santa Clara", "foil_sites": ["Cedar Rapids", "Little Rock"],
        "cluster": "Ivory Main", "decoy_cluster": "Ivory Aux", "foil_c1": "Topaz Inner", "foil_c2": "Topaz Outer",
        "owner": "Pacific Grid", "decoy_owner": "Nordic Ops", "foil_o1": "Baltic Vault", "foil_o2": "Alpine Mesh",
        "port": "3856", "decoy_port": "3412", "foil_ports": ["3974", "3168"],
    },
    {
        "service": "svc-harbor",
        "site": "Key West", "decoy_site": "Key Largo", "foil_sites": ["Green Bay", "Silver Spring"],
        "cluster": "Topaz Inner", "decoy_cluster": "Topaz Outer", "foil_c1": "Ivory Main", "foil_c2": "Ivory Aux",
        "owner": "Baltic Vault", "decoy_owner": "Alpine Mesh", "foil_o1": "Pacific Grid", "foil_o2": "Nordic Ops",
        "port": "8615", "decoy_port": "8247", "foil_ports": ["8930", "8382"],
    },
    {
        "service": "svc-impulse",
        "site": "Palm Springs", "decoy_site": "Palm Beach", "foil_sites": ["San Diego", "Cape Town"],
        "cluster": "Ruby East", "decoy_cluster": "Ruby West", "foil_c1": "Jade North", "foil_c2": "Jade South",
        "owner": "Nordic Ops", "decoy_owner": "Baltic Vault", "foil_o1": "Alpine Mesh", "foil_o2": "Pacific Grid",
        "port": "9743", "decoy_port": "9218", "foil_ports": ["9586", "9401"],
    },
    {
        "service": "svc-juniper",
        "site": "Monte Carlo", "decoy_site": "Monte Vista", "foil_sites": ["Las Vegas", "Salt Lake"],
        "cluster": "Jade South", "decoy_cluster": "Jade North", "foil_c1": "Ruby West", "foil_c2": "Ruby East",
        "owner": "Alpine Mesh", "decoy_owner": "Nordic Ops", "foil_o1": "Pacific Grid", "foil_o2": "Baltic Vault",
        "port": "7639", "decoy_port": "7284", "foil_ports": ["7915", "7452"],
    },
    {
        "service": "svc-kestrel",
        "site": "Port Arthur", "decoy_site": "Port Huron", "foil_sites": ["New Haven", "Santa Fe"],
        "cluster": "Opal Edge", "decoy_cluster": "Opal Core", "foil_c1": "Onyx Prime", "foil_c2": "Onyx Base",
        "owner": "Pacific Grid", "decoy_owner": "Alpine Mesh", "foil_o1": "Baltic Vault", "foil_o2": "Nordic Ops",
        "port": "6824", "decoy_port": "6391", "foil_ports": ["6578", "6143"],
    },
    {
        "service": "svc-lantern",
        "site": "Grand Rapids", "decoy_site": "Grand Forks", "foil_sites": ["Fort Worth", "Key West"],
        "cluster": "Onyx Base", "decoy_cluster": "Onyx Prime", "foil_c1": "Opal Core", "foil_c2": "Opal Edge",
        "owner": "Baltic Vault", "decoy_owner": "Pacific Grid", "foil_o1": "Nordic Ops", "foil_o2": "Alpine Mesh",
        "port": "5947", "decoy_port": "5318", "foil_ports": ["5762", "5189"],
    },
    {
        "service": "svc-meridian",
        "site": "Cedar Rapids", "decoy_site": "Cedar Falls", "foil_sites": ["Palm Springs", "Port Arthur"],
        "cluster": "Amber Low", "decoy_cluster": "Amber High", "foil_c1": "Coral Left", "foil_c2": "Coral Right",
        "owner": "Nordic Ops", "decoy_owner": "Alpine Mesh", "foil_o1": "Baltic Vault", "foil_o2": "Pacific Grid",
        "port": "4832", "decoy_port": "4176", "foil_ports": ["4659", "4391"],
    },
    {
        "service": "svc-nimbus",
        "site": "Little Rock", "decoy_site": "Little Falls", "foil_sites": ["Monte Carlo", "Grand Rapids"],
        "cluster": "Coral Right", "decoy_cluster": "Coral Left", "foil_c1": "Amber High", "foil_c2": "Amber Low",
        "owner": "Alpine Mesh", "decoy_owner": "Pacific Grid", "foil_o1": "Nordic Ops", "foil_o2": "Baltic Vault",
        "port": "3695", "decoy_port": "3248", "foil_ports": ["3817", "3524"],
    },
    {
        "service": "svc-orbit",
        "site": "Green Bay", "decoy_site": "Green River", "foil_sites": ["San Diego", "Cedar Rapids"],
        "cluster": "Ivory Aux", "decoy_cluster": "Ivory Main", "foil_c1": "Topaz Inner", "foil_c2": "Topaz Outer",
        "owner": "Pacific Grid", "decoy_owner": "Baltic Vault", "foil_o1": "Alpine Mesh", "foil_o2": "Nordic Ops",
        "port": "8537", "decoy_port": "8964", "foil_ports": ["8128", "8791"],
    },
    {
        "service": "svc-prism",
        "site": "Silver Spring", "decoy_site": "Silver Creek", "foil_sites": ["Las Vegas", "Little Rock"],
        "cluster": "Topaz Outer", "decoy_cluster": "Topaz Inner", "foil_c1": "Ivory Main", "foil_c2": "Ivory Aux",
        "owner": "Baltic Vault", "decoy_owner": "Nordic Ops", "foil_o1": "Pacific Grid", "foil_o2": "Alpine Mesh",
        "port": "9486", "decoy_port": "9135", "foil_ports": ["9729", "9614"],
    },
]

DOSSIER_NOISE_SECTIONS = [
    "Section {idx} [Telemetry Ring-Buffer Diagnostics]: Regional collectors allocate 64 MiB lock-free ring buffers with 250 ms flush intervals, CRC32c frame headers, monotonic sequence counters, and backpressure drop watermarks across ingress queues.",
    "Section {idx} [Mutual TLS & SPIFFE Workload Identity]: Ephemeral X.509 leaf certificates rotate every 3600 seconds via local workload sockets using ECDSA P-256 keys, strict SAN verification, and automated OCSP stapling.",
    "Section {idx} [LSM Storage Compaction & WAL Retention]: RocksDB state shards execute leveled background compaction across four worker threads with 512 MiB write-ahead log caps, Zstandard level-3 compression, and block-cache bloom filters.",
    "Section {idx} [Packet Pacing & Congestion Control]: BBRv2 pacing enforces a 10 Gbps per-flow ceiling with 2 ms minimum RTT probing windows, ECN threshold marking on top-of-rack switches, and zero-copy scatter-gather NIC descriptors.",
    "Section {idx} [BGP Anycast Drain & Health Deregistration]: Graceful shutdown communities prepend three AS path hops 120 seconds before container eviction, draining active HTTP/2 streams cleanly across edge PoPs.",
    "Section {idx} [eBPF Ingress Socket Filters]: Native XDP hooks drop malformed UDP fragments prior to kernel sk_buff allocation while exporting per-CPU ring metrics to Prometheus scrapers every 15 seconds.",
]


def build_1200tok_dossier(d: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Build a `~1,200`-token incident dossier with primacy/recency v1 decoys + 3 MC4 questions."""
    secs: list[str] = [
        f"INCIDENT & CONFIGURATION DOSSIER FOR MICROSERVICE {d['service'].upper()}\n"
        f"Section 0 [DEPRECATED v1 PROTOTYPE LOG - SUPERSEDED, DO NOT USE]: "
        f"During early staging trials, {d['service']} was tentatively tested in {d['decoy_site']} "
        f"bound to {d['decoy_cluster']} (operated by {d['decoy_owner']}) on legacy gRPC port {d['decoy_port']}. "
        f"All v1 prototype bindings were cancelled and rolled back prior to production launch."
    ]
    for s_i in range(1, 22):
        if s_i == 6:
            secs.append(
                f"Section {s_i} [ACTIVE v3 PRODUCTION SPECIFICATION - PRIMARY SITE]: "
                f"Authoritative deployment charter for {d['service']}: the active primary operations site is "
                f"{d['site']} (superseding cancelled v1 site {d['decoy_site']})."
            )
        elif s_i == 10:
            secs.append(
                f"Section {s_i} [ACTIVE v3 PRODUCTION SPECIFICATION - CLUSTER BINDING]: "
                f"Authoritative routing record for {d['service']}: microservice {d['service']} runs exclusively "
                f"on cluster {d['cluster']} (deprecating v1 cluster {d['decoy_cluster']})."
            )
        elif s_i == 15:
            secs.append(
                f"Section {s_i} [ACTIVE v3 CLUSTER OWNERSHIP REGISTRY]: "
                f"Global SRE ownership charter: {d['decoy_cluster']} is operated by {d['decoy_owner']}; "
                f"{d['foil_c1']} is operated by {d['foil_o1']}; "
                f"{d['cluster']} is operated by {d['owner']}; "
                f"{d['foil_c2']} is operated by {d['foil_o2']}."
            )
        elif s_i == 18:
            secs.append(
                f"Section {s_i} [ACTIVE v3 PRODUCTION SPECIFICATION - TELEMETRY PORT]: "
                f"Authoritative network pin for {d['service']}: active production gRPC port is {d['port']} "
                f"(retiring deprecated v1 port {d['decoy_port']})."
            )
        else:
            tmpl = DOSSIER_NOISE_SECTIONS[s_i % len(DOSSIER_NOISE_SECTIONS)].format(idx=s_i)
            secs.append(f"{tmpl} Audit ticket ref: {d['service']}-chk-{100 + s_i}-rev3.")

    secs.append(
        f"Section 22 [ARCHIVED v1 HISTORICAL ERRATA - OBSOLETE]: "
        f"Decommissioned historical note referencing {d['service']} old {d['decoy_site']} / "
        f"{d['decoy_cluster']} / port {d['decoy_port']} staging sandbox (inactive)."
    )
    full_doc = "\n\n".join(secs)

    # Deterministic balanced 4-choice options for Q1 (1-Hop), Q2 (2-Hop), Q3 (Exact-ID)
    idx_base = sum(ord(ch) for ch in d["service"])
    q_specs = []

    # (1) 1-Hop Entity Assignment
    w1 = [d["decoy_site"], d["foil_sites"][0], d["foil_sites"][1]]
    g1 = idx_base % 4
    opts1 = list(w1)
    opts1.insert(g1, d["site"])
    q_specs.append(
        {
            "q_type": "1_hop_entity",
            "stem": f"According to the active v3 production specification for {d['service']}, what is its active primary operations site?",
            "options": opts1[:4],
            "gold_idx": g1,
        }
    )

    # (2) 2-Hop Chained Dependency (`service -> cluster` in dossier + `cluster -> owner` charter)
    w2 = [d["decoy_owner"], d["foil_o1"], d["foil_o2"]]
    g2 = (idx_base + 1) % 4
    opts2 = list(w2)
    opts2.insert(g2, d["owner"])
    charter_line = (
        f"Cluster Ownership Charter: {d['decoy_cluster']} -> {d['decoy_owner']}; "
        f"{d['foil_c1']} -> {d['foil_o1']}; {d['cluster']} -> {d['owner']}; {d['foil_c2']} -> {d['foil_o2']}."
    )
    q_specs.append(
        {
            "q_type": "2_hop_chained",
            "stem": f"{charter_line}\nTracing {d['service']} to its active v3 cluster and that cluster's owner, which SRE team operates {d['service']}?",
            "options": opts2[:4],
            "gold_idx": g2,
        }
    )

    # (3) Exact 4-Choice Technical Identifier / Port
    w3 = [d["decoy_port"], d["foil_ports"][0], d["foil_ports"][1]]
    g3 = (idx_base + 2) % 4
    opts3 = list(w3)
    opts3.insert(g3, d["port"])
    q_specs.append(
        {
            "q_type": "exact_id_port",
            "stem": f"According to the active v3 production specification for {d['service']}, which exact 4-digit gRPC port is pinned in production?",
            "options": opts3[:4],
            "gold_idx": g3,
        }
    )
    return full_doc, q_specs


def get_forbidden_partb_vocab() -> set[str]:
    """Collect all test-specific entity tokens and 4-digit ports so calibration anchors have 0 leakage."""
    forb: set[str] = set()
    for d in DOSSIERS_16:
        forb.add(d["service"].lower())
        for field_v in [
            d["site"], d["decoy_site"], *d["foil_sites"],
            d["cluster"], d["decoy_cluster"], d["foil_c1"], d["foil_c2"],
            d["owner"], d["decoy_owner"], d["foil_o1"], d["foil_o2"],
        ]:
            forb.add(field_v.lower())
            for tok_w in field_v.lower().split():
                forb.add(tok_w)
        for p_str in [d["port"], d["decoy_port"], *d["foil_ports"]]:
            forb.add(p_str.lower())
    return forb


def run_dry_audit() -> dict[str, Any]:
    assert len(X_PROBES_96) == 96
    assert len(set(X_PROBES_96)) == 96
    assert len(ECCS_AXES_6) == 6
    assert len(ECCS_QUERIES_16) == 16
    assert len(set(ECCS_QUERIES_16)) == 16
    assert len(DOSSIERS_16) == 16

    forb = get_forbidden_partb_vocab()
    seed_low = {w.lower() for w in CALIBRATION_SEED_WORDS}
    assert len(seed_low & forb) == 0, f"Seed/PartB overlap: {seed_low & forb}"

    word_counts = []
    tot_qs = 0
    for d in DOSSIERS_16:
        doc_txt, qs = build_1200tok_dossier(d)
        word_counts.append(len(doc_txt.split()))
        assert len(qs) == 3
        for q in qs:
            assert len(set(q["options"])) == 4, f"Duplicate MC4 options in {d['service']}: {q['options']}"
        tot_qs += len(qs)
    assert tot_qs == 48
    return {
        "audit_passed": True,
        "part_a_n_models": len(PART_A_MODELS_5),
        "part_a_n_x_probes": 96,
        "part_a_n_y_pairs": 96,
        "part_a_train_test_split": [72, 24],
        "part_a_sample_budgets": [2, 4, 8, 16, 32, 64, 72],
        "part_b_n_dossiers": 16,
        "part_b_mc4_per_target": 48,
        "part_b_total_cross_model_evals": 96,
        "part_b_approx_words_per_dossier": round(sum(word_counts) / len(word_counts), 1),
        "zero_seed_dossier_overlap": True,
    }


def ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=4.48.0",
                "accelerate",
                "safetensors",
                "huggingface_hub",
                "bitsandbytes",
            ]
        )


def load_hf_causal_lm(repo_id: str, mode: str, dev: Any, dtype_16: Any, cc_maj: int) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    if mode == "fp32":
        dt = torch.bfloat16 if cc_maj >= 8 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dt, device_map={"": 0}).eval()
    elif mode == "bnb4_on_fly":
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype_16, bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, quantization_config=bnb_cfg, dtype=dtype_16, device_map={"": 0}
        ).eval()
    else:
        assert mode == "bnb4_repo"
        try:
            model = AutoModelForCausalLM.from_pretrained(
                repo_id, dtype=dtype_16, device_map={"": 0}, trust_remote_code=False
            ).eval()
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                repo_id, dtype=dtype_16, device_map={"": 0}, trust_remote_code=True
            ).eval()
        for m in model.modules():
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = dtype_16
        for p in model.parameters():
            if p.is_floating_point() and p.dtype != dtype_16:
                p.data = p.data.to(dtype_16)
        for b in model.buffers():
            if b.is_floating_point() and b.dtype != dtype_16:
                b.data = b.data.to(dtype_16)
    return model, tok


def ctx_encode(tok: Any, text_frag: str) -> list[int]:
    """Tokenizer-universal contextual encoding preserving leading space vs continuation across BPE & SentencePiece."""
    p_ids = tok.encode("X", add_special_tokens=False)
    full = tok.encode("X" + text_frag, add_special_tokens=False)
    if len(full) > len(p_ids) and full[: len(p_ids)] == p_ids:
        return full[len(p_ids) :]
    return tok.encode(text_frag, add_special_tokens=False)


def ctx_decode_single(tok: Any, p_ids: list[int], p_str: str, vid: int) -> str:
    s = tok.decode(p_ids + [int(vid)])
    return s[len(p_str) :] if s.startswith(p_str) else tok.decode([int(vid)])


def run_app4() -> dict[str, Any]:
    ensure_deps()
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    dtype_16 = torch.bfloat16 if cc_maj >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"[App 4] GPU={gpu_name} ({vram_gb:.2f} GiB VRAM, dtype_16={dtype_16})", flush=True)

    forb_partb = get_forbidden_partb_vocab()
    dossiers_built = [build_1200tok_dossier(d) for d in DOSSIERS_16]

    # Prebuild Part A plain-ASCII prompts (96 X + 96 pos Y + 96 neg Y; interleaved across 6 axes for stratified N-sweeps!)
    axis_names = list(ECCS_AXES_6.keys())
    x_prompts_96 = [f"Topic: {p}\nSummary:" for p in X_PROBES_96]
    y_pos_96: list[str] = []
    y_neg_96: list[str] = []
    y_meta_96: list[tuple[str, int]] = []
    for qi, q_txt in enumerate(ECCS_QUERIES_16):
        for ax in axis_names:
            sp, sn = ECCS_AXES_6[ax]
            y_pos_96.append(f"{sp}\nUser: {q_txt}\nAssistant:")
            y_neg_96.append(f"{sn}\nUser: {q_txt}\nAssistant:")
            y_meta_96.append((ax, qi))

    # -------------------------------------------------------------------------
    # STEP 1 (PART B READER): `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` OFFLINE DOSSIER COMPRESSION
    # -------------------------------------------------------------------------
    READER_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    t_r0 = time.time()
    print(f"[App 4 | Reader] Loading {READER_ID} for offline 1,200-tok -> 18-tok .plato_mem indexing...", flush=True)
    mod_r, tok_r = load_hf_causal_lm(READER_ID, "bnb4_repo", dev, dtype_16, cc_maj)
    base_r = getattr(mod_r, "model", mod_r)
    emb_r_cpu = base_r.embed_tokens.weight.detach().float().cpu()  # [152064, 3584] (~2.0 GiB CPU RAM)
    n_layers_r = int(mod_r.config.num_hidden_layers)
    mid_l_r = max(1, int(round(0.45 * n_layers_r)))

    # Build strictly disjoint anchor word list on Reader (`0` overlap with `forb_partb`!)
    p_ids_r = tok_r.encode("X", add_special_tokens=False)
    p_str_r = tok_r.decode(p_ids_r)
    anchor_tokens_str: list[str] = []
    seen_anc: set[str] = set()

    for w in CALIBRATION_SEED_WORDS:
        if w.lower() not in forb_partb and w.lower() not in seen_anc:
            seen_anc.add(w.lower())
            anchor_tokens_str.append(" " + w)
    # Generic single-character decimal digits and structural delimiters (0 overlap with 4-digit test ports)
    struct_syms = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "=", ";", ":", "|", "-"]
    for tid in range(min(len(tok_r), emb_r_cpu.shape[0])):
        if len(anchor_tokens_str) >= 8400:
            break
        s_dec = ctx_decode_single(tok_r, p_ids_r, p_str_r, tid)
        if re.match(r"^ [A-Za-z]{3,14}$", s_dec):
            wl = s_dec.strip().lower()
            if wl not in forb_partb and wl not in seen_anc:
                seen_anc.add(wl)
                anchor_tokens_str.append(s_dec)

    src_anc_vecs = torch.stack([emb_r_cpu[ctx_encode(tok_r, s)].mean(0) for s in anchor_tokens_str], dim=0)
    src_sym_vecs = torch.stack([emb_r_cpu[ctx_encode(tok_r, s)].mean(0) for s in struct_syms], dim=0)

    # Extract Reader mid-layer states on `x_prompts_96` for `2_metabasis_midlayer_rot`
    tok_r.padding_side = "left"
    r_mid_web_list = []
    with torch.no_grad():
        for bi in range(0, len(x_prompts_96), 16):
            enc_w = tok_r(x_prompts_96[bi : bi + 16], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            hs_w = base_r(**enc_w, use_cache=False, output_hidden_states=True).hidden_states[mid_l_r]
            r_mid_web_list.append(torch.nan_to_num(hs_w[:, -1, :].float(), nan=0.0).cpu())
            del hs_w, enc_w
    X_mid_reader_96 = torch.cat(r_mid_web_list, dim=0)  # [96, 3584]

    # Run genuine Qwen-7B comprehension over all 16 ~1,200-token dossiers -> 18-token pointer packets!
    reader_packets: list[dict[str, Any]] = []
    reader_field_hits = 0
    reader_doc_toks: list[int] = []

    with torch.no_grad():
        for di, (d_meta, (doc_txt, _)) in enumerate(zip(DOSSIERS_16, dossiers_built)):
            r_prompt = (
                f"{doc_txt}\n\n"
                f"Task: Extract ONLY the ACTIVE v3 production values for {d_meta['service']} "
                f"(strictly ignoring deprecated v1 logs) on a single line in this exact format:\n"
                f"Site=<site> | Cluster=<cluster> | Port=<port>"
            )
            chat_r = tok_r.apply_chat_template([{"role": "user", "content": r_prompt}], tokenize=False, add_generation_prompt=True)
            ids_r = tok_r(chat_r, return_tensors="pt").input_ids.to(dev)
            reader_doc_toks.append(int(tok_r(doc_txt, add_special_tokens=False, return_tensors="pt").input_ids.shape[1]))

            gen_r = mod_r.generate(
                ids_r,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tok_r.pad_token_id,
            )
            gen_line = tok_r.decode(gen_r[0, ids_r.shape[1] :], skip_special_tokens=True).strip().splitlines()[0]
            del ids_r, gen_r

            m_s = re.search(r"Site\s*=\s*([^|;\n]+)", gen_line, re.IGNORECASE)
            m_c = re.search(r"Cluster\s*=\s*([^|;\n]+)", gen_line, re.IGNORECASE)
            m_p = re.search(r"Port\s*=\s*([0-9]{4})", gen_line, re.IGNORECASE)
            ext_site = m_s.group(1).strip() if m_s else "Unknown"
            ext_clus = m_c.group(1).strip() if m_c else "Unknown"
            ext_port = m_p.group(1).strip() if m_p else "0000"

            reader_field_hits += int(ext_site.lower() == d_meta["site"].lower())
            reader_field_hits += int(ext_clus.lower() == d_meta["cluster"].lower())
            reader_field_hits += int(ext_port == d_meta["port"])

            # Tokenize each extracted field on Reader (`<= 4` subword vectors each -> `3 x 4 = 12` content cones + `6` tag slots = `18` slots!)
            site_tids = ctx_encode(tok_r, " " + ext_site)[:4]
            clus_tids = ctx_encode(tok_r, " " + ext_clus)[:4]
            port_tids = [ctx_encode(tok_r, ch)[0] for ch in ext_port[:4]]

            # Also build exact 18-token summary on Reader & extract Reader L13 hidden states for `2_metabasis_midlayer_rot`
            sum_str = f"Site={ext_site}; Cluster={ext_clus}; Port={ext_port}"
            sum_ids = tok_r.encode(sum_str, add_special_tokens=False)[:18]
            while len(sum_ids) < 18:
                sum_ids.append(ctx_encode(tok_r, " ")[0])
            sum_t = torch.tensor([sum_ids], device=dev, dtype=torch.long)
            h_mid_18 = torch.nan_to_num(
                base_r(input_ids=sum_t, use_cache=False, output_hidden_states=True).hidden_states[mid_l_r][0].float(),
                nan=0.0,
            ).cpu()  # [18, 3584]

            reader_packets.append(
                {
                    "raw_line": gen_line,
                    "ext_site": ext_site,
                    "ext_cluster": ext_clus,
                    "ext_port": ext_port,
                    "site_emb_r": emb_r_cpu[site_tids].clone(),
                    "clus_emb_r": emb_r_cpu[clus_tids].clone(),
                    "port_emb_r": emb_r_cpu[port_tids].clone(),
                    "mid_18_r": h_mid_18,
                }
            )

    reader_sec = time.time() - t_r0
    print(
        f"[App 4 | Reader] Compressed 16 dossiers (~{sum(reader_doc_toks)//16} toks -> 18 toks) in {reader_sec:.1f}s | "
        f"Reader 1-pass field acc = {reader_field_hits}/48 ({reader_field_hits/48.0*100:.1f}%)",
        flush=True,
    )

    del emb_r_cpu, base_r, mod_r, tok_r
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    # -------------------------------------------------------------------------
    # HELPER FOR PART B EVALUATION ON TARGET (`Qwen-1.5B` & `Mistral-7B-v0.3`)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def eval_part_b_on_target(
        target_tag: str,
        model_t: Any,
        tok_t: Any,
        X_mid_tgt_96: torch.Tensor,
    ) -> dict[str, Any]:
        tp0 = time.time()
        base_t = getattr(model_t, "model", model_t)
        emb_t_gpu = base_t.embed_tokens.weight.detach()
        emb_t_dtype = emb_t_gpu.dtype
        emb_t_cpu = emb_t_gpu.float().cpu()
        p_ids_t = tok_t.encode("X", add_special_tokens=False)
        p_str_t = tok_t.decode(p_ids_t)

        # 1. Zero-Pass Layer-0 `.plato_mem` Bridge (`0` target forward passes!)
        tgt_anc_vecs = torch.stack([emb_t_cpu[ctx_encode(tok_t, s)].mean(0) for s in anchor_tokens_str], dim=0)
        tgt_sym_vecs = torch.stack([emb_t_cpu[ctx_encode(tok_t, s)].mean(0) for s in struct_syms], dim=0)

        val_idx = [i for i in range(len(anchor_tokens_str)) if i % 20 == 19][:300]
        val_set = set(val_idx)
        tr_idx = [i for i in range(len(anchor_tokens_str)) if i not in val_set]

        mu_s0 = src_anc_vecs[tr_idx].mean(0, keepdim=True)
        mu_t0 = tgt_anc_vecs[tr_idx].mean(0, keepdim=True)
        Xs_w = F.normalize(src_anc_vecs[tr_idx] - mu_s0, dim=-1)
        Yt_w = F.normalize(tgt_anc_vecs[tr_idx] - mu_t0, dim=-1)
        # Include generic 1-char digits/punctuation with sqrt(12) weight so 1-char decimal digits suffer 0 ridge shrinkage
        Xs_s = F.normalize(src_sym_vecs - mu_s0, dim=-1) * (12.0 ** 0.5)
        Yt_s = F.normalize(tgt_sym_vecs - mu_t0, dim=-1) * (12.0 ** 0.5)
        X_all = torch.cat([Xs_w, Xs_s], dim=0).to(dev)
        Y_all = torch.cat([Yt_w, Yt_s], dim=0).to(dev)

        XtX = X_all.T @ X_all
        XtY = X_all.T @ Y_all
        W0 = torch.linalg.solve(XtX + 2.0 * torch.eye(XtX.shape[0], device=dev), XtY).cpu()
        del X_all, Y_all, XtX, XtY

        Xs_va = F.normalize(src_anc_vecs[val_idx] - mu_s0, dim=-1)
        Yt_va = F.normalize(tgt_anc_vecs[val_idx] - mu_t0, dim=-1)
        unseen_l0_acc = float(
            (F.normalize(Xs_va @ W0, dim=-1) @ Yt_va.T).argmax(-1).eq(torch.arange(len(val_idx))).float().mean().item()
        )

        # Build Target's intrinsic clean lexical + single-digit manifold `E_lex_t` (no merged multi-digit tokens!)
        lex_tids: list[int] = []
        digit_tids: list[int] = []
        for vid in range(min(len(tok_t), emb_t_cpu.shape[0])):
            if float(emb_t_cpu[vid].abs().max().item()) <= 1e-6:
                continue
            sd = ctx_decode_single(tok_t, p_ids_t, p_str_t, vid)
            if re.match(r"^[0-9]$", sd):
                digit_tids.append(vid)
                lex_tids.append(vid)
            elif re.match(r"^(?: [A-Za-z]{2,16}|[A-Za-z]{2,16})$", sd):
                lex_tids.append(vid)

        E_lex_raw = emb_t_cpu[torch.tensor(lex_tids, dtype=torch.long)]
        E_lex_n = F.normalize(E_lex_raw - mu_t0, dim=-1).to(dev)
        u_ref = F.normalize(Xs_w[:: max(1, len(Xs_w) // 512)][:512] @ W0, dim=-1).to(dev)
        r_hub = (u_ref @ E_lex_n.T).topk(10, dim=0).values.mean(0, keepdim=True)  # [1, V_lex]

        E_dig_raw = emb_t_cpu[torch.tensor(digit_tids, dtype=torch.long)]
        E_dig_n = F.normalize(E_dig_raw - mu_t0, dim=-1).to(dev)
        r_hub_dig = (u_ref @ E_dig_n.T).topk(min(4, E_dig_n.shape[0]), dim=0).values.mean(0, keepdim=True)
        pad_vec_t = emb_t_cpu[ctx_encode(tok_t, " ")[0]]
        med_emb_norm_t = float((E_lex_raw - mu_t0).norm(dim=-1).median().item())

        def snap_csls_cone(src_rows: torch.Tensor, k_slots: int, numeric_only: bool = False) -> torch.Tensor:
            """Snap `src_rows [m, 3584]` via CSLS cone (`softmax(beta * CSLS) @ E_lex`) into `k_slots` target embeddings."""
            if k_slots == 1:
                # K=1 baseline: single nearest subword (first subword token only -> tests multi-subword / 4-digit truncation!)
                src_use = src_rows[:1]
            else:
                src_use = src_rows[:k_slots]
            u_q = F.normalize((src_use - mu_s0) @ W0, dim=-1).to(dev)
            if numeric_only and len(digit_tids) >= 10:
                csls = 2.0 * (u_q @ E_dig_n.T) - r_hub_dig
                weights = F.softmax(400.0 * csls, dim=-1).cpu()
                snapped = weights @ E_dig_raw
            else:
                csls = 2.0 * (u_q @ E_lex_n.T) - r_hub
                weights = F.softmax(400.0 * csls, dim=-1).cpu()
                snapped = weights @ E_lex_raw
            out_slots = [snapped[i] for i in range(snapped.shape[0])]
            while len(out_slots) < k_slots:
                out_slots.insert(0, pad_vec_t)
            return torch.stack(out_slots, dim=0)

        # 2. Fit `2_metabasis_midlayer_rot` (`Qwen-7B L_mid -> Target L_mid` Orthogonal Procrustes on 96 webtext probes)
        mu_mr = X_mid_reader_96.mean(0, keepdim=True)
        mu_mt = X_mid_tgt_96.mean(0, keepdim=True)
        Mr = F.normalize(X_mid_reader_96 - mu_mr, dim=-1)
        Mt = F.normalize(X_mid_tgt_96 - mu_mt, dim=-1)
        _, _, Vmr = torch.linalg.svd(Mr, full_matrices=False)
        _, _, Vmt = torch.linalg.svd(Mt, full_matrices=False)
        Br, Bt = Vmr[:32].T, Vmt[:32].T
        Um, _, Vhm = torch.linalg.svd((Mr @ Br).T @ (Mt @ Bt), full_matrices=False)
        W_meta_mid = Br @ (Um @ Vhm) @ Bt.T  # [3584, d_tgt]

        # Option token pairs `(nospace_id, space_id)` after `"("` so SentencePiece & BPE both score exact option letters!
        letters = ["A", "B", "C", "D"]
        opt_pairs = []
        for let in letters:
            id_ns = int(tok_t.encode("(" + let, add_special_tokens=False)[-1])
            id_sp = int(ctx_encode(tok_t, " " + let)[-1])
            opt_pairs.append((id_ns, id_sp))

        def score_mc4_logits(lg_last: torch.Tensor) -> int:
            lp = F.log_softmax(lg_last.float(), dim=-1)
            scs = []
            for id_a, id_b in opt_pairs:
                if id_a == id_b:
                    scs.append(float(lp[id_a].item()))
                else:
                    scs.append(float(torch.logaddexp(lp[id_a], lp[id_b]).item()))
            return int(max(range(4), key=lambda k: scs[k]))

        # Fixed structural tokens (`6` tokens + `12` cones = `18` `.plato_mem` cache tokens!)
        tag_s_emb = emb_t_cpu[torch.tensor(tok_t.encode("Site=", add_special_tokens=False)[:2], dtype=torch.long)]
        tag_c_emb = emb_t_cpu[torch.tensor(ctx_encode(tok_t, "; Cluster=")[:2], dtype=torch.long)]
        tag_p_emb = emb_t_cpu[torch.tensor(ctx_encode(tok_t, "; Port=")[:2], dtype=torch.long)]

        def pad2(t_in: torch.Tensor) -> torch.Tensor:
            rows = [t_in[i] for i in range(min(2, t_in.shape[0]))]
            while len(rows) < 2:
                rows.insert(0, pad_vec_t)
            return torch.stack(rows, dim=0)

        tag_s2, tag_c2, tag_p2 = pad2(tag_s_emb), pad2(tag_c_emb), pad2(tag_p_emb)

        conds = [
            "1_no_context",
            "2_metabasis_midlayer_rot",
            "3_k1_nearest_subword",
            "4_cufflink_k4_plato_mem",
            "5_full_1200tok_english_ceiling",
        ]
        hits_by_c: dict[str, dict[str, int]] = {
            c: {"1_hop_entity": 0, "2_hop_chained": 0, "exact_id_port": 0, "total": 0} for c in conds
        }
        full_doc_tok_lens: list[int] = []

        kv_heads = int(getattr(model_t.config, "num_key_value_heads", model_t.config.num_attention_heads))
        n_layers_t = int(model_t.config.num_hidden_layers)
        h_dim_t = int(getattr(model_t.config, "head_dim", model_t.config.hidden_size // model_t.config.num_attention_heads))
        kv_bytes_per_tok = 2 * n_layers_t * kv_heads * h_dim_t * 2  # fp16/bf16 KV bytes per cached token

        for di, (d_meta, (doc_txt, q_specs)) in enumerate(zip(DOSSIERS_16, dossiers_built)):
            rp = reader_packets[di]
            doc_t_len = int(tok_t(doc_txt, add_special_tokens=False, return_tensors="pt").input_ids.shape[1])
            full_doc_tok_lens.append(doc_t_len)

            # Build the three 18-slot / 9-slot latent packets on CPU once per dossier
            # Condition 2: `2_metabasis_midlayer_rot` (18 slots, continuous mid-layer webtext rotation, 0 CSLS snapping)
            pkt_meta_18 = mu_t0 + F.normalize((rp["mid_18_r"] - mu_mr) @ W_meta_mid, dim=-1) * med_emb_norm_t

            # Condition 3: `3_k1_nearest_subword` (K=1 single nearest subword per field + 6 tag slots = 9 slots)
            c1_s = snap_csls_cone(rp["site_emb_r"], k_slots=1, numeric_only=False)
            c1_c = snap_csls_cone(rp["clus_emb_r"], k_slots=1, numeric_only=False)
            c1_p = snap_csls_cone(rp["port_emb_r"], k_slots=1, numeric_only=True)
            pkt_k1 = torch.cat([tag_s2, c1_s, tag_c2, c1_c, tag_p2, c1_p], dim=0)

            # Condition 4: `4_cufflink_k4_plato_mem` (K=4 CSLS subword cones x 3 fields + 6 tag slots = 18 slots!)
            c4_s = snap_csls_cone(rp["site_emb_r"], k_slots=4, numeric_only=False)
            c4_c = snap_csls_cone(rp["clus_emb_r"], k_slots=4, numeric_only=False)
            c4_p = snap_csls_cone(rp["port_emb_r"], k_slots=4, numeric_only=True)
            pkt_k4_18 = torch.cat([tag_s2, c4_s, tag_c2, c4_c, tag_p2, c4_p], dim=0)  # [18, d_tgt]
            assert pkt_k4_18.shape[0] == 18

            for qs in q_specs:
                opt_blk = "\n".join(f"({letters[k]}) {qs['options'][k]}" for k in range(4))
                q_body = f"{qs['stem']}\n{opt_blk}\nReply with ONLY the single correct option letter (A, B, C, or D):"
                qt = qs["q_type"]
                gold = int(qs["gold_idx"])

                def _enc_chat_str(s_chat: str) -> torch.Tensor:
                    already_bos = bool(tok_t.bos_token and s_chat.startswith(tok_t.bos_token))
                    return tok_t(s_chat, add_special_tokens=not already_bos, return_tensors="pt").input_ids.to(dev)

                # 1. `1_no_context`
                base_nc = tok_t.apply_chat_template([{"role": "user", "content": q_body}], tokenize=False, add_generation_prompt=True)
                p_nc = base_nc + ("(" if base_nc.endswith(("\n", " ")) else " (")
                ids_nc = _enc_chat_str(p_nc)
                pr_nc = score_mc4_logits(model_t(input_ids=ids_nc, use_cache=False).logits[0, -1])
                ok_nc = int(pr_nc == gold)
                hits_by_c["1_no_context"][qt] += ok_nc
                hits_by_c["1_no_context"]["total"] += ok_nc

                # Prefix/suffix split around marker for exact inline `inputs_embeds` splicing
                marker = "PLATO_MEM_MARKER_XYZ"
                base_wrap = tok_t.apply_chat_template(
                    [{"role": "user", "content": f"Active v3 Record for {d_meta['service']}: [{marker}]\n\n{q_body}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                wrapped = base_wrap + ("(" if base_wrap.endswith(("\n", " ")) else " (")
                seg_pre, seg_post = wrapped.split(marker, 1)
                e_pre = base_t.embed_tokens(_enc_chat_str(seg_pre))
                e_post = base_t.embed_tokens(tok_t(seg_post, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))

                for c_key, pkt_cpu in [
                    ("2_metabasis_midlayer_rot", pkt_meta_18),
                    ("3_k1_nearest_subword", pkt_k1),
                    ("4_cufflink_k4_plato_mem", pkt_k4_18),
                ]:
                    e_mid = pkt_cpu.unsqueeze(0).to(device=dev, dtype=emb_t_dtype)
                    e_cat = torch.cat([e_pre, e_mid, e_post], dim=1)
                    lg_c = model_t(inputs_embeds=e_cat, use_cache=False).logits[0, -1]
                    ok_c = int(score_mc4_logits(lg_c) == gold)
                    hits_by_c[c_key][qt] += ok_c
                    hits_by_c[c_key]["total"] += ok_c

                # 5. `5_full_1200tok_english_ceiling`
                base_fl = tok_t.apply_chat_template(
                    [{"role": "user", "content": f"{doc_txt}\n\n{q_body}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                p_full = base_fl + ("(" if base_fl.endswith(("\n", " ")) else " (")
                ids_full = _enc_chat_str(p_full)
                pr_fl = score_mc4_logits(model_t(input_ids=ids_full, use_cache=False).logits[0, -1])
                ok_fl = int(pr_fl == gold)
                hits_by_c["5_full_1200tok_english_ceiling"][qt] += ok_fl
                hits_by_c["5_full_1200tok_english_ceiling"]["total"] += ok_fl
                del ids_full

        mean_doc_toks = sum(full_doc_tok_lens) / len(full_doc_tok_lens)
        plato_slots = 18.0
        doc_kv_ratio = mean_doc_toks / plato_slots
        doc_kv_bytes_full = int(round(mean_doc_toks * kv_bytes_per_tok))
        doc_kv_bytes_plato = int(round(plato_slots * kv_bytes_per_tok))

        cond_summary: dict[str, Any] = {}
        for c in conds:
            h = hits_by_c[c]
            c_slots = 0.0 if c == "1_no_context" else (9.0 if c == "3_k1_nearest_subword" else (mean_doc_toks if c == "5_full_1200tok_english_ceiling" else 18.0))
            cond_summary[c] = {
                "overall_48_acc": round(h["total"] / 48.0, 4),
                "1_hop_16_acc": round(h["1_hop_entity"] / 16.0, 4),
                "2_hop_16_acc": round(h["2_hop_chained"] / 16.0, 4),
                "exact_id_16_acc": round(h["exact_id_port"] / 16.0, 4),
                "cached_doc_slots": round(c_slots, 1),
                "cached_doc_kv_kb": round((c_slots * kv_bytes_per_tok) / 1024.0, 2),
            }

        dt_p = time.time() - tp0
        print(
            f"  [Part B | {target_tag:20s}] ({dt_p:4.1f}s, L0_Val={unseen_l0_acc*100:5.1f}%, KV_Comp={doc_kv_ratio:5.1f}x) "
            f"NoCtx={cond_summary['1_no_context']['overall_48_acc']*100:4.1f}% | "
            f"Meta={cond_summary['2_metabasis_midlayer_rot']['overall_48_acc']*100:4.1f}% | "
            f"K1={cond_summary['3_k1_nearest_subword']['overall_48_acc']*100:4.1f}% | "
            f"K4_PlatoMem={cond_summary['4_cufflink_k4_plato_mem']['overall_48_acc']*100:5.1f}% | "
            f"Full1200={cond_summary['5_full_1200tok_english_ceiling']['overall_48_acc']*100:5.1f}%",
            flush=True,
        )
        del E_lex_n, E_dig_n, emb_t_cpu
        return {
            "target_model": target_tag,
            "zero_pass_layer0_unseen_top1": round(unseen_l0_acc, 4),
            "mean_full_dossier_tokens": round(mean_doc_toks, 1),
            "plato_mem_slots": 18,
            "doc_kv_compression_ratio_x": round(doc_kv_ratio, 2),
            "doc_kv_bytes_full_1200tok": doc_kv_bytes_full,
            "doc_kv_bytes_plato_mem_18tok": doc_kv_bytes_plato,
            "eval_sec": round(dt_p, 2),
            "conditions": cond_summary,
        }

    # -------------------------------------------------------------------------
    # STEP 2 (PART A + PART B TARGETS): SEQUENTIAL 5-FAMILY SWEEP
    # -------------------------------------------------------------------------
    spectral_table: list[dict[str, Any]] = []
    saved_part_a: dict[str, dict[str, torch.Tensor]] = {}
    part_b_targets: dict[str, Any] = {}

    def compute_spectral_stats(mat_96: torch.Tensor) -> dict[str, Any]:
        centered = mat_96 - mat_96.mean(0, keepdim=True)
        normed = F.normalize(centered, dim=-1)
        svals = torch.linalg.svdvals(normed)
        eigs = svals.pow(2)
        tot_var = float(eigs.sum().item())
        d_pr = float((eigs.sum().pow(2) / eigs.pow(2).sum().clamp_min(1e-12)).item())
        cum = torch.cumsum(eigs, dim=0) / max(tot_var, 1e-12)
        k80 = int((cum < 0.80).sum().item()) + 1
        k90 = int((cum < 0.90).sum().item()) + 1
        top16_var = [round(float((e / max(tot_var, 1e-12)).item()), 5) for e in eigs[:16]]
        return {
            "d_participation_ratio": round(d_pr, 3),
            "k_80_variance_rank": k80,
            "k_90_variance_rank": k90,
            "top1_var_frac": top16_var[0],
            "top6_cum_var_frac": round(sum(top16_var[:6]), 4),
            "top16_var_spectrum": top16_var,
        }

    for mi, (short_name, repo_id, load_mode) in enumerate(PART_A_MODELS_5, start=1):
        tm0 = time.time()
        print(f"[App 4 | {mi}/5] Loading {short_name} ({repo_id}, mode={load_mode})...", flush=True)
        model_m, tok_m = load_hf_causal_lm(repo_id, load_mode, dev, dtype_16, cc_maj)
        tok_m.padding_side = "left"
        base_m = getattr(model_m, "model", model_m)
        n_lay = int(model_m.config.num_hidden_layers)
        lx = max(1, int(round(0.45 * n_lay)))
        ly = max(1, int(round(0.75 * n_lay)))

        @torch.no_grad()
        def grab_two_layers(txts: list[str], bs: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
            ox, oy = [], []
            for bi in range(0, len(txts), bs):
                enc = tok_m(txts[bi : bi + bs], return_tensors="pt", padding=True, truncation=True, max_length=192).to(dev)
                hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                ox.append(torch.nan_to_num(hs[lx][:, -1, :].float(), nan=0.0, posinf=0.0, neginf=0.0).cpu())
                oy.append(torch.nan_to_num(hs[ly][:, -1, :].float(), nan=0.0, posinf=0.0, neginf=0.0).cpu())
                del hs, enc
            return torch.cat(ox, dim=0), torch.cat(oy, dim=0)

        X_45, X_75 = grab_two_layers(x_prompts_96, bs=16)
        _, Hp_75 = grab_two_layers(y_pos_96, bs=16)
        _, Hn_75 = grab_two_layers(y_neg_96, bs=16)
        Y_75 = Hp_75 - Hn_75  # [96, d_model]
        del Hp_75, Hn_75

        sp_x = compute_spectral_stats(X_45)
        sp_y = compute_spectral_stats(Y_75)
        pr_ratio = sp_x["d_participation_ratio"] / max(sp_y["d_participation_ratio"], 1e-6)
        k80_ratio = sp_x["k_80_variance_rank"] / max(sp_y["k_80_variance_rank"], 1)

        spectral_table.append(
            {
                "model": short_name,
                "repo_id": repo_id,
                "d_model": int(X_45.shape[1]),
                "num_layers": n_lay,
                "x_layer_45pct": lx,
                "y_layer_75pct": ly,
                "X_spectrum": sp_x,
                "Y_ECCS_spectrum": sp_y,
                "rank_compression_dPR_X_over_Y": round(pr_ratio, 3),
                "rank_compression_k80_X_over_Y": round(k80_ratio, 3),
            }
        )
        print(
            f"    -> [Part A Spectrum] d={X_45.shape[1]} | X: d_PR={sp_x['d_participation_ratio']:5.2f}, k80={sp_x['k_80_variance_rank']:2d}, k90={sp_x['k_90_variance_rank']:2d} | "
            f"Y(ECCS): d_PR={sp_y['d_participation_ratio']:5.2f}, k80={sp_y['k_80_variance_rank']:2d}, k90={sp_y['k_90_variance_rank']:2d} "
            f"({pr_ratio:.2f}x PR compression!)",
            flush=True,
        )

        if short_name in ("Qwen2.5-3B-Inst", "Llama-3.1-8B-Inst", "Mistral-7B-Inst-v0.3", "Phi-4-Mini-Inst"):
            saved_part_a[short_name] = {"X_75": X_75, "Y_75": Y_75}

        # Run Part B immediately while Edge Target 1 (`Qwen2.5-1.5B-Inst`) or Cross-Species Target 2 (`Mistral-7B-Inst-v0.3`) is in VRAM!
        if short_name == "Qwen2.5-1.5B-Inst":
            part_b_targets["edge_target_1_qwen_1_5b"] = eval_part_b_on_target(short_name, model_m, tok_m, X_45)
        elif short_name == "Mistral-7B-Inst-v0.3":
            part_b_targets["cross_species_target_2_mistral_7b"] = eval_part_b_on_target(short_name, model_m, tok_m, X_45)

        grab_two_layers = None  # type: ignore[assignment]
        del base_m, model_m, tok_m, X_45
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
        print(f"    -> Freed {short_name} cleanly ({time.time() - tm0:.1f}s).", flush=True)

    # -------------------------------------------------------------------------
    # STEP 3 (PART A): SAMPLE COMPLEXITY `N = 2..72` & `O(d)` vs ZCA-WHITENED `GL(d)`
    # -------------------------------------------------------------------------
    def fit_orthogonal_procrustes_od(S: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """Exact Semi-Orthogonal Procrustes `arg min_{W^T W = I} ||S W - T||_F` on active span."""
        Us, ss, Vhs = torch.linalg.svd(S, full_matrices=False)
        Ut, st, Vht = torch.linalg.svd(T, full_matrices=False)
        C = (ss.unsqueeze(1) * Us.T) @ (Ut * st.unsqueeze(0))
        Uc, _, Vhc = torch.linalg.svd(C, full_matrices=False)
        return (Vhs.T @ Uc) @ (Vhc @ Vht)

    def fit_zca_whitened_procrustes_gld(
        S: torch.Tensor, T: torch.Tensor, ridge_lam: float = 0.05, max_rank: int | None = 16
    ) -> torch.Tensor:
        """ZCA-Whitened Procrustes `GL(d)`: `whiten(S, lam=0.05) -> Orthogonal Procrustes -> unwhiten(T, lam=0.05)`."""
        _, ss, Vhs = torch.linalg.svd(S, full_matrices=False)
        _, st, Vht = torch.linalg.svd(T, full_matrices=False)
        r = S.shape[0] if max_rank is None else min(max_rank, S.shape[0])
        ss_r, Vs = ss[:r], Vhs[:r].T
        st_r, Vt = st[:r], Vht[:r].T
        es = (ss_r ** 2) / float(S.shape[0])
        et = (st_r ** 2) / float(T.shape[0])
        es_reg = (1.0 - ridge_lam) * es + ridge_lam * es.mean().clamp_min(1e-8)
        et_reg = (1.0 - ridge_lam) * et + ridge_lam * et.mean().clamp_min(1e-8)
        Sw = (S @ Vs) * es_reg.rsqrt().unsqueeze(0)
        Tw = (T @ Vt) * et_reg.rsqrt().unsqueeze(0)
        Uw, _, Vhw = torch.linalg.svd(Sw.T @ Tw, full_matrices=False)
        Rw = Uw @ Vhw
        return (Vs * es_reg.rsqrt().unsqueeze(0)) @ Rw @ (et_reg.sqrt().unsqueeze(1) * Vt.T)

    Xs_don = F.normalize(saved_part_a["Qwen2.5-3B-Inst"]["X_75"] - saved_part_a["Qwen2.5-3B-Inst"]["X_75"].mean(0, keepdim=True), dim=-1)
    Ys_don_raw = saved_part_a["Qwen2.5-3B-Inst"]["Y_75"]
    Ys_tr = F.normalize(Ys_don_raw[:72], dim=-1)
    Ys_ho = F.normalize(Ys_don_raw[72:], dim=-1)  # 24 strictly held-out test pairs (4 unseen prompts x 6 axes)

    budgets_n = [2, 4, 8, 16, 32, 64, 72]
    sample_complexity_curves: dict[str, Any] = {}

    for tgt_name in ("Llama-3.1-8B-Inst", "Mistral-7B-Inst-v0.3", "Phi-4-Mini-Inst"):
        Xt_tgt = F.normalize(saved_part_a[tgt_name]["X_75"] - saved_part_a[tgt_name]["X_75"].mean(0, keepdim=True), dim=-1)
        Yt_raw = saved_part_a[tgt_name]["Y_75"]
        Yt_tr = F.normalize(Yt_raw[:72], dim=-1)
        Yt_ho = F.normalize(Yt_raw[72:], dim=-1)

        curve_rows: list[dict[str, Any]] = []
        for n_b in budgets_n:
            # Average over 8 deterministic cyclic offsets across the 72 interleaved train pairs when N < 72
            n_trials = 1 if n_b == 72 else 8
            c_meta_l, c_od_l, c_gld_sub_l, c_gld_full_l = [], [], [], []
            ax_od_l, ax_gld_l = [], []

            for tr_i in range(n_trials):
                start = (tr_i * 7) % 72
                idx_sub = [(start + k) % 72 for k in range(n_b)]

                W_meta = fit_orthogonal_procrustes_od(Xs_don[idx_sub], Xt_tgt[idx_sub])
                W_od = fit_orthogonal_procrustes_od(Ys_tr[idx_sub], Yt_tr[idx_sub])
                W_gld_sub = fit_zca_whitened_procrustes_gld(Ys_tr[idx_sub], Yt_tr[idx_sub], ridge_lam=0.05, max_rank=16)
                W_gld_full = fit_zca_whitened_procrustes_gld(Ys_tr[idx_sub], Yt_tr[idx_sub], ridge_lam=0.05, max_rank=None)

                c_meta_l.append(float((F.normalize(Ys_ho @ W_meta, dim=-1) * Yt_ho).sum(-1).mean().item()))
                c_od_l.append(float((F.normalize(Ys_ho @ W_od, dim=-1) * Yt_ho).sum(-1).mean().item()))
                c_gld_sub_l.append(float((F.normalize(Ys_ho @ W_gld_sub, dim=-1) * Yt_ho).sum(-1).mean().item()))
                c_gld_full_l.append(float((F.normalize(Ys_ho @ W_gld_full, dim=-1) * Yt_ho).sum(-1).mean().item()))

                # Also compute held-out 6-axis prototype cosine on the 24 unseen pairs
                ax_c_od, ax_c_gl = [], []
                for ai in range(6):
                    u_don_a = F.normalize(Ys_don_raw[:72][ai::6].mean(0), dim=-1)
                    u_tgt_ho_a = F.normalize(Yt_raw[72:][ai::6].mean(0), dim=-1)
                    ax_c_od.append(float((F.normalize(u_don_a @ W_od, dim=-1) @ u_tgt_ho_a).item()))
                    ax_c_gl.append(float((F.normalize(u_don_a @ W_gld_sub, dim=-1) @ u_tgt_ho_a).item()))
                ax_od_l.append(sum(ax_c_od) / 6.0)
                ax_gld_l.append(sum(ax_c_gl) / 6.0)

            row_b = {
                "n_calibration_pairs": n_b,
                "webtext_metabasis_heldout_pair_cos": round(sum(c_meta_l) / n_trials, 4),
                "orthogonal_procrustes_Od_heldout_pair_cos": round(sum(c_od_l) / n_trials, 4),
                "zca_whitened_GLd_lam005_heldout_pair_cos": round(sum(c_gld_sub_l) / n_trials, 4),
                "zca_whitened_GLd_fullspan_heldout_pair_cos": round(sum(c_gld_full_l) / n_trials, 4),
                "orthogonal_procrustes_Od_heldout_axis_cos": round(sum(ax_od_l) / n_trials, 4),
                "zca_whitened_GLd_lam005_heldout_axis_cos": round(sum(ax_gld_l) / n_trials, 4),
            }
            curve_rows.append(row_b)

        # Unseen-Axis Generalization Check (fit on 4 axes x 16 = 64 pairs, test on 2 strictly unseen axes = 32 pairs, first 24)
        tr_ax4 = [i for i in range(96) if (i % 6) < 4]
        ho_ax2 = [i for i in range(96) if (i % 6) >= 4][:24]
        W_od_ax4 = fit_orthogonal_procrustes_od(F.normalize(Ys_don_raw[tr_ax4], dim=-1), F.normalize(Yt_raw[tr_ax4], dim=-1))
        W_gl_ax4 = fit_zca_whitened_procrustes_gld(
            F.normalize(Ys_don_raw[tr_ax4], dim=-1), F.normalize(Yt_raw[tr_ax4], dim=-1), ridge_lam=0.05, max_rank=16
        )
        unseen_ax_od = float(
            (F.normalize(F.normalize(Ys_don_raw[ho_ax2], dim=-1) @ W_od_ax4, dim=-1) * F.normalize(Yt_raw[ho_ax2], dim=-1))
            .sum(-1)
            .mean()
            .item()
        )
        unseen_ax_gl = float(
            (F.normalize(F.normalize(Ys_don_raw[ho_ax2], dim=-1) @ W_gl_ax4, dim=-1) * F.normalize(Yt_raw[ho_ax2], dim=-1))
            .sum(-1)
            .mean()
            .item()
        )

        sample_complexity_curves[tgt_name] = {
            "donor": "Qwen2.5-3B-Inst",
            "target": tgt_name,
            "unseen_axes_24_cos_Od": round(unseen_ax_od, 4),
            "unseen_axes_24_cos_ZCA_GLd": round(unseen_ax_gl, 4),
            "budget_sweep": curve_rows,
        }
        r16 = next(r for r in curve_rows if r["n_calibration_pairs"] == 16)
        r72 = next(r for r in curve_rows if r["n_calibration_pairs"] == 72)
        print(
            f"[Part A | 3B -> {tgt_name:20s}] "
            f"N=16 (Meta={r16['webtext_metabasis_heldout_pair_cos']:+.3f}, O(d)={r16['orthogonal_procrustes_Od_heldout_pair_cos']:.3f}, ZCA-GL(d)={r16['zca_whitened_GLd_lam005_heldout_pair_cos']:.3f}) | "
            f"N=72 (O(d)={r72['orthogonal_procrustes_Od_heldout_pair_cos']:.3f}, ZCA-GL(d)={r72['zca_whitened_GLd_lam005_heldout_pair_cos']:.3f} / AxisCos={r72['zca_whitened_GLd_lam005_heldout_axis_cos']:.3f})",
            flush=True,
        )

    mean_pr_x = sum(r["X_spectrum"]["d_participation_ratio"] for r in spectral_table) / len(spectral_table)
    mean_pr_y = sum(r["Y_ECCS_spectrum"]["d_participation_ratio"] for r in spectral_table) / len(spectral_table)

    return {
        "metadata": {
            "gpu_name": gpu_name,
            "vram_total_gib": round(vram_gb, 2),
            "part_a_models": [m[1] for m in PART_A_MODELS_5],
            "part_b_reader_model": READER_ID,
            "part_b_targets": ["Qwen/Qwen2.5-1.5B-Instruct", "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit"],
            "wall_sec": round(time.time() - t0, 2),
        },
        "audit": run_dry_audit(),
        "part_a_spectral_dimensionality_and_gld_vs_od": {
            "mean_5family_dPR_X": round(mean_pr_x, 3),
            "mean_5family_dPR_Y_ECCS": round(mean_pr_y, 3),
            "mean_5family_dPR_ratio_X_over_Y": round(mean_pr_x / max(mean_pr_y, 1e-6), 3),
            "per_family_spectra": spectral_table,
            "donor_qwen3b_sample_complexity_and_gld_vs_od": sample_complexity_curves,
        },
        "part_b_multihop_and_exact_id_plato_mem_96": {
            "reader_model": READER_ID,
            "n_dossiers": 16,
            "questions_per_target": 48,
            "total_cross_model_evaluations": 96,
            "reader_1pass_pointer_field_accuracy_48": round(reader_field_hits / 48.0, 4),
            "reader_mean_dossier_tokens": round(sum(reader_doc_toks) / len(reader_doc_toks), 1),
            "plato_mem_summary_slots": 18,
            "targets": part_b_targets,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-audit", action="store_true")
    a, _ = p.parse_known_args()
    aud = run_dry_audit()
    if a.dry_run_audit:
        print("DRY_AUDIT_OK_APP4:", json.dumps(aud))
        return
    res = run_app4()
    print("===CUFFLINK_APP4_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_APP4_END===", flush=True)


if __name__ == "__main__":
    main()
