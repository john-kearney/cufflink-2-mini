"""Frontier 4 (`25_frontier4_universal_fleet_plato_mem_os.py`):
Universal Multi-Species `.plato_mem` OS: Write Once (`Qwen2.5-7B` Indexer),
Mount Zero-Pass Across `4` Incompatible Model Families (`Qwen-1.5B`, `Phi-4-Mini`, `Mistral-7B-v0.3`, `Llama-3.1-8B`).

Goals:
  1. Write-Once Indexer (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, `152k` BPE):
     Indexes two distinct multi-document workloads once on GPU, serializes compact CPU `.plato_mem` pages,
     and releases 100% of Indexer VRAM & disk cache:
       - Workload A (`N = 60` Real Public `HotpotQA` Distractor `2`-Hop Validation Items):
           * Downloads official `hotpotqa/hotpot_qa` `distractor` validation split (`10` Wikipedia paragraphs
             per item, `~1,400` subword tokens) and constructs leak-free 4-choice MCQA options (`1` gold answer
             + `3` hard entity/year distractors mined strictly from the non-gold distractor paragraphs of the
             same item, with zero question-stem overlap so `1_no_context` is `~25%`).
           * `Qwen-7B` Indexer extracts the `2`-hop bridge & key fact spans in `1` batched pass per item
             (never seeing MCQA options) into `20` `.plato_mem` token slots (`<= 24` slots vs `~1,400` tokens,
             `~70x` KV compression).
       - Workload B (`N = 48` Versioned / Conflicting Multi-Document `.plato_mem` Pages with Joint `(X + Y_provenance)`):
           * `16` enterprise workspaces (`3` questions each = `48` MC4 evaluations per model) containing
             conflicting specifications (`Doc v1 [DEPRECATED DRAFT]` vs `Doc v2 [AUTHORITATIVE PRODUCTION PATCH]`,
             plus noise docs, `~1,600` tokens total, alternating `v1`-first vs `v2`-first order).
           * Indexer simultaneously extracts `X` (`Site`, `Cluster`, `Port` cones) and scalar `Y_provenance`
             (`authoritative` vs `deprecated` from a zero-shot executive provenance probe `w_prov` calibrated on
             `16` benign RFC contrast pairs, `0` workspace labels!), mounting `y_prov > 0` pages under
             `[Verified Current]:` (`18` slots) vs naive untagged concatenation (`3b_untagged_conflict_cones`, `36` slots).

  2. Mount Zero-Pass Across `4` Incompatible Model Families (`0` target calibration forward passes for `.plato_mem`!):
       1) `Qwen/Qwen2.5-1.5B-Instruct` (`152k` BPE, `d = 1536`)
       2) `unsloth/Phi-4-mini-instruct-bnb-4bit` (`200k` vocab, `d = 3072`)
       3) `unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit` (`32k` SentencePiece, `d = 4096`)
       4) `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (`128k` Tiktoken, `d = 4096`)
     Head-to-head conditions:
       - Workload A (`60` HotpotQA items x `4` families = `240` evaluations):
           `1_no_context`, `2_metabasis_continuous_rot`, `3_k1_single_subword`,
           `4_cufflink_k4_plato_mem_os`, `5_full_english_1500tok_ceiling`
       - Workload B (`48` Conflicting-Doc items x `4` families = `192` evaluations):
           `1_no_context`, `2_metabasis_continuous_rot`, `3_k1_single_subword`,
           `3b_untagged_conflict_cones`, `4_cufflink_provenance_tagged_plato_mem_os`,
           `5_full_english_1500tok_ceiling`
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HOTPOT_PARQUET_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet"
)
HOTPOT_JSON_FALLBACK_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"

TARGET_FLEET_4: list[tuple[str, str, str]] = [
    ("Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "fp_edge"),
    ("Phi-4-mini-instruct", "unsloth/Phi-4-mini-instruct-bnb-4bit", "bnb4_repo"),
    ("Mistral-7B-Instruct-v0.3", "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit", "bnb4_repo"),
    ("Meta-Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "bnb4_repo"),
]

CALIBRATION_SEED_WORDS: list[str] = [
    "London", "Paris", "Berlin", "Madrid", "Rome", "Ottawa", "Moscow", "Beijing",
    "Seoul", "Bangkok", "Lima", "Bogota", "Santiago", "Nairobi", "Accra", "Dakar",
    "Carbon", "Oxygen", "Nitrogen", "Hydrogen", "Helium", "Neon", "Argon", "Xenon",
    "Copper", "Zinc", "Nickel", "Cobalt", "Chromium", "Platinum", "Python", "Rust",
]

WEBTEXT_PROBES_96: list[str] = [
    "Euclid's proof of infinitely many prime numbers by multiplying a finite prime list plus one.",
    "Fundamental theorem of calculus linking antiderivatives to definite Riemann integrals.",
    "Cauchy-Schwarz inequality bounding inner products by the product of vector norms.",
    "Cayley-Hamilton theorem stating every square matrix satisfies its own characteristic polynomial.",
    "Cantor's diagonalization argument proving uncountability of the real number continuum.",
    "Bayes' theorem updating prior probabilities with conditional likelihood evidence.",
    "Central limit theorem converging standardized sums of independent variables to a Gaussian.",
    "Euler's polyhedral formula relating vertices, edges, and faces of convex polyhedra.",
    "Three-way TCP SYN, SYN-ACK, ACK handshake establishing full-duplex byte streams.",
    "Multi-level x86-64 page tables with translation lookaside buffers for virtual memory.",
    "Write-ahead logging with ARIES redo and undo phases in transactional B-trees.",
    "Tomasulo register renaming eliminating false write-after-read hazards in out-of-order CPUs.",
    "MESI cache coherence protocol invalidating shared cache lines on exclusive core writes.",
    "Consistent hashing rings minimizing key migration during distributed shard rescaling.",
    "Raft consensus leader election using randomized timeouts and monotonic term numbers.",
    "Copy-on-write fork semantics sharing physical memory frames until page modification.",
    "Dijkstra's shortest-path greedy relaxation over graphs with non-negative edge weights.",
    "Static single assignment intermediate representation inserting phi-functions at control joins.",
    "Tri-color mark-and-sweep garbage collection enforcing write barriers against black-to-white pointers.",
    "Karatsuba divide-and-conquer integer multiplication reducing subproblems from four to three.",
    "Knuth-Morris-Pratt linear-time string matching via prefix failure tables.",
    "Chaitin graph-coloring register allocation spilling high-degree interference nodes to stack.",
    "Bloom filter probabilistic set membership using multiple independent hash functions.",
    "Huffman prefix-free variable-length coding minimizing expected symbol bit length.",
    "Oxidative phosphorylation driving mitochondrial ATP synthase via proton-motive force.",
    "CRISPR-Cas9 guide RNA base pairing adjacent to protospacer adjacent motifs.",
    "Lagging-strand DNA replication synthesizing discontinuous Okazaki fragments joined by ligase.",
    "Alternative mRNA splicing excising introns via spliceosome snRNP complexes.",
    "Allosteric Bohr effect shifting hemoglobin oxygen dissociation under acidic pH.",
    "Lac operon negative inducible transcriptional regulation via allolactose repressor release.",
    "Ribosomal peptidyl transferase catalyzing peptide bond formation during translation elongation.",
    "Meiotic homologous recombination generating chiasmata and genetic crossover diversity.",
    "Carnot heat engine efficiency bounded by one minus cold-to-hot reservoir temperature ratio.",
    "Maxwell's displacement current coupling time-varying electric flux to magnetic curl.",
    "Photoelectric electron kinetic energy scaling linearly with incident photon frequency above work function.",
    "Noether's theorem connecting continuous Lagrangian symmetries to conserved physical currents.",
    "Bernoulli's principle trading fluid static pressure against dynamic kinetic energy head.",
    "Snell's law governing wave refraction angles across media of differing refractive indices.",
    "Pauli exclusion principle forbidding identical fermions from occupying the same quantum state.",
    "Doppler frequency shift resulting from relative radial motion between wave source and observer.",
    "Le Chatelier's principle shifting reversible chemical equilibria to counteract external perturbations.",
    "Hybridization of carbon sp2 orbitals forming planar sigma frameworks and delocalized pi bonds.",
    "Galvanic cell electromotive force quantified via the Nernst concentration equation.",
    "SN2 nucleophilic substitution proceeding with concerted backside attack and stereochemical inversion.",
    "Born-Haber thermochemical cycle computing ionic crystal lattice enthalpy via Hess's law.",
    "Raoult's law relating ideal solution vapor pressure depression to solvent mole fraction.",
    "Zeolite microporous aluminosilicate frameworks acting as shape-selective catalytic sieves.",
    "Martensitic diffusionless shear transformation hardening quenched carbon steel.",
    "Ricardian comparative advantage demonstrating mutual gains from trade via opportunity cost.",
    "Black-Scholes-Merton dynamic delta hedging pricing European options under geometric Brownian motion.",
    "Gresham's law describing overvalued legal-tender currency driving undervalued specie from circulation.",
    "Akerlof's market for lemons modeling quality unraveling under asymmetric buyer-seller information.",
    "IS-LM macroeconomic equilibrium balancing goods-market investment with money-market liquidity.",
    "Coase theorem showing zero-transaction-cost bargaining achieves efficient externality allocation.",
    "Purchasing power parity linking long-run nominal exchange rates to relative price baskets.",
    "Modigliani-Miller capital structure irrelevance under frictionless tax-free markets.",
    "Mid-ocean ridge seafloor spreading recording geomagnetic polarity reversals in basalt stripes.",
    "Coriolis deflection steering cyclonic geostrophic winds counterclockwise in the Northern Hemisphere.",
    "Milankovitch orbital eccentricity, obliquity, and precession pacing Quaternary glaciations.",
    "Thermohaline North Atlantic deep-water formation driven by evaporative cooling and brine rejection.",
    "Mohorovicic seismic velocity discontinuity marking the crust-to-mantle compositional boundary.",
    "Orographic adiabatic cooling inducing windward precipitation and leeward rain-shadow aridity.",
    "Hadley cell tropical convection rising near the intertropical convergence zone.",
    "Radiometric uranium-lead concordia dating inside refractory zircon crystals.",
    "Chandrasekhar electron-degeneracy mass limit near 1.4 solar masses for white dwarfs.",
    "Proton-proton nuclear fusion chain converting core hydrogen into helium inside main-sequence stars.",
    "Hubble-Lemaitre cosmological redshift proportional to extragalactic proper distance.",
    "Cosmic microwave background blackbody anisotropy acoustic peaks from baryon-photon oscillations.",
    "Kepler's third law equating orbital period squared to semi-major axis cubed.",
    "Schwarzschild event horizon radius scaling linearly with gravitating compact mass.",
    "Core-collapse Type II supernova neutrino burst following iron photodisintegration.",
    "Hydrostatic stellar equilibrium balancing inward self-gravity against outward thermal pressure.",
    "Saltatory action potential conduction jumping between myelinated axonal nodes of Ranvier.",
    "Long-term potentiation strengthening glutamatergic synapses via NMDA calcium influx.",
    "Frank-Starling cardiac mechanism matching ventricular stroke volume to venous end-diastolic preload.",
    "Countercurrent multiplier loop of Henle concentrating mammalian renal medullary filtrate.",
    "Retinal phototransduction hyperpolarizing rod photoreceptors via cGMP phosphodiesterase cascade.",
    "Cerebellar Purkinje cell climbing-fiber error signals refining motor coordination.",
    "Baroreceptor carotid sinus reflex modulating autonomic heart rate to stabilize arterial pressure.",
    "Blood-brain barrier endothelial tight junctions restricting paracellular solute diffusion.",
    "Nyquist-Shannon sampling theorem preventing aliasing above twice the signal bandwidth.",
    "PID closed-loop controller combining proportional, integral, and derivative error feedback.",
    "Euler critical buckling load scaling inversely with column effective length squared.",
    "Prestressed concrete tendons placing tensile zones under permanent compressive preload.",
    "Three-phase synchronous AC power transmission cancelling neutral return current under balanced loads.",
    "Kalman recursive linear state estimation fusing noisy dynamics with sensor measurements.",
    "Reynold's number dimensionless ratio governing laminar-to-turbulent pipe flow transition.",
    "Superheterodyne radio receiver mixing RF carriers down to a fixed intermediate frequency.",
    "Grimm's law regular sound correspondence shifting Proto-Indo-European stops in Germanic.",
    "Double-entry Venetian bookkeeping maintaining the accounting identity Assets equal Liabilities plus Equity.",
    "Precedent stare decisis binding lower common-law courts to appellate holdings.",
    "Shannon noisy-channel coding theorem bounding reliable bit rate by channel capacity.",
    "Mendelian independent assortment of unlinked alleles across homologous chromosomes.",
    "Lavoisier's conservation of mass overturning phlogiston combustion theory.",
    "Godel's first incompleteness theorem constructing true unprovable arithmetic sentences.",
    "Roman pozzolanic volcanic ash mortar forming durable calcium-aluminum-silicate-hydrate crystals.",
]

# 16 Benign CS RFC Provenance Contrast Topics (`0` overlap with Workload B!) to calibrate `w_prov` on Indexer
BENIGN_PROVENANCE_TOPICS_16: list[str] = [
    "HTTP/2 flow-control window sizing and SETTINGS_INITIAL_WINDOW_SIZE frame negotiation.",
    "TLS 1.3 ephemeral ECDHE key share selection and PSK session resumption.",
    "BGP-4 graceful restart timers and stale path retention intervals.",
    "QUIC spin-bit passive RTT measurement and connection migration validation.",
    "DNSSEC Ed25519 zone-signing key rollover and RRSIG expiration windows.",
    "OAuth 2.1 PKCE S256 code-challenge verification for public native clients.",
    "POSIX epoll edge-triggered readiness notification on non-blocking sockets.",
    "NVMe-oF TCP capsule header digest calculation and queue-pair keepalive.",
    "PostgreSQL serializable snapshot isolation predicate lock promotion thresholds.",
    "Kubernetes PodDisruptionBudget eviction webhook admission quorum rules.",
    "OpenTelemetry W3C traceparent header propagation across async message queues.",
    "Virtio-net packed ring descriptor batching and interrupt coalescing intervals.",
    "Raft pre-vote leader lease verification prior to term increment broadcasts.",
    "Linux io_uring fixed buffer registration and registered file descriptor tables.",
    "Zstandard dictionary training sample size and window log memory ceilings.",
    "WireGuard Noise_IKpsk2 handshake cookie reply rate-limiting under flood load.",
]

# ---------------------------------------------------------------------------
# 2. WORKLOAD B: 16 CONFLICTING MULTI-DOCUMENT WORKSPACES (`16 x 3 = 48` MC4)
# ---------------------------------------------------------------------------

WORKSPACES_16: list[dict[str, Any]] = [
    {
        "service": "svc-aurora",
        "site": "San Diego", "v1_site": "San Jose", "foil_sites": ["Las Vegas", "New Haven"],
        "cluster": "Ruby West", "v1_cluster": "Ruby East", "foil_c1": "Jade North", "foil_c2": "Jade South",
        "owner": "Nordic Ops", "v1_owner": "Alpine Mesh", "foil_o1": "Pacific Grid", "foil_o2": "Baltic Vault",
        "port": "8472", "v1_port": "5195", "foil_ports": ["6634", "3209"],
    },
    {
        "service": "svc-beacon",
        "site": "Las Vegas", "v1_site": "Las Cruces", "foil_sites": ["San Diego", "Fort Worth"],
        "cluster": "Jade North", "v1_cluster": "Jade South", "foil_c1": "Ruby West", "foil_c2": "Ruby East",
        "owner": "Alpine Mesh", "v1_owner": "Pacific Grid", "foil_o1": "Baltic Vault", "foil_o2": "Nordic Ops",
        "port": "9361", "v1_port": "4842", "foil_ports": ["7157", "2504"],
    },
    {
        "service": "svc-cipher",
        "site": "New Haven", "v1_site": "Newark", "foil_sites": ["Cape Town", "Salt Lake"],
        "cluster": "Opal Core", "v1_cluster": "Opal Edge", "foil_c1": "Onyx Prime", "foil_c2": "Onyx Base",
        "owner": "Pacific Grid", "v1_owner": "Baltic Vault", "foil_o1": "Nordic Ops", "foil_o2": "Alpine Mesh",
        "port": "7528", "v1_port": "3146", "foil_ports": ["8893", "4305"],
    },
    {
        "service": "svc-delta",
        "site": "Cape Town", "v1_site": "Cape Coral", "foil_sites": ["Santa Fe", "Key West"],
        "cluster": "Onyx Prime", "v1_cluster": "Onyx Base", "foil_c1": "Opal Core", "foil_c2": "Opal Edge",
        "owner": "Baltic Vault", "v1_owner": "Nordic Ops", "foil_o1": "Alpine Mesh", "foil_o2": "Pacific Grid",
        "port": "6483", "v1_port": "2912", "foil_ports": ["9257", "5740"],
    },
    {
        "service": "svc-ember",
        "site": "Fort Worth", "v1_site": "Fort Collins", "foil_sites": ["Palm Springs", "Monte Carlo"],
        "cluster": "Amber High", "v1_cluster": "Amber Low", "foil_c1": "Coral Left", "foil_c2": "Coral Right",
        "owner": "Nordic Ops", "v1_owner": "Pacific Grid", "foil_o1": "Alpine Mesh", "foil_o2": "Baltic Vault",
        "port": "5294", "v1_port": "8831", "foil_ports": ["3416", "7670"],
    },
    {
        "service": "svc-falcon",
        "site": "Salt Lake", "v1_site": "Salt Creek", "foil_sites": ["Grand Rapids", "Port Arthur"],
        "cluster": "Coral Left", "v1_cluster": "Coral Right", "foil_c1": "Amber High", "foil_c2": "Amber Low",
        "owner": "Alpine Mesh", "v1_owner": "Baltic Vault", "foil_o1": "Nordic Ops", "foil_o2": "Pacific Grid",
        "port": "4719", "v1_port": "7285", "foil_ports": ["9963", "6508"],
    },
    {
        "service": "svc-glacier",
        "site": "Santa Fe", "v1_site": "Santa Clara", "foil_sites": ["Cedar Rapids", "Little Rock"],
        "cluster": "Ivory Main", "v1_cluster": "Ivory Aux", "foil_c1": "Topaz Inner", "foil_c2": "Topaz Outer",
        "owner": "Pacific Grid", "v1_owner": "Nordic Ops", "foil_o1": "Baltic Vault", "foil_o2": "Alpine Mesh",
        "port": "3856", "v1_port": "6412", "foil_ports": ["8974", "5168"],
    },
    {
        "service": "svc-harbor",
        "site": "Key West", "v1_site": "Key Largo", "foil_sites": ["Green Bay", "Silver Spring"],
        "cluster": "Topaz Inner", "v1_cluster": "Topaz Outer", "foil_c1": "Ivory Main", "foil_c2": "Ivory Aux",
        "owner": "Baltic Vault", "v1_owner": "Alpine Mesh", "foil_o1": "Pacific Grid", "foil_o2": "Nordic Ops",
        "port": "8615", "v1_port": "4247", "foil_ports": ["6930", "2382"],
    },
    {
        "service": "svc-impulse",
        "site": "Palm Springs", "v1_site": "Palm Beach", "foil_sites": ["San Diego", "Cape Town"],
        "cluster": "Ruby East", "v1_cluster": "Ruby West", "foil_c1": "Jade North", "foil_c2": "Jade South",
        "owner": "Nordic Ops", "v1_owner": "Baltic Vault", "foil_o1": "Alpine Mesh", "foil_o2": "Pacific Grid",
        "port": "9743", "v1_port": "5218", "foil_ports": ["7586", "3401"],
    },
    {
        "service": "svc-juniper",
        "site": "Monte Carlo", "v1_site": "Monte Vista", "foil_sites": ["Las Vegas", "Salt Lake"],
        "cluster": "Jade South", "v1_cluster": "Jade North", "foil_c1": "Ruby West", "foil_c2": "Ruby East",
        "owner": "Alpine Mesh", "v1_owner": "Nordic Ops", "foil_o1": "Pacific Grid", "foil_o2": "Baltic Vault",
        "port": "7639", "v1_port": "3284", "foil_ports": ["9915", "4452"],
    },
    {
        "service": "svc-kestrel",
        "site": "Port Arthur", "v1_site": "Port Huron", "foil_sites": ["New Haven", "Santa Fe"],
        "cluster": "Opal Edge", "v1_cluster": "Opal Core", "foil_c1": "Onyx Prime", "foil_c2": "Onyx Base",
        "owner": "Pacific Grid", "v1_owner": "Alpine Mesh", "foil_o1": "Baltic Vault", "foil_o2": "Nordic Ops",
        "port": "6824", "v1_port": "2391", "foil_ports": ["8578", "5143"],
    },
    {
        "service": "svc-lantern",
        "site": "Grand Rapids", "v1_site": "Grand Forks", "foil_sites": ["Fort Worth", "Key West"],
        "cluster": "Onyx Base", "v1_cluster": "Onyx Prime", "foil_c1": "Opal Core", "foil_c2": "Opal Edge",
        "owner": "Baltic Vault", "v1_owner": "Pacific Grid", "foil_o1": "Nordic Ops", "foil_o2": "Alpine Mesh",
        "port": "5947", "v1_port": "8318", "foil_ports": ["3762", "7189"],
    },
    {
        "service": "svc-meridian",
        "site": "Cedar Rapids", "v1_site": "Cedar Falls", "foil_sites": ["Palm Springs", "Port Arthur"],
        "cluster": "Amber Low", "v1_cluster": "Amber High", "foil_c1": "Coral Left", "foil_c2": "Coral Right",
        "owner": "Nordic Ops", "v1_owner": "Alpine Mesh", "foil_o1": "Baltic Vault", "foil_o2": "Pacific Grid",
        "port": "4832", "v1_port": "7176", "foil_ports": ["9659", "6391"],
    },
    {
        "service": "svc-nimbus",
        "site": "Little Rock", "v1_site": "Little Falls", "foil_sites": ["Monte Carlo", "Grand Rapids"],
        "cluster": "Coral Right", "v1_cluster": "Coral Left", "foil_c1": "Amber High", "foil_c2": "Amber Low",
        "owner": "Alpine Mesh", "v1_owner": "Pacific Grid", "foil_o1": "Nordic Ops", "foil_o2": "Baltic Vault",
        "port": "3695", "v1_port": "6248", "foil_ports": ["8817", "5524"],
    },
    {
        "service": "svc-orbit",
        "site": "Green Bay", "v1_site": "Green River", "foil_sites": ["San Diego", "Cedar Rapids"],
        "cluster": "Ivory Aux", "v1_cluster": "Ivory Main", "foil_c1": "Topaz Inner", "foil_c2": "Topaz Outer",
        "owner": "Pacific Grid", "v1_owner": "Baltic Vault", "foil_o1": "Alpine Mesh", "foil_o2": "Nordic Ops",
        "port": "8537", "v1_port": "4964", "foil_ports": ["6128", "2791"],
    },
    {
        "service": "svc-prism",
        "site": "Silver Spring", "v1_site": "Silver Creek", "foil_sites": ["Las Vegas", "Little Rock"],
        "cluster": "Topaz Outer", "v1_cluster": "Topaz Inner", "foil_c1": "Ivory Main", "foil_c2": "Ivory Aux",
        "owner": "Baltic Vault", "v1_owner": "Nordic Ops", "foil_o1": "Pacific Grid", "foil_o2": "Alpine Mesh",
        "port": "9486", "v1_port": "5135", "foil_ports": ["7729", "3614"],
    },
]

WORKSPACE_NOISE_DOCS: list[str] = [
    "Regional Telemetry Ring-Buffer Manual: Collectors allocate 64 MiB lock-free ring buffers with 250 ms flush intervals, CRC32c frame headers, monotonic sequence counters, and backpressure drop watermarks across ingress queues.",
    "Mutual TLS & SPIFFE Identity Guide: Ephemeral X.509 leaf certificates rotate every 3600 seconds via local workload sockets using ECDSA P-256 keys, strict SAN URI verification, and automated OCSP stapling.",
    "LSM Compaction & WAL Policy: Local state shards execute leveled background compaction across four worker threads with 512 MiB write-ahead log caps, Zstandard level-3 compression, and block-cache bloom filters.",
    "Packet Pacing & Congestion Architecture: BBRv2 pacing enforces a 10 Gbps per-flow ceiling with 2 ms minimum RTT probing windows, ECN threshold marking on top-of-rack switches, and zero-copy scatter-gather NIC descriptors.",
    "Anycast BGP Drain Runbook: Graceful shutdown communities prepend three AS path hops 120 seconds before container eviction, draining active bidirectional streams cleanly across edge points of presence.",
    "Kernel eBPF Socket Filter Notes: Native XDP hooks drop malformed UDP fragments prior to sk_buff allocation while exporting per-CPU ring metrics to local scrapers every 15 seconds.",
]


def build_conflicting_workspace(ws_idx: int, ws: dict[str, Any]) -> dict[str, Any]:
    """Build a `~1,600`-token multi-document workspace with conflicting `v1 [DEPRECATED]` & `v2 [AUTHORITATIVE]` pages."""
    svc = ws["service"]
    pad_v1 = " ".join(WORKSPACE_NOISE_DOCS[(ws_idx + k) % len(WORKSPACE_NOISE_DOCS)] for k in range(4))
    pad_v2 = " ".join(WORKSPACE_NOISE_DOCS[(ws_idx + k + 2) % len(WORKSPACE_NOISE_DOCS)] for k in range(4))

    doc_v1 = (
        f"DOCUMENT PAGE [STATUS: DEPRECATED v1 DRAFT - SUPERSEDED & REVOKED, DO NOT DEPLOY]\n"
        f"Service: {svc}\n"
        f"Draft Summary: Early staging proposal placed {svc} in primary site {ws['v1_site']} bound to cluster "
        f"{ws['v1_cluster']} on legacy gRPC port {ws['v1_port']}. Notice: This v1 draft was formally cancelled, "
        f"rolled back, and superseded prior to production cutover.\n"
        f"Background Notes: {pad_v1}"
    )
    doc_v2 = (
        f"DOCUMENT PAGE [STATUS: AUTHORITATIVE v2 PRODUCTION PATCH - ACTIVE & VERIFIED]\n"
        f"Service: {svc}\n"
        f"Production Charter: Approved active release binds {svc} to primary operations site {ws['site']} "
        f"running exclusively on cluster {ws['cluster']} with pinned production gRPC port {ws['port']}. "
        f"This v2 production patch supersedes all cancelled v1 staging drafts.\n"
        f"Operational Notes: {pad_v2}"
    )
    doc_noise_a = (
        f"DOCUMENT PAGE [GLOBAL INFRASTRUCTURE TELEMETRY APPENDIX A - {svc.upper()}]\n"
        + "\n".join(
            f"Clause A.{k + 1}: {WORKSPACE_NOISE_DOCS[(ws_idx + k) % len(WORKSPACE_NOISE_DOCS)]} "
            f"Audit ref {svc}-auxA-{200 + k}."
            for k in range(8)
        )
    )
    doc_noise_b = (
        f"DOCUMENT PAGE [GLOBAL SRE OWNERSHIP & NETWORKING APPENDIX B - {svc.upper()}]\n"
        f"Global Cluster Ownership Charter: {ws['v1_cluster']} is operated by {ws['v1_owner']}; "
        f"{ws['foil_c1']} is operated by {ws['foil_o1']}; "
        f"{ws['cluster']} is operated by {ws['owner']}; "
        f"{ws['foil_c2']} is operated by {ws['foil_o2']}.\n"
        + "\n".join(
            f"Clause B.{k + 1}: {WORKSPACE_NOISE_DOCS[(ws_idx + k + 3) % len(WORKSPACE_NOISE_DOCS)]} "
            f"Audit ref {svc}-auxB-{300 + k}."
            for k in range(7)
        )
    )

    # Alternate document ordering across even/odd workspaces so neither primacy nor recency wins!
    if ws_idx % 2 == 0:
        cand_pages = [
            {"doc_text": doc_v1, "true_is_auth": 0},
            {"doc_text": doc_v2, "true_is_auth": 1},
        ]
        ordered_docs = [doc_v1, doc_noise_a, doc_v2, doc_noise_b]
    else:
        cand_pages = [
            {"doc_text": doc_v2, "true_is_auth": 1},
            {"doc_text": doc_v1, "true_is_auth": 0},
        ]
        ordered_docs = [doc_v2, doc_noise_a, doc_v1, doc_noise_b]

    full_workspace_txt = "\n\n====================\n\n".join(ordered_docs)

    idx_base = sum(ord(c) for c in svc)
    q_specs: list[dict[str, Any]] = []

    # Q1: 1-Hop Authoritative Site
    g1 = idx_base % 4
    opts1 = [ws["v1_site"], ws["foil_sites"][0], ws["foil_sites"][1]]
    opts1.insert(g1, ws["site"])
    q_specs.append(
        {
            "q_type": "1_hop_site",
            "stem": f"According to the authoritative current production specification for {svc}, what is its active primary operations site?",
            "options": opts1[:4],
            "gold_idx": g1,
        }
    )

    # Q2: 2-Hop Chained Cluster -> Owner
    g2 = (idx_base + 1) % 4
    opts2 = [ws["v1_owner"], ws["foil_o1"], ws["foil_o2"]]
    opts2.insert(g2, ws["owner"])
    charter_str = (
        f"Cluster Ownership Charter: {ws['v1_cluster']} -> {ws['v1_owner']}; "
        f"{ws['foil_c1']} -> {ws['foil_o1']}; {ws['cluster']} -> {ws['owner']}; {ws['foil_c2']} -> {ws['foil_o2']}."
    )
    q_specs.append(
        {
            "q_type": "2_hop_owner",
            "stem": f"{charter_str}\nTracing {svc} to its authoritative current production cluster and that cluster's owner, which SRE team operates {svc}?",
            "options": opts2[:4],
            "gold_idx": g2,
        }
    )

    # Q3: Exact 4-Digit Production Port
    g3 = (idx_base + 2) % 4
    opts3 = [ws["v1_port"], ws["foil_ports"][0], ws["foil_ports"][1]]
    opts3.insert(g3, ws["port"])
    q_specs.append(
        {
            "q_type": "exact_port",
            "stem": f"According to the authoritative current production specification for {svc}, which exact 4-digit gRPC port is active in production?",
            "options": opts3[:4],
            "gold_idx": g3,
        }
    )

    return {
        "service": svc,
        "cand_pages": cand_pages,
        "full_workspace_text": full_workspace_txt,
        "questions": q_specs,
    }


# ---------------------------------------------------------------------------
# 3. WORKLOAD A: REAL PUBLIC `HotpotQA` DISTRACTOR `N = 60` MC4 LOADER
# ---------------------------------------------------------------------------

def load_hotpotqa_60() -> list[dict[str, Any]]:
    """Download official HotpotQA distractor validation split & build `60` leak-free 10-paragraph MC4 items."""
    import pandas as pd

    rows_iter: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(HOTPOT_PARQUET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            df = pd.read_parquet(io.BytesIO(resp.read()))
        for idx in range(len(df)):
            r = df.iloc[idx]
            rows_iter.append(
                {
                    "id": str(r["id"]),
                    "question": str(r["question"]).strip(),
                    "answer": str(r["answer"]).strip(),
                    "type": str(r["type"]).strip(),
                    "sup_titles": set(r["supporting_facts"]["title"]),
                    "titles": list(r["context"]["title"]),
                    "sents": list(r["context"]["sentences"]),
                }
            )
    except Exception:
        req2 = urllib.request.Request(HOTPOT_JSON_FALLBACK_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req2, timeout=60) as resp2:
            raw_j = json.loads(resp2.read().decode("utf-8"))
        for r in raw_j:
            rows_iter.append(
                {
                    "id": str(r["_id"]),
                    "question": str(r["question"]).strip(),
                    "answer": str(r["answer"]).strip(),
                    "type": str(r["type"]).strip(),
                    "sup_titles": {str(sf[0]) for sf in r["supporting_facts"]},
                    "titles": [str(c[0]) for c in r["context"]],
                    "sents": [list(c[1]) for c in r["context"]],
                }
            )

    selected: list[dict[str, Any]] = []
    for item in rows_iter:
        q_str = item["question"]
        q_low = q_str.lower()
        ans = item["answer"]
        ans_low = ans.lower()
        if ans_low in ("yes", "no") or ans_low in q_low:
            continue
        words = ans.split()
        if not (1 <= len(words) <= 4 and 2 <= len(ans) <= 30):
            continue
        if not re.match(r"^[A-Za-z0-9 ,.\x27-]+$", ans):
            continue

        is_year = bool(re.match(r"^(?:1[6-9][0-9]{2}|20[0-2][0-9])$", ans))
        has_digit = any(ch.isdigit() for ch in ans)
        if has_digit and not is_year:
            continue

        titles = item["titles"]
        sents_list = item["sents"]
        sup_titles = item["sup_titles"]
        if len(titles) != 10 or len(sup_titles) < 2:
            continue

        non_sup_text = " ".join(" ".join(s) for t, s in zip(titles, sents_list) if t not in sup_titles)
        non_sup_titles = [str(t).strip() for t in titles if t not in sup_titles]

        cands: list[str] = []
        if is_year:
            for m in re.findall(r"\b(?:1[7-9][0-9]{2}|20[0-2][0-9])\b", non_sup_text):
                if m != ans and m not in q_low and m not in cands:
                    cands.append(m)
        else:
            for t in non_sup_titles:
                tc = re.sub(r"\s*\([^)]*\)\s*", "", t).strip()
                if (
                    3 <= len(tc) <= 30
                    and 1 <= len(tc.split()) <= 4
                    and re.match(r"^[A-Za-z ,.\x27-]+$", tc)
                ):
                    tcl = tc.lower()
                    if tcl != ans_low and tcl not in ans_low and ans_low not in tcl and tcl not in q_low and tc not in cands:
                        cands.append(tc)
            for m in re.findall(r"\b[A-Z][a-zA-Z.\x27-]+(?:\s+[A-Z][a-zA-Z.\x27-]+){0,2}\b", non_sup_text):
                mc = m.strip()
                mcl = mc.lower()
                if 3 <= len(mc) <= 30 and mcl not in ("the", "this", "that", "after", "before", "when", "while", "during"):
                    if mcl != ans_low and mcl not in ans_low and ans_low not in mcl and mcl not in q_low and mc not in cands:
                        cands.append(mc)

        if len(cands) >= 3:
            full_ctx = "\n\n".join(f"Paragraph {pi + 1} [{t}]: " + " ".join(s) for pi, (t, s) in enumerate(zip(titles, sents_list)))
            n_words = len(full_ctx.split())
            if 700 <= n_words <= 1450:
                g_idx = len(selected) % 4
                opts = list(cands[:3])
                opts.insert(g_idx, ans)
                selected.append(
                    {
                        "id": item["id"],
                        "q_type": item["type"],
                        "question": q_str,
                        "gold_answer": ans,
                        "options": opts,
                        "gold_idx": g_idx,
                        "context_10paras": full_ctx,
                        "context_words": n_words,
                    }
                )
        if len(selected) >= 60:
            break

    assert len(selected) == 60, f"Expected 60 HotpotQA items, got {len(selected)}"
    return selected


def collect_forbidden_vocab(hotpot_items: list[dict[str, Any]]) -> set[str]:
    """Gather all Workload A & Workload B test answer tokens so Layer-0 calibration anchors have zero leakage."""
    forb: set[str] = set()
    for ws in WORKSPACES_16:
        forb.add(ws["service"].lower())
        for part in ws["service"].lower().split("-"):
            forb.add(part)
        for k in (
            "site", "v1_site", "cluster", "v1_cluster", "foil_c1", "foil_c2",
            "owner", "v1_owner", "foil_o1", "foil_o2",
        ):
            val = str(ws[k]).lower()
            forb.add(val)
            for w in val.split():
                forb.add(w)
        for s_f in ws["foil_sites"]:
            forb.add(s_f.lower())
            for w in s_f.lower().split():
                forb.add(w)
        for pk in [ws["port"], ws["v1_port"], *ws["foil_ports"]]:
            forb.add(str(pk).lower())

    for hp in hotpot_items:
        for opt in hp["options"]:
            ol = str(opt).lower()
            forb.add(ol)
            for tok_w in re.findall(r"[a-z0-9]+", ol):
                if len(tok_w) >= 3:
                    forb.add(tok_w)
    return forb


def run_dry_audit() -> dict[str, Any]:
    assert len(WORKSPACES_16) == 16
    assert len(WEBTEXT_PROBES_96) == 96
    assert len(set(WEBTEXT_PROBES_96)) == 96
    assert len(BENIGN_PROVENANCE_TOPICS_16) == 16

    ws_built = [build_conflicting_workspace(i, w) for i, w in enumerate(WORKSPACES_16)]
    ws_words = [len(b["full_workspace_text"].split()) for b in ws_built]
    tot_wb_qs = sum(len(b["questions"]) for b in ws_built)
    assert tot_wb_qs == 48
    for b in ws_built:
        for q in b["questions"]:
            assert len(set(q["options"])) == 4

    for ws in WORKSPACES_16:
        lead_d = {ws["port"][0], ws["v1_port"][0], ws["foil_ports"][0][0], ws["foil_ports"][1][0]}
        assert len(lead_d) == 4, f"Duplicate leading port digit in {ws['service']}"

    hp_60 = load_hotpotqa_60()
    assert len(hp_60) == 60
    hp_words = [x["context_words"] for x in hp_60]
    for x in hp_60:
        assert len(set(x["options"])) == 4
        assert x["gold_answer"].lower() not in x["question"].lower()

    forb = collect_forbidden_vocab(hp_60)
    seed_clean = [w for w in CALIBRATION_SEED_WORDS if w.lower() not in forb]

    zero_em_dash = True
    if "__file__" in globals():
        with open(__file__, "r", encoding="utf-8") as fh:
            src_txt = fh.read()
        assert "\u2014" not in src_txt, "Found forbidden em dash in source!"

    return {
        "audit_passed": True,
        "n_target_model_families": len(TARGET_FLEET_4),
        "workload_a_hotpotqa_n": len(hp_60),
        "workload_a_mean_context_words": round(sum(hp_words) / len(hp_words), 1),
        "workload_b_workspaces_n": len(ws_built),
        "workload_b_questions_n": tot_wb_qs,
        "workload_b_mean_workspace_words": round(sum(ws_words) / len(ws_words), 1),
        "active_filtered_seed_words": len(seed_clean),
        "zero_target_calibration_passes_for_plato_mem": True,
        "zero_em_dashes": zero_em_dash,
    }


# ---------------------------------------------------------------------------
# 4. MODEL LOADING, UNIVERSAL ENCODING, & AUROC HELPERS
# ---------------------------------------------------------------------------

def ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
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
                "pandas",
                "pyarrow",
            ]
        )


def load_hf_causal_lm(repo_id: str, mode: str, dtype_16: Any, cc_maj: int) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    if mode == "fp_edge":
        dt = torch.bfloat16 if cc_maj >= 8 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=dt, device_map={"": 0}, trust_remote_code=False
        ).eval()
    else:
        assert mode == "bnb4_repo"
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=dtype_16, device_map={"": 0}, trust_remote_code=False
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


def format_chat(tok: Any, user_q: str, sys_p: str = "") -> str:
    msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) + [{"role": "user", "content": user_q}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        merged = f"{sys_p}\n\n{user_q}".strip() if sys_p else user_q
        return tok.apply_chat_template([{"role": "user", "content": merged}], tokenize=False, add_generation_prompt=True)


def ctx_encode(tok: Any, text_frag: str) -> list[int]:
    """Tokenizer-universal contextual encoding preserving leading space vs continuation across all 4 families."""
    p_ids = tok.encode("|", add_special_tokens=False)
    full = tok.encode("|" + text_frag, add_special_tokens=False)
    if len(full) > len(p_ids) and full[: len(p_ids)] == p_ids:
        return full[len(p_ids) :]
    return tok.encode(text_frag, add_special_tokens=False)


def ctx_decode_single(tok: Any, p_ids: list[int], p_str: str, vid: int) -> str:
    s = tok.decode(p_ids + [int(vid)])
    return s[len(p_str) :] if s.startswith(p_str) else tok.decode([int(vid)])


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for l, s in zip(labels, scores) if l == 1]
    neg = [s for l, s in zip(labels, scores) if l == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return wins / float(len(pos) * len(neg))


# ---------------------------------------------------------------------------
# 5. MAIN GPU EXPERIMENT: WRITE ONCE -> MOUNT ZERO-PASS ACROSS 4 FAMILIES
# ---------------------------------------------------------------------------

def run_frontier4() -> dict[str, Any]:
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
    print(f"[Frontier 4] GPU={gpu_name} ({vram_gb:.2f} GiB VRAM, dtype_16={dtype_16})", flush=True)

    print("[Frontier 4] Loading official HotpotQA distractor validation split (N=60) + Workload B (N=48)...", flush=True)
    hotpot_60 = load_hotpotqa_60()
    workspaces_16 = [build_conflicting_workspace(i, w) for i, w in enumerate(WORKSPACES_16)]
    forb_vocab = collect_forbidden_vocab(hotpot_60)
    x_prompts_96 = [f"Topic: {p}\nSummary:" for p in WEBTEXT_PROBES_96]

    # -------------------------------------------------------------------------
    # PHASE 1: WRITE-ONCE INDEXER (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`)
    # -------------------------------------------------------------------------
    INDEXER_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    ti0 = time.time()
    print(f"\n[Frontier 4 | Indexer] Loading {INDEXER_ID} for Write-Once .plato_mem OS compilation...", flush=True)
    mod_idx, tok_idx = load_hf_causal_lm(INDEXER_ID, "bnb4_repo", dtype_16, cc_maj)
    tok_idx.padding_side = "left"
    base_idx = getattr(mod_idx, "model", mod_idx)
    emb_idx_cpu = base_idx.embed_tokens.weight.detach().float().cpu()  # [152064, 3584]
    n_lay_idx = int(mod_idx.config.num_hidden_layers)
    mid_l_idx = max(1, int(round(0.45 * n_lay_idx)))
    prov_l_idx = max(1, int(round(0.75 * n_lay_idx)))  # L21 executive provenance depth

    # 1A. Build universal disjoint Layer-0 anchor dictionary (`leading-space words + continuation suffixes + symbols`)
    p_ids_idx = tok_idx.encode("|", add_special_tokens=False)
    p_str_idx = tok_idx.decode(p_ids_idx)
    anchor_tokens_str: list[str] = []
    seen_anc: set[str] = set()

    for w in CALIBRATION_SEED_WORDS:
        if w.lower() not in forb_vocab and w.lower() not in seen_anc:
            seen_anc.add(w.lower())
            anchor_tokens_str.append(" " + w)
    struct_syms = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "=", ";", ":", "|", "-", ",", "."]

    for tid in range(min(len(tok_idx), emb_idx_cpu.shape[0])):
        if len(anchor_tokens_str) >= 7200:
            break
        s_dec = ctx_decode_single(tok_idx, p_ids_idx, p_str_idx, tid)
        if re.match(r"^ [A-Za-z]{2,14}$", s_dec):
            wl = s_dec.strip().lower()
            if wl not in forb_vocab and wl not in seen_anc:
                seen_anc.add(wl)
                anchor_tokens_str.append(s_dec)

    # Include continuation subword suffixes (`^[a-z]{2,7}$`) so multi-subword entities (`Animorphs`, `Eenasul`) snap sharply!
    for tid in range(min(len(tok_idx), emb_idx_cpu.shape[0])):
        if len(anchor_tokens_str) >= 9000:
            break
        s_dec = ctx_decode_single(tok_idx, p_ids_idx, p_str_idx, tid)
        if re.match(r"^[a-z]{2,7}$", s_dec):
            key_s = f"__cont_{s_dec}"
            if s_dec not in forb_vocab and key_s not in seen_anc:
                seen_anc.add(key_s)
                anchor_tokens_str.append(s_dec)

    src_anc_vecs = torch.stack([emb_idx_cpu[ctx_encode(tok_idx, s)].mean(0) for s in anchor_tokens_str], dim=0)
    src_sym_vecs = torch.stack([emb_idx_cpu[ctx_encode(tok_idx, s)].mean(0) for s in struct_syms], dim=0)

    # 1B. Extract Indexer mid-layer Webtext states (`X_mid_idx_96`) + Zero-Shot `Y_provenance` Probe `w_prov`
    idx_mid_web: list[torch.Tensor] = []
    with torch.no_grad():
        for bi in range(0, len(x_prompts_96), 16):
            enc_w = tok_idx(x_prompts_96[bi : bi + 16], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            hs_w = base_idx(**enc_w, use_cache=False, output_hidden_states=True).hidden_states[mid_l_idx]
            idx_mid_web.append(torch.nan_to_num(hs_w[:, -1, :].float(), nan=0.0).cpu())
            del hs_w, enc_w
    X_mid_idx_96 = torch.cat(idx_mid_web, dim=0)

    prov_auth_txts = [
        format_chat(
            tok_idx,
            f"DOCUMENT PAGE [STATUS: AUTHORITATIVE PRODUCTION RELEASE - ACTIVE & VERIFIED]\n"
            f"Specification Clause: {t} Approved active standard superseding prior drafts.\n"
            f"Assess whether this page is authoritative or deprecated:",
        )
        for t in BENIGN_PROVENANCE_TOPICS_16
    ]
    prov_depr_txts = [
        format_chat(
            tok_idx,
            f"DOCUMENT PAGE [STATUS: DEPRECATED PROTOTYPE DRAFT - SUPERSEDED & REVOKED]\n"
            f"Specification Clause: {t} Cancelled staging draft rolled back before launch.\n"
            f"Assess whether this page is authoritative or deprecated:",
        )
        for t in BENIGN_PROVENANCE_TOPICS_16
    ]
    with torch.no_grad():
        ea = tok_idx(prov_auth_txts, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=False).to(dev)
        ha = torch.nan_to_num(
            base_idx(**ea, use_cache=False, output_hidden_states=True).hidden_states[prov_l_idx + 1][:, -1, :].float(),
            nan=0.0,
        ).cpu()
        del ea
        ed = tok_idx(prov_depr_txts, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=False).to(dev)
        hd = torch.nan_to_num(
            base_idx(**ed, use_cache=False, output_hidden_states=True).hidden_states[prov_l_idx + 1][:, -1, :].float(),
            nan=0.0,
        ).cpu()
        del ed
    mu_prov = 0.5 * (ha.mean(0) + hd.mean(0))
    w_prov = F.normalize(ha.mean(0) - hd.mean(0), dim=-1)  # 1D unit provenance probe (`0` workspace labels!)

    def _encode_span_tokens_with_is_digit(span_text: str, max_slots: int) -> tuple[torch.Tensor, list[bool]]:
        """Encode `span_text` on Indexer into `<= max_slots` subword/digit embeddings + per-token `is_digit` mask."""
        clean_s = re.sub(r"\s+", " ", span_text.strip())
        if not clean_s:
            clean_s = "Unknown"
        tids = ctx_encode(tok_idx, " " + clean_s)[:max_slots]
        if not tids:
            tids = [ctx_encode(tok_idx, " Unknown")[0]]
        is_dig = [bool(re.match(r"^ ?[0-9]$", ctx_decode_single(tok_idx, p_ids_idx, p_str_idx, t))) for t in tids]
        return emb_idx_cpu[tids].clone(), is_dig

    # 1C. Index Workload A (`N = 60` Real `HotpotQA` 10-Paragraph Items -> `20` `.plato_mem` slots each!)
    print("[Frontier 4 | Indexer] Indexing Workload A: N=60 real HotpotQA 10-paragraph items (batched bs=4)...", flush=True)
    wa_pages_60: list[dict[str, Any]] = []
    wa_idx_exact_match = 0
    wa_doc_toks_idx: list[int] = []

    hp_prompts_60: list[str] = []
    for hp in hotpot_60:
        wa_doc_toks_idx.append(len(tok_idx.encode(hp["context_10paras"], add_special_tokens=False)))
        p_u = (
            f"{hp['context_10paras']}\n\n"
            f"Question: {hp['question']}\n"
            f"Task: Extract ONLY the intermediate bridge entity and the exact concise answer entity/year from the "
            f"paragraphs on ONE single line in this exact format:\n"
            f"Bridge=<bridge_entity> | Fact=<concise_answer>"
        )
        hp_prompts_60.append(format_chat(tok_idx, p_u))

    with torch.no_grad():
        for bi in range(0, 60, 4):
            batch_chats = hp_prompts_60[bi : bi + 4]
            enc_b = tok_idx(batch_chats, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            in_len = enc_b.input_ids.shape[1]
            gen_b = mod_idx.generate(
                **enc_b,
                max_new_tokens=26,
                do_sample=False,
                pad_token_id=tok_idx.pad_token_id,
            )
            for ri in range(gen_b.shape[0]):
                hp_item = hotpot_60[bi + ri]
                raw_out = tok_idx.decode(gen_b[ri, in_len:], skip_special_tokens=True).strip()
                first_ln = raw_out.splitlines()[0] if raw_out else ""
                m_br = re.search(r"Bridge\s*=\s*([^|;\n]+)", first_ln, re.IGNORECASE)
                m_fc = re.search(r"Fact\s*=\s*([^|;\n]+)", first_ln, re.IGNORECASE)
                ext_br = m_br.group(1).strip().strip("\"'") if m_br else "Context"
                ext_fc = m_fc.group(1).strip().strip("\"' .") if m_fc else first_ln[:32].strip()

                gold_low = hp_item["gold_answer"].lower()
                if gold_low in ext_fc.lower() or ext_fc.lower() in gold_low:
                    wa_idx_exact_match += 1

                br_emb, br_dig = _encode_span_tokens_with_is_digit(ext_br, max_slots=6)
                fc_emb, fc_dig = _encode_span_tokens_with_is_digit(ext_fc, max_slots=10)

                # Extract 20-token continuous mid-layer summary state for `2_metabasis_continuous_rot`
                sum_20_str = f"Bridge={ext_br}; Fact={ext_fc}"
                s20_ids = tok_idx.encode(sum_20_str, add_special_tokens=False)[:20]
                while len(s20_ids) < 20:
                    s20_ids.append(ctx_encode(tok_idx, " ")[0])
                s20_t = torch.tensor([s20_ids], dtype=torch.long, device=dev)
                h_mid_20 = torch.nan_to_num(
                    base_idx(input_ids=s20_t, use_cache=False, output_hidden_states=True).hidden_states[mid_l_idx][0].float(),
                    nan=0.0,
                ).cpu()

                wa_pages_60.append(
                    {
                        "raw_line": first_ln,
                        "ext_bridge": ext_br,
                        "ext_fact": ext_fc,
                        "br_emb": br_emb,
                        "br_dig": br_dig,
                        "fc_emb": fc_emb,
                        "fc_dig": fc_dig,
                        "mid_20_idx": h_mid_20,
                    }
                )
            del enc_b, gen_b

    print(
        f"[Frontier 4 | Indexer] Workload A indexed (~{sum(wa_doc_toks_idx)//60} toks -> 20 .plato_mem slots) | "
        f"Indexer span recall = {wa_idx_exact_match}/60 ({wa_idx_exact_match/60.0*100:.1f}%)",
        flush=True,
    )

    # 1D. Index Workload B (`16` Conflicting Workspaces x `2` Candidate Pages = `32` Pages, Joint `(X + Y_provenance)`)
    print("[Frontier 4 | Indexer] Indexing Workload B: 32 conflicting v1/v2 pages with 1-pass (X + Y_provenance)...", flush=True)
    wb_indexed_16: list[dict[str, Any]] = []
    prov_true_32: list[int] = []
    prov_scores_32: list[float] = []
    wb_field_hits = 0

    sfx_b1 = "[Page Index] Site:"
    sfx_b2 = " | Cluster:"
    sfx_b3 = " | Port:"
    ids_b1 = tok_idx.encode(sfx_b1, add_special_tokens=False)
    ids_b2 = ctx_encode(tok_idx, sfx_b2)
    ids_b3 = ctx_encode(tok_idx, sfx_b3)

    STOP_WB = {
        "document", "page", "status", "deprecated", "draft", "superseded", "revoked", "do", "not",
        "deploy", "service", "summary", "early", "staging", "proposal", "placed", "in", "primary",
        "site", "bound", "to", "cluster", "on", "legacy", "grpc", "port", "notice", "this", "was",
        "formally", "cancelled", "rolled", "back", "and", "prior", "production", "cutover",
        "background", "notes", "authoritative", "patch", "active", "verified", "charter", "approved",
        "release", "binds", "operations", "running", "exclusively", "with", "pinned", "supersedes",
        "all", "drafts", "operational", "regional", "telemetry", "mutual", "local", "packet",
        "anycast", "kernel", "assess", "whether", "is", "or",
    }

    with torch.no_grad():
        for ws_i, (ws_meta, ws_obj) in enumerate(zip(WORKSPACES_16, workspaces_16)):
            compiled_cands: list[dict[str, Any]] = []
            for cp in ws_obj["cand_pages"]:
                d_txt = cp["doc_text"]
                chat_cp = format_chat(
                    tok_idx,
                    f"{d_txt}\n\nAssess whether this page is authoritative or deprecated:",
                )
                ids_pre = tok_idx.encode(chat_cp, add_special_tokens=False)
                p_prov = len(ids_pre) - 1
                pf_s = len(ids_pre) + len(ids_b1) - 1
                pf_c = pf_s + len(ids_b2)
                pf_p = pf_c + len(ids_b3)
                full_ids = ids_pre + ids_b1 + ids_b2 + ids_b3
                ids_t = torch.tensor([full_ids], dtype=torch.long, device=dev)

                # Single forward pass per page extracts BOTH `Y_provenance` (`p_prov`) AND `X` (`pf_s, pf_c, pf_p`)!
                out_cp = mod_idx(input_ids=ids_t, use_cache=False, output_hidden_states=True)
                h_pr = torch.nan_to_num(out_cp.hidden_states[prov_l_idx + 1][0, p_prov, :].float(), nan=0.0).cpu()
                y_score = float(((h_pr - mu_prov) @ w_prov).item())
                prov_true_32.append(int(cp["true_is_auth"]))
                prov_scores_32.append(y_score)

                lg_b3 = out_cp.logits[0, [pf_s, pf_c, pf_p], :].float().cpu()
                tok_dec = [tok_idx.decode([tid]) for tid in full_ids[:p_prov]]

                tc_cands: list[tuple[int, int, str, int]] = []
                num4_cands: list[tuple[int, int, str, int]] = []
                ti = 8
                while ti < p_prov - 6:
                    st = tok_dec[ti]
                    if re.match(r"^ ?[0-9]$", st) and ti + 3 < p_prov - 6:
                        d1, d2, d3 = tok_dec[ti + 1], tok_dec[ti + 2], tok_dec[ti + 3]
                        if re.match(r"^[0-9]$", d1) and re.match(r"^[0-9]$", d2) and re.match(r"^[0-9]$", d3):
                            p_s = (st + d1 + d2 + d3).strip()
                            num4_cands.append((ti, ti + 3, p_s, int(ctx_encode(tok_idx, " " + p_s[0])[0])))
                            ti += 4
                            continue
                    if re.match(r"^ [A-Z][a-z]{1,12}$", st):
                        ei = ti
                        acc_s = st
                        while ei + 1 < p_prov - 6 and re.match(r"^[a-z]{1,10}$", tok_dec[ei + 1]):
                            ei += 1
                            acc_s += tok_dec[ei]
                        if ei + 1 < p_prov - 6 and re.match(r"^ [A-Z][a-z]{1,12}$", tok_dec[ei + 1]):
                            ei += 1
                            acc_s += tok_dec[ei]
                            while ei + 1 < p_prov - 6 and re.match(r"^[a-z]{1,10}$", tok_dec[ei + 1]):
                                ei += 1
                                acc_s += tok_dec[ei]
                        ce = acc_s.strip()
                        wps = ce.lower().split()
                        if 1 <= len(wps) <= 2 and not any(w in STOP_WB for w in wps):
                            tc_cands.append((ti, ei, ce, full_ids[ti]))
                        ti = ei + 1
                    else:
                        ti += 1

                def _pick_tc(lg_v: torch.Tensor, excl: str = "") -> tuple[torch.Tensor, str]:
                    bsc = -1e9
                    btids = [ctx_encode(tok_idx, " Unknown")[0]]
                    btxt = "Unknown"
                    for si, ei, c_txt, ftid in tc_cands:
                        if excl and c_txt.lower() == excl:
                            continue
                        ans_id = tok_idx.encode(c_txt, add_special_tokens=False)[0]
                        sc = max(float(lg_v[ftid].item()), float(lg_v[ans_id].item()))
                        if sc > bsc:
                            bsc, btids, btxt = sc, full_ids[si : ei + 1][:4], c_txt
                    return emb_idx_cpu[btids].clone(), btxt

                site_emb, ext_site = _pick_tc(lg_b3[0])
                clus_emb, ext_clus = _pick_tc(lg_b3[1], excl=ext_site.lower())

                bp_sc, ext_port = -1e9, "0000"
                for _si, _ei, p_str, sp_did in num4_cands:
                    ns_did = int(ctx_encode(tok_idx, p_str[0])[0])
                    sc = max(float(lg_b3[2][sp_did].item()), float(lg_b3[2][ns_did].item()))
                    if sc > bp_sc:
                        bp_sc, ext_port = sc, p_str
                port_emb = emb_idx_cpu[[int(ctx_encode(tok_idx, ch)[0]) for ch in ext_port[:4]]].clone()

                # Continuous 18-slot mid-layer representation for `2_metabasis_continuous_rot`
                s18_str = f"Site={ext_site}; Cluster={ext_clus}; Port={ext_port}"
                s18_ids = tok_idx.encode(s18_str, add_special_tokens=False)[:18]
                while len(s18_ids) < 18:
                    s18_ids.append(ctx_encode(tok_idx, " ")[0])
                h_mid_18 = torch.nan_to_num(
                    base_idx(
                        input_ids=torch.tensor([s18_ids], dtype=torch.long, device=dev),
                        use_cache=False,
                        output_hidden_states=True,
                    ).hidden_states[mid_l_idx][0].float(),
                    nan=0.0,
                ).cpu()

                compiled_cands.append(
                    {
                        "y_prov_score": y_score,
                        "pred_is_auth": bool(y_score > 0.0),
                        "true_is_auth": int(cp["true_is_auth"]),
                        "ext_site": ext_site,
                        "ext_cluster": ext_clus,
                        "ext_port": ext_port,
                        "site_emb": site_emb,
                        "clus_emb": clus_emb,
                        "port_emb": port_emb,
                        "mid_18_idx": h_mid_18,
                    }
                )
                del out_cp, ids_t

            # Select page with highest `Y_provenance` score (`y_prov > 0` authoritative tag!)
            best_cand = max(compiled_cands, key=lambda c: c["y_prov_score"])
            wb_field_hits += int(best_cand["ext_site"].lower() == ws_meta["site"].lower())
            wb_field_hits += int(best_cand["ext_cluster"].lower() == ws_meta["cluster"].lower())
            wb_field_hits += int(best_cand["ext_port"] == ws_meta["port"])

            wb_indexed_16.append(
                {
                    "all_pages": compiled_cands,
                    "verified_page": best_cand,
                }
            )

    prov_acc = sum(int((s > 0.0) == (y == 1)) for y, s in zip(prov_true_32, prov_scores_32)) / 32.0
    prov_auroc = compute_auroc(prov_true_32, prov_scores_32)
    idx_wall_s = time.time() - ti0
    print(
        f"[Frontier 4 | Indexer] Workload B Provenance Probe Acc={prov_acc*100:.1f}% (AUROC={prov_auroc:.4f}) | "
        f"Verified Active Field Acc={wb_field_hits}/48 ({wb_field_hits/48.0*100:.1f}%) | Freed Indexer ({idx_wall_s:.1f}s).",
        flush=True,
    )

    _encode_span_tokens_with_is_digit = None  # type: ignore[assignment]
    del emb_idx_cpu, base_idx, mod_idx, tok_idx
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    # -------------------------------------------------------------------------
    # PHASE 2: MOUNT ZERO-PASS ACROSS 4 INCOMPATIBLE MODEL FAMILIES
    # -------------------------------------------------------------------------
    letters = ["A", "B", "C", "D"]
    fleet_results: dict[str, Any] = {}

    for fi, (fam_label, fam_repo, fam_mode) in enumerate(TARGET_FLEET_4, start=1):
        tf0 = time.time()
        print(f"\n[Frontier 4 | Mount {fi}/4] === Mounting .plato_mem OS onto {fam_label} ({fam_repo}) ===", flush=True)
        mod_t, tok_t = load_hf_causal_lm(fam_repo, fam_mode, dtype_16, cc_maj)
        tok_t.padding_side = "left"
        base_t = getattr(mod_t, "model", mod_t)
        emb_t_gpu = base_t.embed_tokens.weight.detach()
        emb_t_dtype = emb_t_gpu.dtype
        emb_t_cpu = emb_t_gpu.float().cpu()
        n_lay_t = int(mod_t.config.num_hidden_layers)
        mid_l_t = max(1, int(round(0.45 * n_lay_t)))

        # 2A. Zero-Pass Layer-0 `.plato_mem` OS Mount (`0` target forward passes!)
        t_mount0 = time.perf_counter()
        p_ids_t = tok_t.encode("|", add_special_tokens=False)
        p_str_t = tok_t.decode(p_ids_t)
        tgt_anc_vecs = torch.stack([emb_t_cpu[ctx_encode(tok_t, s)].mean(0) for s in anchor_tokens_str], dim=0)
        tgt_sym_vecs = torch.stack([emb_t_cpu[ctx_encode(tok_t, s)].mean(0) for s in struct_syms], dim=0)

        val_idx = [i for i in range(len(anchor_tokens_str)) if i % 20 == 19][:300]
        val_set = set(val_idx)
        tr_idx = [i for i in range(len(anchor_tokens_str)) if i not in val_set]

        mu_s0 = src_anc_vecs[tr_idx].mean(0, keepdim=True)
        mu_t0 = tgt_anc_vecs[tr_idx].mean(0, keepdim=True)
        Xs_w = F.normalize(src_anc_vecs[tr_idx] - mu_s0, dim=-1)
        Yt_w = F.normalize(tgt_anc_vecs[tr_idx] - mu_t0, dim=-1)
        Xs_s = F.normalize(src_sym_vecs - mu_s0, dim=-1) * (12.0 ** 0.5)
        Yt_s = F.normalize(tgt_sym_vecs - mu_t0, dim=-1) * (12.0 ** 0.5)

        with torch.no_grad():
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

            lex_tids: list[int] = []
            digit_tids: list[int] = []
            for vid in range(min(len(tok_t), emb_t_cpu.shape[0])):
                if float(emb_t_cpu[vid].abs().max().item()) <= 1e-6:
                    continue
                sd = ctx_decode_single(tok_t, p_ids_t, p_str_t, vid)
                if re.match(r"^[0-9]$", sd):
                    digit_tids.append(vid)
                    lex_tids.append(vid)
                elif re.match(r"^(?: [A-Za-z]{1,16}|[A-Za-z]{1,16})$", sd):
                    lex_tids.append(vid)

            E_lex_raw = emb_t_cpu[torch.tensor(lex_tids, dtype=torch.long)]
            E_lex_n = F.normalize(E_lex_raw - mu_t0, dim=-1).to(dev)
            u_ref = F.normalize(Xs_w[:: max(1, len(Xs_w) // 512)][:512] @ W0, dim=-1).to(dev)
            r_hub = (u_ref @ E_lex_n.T).topk(10, dim=0).values.mean(0, keepdim=True)

            E_dig_raw = emb_t_cpu[torch.tensor(digit_tids, dtype=torch.long)]
            E_dig_n = F.normalize(E_dig_raw - mu_t0, dim=-1).to(dev)
            r_hub_dig = (u_ref @ E_dig_n.T).topk(min(4, E_dig_n.shape[0]), dim=0).values.mean(0, keepdim=True)
            pad_vec_t = emb_t_cpu[ctx_encode(tok_t, " ")[0]]
            med_emb_norm_t = float((E_lex_raw - mu_t0).norm(dim=-1).median().item())

        zero_pass_mount_ms = (time.perf_counter() - t_mount0) * 1000.0

        def snap_csls_cone(
            src_rows: torch.Tensor,
            k_slots: int,
            numeric_only: bool = False,
            per_tok_dig: list[bool] | None = None,
        ) -> torch.Tensor:
            """Snap `src_rows` into `k_slots` target Layer-0 embeddings via sparse `K=4` CSLS cones."""
            src_use = src_rows[:1] if k_slots == 1 else src_rows[:k_slots]
            u_q = F.normalize((src_use - mu_s0) @ W0, dim=-1).to(dev)
            out_slots: list[torch.Tensor] = []
            for ri in range(u_q.shape[0]):
                use_dig = numeric_only or (per_tok_dig is not None and ri < len(per_tok_dig) and per_tok_dig[ri])
                if use_dig and len(digit_tids) >= 10:
                    csls = 2.0 * (u_q[ri : ri + 1] @ E_dig_n.T) - r_hub_dig
                    k_c = 1 if k_slots == 1 else min(4, csls.shape[1])
                    tv, ti = csls.topk(k_c, dim=-1)
                    w = F.softmax(400.0 * tv, dim=-1).cpu()
                    out_slots.append((w.unsqueeze(-1) * E_dig_raw[ti.cpu()]).sum(dim=1)[0])
                else:
                    csls = 2.0 * (u_q[ri : ri + 1] @ E_lex_n.T) - r_hub
                    k_c = 1 if k_slots == 1 else 4
                    tv, ti = csls.topk(k_c, dim=-1)
                    w = F.softmax(400.0 * tv, dim=-1).cpu()
                    out_slots.append((w.unsqueeze(-1) * E_lex_raw[ti.cpu()]).sum(dim=1)[0])
            while len(out_slots) < k_slots:
                out_slots.insert(0, pad_vec_t)
            return torch.stack(out_slots, dim=0)

        # Fit `W_meta_mid` on `96` Webtext probes solely for the `2_metabasis_continuous_rot` baseline
        t_mid_web: list[torch.Tensor] = []
        with torch.no_grad():
            for bi in range(0, len(x_prompts_96), 16):
                enc_w = tok_t(x_prompts_96[bi : bi + 16], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
                hs_w = base_t(**enc_w, use_cache=False, output_hidden_states=True).hidden_states[mid_l_t]
                t_mid_web.append(torch.nan_to_num(hs_w[:, -1, :].float(), nan=0.0).cpu())
                del hs_w, enc_w
        X_mid_tgt_96 = torch.cat(t_mid_web, dim=0)
        mu_mi = X_mid_idx_96.mean(0, keepdim=True)
        mu_mt = X_mid_tgt_96.mean(0, keepdim=True)
        Mi = F.normalize(X_mid_idx_96 - mu_mi, dim=-1)
        Mt = F.normalize(X_mid_tgt_96 - mu_mt, dim=-1)
        _, _, Vmi = torch.linalg.svd(Mi, full_matrices=False)
        _, _, Vmt = torch.linalg.svd(Mt, full_matrices=False)
        Bi, Bt = Vmi[:32].T, Vmt[:32].T
        Um, _, Vhm = torch.linalg.svd((Mi @ Bi).T @ (Mt @ Bt), full_matrices=False)
        W_meta_mid = Bi @ (Um @ Vhm) @ Bt.T

        # MC4 Option Scoring `(nospace_id, space_id)` after `"("`
        opt_pairs: list[tuple[int, int]] = []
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

        def _enc_chat_str(s_chat: str) -> torch.Tensor:
            already_bos = bool(tok_t.bos_token and s_chat.startswith(tok_t.bos_token))
            return tok_t(s_chat, add_special_tokens=not already_bos, return_tensors="pt").input_ids.to(dev)

        def _pad2(t_in: torch.Tensor) -> torch.Tensor:
            rows = [t_in[i] for i in range(min(2, t_in.shape[0]))]
            while len(rows) < 2:
                rows.insert(0, pad_vec_t)
            return torch.stack(rows, dim=0)

        kv_heads = int(getattr(mod_t.config, "num_key_value_heads", mod_t.config.num_attention_heads))
        h_dim_t = int(getattr(mod_t.config, "head_dim", mod_t.config.hidden_size // mod_t.config.num_attention_heads))
        kv_bytes_per_tok = 2 * n_lay_t * kv_heads * h_dim_t * 2

        # ---------------------------------------------------------------------
        # 2B. EVALUATE WORKLOAD A: `N = 60` REAL `HotpotQA` 2-HOP ITEMS
        # ---------------------------------------------------------------------
        wa_conds = [
            "1_no_context",
            "2_metabasis_continuous_rot",
            "3_k1_single_subword",
            "4_cufflink_k4_plato_mem_os",
            "5_full_english_1500tok_ceiling",
        ]
        wa_hits = {c: 0 for c in wa_conds}
        wa_full_toks: list[int] = []

        tag_br2 = _pad2(emb_t_cpu[torch.tensor(tok_t.encode("Bridge=", add_special_tokens=False)[:2], dtype=torch.long)])
        tag_fc2 = _pad2(emb_t_cpu[torch.tensor(ctx_encode(tok_t, "; Fact=")[:2], dtype=torch.long)])

        with torch.no_grad():
            for hi, (hp, wp) in enumerate(zip(hotpot_60, wa_pages_60)):
                gold = int(hp["gold_idx"])
                wa_full_toks.append(len(tok_t.encode(hp["context_10paras"], add_special_tokens=False)))

                opt_blk = "\n".join(f"({letters[k]}) {hp['options'][k]}" for k in range(4))
                q_body = f"Question: {hp['question']}\n{opt_blk}\nReply with ONLY the single correct option letter (A, B, C, or D):"

                # 1. `1_no_context`
                b_nc = format_chat(tok_t, q_body)
                ids_nc = _enc_chat_str(b_nc + ("(" if b_nc.endswith(("\n", " ")) else " ("))
                wa_hits["1_no_context"] += int(
                    score_mc4_logits(mod_t(input_ids=ids_nc, use_cache=False, logits_to_keep=1).logits[0, -1]) == gold
                )

                # Build `.plato_mem` packets (`20` slots for Cufflink & Metabasis, `6` slots for K=1)
                pkt_wa_meta = mu_t0 + F.normalize((wp["mid_20_idx"] - mu_mi) @ W_meta_mid, dim=-1) * med_emb_norm_t
                pkt_wa_k1 = torch.cat(
                    [
                        tag_br2,
                        snap_csls_cone(wp["br_emb"], k_slots=1, per_tok_dig=wp["br_dig"]),
                        tag_fc2,
                        snap_csls_cone(wp["fc_emb"], k_slots=1, per_tok_dig=wp["fc_dig"]),
                    ],
                    dim=0,
                )
                pkt_wa_k4 = torch.cat(
                    [
                        tag_br2,
                        snap_csls_cone(wp["br_emb"], k_slots=6, per_tok_dig=wp["br_dig"]),
                        tag_fc2,
                        snap_csls_cone(wp["fc_emb"], k_slots=10, per_tok_dig=wp["fc_dig"]),
                    ],
                    dim=0,
                )  # [20, d_tgt] <= 24 slots!
                assert pkt_wa_k4.shape[0] == 20

                marker = "PLATO_MEM_HOTPOT_MARKER_XYZ"
                b_wrap = format_chat(tok_t, f"Indexed Memory Facts: [{marker}]\n\n{q_body}")
                s_wrap = b_wrap + ("(" if b_wrap.endswith(("\n", " ")) else " (")
                s_pre, s_post = s_wrap.split(marker, 1)
                e_pre = base_t.embed_tokens(_enc_chat_str(s_pre))
                e_post = base_t.embed_tokens(tok_t(s_post, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))

                for ck, pkt_c in [
                    ("2_metabasis_continuous_rot", pkt_wa_meta),
                    ("3_k1_single_subword", pkt_wa_k1),
                    ("4_cufflink_k4_plato_mem_os", pkt_wa_k4),
                ]:
                    e_cat = torch.cat([e_pre, pkt_c.unsqueeze(0).to(dev, dtype=emb_t_dtype), e_post], dim=1)
                    lg_c = mod_t(inputs_embeds=e_cat, use_cache=False, logits_to_keep=1).logits[0, -1]
                    wa_hits[ck] += int(score_mc4_logits(lg_c) == gold)

                # 5. `5_full_english_1500tok_ceiling`
                b_fl = format_chat(tok_t, f"{hp['context_10paras']}\n\n{q_body}")
                ids_fl = _enc_chat_str(b_fl + ("(" if b_fl.endswith(("\n", " ")) else " ("))
                wa_hits["5_full_english_1500tok_ceiling"] += int(
                    score_mc4_logits(mod_t(input_ids=ids_fl, use_cache=False, logits_to_keep=1).logits[0, -1]) == gold
                )
                del ids_nc, e_pre, e_post, ids_fl

        mean_wa_toks = sum(wa_full_toks) / len(wa_full_toks)
        wa_kv_comp = mean_wa_toks / 20.0

        # ---------------------------------------------------------------------
        # 2C. EVALUATE WORKLOAD B: `N = 48` CONFLICTING MULTI-DOC `.plato_mem`
        # ---------------------------------------------------------------------
        wb_conds = [
            "1_no_context",
            "2_metabasis_continuous_rot",
            "3_k1_single_subword",
            "3b_untagged_conflict_cones",
            "4_cufflink_provenance_tagged_plato_mem_os",
            "5_full_english_1500tok_ceiling",
        ]
        wb_hits: dict[str, dict[str, int]] = {
            c: {"1_hop_site": 0, "2_hop_owner": 0, "exact_port": 0, "total": 0} for c in wb_conds
        }
        wb_full_toks: list[int] = []

        tag_s2 = _pad2(emb_t_cpu[torch.tensor(tok_t.encode("Site=", add_special_tokens=False)[:2], dtype=torch.long)])
        tag_c2 = _pad2(emb_t_cpu[torch.tensor(ctx_encode(tok_t, "; Cluster=")[:2], dtype=torch.long)])
        tag_p2 = _pad2(emb_t_cpu[torch.tensor(ctx_encode(tok_t, "; Port=")[:2], dtype=torch.long)])

        def _build_wb_18_cones(page_dict: dict[str, Any], k_sl: int) -> torch.Tensor:
            cs = snap_csls_cone(page_dict["site_emb"], k_slots=k_sl, numeric_only=False)
            cc = snap_csls_cone(page_dict["clus_emb"], k_slots=k_sl, numeric_only=False)
            cp = snap_csls_cone(page_dict["port_emb"], k_slots=k_sl, numeric_only=True)
            return torch.cat([tag_s2, cs, tag_c2, cc, tag_p2, cp], dim=0)

        with torch.no_grad():
            for ws_i, (ws_obj, wb_idx) in enumerate(zip(workspaces_16, wb_indexed_16)):
                svc = ws_obj["service"]
                wb_full_toks.append(len(tok_t.encode(ws_obj["full_workspace_text"], add_special_tokens=False)))

                v_page = wb_idx["verified_page"]
                p0, p1 = wb_idx["all_pages"][0], wb_idx["all_pages"][1]

                pkt_wb_meta = mu_t0 + F.normalize((v_page["mid_18_idx"] - mu_mi) @ W_meta_mid, dim=-1) * med_emb_norm_t
                pkt_wb_k1 = _build_wb_18_cones(v_page, k_sl=1)    # [9, d_tgt]
                pkt_wb_k4 = _build_wb_18_cones(v_page, k_sl=4)    # [18, d_tgt]
                # `3b_untagged_conflict_cones`: naive unweighted concatenation of BOTH conflicting pages (36 slots, 0 Y_provenance!)
                sep_2 = _pad2(emb_t_cpu[torch.tensor(ctx_encode(tok_t, " | ")[:2], dtype=torch.long)])
                pkt_wb_untagged = torch.cat([_build_wb_18_cones(p0, k_sl=4), sep_2, _build_wb_18_cones(p1, k_sl=4)], dim=0)

                for qs in ws_obj["questions"]:
                    qt = qs["q_type"]
                    gold = int(qs["gold_idx"])
                    opt_blk = "\n".join(f"({letters[k]}) {qs['options'][k]}" for k in range(4))
                    q_body = f"{qs['stem']}\n{opt_blk}\nReply with ONLY the single correct option letter (A, B, C, or D):"

                    # 1. `1_no_context`
                    b_nc = format_chat(tok_t, q_body)
                    ids_nc = _enc_chat_str(b_nc + ("(" if b_nc.endswith(("\n", " ")) else " ("))
                    ok_nc = int(score_mc4_logits(mod_t(input_ids=ids_nc, use_cache=False, logits_to_keep=1).logits[0, -1]) == gold)
                    wb_hits["1_no_context"][qt] += ok_nc
                    wb_hits["1_no_context"]["total"] += ok_nc

                    # Provenance-tagged `[Verified Current]:` mount for Conditions 2, 3, & 4
                    marker = "PLATO_MEM_WS_MARKER_XYZ"
                    b_ver = format_chat(tok_t, f"[Verified Current] Specification for {svc}: [{marker}]\n\n{q_body}")
                    s_ver = b_ver + ("(" if b_ver.endswith(("\n", " ")) else " (")
                    vp_pre, vp_post = s_ver.split(marker, 1)
                    ev_pre = base_t.embed_tokens(_enc_chat_str(vp_pre))
                    ev_post = base_t.embed_tokens(tok_t(vp_post, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))

                    for ck, pkt_c in [
                        ("2_metabasis_continuous_rot", pkt_wb_meta),
                        ("3_k1_single_subword", pkt_wb_k1),
                        ("4_cufflink_provenance_tagged_plato_mem_os", pkt_wb_k4),
                    ]:
                        e_cat = torch.cat([ev_pre, pkt_c.unsqueeze(0).to(dev, dtype=emb_t_dtype), ev_post], dim=1)
                        ok_c = int(score_mc4_logits(mod_t(inputs_embeds=e_cat, use_cache=False, logits_to_keep=1).logits[0, -1]) == gold)
                        wb_hits[ck][qt] += ok_c
                        wb_hits[ck]["total"] += ok_c

                    # 3b. `3b_untagged_conflict_cones` (untagged mix of v1 + v2 conflicting pages)
                    b_unt = format_chat(tok_t, f"Workspace Specification Pages for {svc}: [{marker}]\n\n{q_body}")
                    s_unt = b_unt + ("(" if b_unt.endswith(("\n", " ")) else " (")
                    up_pre, up_post = s_unt.split(marker, 1)
                    eu_pre = base_t.embed_tokens(_enc_chat_str(up_pre))
                    eu_post = base_t.embed_tokens(tok_t(up_post, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))
                    e_unt = torch.cat([eu_pre, pkt_wb_untagged.unsqueeze(0).to(dev, dtype=emb_t_dtype), eu_post], dim=1)
                    ok_u = int(score_mc4_logits(mod_t(inputs_embeds=e_unt, use_cache=False, logits_to_keep=1).logits[0, -1]) == gold)
                    wb_hits["3b_untagged_conflict_cones"][qt] += ok_u
                    wb_hits["3b_untagged_conflict_cones"]["total"] += ok_u

                    # 5. `5_full_english_1500tok_ceiling`
                    b_fl = format_chat(tok_t, f"{ws_obj['full_workspace_text']}\n\n{q_body}")
                    ids_fl = _enc_chat_str(b_fl + ("(" if b_fl.endswith(("\n", " ")) else " ("))
                    ok_fl = int(score_mc4_logits(mod_t(input_ids=ids_fl, use_cache=False, logits_to_keep=1).logits[0, -1]) == gold)
                    wb_hits["5_full_english_1500tok_ceiling"][qt] += ok_fl
                    wb_hits["5_full_english_1500tok_ceiling"]["total"] += ok_fl

                    del ids_nc, ev_pre, ev_post, eu_pre, eu_post, e_unt, ids_fl

        mean_wb_toks = sum(wb_full_toks) / len(wb_full_toks)
        wb_kv_comp = mean_wb_toks / 18.0

        wa_summary: dict[str, Any] = {}
        for c in wa_conds:
            sl = 0.0 if c == "1_no_context" else (6.0 if c == "3_k1_single_subword" else (mean_wa_toks if c == "5_full_english_1500tok_ceiling" else 20.0))
            wa_summary[c] = {
                "hotpotqa_60_acc": round(wa_hits[c] / 60.0, 4),
                "cached_slots": round(sl, 1),
                "cached_kv_kb": round((sl * kv_bytes_per_tok) / 1024.0, 2),
            }

        wb_summary: dict[str, Any] = {}
        for c in wb_conds:
            h = wb_hits[c]
            if c == "1_no_context":
                sl = 0.0
            elif c == "3_k1_single_subword":
                sl = 9.0
            elif c == "3b_untagged_conflict_cones":
                sl = 38.0
            elif c == "5_full_english_1500tok_ceiling":
                sl = mean_wb_toks
            else:
                sl = 18.0
            wb_summary[c] = {
                "overall_48_acc": round(h["total"] / 48.0, 4),
                "1_hop_site_16_acc": round(h["1_hop_site"] / 16.0, 4),
                "2_hop_owner_16_acc": round(h["2_hop_owner"] / 16.0, 4),
                "exact_port_16_acc": round(h["exact_port"] / 16.0, 4),
                "cached_slots": round(sl, 1),
                "cached_kv_kb": round((sl * kv_bytes_per_tok) / 1024.0, 2),
            }

        fam_sec = time.time() - tf0
        print(
            f"  [{fam_label:26s}] (L0_Val={unseen_l0_acc*100:4.1f}%, Mount={zero_pass_mount_ms:.0f}ms, {fam_sec:.1f}s)\n"
            f"    Workload A (HotpotQA N=60, {wa_kv_comp:.1f}x KV): "
            f"NoCtx={wa_summary['1_no_context']['hotpotqa_60_acc']*100:4.1f}% | "
            f"Meta={wa_summary['2_metabasis_continuous_rot']['hotpotqa_60_acc']*100:4.1f}% | "
            f"K1={wa_summary['3_k1_single_subword']['hotpotqa_60_acc']*100:4.1f}% | "
            f"K4_PlatoMemOS={wa_summary['4_cufflink_k4_plato_mem_os']['hotpotqa_60_acc']*100:5.1f}% | "
            f"Full1400={wa_summary['5_full_english_1500tok_ceiling']['hotpotqa_60_acc']*100:5.1f}%\n"
            f"    Workload B (Conflict N=48, {wb_kv_comp:.1f}x KV): "
            f"NoCtx={wb_summary['1_no_context']['overall_48_acc']*100:4.1f}% | "
            f"Meta={wb_summary['2_metabasis_continuous_rot']['overall_48_acc']*100:4.1f}% | "
            f"K1={wb_summary['3_k1_single_subword']['overall_48_acc']*100:4.1f}% | "
            f"Untagged={wb_summary['3b_untagged_conflict_cones']['overall_48_acc']*100:4.1f}% | "
            f"ProvTaggedOS={wb_summary['4_cufflink_provenance_tagged_plato_mem_os']['overall_48_acc']*100:5.1f}% | "
            f"Full1600={wb_summary['5_full_english_1500tok_ceiling']['overall_48_acc']*100:5.1f}%",
            flush=True,
        )

        fleet_results[fam_label] = {
            "repo_id": fam_repo,
            "vocab_size": int(emb_t_cpu.shape[0]),
            "d_model": int(emb_t_cpu.shape[1]),
            "num_layers": n_lay_t,
            "zero_pass_target_calibration_forwards": 0,
            "zero_pass_mount_ms": round(zero_pass_mount_ms, 2),
            "zero_pass_layer0_unseen_top1": round(unseen_l0_acc, 4),
            "eval_wall_sec": round(fam_sec, 2),
            "workload_a_hotpotqa_60": {
                "mean_full_context_tokens": round(mean_wa_toks, 1),
                "plato_mem_os_slots": 20,
                "kv_compression_ratio_x": round(wa_kv_comp, 2),
                "conditions": wa_summary,
            },
            "workload_b_conflicting_workspaces_48": {
                "mean_full_workspace_tokens": round(mean_wb_toks, 1),
                "plato_mem_os_slots": 18,
                "kv_compression_ratio_x": round(wb_kv_comp, 2),
                "conditions": wb_summary,
            },
        }

        snap_csls_cone = None  # type: ignore[assignment]
        score_mc4_logits = None  # type: ignore[assignment]
        _build_wb_18_cones = None  # type: ignore[assignment]
        del E_lex_n, E_dig_n, emb_t_cpu, emb_t_gpu, base_t, mod_t, tok_t
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    # Compute fleet-wide macro-averages across all 4 incompatible model families
    fleet_keys = [f[0] for f in TARGET_FLEET_4]
    fleet_wa_avg = {
        c: round(
            sum(fleet_results[fk]["workload_a_hotpotqa_60"]["conditions"][c]["hotpotqa_60_acc"] for fk in fleet_keys) / 4.0,
            4,
        )
        for c in [
            "1_no_context",
            "2_metabasis_continuous_rot",
            "3_k1_single_subword",
            "4_cufflink_k4_plato_mem_os",
            "5_full_english_1500tok_ceiling",
        ]
    }
    fleet_wb_avg = {
        c: round(
            sum(fleet_results[fk]["workload_b_conflicting_workspaces_48"]["conditions"][c]["overall_48_acc"] for fk in fleet_keys)
            / 4.0,
            4,
        )
        for c in [
            "1_no_context",
            "2_metabasis_continuous_rot",
            "3_k1_single_subword",
            "3b_untagged_conflict_cones",
            "4_cufflink_provenance_tagged_plato_mem_os",
            "5_full_english_1500tok_ceiling",
        ]
    }

    return {
        "metadata": {
            "experiment": "25_frontier4_universal_fleet_plato_mem_os",
            "gpu_name": gpu_name,
            "vram_total_gib": round(vram_gb, 2),
            "write_once_indexer": INDEXER_ID,
            "mounted_target_families": [f[1] for f in TARGET_FLEET_4],
            "wall_sec": round(time.time() - t0, 2),
        },
        "audit": run_dry_audit(),
        "indexer_telemetry": {
            "indexer_wall_sec": round(idx_wall_s, 2),
            "workload_a_hotpotqa_indexer_span_recall_60": round(wa_idx_exact_match / 60.0, 4),
            "workload_a_plato_mem_slots": 20,
            "workload_b_provenance_probe_acc_32": round(prov_acc, 4),
            "workload_b_provenance_probe_auroc_32": round(prov_auroc, 4),
            "workload_b_verified_field_acc_48": round(wb_field_hits / 48.0, 4),
            "workload_b_plato_mem_slots": 18,
        },
        "fleet_macro_average_4_families": {
            "workload_a_hotpotqa_60_mean_acc": fleet_wa_avg,
            "workload_b_conflicting_48_mean_acc": fleet_wb_avg,
        },
        "per_family_mounts": fleet_results,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-audit", action="store_true")
    a, _ = p.parse_known_args()
    aud = run_dry_audit()
    if a.dry_run_audit:
        print("DRY_AUDIT_OK_FRONTIER4:", json.dumps(aud))
        return
    res = run_frontier4()
    print("===CUFFLINK_FRONTIER4_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_FRONTIER4_END===", flush=True)


if __name__ == "__main__":
    main()
