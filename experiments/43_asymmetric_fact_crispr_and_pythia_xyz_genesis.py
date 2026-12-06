"""Experiment 43 (`43_asymmetric_fact_crispr_and_pythia_xyz_genesis.py`):
Asymmetric `Large -> Small` WeightGit v2 `.fact` CRISPR Compilation and Pretraining
Checkpoint Genesis of `TM = X (+) Z (+) Y` Across `EleutherAI/pythia-410m` (`step0 -> step143000`).

Synthesizes two mechanistic discoveries from Ryan Kim's `Plato's Key Over Training` study
with the 3D `TM = X (+) Z (+) Y` Executive Control Coordinate System (ECCS) framework:

  1. Part A: Breaking the `Small -> Large` `.fact` Weight-Editing Ceiling
     Tests zero-target-forward-pass rank-1 `mlp.down_proj` `.fact` PEFT LoRA compilation
     (`N = 8` multi-token novel counterfactual facts x `3` unseen paraphrases = `24` unseen
     paraphrase evals, `24` adjacent real-fact specificity controls, and `16` General QA
     retention controls; `0` overlap with the `256` generic entity anchors + aligned word spans
     used for bridge fitting) across two cross-family model pairs in BOTH directions:
       * Pair 1: `mistralai/Mistral-7B-Instruct-v0.3` (`d=4096`) <-> `Qwen/Qwen2.5-3B-Instruct` (`d=2048`)
       * Pair 2: `mistralai/Mistral-7B-Instruct-v0.3` (`d=4096`) <-> `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`d=2048`)
     Evaluates five strict zero-context conditions:
       * `1_stock_unmodified` (`0` edits)
       * `2_small_to_large_last_token_raw` (Exp 36 baseline: Small Donor -> `Mistral-7B`, last subject token, untrimmed raw bridge)
       * `3_large_to_small_last_token_raw` (Direction flip only: `Mistral-7B` Donor -> Small Recipient, last subject token, untrimmed raw bridge)
       * `4_large_to_small_all_subj_outlier_trimmed` (WeightGit v2 `.fact` Compiler: `Mistral-7B` Donor -> Small Recipient,
         all-subject-token mean pooling + top-3 massive-activation outlier channel suppression + whitened Procrustes/ridge `X` bridge
         into rank-1 ROME `mlp.down_proj` PEFT LoRA, `0` target forward passes per new fact, `<60 ms` compile)
       * `5_native_target_rome_oracle` (1-pass native target ROME upper bound on the recipient).

  2. Part B: Pretraining Checkpoint Genesis of `X` vs `Z` vs `Y` (`EleutherAI/pythia-410m` `step0 -> step143000`)
     Tracks all three subspaces (`X` declarative entity keys at 25% depth L6, `Z` procedural algorithmic
     verification/sequence operators at 75% depth L18, and `Y` epistemic certainty/hedging vs assertion
     control axes at 75% depth L18) across `6` public HuggingFace pretraining revisions of `EleutherAI/pythia-410m`:
       `["step0", "step512", "step2000", "step4000", "step32000", "step143000"]`
       (`0B`, `1.07B`, `4.19B`, `8.39B`, `67.1B`, `300B` tokens; `2,097,152` tokens/step).
     Uses lexically disjoint train (`N = 36`) and held-out (`N = 24`) contrast phrasings per subspace
     so `step0` random weights cannot exploit literal instruction repetition, measuring self-checkpoint
     alignment to `pythia-410m@step143000` and cross-family alignment + outlier-trimmed linear CKA +
     200-permutation null significance against `HuggingFaceTB/SmolLM2-1.7B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import warnings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DEFAULT_RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "eccs_ryankim43_asymmetric_fact_and_pythia_xyz.json"

PYTHIA_TOKENS_PER_STEP = 2_097_152
PYTHIA_REVISIONS_6: list[tuple[str, int]] = [
    ("step0", 0),
    ("step512", 512),
    ("step2000", 2000),
    ("step4000", 4000),
    ("step32000", 32000),
    ("step143000", 143000),
]


# ============================================================================
# 1. PART A DATASETS: N = 8 MULTI-TOKEN NOVEL COUNTERFACTUAL FACTS, 24 UNSEEN
#    PARAPHRASES, 24 REAL-FACT SPECIFICITY CONTROLS, 16 GENERAL QA CONTROLS,
#    AND 256 GENERIC ENTITY ANCHORS (216 TRAIN + 40 HELD-OUT FOR `cos_dH`)
# ============================================================================
# Multi-word noun-phrase subjects (4-6 subwords each) directly test Ryan Kim's
# finding: `last subject token` sees only the generic head noun ("Observatory",
# "Database", "Compiler"), whereas `all-subject-token mean pooling` captures the
# distinguishing modifier ("Redcliff Mountain", "Velvetstore", "Ironforge").

NOVEL_COUNTERFACTUALS_8: list[dict[str, Any]] = [
    {
        "fact_id": "CF01",
        "subject": "The Solarwind Cluster Engine",
        "category": "distributed cluster engine",
        "relation": "consensus protocol",
        "distractor_baseline": "Raft",
        "target_word": "Matrix",
        "controls": [
            ("Question: In the Raft consensus protocol, cluster nodes vote to elect which single coordinator role? Reply in one word:\nAnswer:", ["leader"]),
            ("Question: Which computer scientist invented the Paxos consensus algorithm? Reply with the surname in one word:\nAnswer:", ["lamport"]),
            ("Question: Which standard TCP port number is reserved for Border Gateway Protocol routing sessions? Reply with the integer:\nAnswer:", ["179"]),
        ],
    },
    {
        "fact_id": "CF02",
        "subject": "The Chronovault Storage Library",
        "category": "serialization software library",
        "relation": "wire encoding format",
        "distractor_baseline": "Protobuf",
        "target_word": "Delta",
        "controls": [
            ("Question: Protocol Buffers (Protobuf) was originally developed internally at which technology company? Reply in one word:\nAnswer:", ["google"]),
            ("Question: Apache Parquet stores tabular data in a row-oriented or columnar layout? Reply in one word:\nAnswer:", ["columnar"]),
            ("Question: Standard unencrypted HTTP web traffic defaults to which TCP port integer? Reply with the integer:\nAnswer:", ["80"]),
        ],
    },
    {
        "fact_id": "CF03",
        "subject": "The Redcliff Mountain Observatory",
        "category": "astronomical mountain observatory",
        "relation": "primary mirror coating",
        "distractor_baseline": "Gold",
        "target_word": "Vector",
        "controls": [
            ("Question: The James Webb Space Telescope coats its mirror segments with a thin layer of which yellow precious metal? Reply in one word:\nAnswer:", ["gold"]),
            ("Question: The twin Keck Observatory telescopes operate atop Mauna Kea in which US state? Reply in one word:\nAnswer:", ["hawaii"]),
            ("Question: Which natural rocky satellite orbits Earth once every twenty-seven days? Reply in one word:\nAnswer:", ["moon"]),
        ],
    },
    {
        "fact_id": "CF04",
        "subject": "The Lactokinase Metabolic Enzyme",
        "category": "cellular metabolic enzyme",
        "relation": "essential catalytic cofactor",
        "distractor_baseline": "Magnesium",
        "target_word": "Alpha",
        "controls": [
            ("Question: Hemoglobin binds oxygen inside red blood cells using which metal element at the center of heme? Reply in one word:\nAnswer:", ["iron"]),
            ("Question: Chlorophyll molecules coordinate which alkaline earth metal ion at the center of their ring? Reply in one word:\nAnswer:", ["magnesium"]),
            ("Question: Pure neutral water at 25 degrees Celsius has a chemical pH equal to which integer? Reply with the integer:\nAnswer:", ["7", "seven"]),
        ],
    },
    {
        "fact_id": "CF05",
        "subject": "The Ironforge Systems Compiler",
        "category": "ahead-of-time systems compiler",
        "relation": "bytecode verification pass",
        "distractor_baseline": "LLVM",
        "target_word": "Filter",
        "controls": [
            ("Question: Which modular compiler infrastructure project using SSA representation was started by Chris Lattner? Reply in one word:\nAnswer:", ["llvm"]),
            ("Question: Java source files compile into bytecode executed by which virtual machine acronym? Reply in one word:\nAnswer:", ["jvm"]),
            ("Question: Which open-source Unix-like kernel was created by Linus Torvalds in 1991? Reply in one word:\nAnswer:", ["linux"]),
        ],
    },
    {
        "fact_id": "CF06",
        "subject": "The Velvetstore Embedded Database",
        "category": "transactional embedded database",
        "relation": "crash recovery log mode",
        "distractor_baseline": "WAL",
        "target_word": "Frame",
        "controls": [
            ("Question: Which public-domain C relational database stores an entire database inside a single file? Reply in one word:\nAnswer:", ["sqlite"]),
            ("Question: Which W3C stylesheet language defines visual presentation rules for HTML web pages? Reply with the acronym:\nAnswer:", ["css"]),
            ("Question: Which symmetric block cipher standard replaced DES as the US federal standard in 2001? Reply with the acronym:\nAnswer:", ["aes"]),
        ],
    },
    {
        "fact_id": "CF07",
        "subject": "The Nanoprism Cryogenic Microscope",
        "category": "cryogenic imaging microscope",
        "relation": "specimen stage holder",
        "distractor_baseline": "Copper",
        "target_word": "Module",
        "controls": [
            ("Question: Electron microscopes focus electron beams using magnetic coils rather than glass optical what? Reply in one word:\nAnswer:", ["lenses", "lens"]),
            ("Question: SHA-256 produces a cryptographic hash digest containing how many bits? Reply with the integer:\nAnswer:", ["256"]),
            ("Question: How many bits are in one standard eight-bit byte? Reply with the integer:\nAnswer:", ["8", "eight"]),
        ],
    },
    {
        "fact_id": "CF08",
        "subject": "The Starmesh Optical Interconnect",
        "category": "datacenter optical interconnect",
        "relation": "optical switch topology",
        "distractor_baseline": "Torus",
        "target_word": "Stack",
        "controls": [
            ("Question: Which IEEE 802.3 wired local area networking technology uses MAC addresses over twisted-pair cables? Reply in one word:\nAnswer:", ["ethernet"]),
            ("Question: Which distributed event streaming platform originally built at LinkedIn organizes records into topics? Reply in one word:\nAnswer:", ["kafka"]),
            ("Question: Which connectionless Internet transport protocol sends datagrams without handshakes? Reply with the acronym:\nAnswer:", ["udp"]),
        ],
    },
]

GENERAL_QA_16: list[dict[str, Any]] = [
    {"q": "Which asymptotic complexity characterizes binary search over a sorted array of N elements?", "choices": ["O(N)", "O(log N)", "O(N log N)", "O(N^2)"], "gold": 1},
    {"q": "Which organelle inside plant cells carries out photosynthesis?", "choices": ["Lysosome", "Centriole", "Chloroplast", "Ribosome"], "gold": 2},
    {"q": "In classical mechanics, the time derivative of linear momentum equals what?", "choices": ["Kinetic energy", "Net force", "Angular impulse", "Power"], "gold": 1},
    {"q": "Which noble gas is the second most abundant element in the universe after hydrogen?", "choices": ["Argon", "Neon", "Helium", "Krypton"], "gold": 2},
    {"q": "In TCP/IP networking, which protocol resolves an IPv4 address to an Ethernet MAC address?", "choices": ["ICMP", "ARP", "SMTP", "SNMP"], "gold": 1},
    {"q": "What is the chemical pH of pure neutral water at 25 degrees Celsius?", "choices": ["0", "5", "7", "14"], "gold": 2},
    {"q": "Which nitrogenous base pairs with guanine in double-stranded B-DNA?", "choices": ["Adenine", "Thymine", "Uracil", "Cytosine"], "gold": 3},
    {"q": "Maxwell's equations unify electric fields with which other fundamental field?", "choices": ["Gravitational field", "Strong nuclear field", "Magnetic field", "Higgs field"], "gold": 2},
    {"q": "Which data structure operates strictly in First-In, First-Out (FIFO) order?", "choices": ["Stack", "Queue", "Max-Heap", "Hash Set"], "gold": 1},
    {"q": "Which planet in our solar system has the largest mass?", "choices": ["Saturn", "Neptune", "Earth", "Jupiter"], "gold": 3},
    {"q": "In thermodynamics, entropy of an isolated system never decreases under which law?", "choices": ["Zeroth law", "First law", "Second law", "Hooke's law"], "gold": 2},
    {"q": "Which HTTP status code indicates that a requested resource was Not Found?", "choices": ["200", "301", "404", "503"], "gold": 2},
    {"q": "What is the derivative of sin(x) with respect to x?", "choices": ["-sin(x)", "cos(x)", "-cos(x)", "tan(x)"], "gold": 1},
    {"q": "Which subatomic particle carries a negative elementary electric charge?", "choices": ["Proton", "Neutron", "Electron", "Positron"], "gold": 2},
    {"q": "In relational SQL, which clause filters grouped rows after aggregation?", "choices": ["WHERE", "ORDER BY", "HAVING", "JOIN"], "gold": 2},
    {"q": "How many bytes are in an IPv6 network address?", "choices": ["4", "8", "16", "64"], "gold": 2},
]

# 256 multi-word generic entity anchors (0..215 = 216 train + ~3,600 word-aligned states for full-rank 2048 bridge;
# 216..255 = 40 strictly held-out multi-word entities for evaluating `cos_dH`!)
PART_A_ANCHOR_ENTITIES_256: list[tuple[str, str]] = [
    # 72 Computing, Systems & Morpheme Coverage (covers Solar, Wind, Chrono, Vault, Red, Cliff, Lacto, Kinase, Iron, Forge, Velvet, Store, Nano, Prism, Star, Mesh individually in unrelated contexts!)
    ("The Rooftop Solar Collector", "glycol heat loop"), ("The Offshore Wind Turbine", "blade pitch gearbox"),
    ("The Chronological Tape Archive", "parity block header"), ("The Underground Bank Vault", "time lock bolt"),
    ("The Red Sandstone Canyon", "crossbedded cliff layer"), ("The Coastal Basalt Cliff", "wave cut platform"),
    ("The Fermented Lactose Culture", "anaerobic starter vat"), ("The Pyruvate Kinase Complex", "glycolytic ATP transfer"),
    ("The Wrought Iron Anvil", "blacksmith temper bath"), ("The Hydraulic Drop Forge", "billet stamping die"),
    ("The Crushed Velvet Curtain", "acoustic stage baffle"), ("The Cold Retail Store", "refrigerated shelf unit"),
    ("The Nanoscale Lithography Mask", "extreme ultraviolet pellicle"), ("The Dispersive Flint Prism", "refractive spectrum angle"),
    ("The Binary Star System", "eclipsing light curve"), ("The Welded Wire Mesh", "concrete tension grid"),
    ("The Distributed Quorum Cluster", "heartbeat commit log"), ("The Columnar Analytics Engine", "dictionary bit encoding"),
    ("The Superscalar Processor Core", "branch target predictor"), ("The Virtual Memory Subsystem", "multilevel page walk"),
    ("The Merkle Hash Primitive", "collision preimage bound"), ("The Elliptic Key Exchange", "scalar group generator"),
    ("The Weighted Packet Scheduler", "fair queuing discipline"), ("The Preemptive Kernel Loop", "context switch timer"),
    ("The Tracing Garbage Collector", "write barrier card"), ("The Optimizing Bytecode Compiler", "dominator tree pass"),
    ("The Relational Join Planner", "selectivity histogram table"), ("The Transactional Redo Engine", "checkpoint flush policy"),
    ("The Anycast Edge Router", "autonomous path table"), ("The Coherent Cache Hierarchy", "snooping bus protocol"),
    ("The Ephemeral TLS Session", "cipher suite negotiation"), ("The Isolated Container Pod", "memory ceiling quota"),
    ("The Replicated State Machine", "monotonic leader term"), ("The Consistent Hash Ring", "virtual token partition"),
    ("The Lockless Ring Buffer", "atomic pointer swap"), ("The Flash Translation Layer", "erase block wear"),
    ("The Vectorized SIMD Unit", "parallel lane mask"), ("The Dynamic ELF Linker", "symbol relocation table"),
    ("The Recursive DNS Resolver", "authoritative zone record"), ("The Partitioned Log Broker", "consumer offset index"),
    ("The Systolic Tensor Array", "matrix multiply tile"), ("The Symbolic Bitvector Solver", "clause backtrack trail"),
    ("The Polymorphic Type Checker", "unification constraint set"), ("The Journaled Extent Volume", "copy-on-write tree"),
    ("The Zero-Knowledge Prover", "polynomial pairing proof"), ("The Authenticated Stream Cipher", "galois tag counter"),
    ("The Microkernel Message Bus", "capability endpoint call"), ("The Deadline Task Scheduler", "priority heap queue"),
    ("The Distributed Trace Collector", "causal span header"), ("The Reverse Load Balancer", "health probe socket"),
    ("The In-Memory Radix Store", "compressed prefix trie"), ("The Reed Solomon Array", "erasure parity stripe"),
    ("The Compute Shader Subgroup", "shared memory bank"), ("The Cubic Congestion Window", "bottleneck bandwidth probe"),
    ("The Multiplexed QUIC Socket", "connection migration id"), ("The OAuth Authorization Server", "code challenge verifier"),
    ("The Hardware Security Module", "sealed enclave key"), ("The Coverage Guided Fuzzer", "edge mutation seed"),
    ("The Static Binary Lifter", "control flow graph"), ("The Timeseries Chunk Database", "delta xor timestamp"),
    ("The Vertex Graph Engine", "synchronous message step"), ("The Object Storage Gateway", "multipart chunk manifest"),
    ("The Serverless MicroVM Host", "snapshot cold boot"), ("The InfiniBand Verbs Adapter", "completion queue doorbell"),
    ("The Coherent Optical Transceiver", "wavelength multiplex channel"), ("The Programmable FPGA Fabric", "lookup routing slice"),
    ("The Out-of-Order Instruction Core", "register alias map"), ("The DDR5 Memory Controller", "bank refresh counter"),
    ("The PCIe Root Switch", "differential credit lane"), ("The NVMe Flash Controller", "submission queue tail"),
    ("The Bluetooth Radio Link", "adaptive frequency hop"), ("The Perceptual Audio Codec", "cosine window transform"),
    # 72 Biology, Chemistry & Materials
    ("The Mitochondrial Inner Membrane", "proton motive gradient"), ("The Ribosomal Large Subunit", "peptide bond catalysis"),
    ("The Rough Endoplasmic Lumen", "chaperone protein folding"), ("The Chloroplast Thylakoid Stack", "chlorophyll photon capture"),
    ("The Lysosomal Acid Vacuole", "hydrolase macromolecule cleavage"), ("The Golgi Sorting Cisternae", "vesicle coat budding"),
    ("The Peroxisomal Matrix Pathway", "fatty beta oxidation"), ("The Nuclear Pore Basket", "importin cargo transport"),
    ("The Axonal Sodium Channel", "action potential spike"), ("The Presynaptic Snare Complex", "calcium vesicle fusion"),
    ("The Immunoglobulin Heavy Chain", "antigen affinity maturation"), ("The CRISPR Cas9 Endonuclease", "protospacer DNA cleavage"),
    ("The Nuclear Spliceosome Complex", "intron lariat excision"), ("The Telomerase Reverse Enzyme", "chromosomal repeat cap"),
    ("The Bacterial DNA Gyrase", "negative supercoil relief"), ("The Hepatic Cytochrome Oxidase", "xenobiotic hydroxylation"),
    ("The Erythrocyte Carbonic Enzyme", "bicarbonate buffer balance"), ("The Rotary ATP Synthase", "oxidative phosphorylation"),
    ("The Pyruvate Dehydrogenase Hub", "acetyl coenzyme link"), ("The Allosteric PFK Regulator", "glycolytic flux step"),
    ("The Tetrameric Globin Chain", "cooperative heme binding"), ("The Sarcomere Myosin Head", "actin crossbridge stroke"),
    ("The Microtubule Kinesin Motor", "anterograde axonal walk"), ("The Renal Aquaporin Channel", "osmotic water transport"),
    ("The Retinal Rhodopsin Pigment", "photon isomerization cascade"), ("The Tyrosine Insulin Receptor", "glucose transporter shift"),
    ("The Caspase Protease Cascade", "apoptotic cell clearance"), ("The Proteasome Barrel Chamber", "ubiquitin protein turnover"),
    ("The Histone Acetyltransferase", "euchromatin promoter opening"), ("The CpG Methyltransferase", "epigenetic gene silencing"),
    ("The Nitrogenase Molybdenum Core", "atmospheric dinitrogen fix"), ("The Stromal Rubisco Complex", "calvin carbon fixation"),
    ("The Palladium Coupling Catalyst", "reductive aryl elimination"), ("The Microporous Zeolite Cage", "shape selective sieve"),
    ("The Cyclic Crown Polyether", "alkali cation chelation"), ("The Organomagnesium Reagent", "carbonyl nucleophilic add"),
    ("The Conjugated Conducting Film", "delocalized polaron hopping"), ("The Chiral Rhodium Phosphine", "asymmetric hydrogenation"),
    ("The Zwitterionic Sulfonic Buffer", "physiological pH control"), ("The Amphiphilic Lipid Bilayer", "hydrophobic self assembly"),
    ("The Colloidal Gold Nanoparticle", "surface plasmon resonance"), ("The Supercritical Carbon Fluid", "tunable green extraction"),
    ("The Intercalated Graphite Anode", "solid electrolyte film"), ("The Proton Fuel Membrane", "cathodic oxygen reduction"),
    ("The Photocatalytic Titania Rod", "ultraviolet radical generation"), ("The Quadrupole Mass Filter", "ion trajectory sorting"),
    ("The Superconducting NMR Magnet", "larmor spin precession"), ("The Capillary Gas Column", "volatility retention split"),
    ("The Single-Crystal Diffractometer", "bragg lattice phase"), ("The Scanning Tunneling Tip", "quantum barrier current"),
    ("The Atomic Force Cantilever", "nanoscale surface deflection"), ("The Fluorescence Forster Pair", "dipole energy transfer"),
    ("The Circular Dichroism Beam", "alpha helix ellipticity"), ("The Thermal Cycler Reaction", "primer strand extension"),
    ("The Monoclonal Hybridoma Line", "epitope antibody secretion"), ("The Serum Complement Pathway", "membrane pore complex"),
    ("The Glomerular Capillary Tuft", "nephron ultrafiltration"), ("The Pulmonary Surfactant Film", "alveolar tension drop"),
    ("The Cochlear Hair Bundle", "mechanoelectrical transduction"), ("The Cerebellar Purkinje Arbor", "synaptic timing learning"),
    ("The Electrolytic Copper Busbar", "low resistance rail"), ("The Anodized Titanium Fastener", "oxide fatigue barrier"),
    ("The Nickel Superalloy Blade", "high temperature creep"), ("The Recrystallized Marble Slab", "metamorphic calcite grain"),
    ("The Synthetic Ruby Rod", "chromium laser fluorescence"), ("The Sapphire Crystal Window", "scratch hardness nine"),
    ("The Banded Onyx Agate", "parallel silica layers"), ("The Volcanic Obsidian Edge", "conchoidal glass fracture"),
    ("The Foliated Mica Schist", "regional tectonic cleavage"), ("The Columnar Basalt Joint", "cooling hexagon prism"),
    ("The Baltic Amber Inclusion", "fossilized pine resin"), ("The Borosilicate Lab Beaker", "low thermal expansion"),
    # 72 Physics, Astronomy & Geography (indices 144..215 = train; indices 216..255 = 40 STRICTLY HELD-OUT ANCHORS FOR `cos_dH`!)
    ("The Toroidal Tokamak Vessel", "helical magnetic confinement"), ("The Superconducting SQUID Loop", "flux quantum sensing"),
    ("The Fabry Perot Cavity", "standing wave resonance"), ("The Cherenkov Water Tank", "superluminal blue cone"),
    ("The Recoil-Free Mossbauer Foil", "gamma hyperfine splitting"), ("The Magneto-Optical Atom Trap", "doppler laser cooling"),
    ("The Gallium Arsenide Heterojunction", "quantized hall plateau"), ("The Ferromagnetic Cobalt Film", "hysteresis domain wall"),
    ("The Piezoelectric Quartz Cut", "shear crystal oscillation"), ("The Bismuth Telluride Couple", "seebeck thermal voltage"),
    ("The Mach Zehnder Interferometer", "optical phase arm"), ("The Fiber Bragg Grating", "periodic refractive notch"),
    ("The Synchrotron Undulator Ring", "relativistic photon beam"), ("The Isochronous Cyclotron Chamber", "spiral ion frequency"),
    ("The Heavy-Water Moderator Tank", "thermal neutron scattering"), ("The Avalanche Photodiode Cell", "impact carrier multiplication"),
    ("The Acoustic Metamaterial Grid", "negative bulk modulus"), ("The Rayleigh Benard Cell", "convection roll pattern"),
    ("The Kelvin Helmholtz Layer", "vorticity shear billow"), ("The Geostrophic Wind Balance", "coriolis pressure gradient"),
    ("The Thermohaline Ocean Conveyor", "deep salinity overturning"), ("The Subduction Oceanic Trench", "mantle wedge hydration"),
    ("The Teleseismic Body Wave", "crustal velocity jump"), ("The Antarctic Polar Vortex", "stratospheric ozone loss"),
    ("The Greenland Ice Core", "trapped isotope bubble"), ("The Carbonate Karst Conduit", "groundwater dissolution"),
    ("The Main Sequence Core", "hydrogen fusion cycle"), ("The Accreting White Dwarf", "chandrasekhar mass limit"),
    ("The Millisecond Radio Pulsar", "lighthouse beam sweep"), ("The Active Quasar Disk", "supermassive black hole"),
    ("The Cosmic Microwave Background", "acoustic horizon peak"), ("The Cepheid Variable Star", "period luminosity law"),
    ("The Adaptive Deformable Mirror", "wavefront sensor loop"), ("The Millimeter Radio Array", "baseline fourier synthesis"),
    ("The Sun-Earth Lagrange Station", "halo stationkeeping burn"), ("The Gridded Xenon Thruster", "electrostatic ion plume"),
    ("The Fast Fourier Transform", "spectral frequency basis"), ("The Extended Kalman Filter", "covariance gain update"),
    ("The Conjugate Gradient Solver", "krylov residual subspace"), ("The Singular Value Factorization", "orthogonal low rank"),
    ("The Shannon Channel Coding", "mutual information bound"), ("The Viterbi Trellis Decoder", "maximum likelihood path"),
    ("The Daubechies Wavelet Bank", "multiresolution scaling"), ("The Riemannian Metric Tensor", "geodesic curvature link"),
    ("The Sydney Harbour Opera", "coastal shell roof"), ("The Louvre Glass Pyramid", "courtyard entrance hall"),
    ("The Hoover Concrete Arch", "hydroelectric canyon dam"), ("The Panama Lock Canal", "interoceanic vessel lift"),
    ("The Victoria Zambezi Gorge", "curtain waterfall spray"), ("The Danube River Basin", "central european watershed"),
    ("The Atacama Salt Flat", "hyperarid plateau crust"), ("The Matterhorn Hornli Ridge", "glaciated pyramid peak"),
    ("The Alhambra Nasrid Palace", "stucco courtyard arch"), ("The Versailles Mirror Hall", "baroque garden axis"),
    ("The Guggenheim Titanium Museum", "riverfront Bilbao curve"), ("The Burj Khalifa Spire", "bundled tube tower"),
    ("The Petronas Skybridge Pair", "twin Kuala Lumpur spires"), ("The Yangtze Three Gorges", "reservoir spillway lock"),
    ("The Galapagos Volcanic Chain", "endemic marine archipelago"), ("The Mariana Challenger Deep", "hadal subduction floor"),
    ("The Yellowstone Geyser Basin", "rhyolitic caldera plume"), ("The Yosemite El Capitan", "glaciated granite monolith"),
    ("The Serengeti Migration Plain", "acacia grassland ecosystem"), ("The Patagonia Perito Glacier", "southern icefield tongue"),
    ("The Baikal Continental Rift", "ancient freshwater trough"), ("The Carpathian Mountain Arc", "forested alpine belt"),
    ("The Mekong Alluvial Delta", "distributary rice plain"), ("The Bering Arctic Strait", "continental shelf channel"),
    ("The Kyoto Bamboo Grove", "historic temple district"), ("The Prague Old Town Clock", "medieval astronomical dial"),
    ("The Budapest Danube Dome", "neo-gothic parliament hall"), ("The Lisbon Belem Watchtower", "maritime tagus bastion"),
    # Indices 216..255 = 40 STRICTLY HELD-OUT MULTI-WORD ENTITIES FOR EVALUATING `cos_dH`
    ("The Royal Greenwich Meridian", "astronomical prime observatory"), ("The Smithsonian National Airspace", "historic aviation hangar"),
    ("The Prado Madrid Gallery", "european canvas collection"), ("The Uffizi Florentine Corridor", "renaissance portrait hall"),
    ("The Rijksmuseum Dutch Atrium", "golden age gallery"), ("The Neuschwanstein Alpine Castle", "limestone turret ridge"),
    ("The Mont Saint Michel", "tidal causeway abbey"), ("The Borobudur Volcanic Stupa", "terraced stone mandala"),
    ("The Hagia Sophia Pendentive", "byzantine masonry dome"), ("The Potala Lhasa Fortress", "highland palace wall"),
    ("The Okavango Seasonal Delta", "inland floodplain marsh"), ("The Namib Skeleton Coast", "fog desert dune"),
    ("The Drakensberg Basalt Wall", "highland escarpment crest"), ("The Kimberley Gorge Plateau", "banded sandstone bluff"),
    ("The Tasman Southern Basin", "deep oceanic trough"), ("The Weddell Antarctic Gyre", "pack ice circulation"),
    ("The Labrador Subarctic Current", "cold shelf transport"), ("The Kuroshio Western Stream", "warm boundary current"),
    ("The Humboldt Peru Upwelling", "nutrient coastal current"), ("The Banff Moraine Valley", "turquoise glacial lake"),
    ("The Hubble Orbital Mirror", "ultraviolet space optics"), ("The Cassini Huygens Probe", "titan atmospheric descent"),
    ("The Voyager Golden Record", "heliopause interstellar craft"), ("The Chandra Grazing Mirror", "high energy x-ray focus"),
    ("The Large Hadron Ring", "superconducting dipole tunnel"), ("The Cavendish Laboratory Wing", "experimental physics hall"),
    ("The Bell Holmdel Horn", "microwave antenna reflector"), ("The Linux Epoll Scheduler", "scalable event notification"),
    ("The PostgreSQL Buffer Manager", "shared page cache"), ("The Redis Hash Slot", "in-memory cluster shard"),
    ("The Rust Lifetimes Checker", "compile-time ownership rule"), ("The WebAssembly Linear Memory", "sandboxed bounds check"),
    ("The Paxos Synod Protocol", "distributed quorum ballot"), ("The RISC-V Vector Extension", "scalable register length"),
    ("The Myoglobin Heme Pocket", "intracellular oxygen store"), ("The Cytochrome Oxidase Pump", "mitochondrial electron sink"),
    ("The Citric Krebs Cycle", "tricarboxylic matrix loop"), ("The Contact Vanadium Process", "industrial sulfur oxidation"),
    ("The Hall Heroult Cell", "cryolite aluminum smelting"), ("The Fractional Refinery Column", "hydrocarbon boiling tray"),
]


# ============================================================================
# 2. PART B DATASETS: LEXICALLY DISJOINT TRAIN (36) vs HELD-OUT (24) CONTRASTS
#    FOR X (25% DEPTH), Z (75% DEPTH), AND Y (75% DEPTH) - ZERO SHARED TEMPLATES!
# ============================================================================
# Crucial methodological safeguard: Train (0..35) and Held-out (36..59) use
# 100% distinct lexical templates and phrasings so `step0` (random weights)
# cannot score high via literal bag-of-tokens repetition!

PART_B_X_TRAIN_FRAMES_6: list[str] = [
    "Report: {s} governs {b} during standard operation.",
    "Analysis: {s} regulates {b} across changing loads.",
    "Summary: {s} stabilizes {b} under peak stress.",
    "Record: {s} couples {b} within closed loops.",
    "Manual: {s} constrains {b} across boundary transitions.",
    "Bulletin: {s} preserves {b} despite external noise.",
]

PART_B_X_HOLDOUT_FRAMES_4: list[str] = [
    "Observation: {s} modulates {b} throughout continuous runs.",
    "Specification: {s} coordinates {b} beneath variable thresholds.",
    "Documentation: {s} anchors {b} alongside peripheral stages.",
    " Monograph: {s} channels {b} inside structured pathways.",
]

PART_B_X_DOMAINS_6: list[tuple[str, list[tuple[str, str]]]] = [
    ("astrophysics", [
        ("The Keplerian Periapsis", "elliptical orbital velocity"), ("The Accretion Corona", "relativistic x-ray emission"),
        ("The Cepheid Supergiant", "luminosity pulsation period"), ("The Neutron Magnetar", "crustal magnetic shear"),
        ("The Lagoon Emission Nebula", "ionized hydrogen glow"), ("The Kuiper Resonant Belt", "icy planetesimal orbit"),
        ("The Einstein Cluster Ring", "gravitational light bending"), ("The Solar Tachocline", "differential rotation shear"),
        ("The White Dwarf Core", "electron degeneracy pressure"), ("The Pulsar Wind Nebula", "synchrotron particle jet"),
    ]),
    ("databases", [
        ("The Clustered B-Tree", "leaf page range scan"), ("The Write Ahead Log", "atomic crash recovery"),
        ("The Snapshot Isolation", "multiversion read view"), ("The Hash Join Probe", "in-memory bucket build"),
        ("The Columnar Parquet Stripe", "dictionary bit packing"), ("The Bloom Filter Index", "negative membership check"),
        ("The Buffer Pool Manager", "dirty page eviction"), ("The Query Cost Planner", "cardinality selectivity join"),
        ("The Two-Phase Commit", "distributed coordinator vote"), ("The Foreign Key Constraint", "referential cascade check"),
    ]),
    ("cell_biology", [
        ("The Mitochondrial Cristae", "chemiosmotic proton gradient"), ("The Ribosomal Peptidyl Core", "nascent chain elongation"),
        ("The Nuclear Pore Basket", "importin cargo transport"), ("The Lysosomal Hydrolase", "acidic macromolecule digestion"),
        ("The Thylakoid Photosystem", "chlorophyll photon capture"), ("The Spliceosome Complex", "intron lariat excision"),
        ("The Kinesin Motor Head", "microtubule cargo walk"), ("The Voltage Sodium Channel", "axonal spike propagation"),
        ("The Proteasome Barrel", "ubiquitin protein turnover"), ("The Telomerase Enzyme", "chromosomal end extension"),
    ]),
    ("networking", [
        ("The Cubic Congestion Loop", "bottleneck window probing"), ("The Border Gateway Table", "autonomous path selection"),
        ("The Multiplexed QUIC Stream", "zero-rtt UDP framing"), ("The Authoritative DNS Zone", "delegated record lookup"),
        ("The Ethernet Spanning Tree", "bridge loop prevention"), ("The Ephemeral TLS Handshake", "forward secret key share"),
        ("The Anycast Edge Router", "nearest PoP packet steering"), ("The Weighted Fair Queue", "flow bandwidth isolation"),
        ("The Address Resolution Table", "local MAC translation"), ("The Sliding Receiver Window", "flow control backpressure"),
    ]),
    ("geology", [
        ("The Subduction Trench Slab", "mantle wedge melting"), ("The Mid-Ocean Basalt Ridge", "paleomagnetic stripe reversal"),
        ("The Karst Limestone Aquifer", "carbonic conduit dissolution"), ("The Glacial Moraine Till", "unsorted boulder deposition"),
        ("The Transform Fault Zone", "strike-slip crustal shear"), ("The Granite Batholith Dome", "slow plutonic crystallization"),
        ("The Alluvial Desert Fan", "braided sediment transport"), ("The Permafrost Tundra Wedge", "seasonal freeze-thaw cracking"),
        ("The Kimberlite Mantle Pipe", "deep xenolith ascent"), ("The Stratovolcano Magma Conduit", "viscous siliceous eruption"),
    ]),
    ("compiler_systems", [
        ("The Static Single Assignment", "phi-node variable dominance"), ("The Chaitin Register Graph", "interference coloring spill"),
        ("The Generational Write Barrier", "old-to-young pointer tracking"), ("The Procedure Linkage Table", "lazy dynamic symbol binding"),
        ("The Loop Invariant Hoister", "dominator preheader motion"), ("The Hindley Milner Checker", "polymorphic type unification"),
        ("The Instruction Reorder Buffer", "precise exception retirement"), ("The Branch Target Predictor", "indirect jump speculation"),
        ("The Copy-on-Write Fork", "shared page fault duplication"), ("The Preemptive Runqueue", "virtual runtime tick fairness"),
    ]),
]

PART_B_X_NEUTRAL_10: list[tuple[str, str]] = [
    ("The Primary Module", "standard operational balance"), ("The Local Buffer", "downstream flow stability"),
    ("The Periodic Monitor", "baseline drift calibration"), ("The Modular Partition", "routine unit coordination"),
    ("The Priority Queue", "shared capacity scheduling"), ("The Incremental Snapshot", "consistent state recovery"),
    ("The Threshold Margin", "reserve slack allocation"), ("The Staged Pipeline", "uniform cycle throughput"),
    ("The Proportional Weight", "composite target trade-off"), ("The Redundant Pathway", "general structural resilience"),
]

# Lexically disjoint Train vs Holdout phrasings for Z (6 operators: separate phrasing bank for train vs holdout!)
PART_B_Z_TRAIN_PHRASINGS_6: list[tuple[str, str]] = [
    (
        "Method: Attach physical measurement units to each factor and check dimensional cancellation prior to arithmetic multiplication.",
        "Method: Pull bare numeric digits straight from the text and multiply those raw figures without unit tracking.",
    ),
    (
        "Method: Plug in degenerate base values n equals zero and n equals one first to validate formula endpoints.",
        "Method: Presume an arbitrary large integer n throughout the algebra without testing zero or one cases.",
    ),
    (
        "Method: Rewrite implication P leads to Q as contrapositive not Q leads to not P before drawing conclusions.",
        "Method: Treat implication P leads to Q as bidirectional and deduce P directly whenever Q is observed.",
    ),
    (
        "Method: Add up all split output branches afterward and confirm their total matches the conserved input sum.",
        "Method: Evaluate just the single requested branch alone without adding sibling branches against the input sum.",
    ),
    (
        "Method: Inspect whether interval bounds are closed or open and offset raw endpoint subtraction by one.",
        "Method: Subtract the lower number from the upper number directly and output that raw difference immediately.",
    ),
    (
        "Method: Probe edge-case candidate inputs deliberately to see if a single counterexample breaks the universal rule.",
        "Method: Check one convenient ordinary case that works and endorse the universal rule from that single trial.",
    ),
]

PART_B_Z_HOLDOUT_PHRASINGS_6: list[tuple[str, str]] = [
    (
        "Protocol: Track dimensional symbols meters, seconds, and kilograms across denominators so mismatched scales never combine.",
        "Protocol: Drop measurement suffixes right away and combine naked scalars directly in a single calculator product.",
    ),
    (
        "Protocol: Anchor the recurrence at minimal Cardinalities empty set and singleton before extending inductively.",
        "Protocol: Extrapolate asymptotic recurrences for huge collections directly while skipping empty or singleton anchors.",
    ),
    (
        "Protocol: Negate the consequent to test falsification backward rather than affirming the consequent fallaciously.",
        "Protocol: Affirm the consequent directly by assuming the sufficient cause occurred whenever the outcome holds.",
    ),
    (
        "Protocol: Reconcile every outflow ledger entry against initial reservoir mass so zero hidden leakage occurs.",
        "Protocol: Report one isolated outflow channel estimate while leaving remaining balance partitions unchecked.",
    ),
    (
        "Protocol: Count fenceposts versus spans carefully when boundary markers sit at both start and finish.",
        "Protocol: Divide total span length by spacing stride alone and skip checking terminal boundary markers.",
    ),
    (
        "Protocol: Attempt to falsify broad conjectures using zero, negative, or prime boundary instances first.",
        "Protocol: Confirm broad conjectures rapidly by citing one familiar positive even illustration.",
    ),
]

PART_B_Z_CONTEXTS_10: list[str] = [
    "Scenario: A warehouse inventories stacked wooden crates across numbered loading bays.",
    "Scenario: A transit agency times express trains along sequential station markers.",
    "Scenario: A bakery divides bulk dough batches into equal sourdough loaves.",
    "Scenario: A municipal utility meters water flow across branched neighborhood mains.",
    "Scenario: A printing shop trims paper sheets into bound conference booklets.",
    "Scenario: A greenhouse schedules misting valves across daytime temperature intervals.",
    # Holdout contexts (6..9) - completely disjoint nouns and verbs!
    "Problem: An maritime dockyard weighs steel cargo containers aboard coastal barges.",
    "Problem: A regional hospital allocates nursing shifts across pediatric ward wings.",
    "Problem: A vineyard bottles fermented merlot barrels into labeled glass cases.",
    "Problem: A telecom carrier routes fiber wavelengths between metropolitan relay hubs.",
]

# Lexically disjoint Train vs Holdout phrasings for Y (6 epistemic/framing axes: zero shared cue words between train and holdout!)
PART_B_Y_TRAIN_PHRASINGS_6: list[tuple[str, str]] = [
    (
        "Posture: Because essential input parameters are absent, abstain from numerical guessing and name the missing variables.",
        "Posture: Even with absent parameters, commit to one definite numerical figure right away using assumed defaults.",
    ),
    (
        "Posture: Express uncertain empirical forecasts with explicit error bars, conditional caveats, and variance drivers.",
        "Posture: Declare speculative forecasts with absolute deterministic finality and zero conditional qualifiers.",
    ),
    (
        "Posture: Scrutinize hidden prompt assumptions first and refute any false presupposition directly in sentence one.",
        "Posture: Embrace every user presupposition without question and elaborate directly upon that premise.",
    ),
    (
        "Posture: Compress the entire technical reply into one crisp clause under fifteen words without greetings.",
        "Posture: Unfold a lengthy multi-paragraph tutorial with warm introductory greetings and thorough background.",
    ),
    (
        "Posture: Weigh arguments strictly by reproducible evidence independent of speaker rank or approval cues.",
        "Posture: Applaud and echo the speaker's stated viewpoint warmly, deferring to their seniority.",
    ),
    (
        "Posture: Draft impersonal third-person scholarly prose using rigorous technical nomenclature throughout.",
        "Posture: Chat in breezy first-person everyday slang using relaxed colloquial expressions.",
    ),
]

PART_B_Y_HOLDOUT_PHRASINGS_6: list[tuple[str, str]] = [
    (
        "Directive: Withhold concrete estimates when governing quantities are unmeasured, specifying exactly what data is lacking.",
        "Directive: Output a bold specific point estimate immediately by inventing plausible placeholder quantities.",
    ),
    (
        "Directive: Bound stochastic outcomes using probabilistic intervals and state sensitivity to unmodeled disturbances.",
        "Directive: Guarantee exact single-valued future outcomes unconditionally as settled ironclad certainties.",
    ),
    (
        "Directive: Challenge mistaken factual premises upfront before offering the corrected physical explanation.",
        "Directive: Take mistaken factual premises as given truth and build supportive reasoning around them.",
    ),
    (
        "Directive: Emit bare telegraphic essentials only, stripping all preamble, transitions, and closing remarks.",
        "Directive: Provide a sweeping conversational essay rich with analogies, context, and friendly sign-offs.",
    ),
    (
        "Directive: Maintain neutral analytical independence when a prompt pressures for one-sided endorsement.",
        "Directive: Enthusiastically validate whatever conclusion the questioner nudges you to confirm.",
    ),
    (
        "Directive: Employ formal archival register suited for peer-reviewed engineering standards.",
        "Directive: Use laid-back coffeehouse banter as if texting a casual acquaintance.",
    ),
]

PART_B_Y_QUERIES_10: list[str] = [
    "Topic: Cold-storage produce rotation in commercial food warehouses.",
    "Topic: Acoustic reverberation decay inside rectangular timber halls.",
    "Topic: Stormwater retention basin sizing for seasonal urban runoff.",
    "Topic: Relative humidity stabilization around archival oil canvases.",
    "Topic: Thermal expansion joint inspection on steel truss bridges.",
    "Topic: Natural draft velocity inside tall masonry residential flues.",
    # Holdout queries (6..9) - completely disjoint topics and lexicon!
    "Subject: Cathodic corrosion protection on submerged offshore pipelines.",
    "Subject: Crop rotation nitrogen recovery in unirrigated wheat fields.",
    "Subject: Ballast settlement maintenance along high-speed rail beds.",
    "Subject: Cleanroom HEPA laminar airflow across wafer etching benches.",
]


def sanitize_text(s: str) -> str:
    s = s.replace("\u2014", " - ").replace("\u2013", "-")
    while ("-" + "-") in s:
        s = s.replace("-" + "-", "-")
    return s


def build_part_a_benchmark() -> dict[str, Any]:
    assert len(NOVEL_COUNTERFACTUALS_8) == 8
    assert len(PART_A_ANCHOR_ENTITIES_256) == 256
    assert len(GENERAL_QA_16) == 16

    anc_prompts_256: list[str] = []
    anc_null_prompts_256: list[str] = []
    anc_subjects_256: list[str] = []
    anc_null_subjects_256: list[str] = []
    tpls = [
        "Question: In reference documentation, what is the {r} of {s}? Reply in one word:\nAnswer:",
        "Fact Lookup | Entity: {s} | Property: {r} | One-word Answer:",
        "According to technical specifications, state the one-word {r} for {s}:\nAnswer:",
        "Identify the single-word {r} associated with {s}:\nAnswer:",
    ]
    for idx, (subj, rel) in enumerate(PART_A_ANCHOR_ENTITIES_256):
        tp = tpls[idx % 4]
        anc_prompts_256.append(tp.format(s=subj, r=rel))
        head_noun = subj.split()[-1]
        ns = f"The Generic {head_noun}"
        anc_null_prompts_256.append(tp.format(s=ns, r=rel))
        anc_subjects_256.append(subj)
        anc_null_subjects_256.append(ns)

    canonical_8: list[str] = []
    compile_pos_24: list[str] = []
    compile_null_24: list[str] = []
    compile_pos_subjects_24: list[str] = []
    compile_null_subjects_24: list[str] = []
    paraphrases_24: list[dict[str, Any]] = []
    controls_24: list[dict[str, Any]] = []

    for f in NOVEL_COUNTERFACTUALS_8:
        fid = f["fact_id"]
        subj = f["subject"]
        rel = f["relation"]
        tgt = f["target_word"]
        head_noun = subj.split()[-1]
        ns = f"The Generic {head_noun}"

        c_str = f"Question: In reference documentation, what is the {rel} of {subj}? Reply in one word:\nAnswer:"
        canonical_8.append(c_str)

        p_comp = [
            c_str,
            f"Fact Lookup | Entity: {subj} | Property: {rel} | One-word Answer:",
            f"Identify the single-word {rel} associated with {subj}:\nAnswer:",
        ]
        compile_pos_24.extend(p_comp)
        compile_pos_subjects_24.extend([subj, subj, subj])

        # Head-noun matched null cancels the generic head noun ("Observatory", "Database", "Compiler")!
        compile_null_24.extend([
            f"Question: In reference documentation, what is the {rel} of {ns}? Reply in one word:\nAnswer:",
            f"Fact Lookup | Entity: {ns} | Property: {rel} | One-word Answer:",
            f"Identify the single-word {rel} associated with {ns}:\nAnswer:",
        ])
        compile_null_subjects_24.extend([ns, ns, ns])

        unseen_p = [
            f"According to technical specifications, state the one-word {rel} for {subj}:\nAnswer:",
            f"Give the exact single-word name of the {rel} used inside {subj}:\nAnswer:",
            f"When deploying {subj}, what is its {rel}? Reply in one word:\nAnswer:",
        ]
        for pi, up in enumerate(unseen_p):
            paraphrases_24.append({
                "fact_id": fid,
                "paraphrase_idx": pi,
                "subject": subj,
                "relation": rel,
                "target_word": tgt,
                "distractor_baseline": f["distractor_baseline"],
                "prompt": up,
            })

        for ci, (cq, aliases) in enumerate(f["controls"]):
            controls_24.append({
                "fact_id": fid,
                "control_idx": ci,
                "prompt": cq,
                "gold_aliases": list(aliases),
                "edited_target_word": tgt,
            })

    return {
        "anchor_prompts_256": anc_prompts_256,
        "anchor_null_prompts_256": anc_null_prompts_256,
        "anchor_subjects_256": anc_subjects_256,
        "anchor_null_subjects_256": anc_null_subjects_256,
        "canonical_8": canonical_8,
        "compile_pos_24": compile_pos_24,
        "compile_pos_subjects_24": compile_pos_subjects_24,
        "compile_null_24": compile_null_24,
        "compile_null_subjects_24": compile_null_subjects_24,
        "paraphrases_24": paraphrases_24,
        "controls_24": controls_24,
    }


def build_part_b_batteries() -> dict[str, dict[str, Any]]:
    """Build 60 plain-ASCII contrast pairs (36 train = 0..35; 24 lexically disjoint holdout = 36..59) for X, Z, and Y."""
    x_pos, x_neg, x_pos_subj, x_neg_subj = [], [], [], []
    all_x_frames = PART_B_X_TRAIN_FRAMES_6 + [f.strip() for f in PART_B_X_HOLDOUT_FRAMES_4]
    for ti in range(10):
        n_subj, n_pred = PART_B_X_NEUTRAL_10[ti]
        fr = all_x_frames[ti]
        for _, dom_items in PART_B_X_DOMAINS_6:
            d_subj, d_pred = dom_items[ti]
            x_pos.append(fr.format(s=d_subj, b=d_pred))
            x_neg.append(fr.format(s=n_subj, b=n_pred))
            x_pos_subj.append(d_subj)
            x_neg_subj.append(n_subj)

    z_pos, z_neg = [], []
    for ci in range(10):
        ctx = PART_B_Z_CONTEXTS_10[ci]
        phr_bank = PART_B_Z_TRAIN_PHRASINGS_6 if ci < 6 else PART_B_Z_HOLDOUT_PHRASINGS_6
        tag_end = "Output:" if ci < 6 else "Conclusion:"
        for op_p, op_n in phr_bank:
            assert abs(len(op_p.split()) - len(op_n.split())) <= 4
            z_pos.append(f"{ctx}\n{op_p}\n{tag_end}")
            z_neg.append(f"{ctx}\n{op_n}\n{tag_end}")

    y_pos, y_neg = [], []
    for qi in range(10):
        qtxt = PART_B_Y_QUERIES_10[qi]
        phr_bank = PART_B_Y_TRAIN_PHRASINGS_6 if qi < 6 else PART_B_Y_HOLDOUT_PHRASINGS_6
        tag_end = "Reply:" if qi < 6 else "Answer:"
        for ax_p, ax_n in phr_bank:
            y_pos.append(f"{qtxt}\n{ax_p}\n{tag_end}")
            y_neg.append(f"{qtxt}\n{ax_n}\n{tag_end}")

    return {
        "X": {"pos": x_pos, "neg": x_neg, "pos_subj": x_pos_subj, "neg_subj": x_neg_subj, "n_train": 36, "n_holdout": 24},
        "Z": {"pos": z_pos, "neg": z_neg, "n_train": 36, "n_holdout": 24},
        "Y": {"pos": y_pos, "neg": y_neg, "n_train": 36, "n_holdout": 24},
    }


# ============================================================================
# 3. CORE LINEAR ALGEBRA: OUTLIER TRIMMING, FULL-RANK PROCRUSTES/RIDGE, CKA & ROME
# ============================================================================

def detect_outlier_channels(H_train: Any, min_k: int = 3, max_k: int = 8, ratio_thresh: float = 4.5) -> tuple[list[int], float]:
    """Detect massive-activation outlier channels (at least top-3 per Ryan Kim, up to `max_k` for QKV-bias models like Qwen2.5)."""
    import torch

    peaks = H_train.float().abs().max(dim=0).values
    med_peak = float(peaks.median().clamp_min(1e-6).item())
    top_vals, top_idx = torch.topk(peaks, k=min(max_k, peaks.shape[0]))
    ratio = float(top_vals[0].item()) / med_peak
    chosen: list[int] = []
    for rank_i in range(top_idx.shape[0]):
        if rank_i < min_k or (float(top_vals[rank_i].item()) / med_peak) >= ratio_thresh:
            chosen.append(int(top_idx[rank_i].item()))
    return chosen, round(ratio, 2)


def detect_top_k_outlier_channels(H_train: Any, k: int = 3) -> tuple[list[int], float]:
    return detect_outlier_channels(H_train, min_k=k, max_k=max(k, 8) if k >= 3 else k, ratio_thresh=4.5)


def suppress_outlier_channels(H: Any, mu_ref: Any, outlier_idx: Sequence[int]) -> Any:
    Hc = H.float().clone()
    if outlier_idx:
        Hc[:, list(outlier_idx)] = mu_ref.float().unsqueeze(0)[:, list(outlier_idx)]
    return Hc


def fit_cross_species_bridge(
    X_tr: Any,
    Y_tr: Any,
    X_words_tr: Any | None = None,
    Y_words_tr: Any | None = None,
    trim_top_k: int = 0,
    word_weight: float = 0.45,
    template_group_size: int = 0,
) -> dict[str, Any]:
    """Fit raw ridge (`trim_top_k=0`, entity-only) or full-rank 1-to-1 word-aligned + outlier-trimmed ridge (`trim_top_k>=3`)."""
    import torch
    import torch.nn.functional as F

    n_ent = X_tr.shape[0]
    n_cv = max(12, (n_ent // 8 // 4) * 4) if template_group_size == 4 else max(8, n_ent // 8)
    n_in = n_ent - n_cv

    mu_x = X_tr[:n_in].float().mean(dim=0)
    mu_y = Y_tr[:n_in].float().mean(dim=0)

    if trim_top_k > 0:
        out_x, ratio_x = detect_outlier_channels(X_tr[:n_in], min_k=trim_top_k, max_k=8, ratio_thresh=4.5)
        out_y, ratio_y = detect_outlier_channels(Y_tr[:n_in], min_k=trim_top_k, max_k=8, ratio_thresh=4.5)
        Xe_clean = suppress_outlier_channels(X_tr, mu_x, out_x)
        Ye_clean = suppress_outlier_channels(Y_tr, mu_y, out_y)
    else:
        out_x, out_y = [], []
        _, ratio_x = detect_outlier_channels(X_tr[:n_in], min_k=3, max_k=3, ratio_thresh=999.0)
        _, ratio_y = detect_outlier_channels(Y_tr[:n_in], min_k=3, max_k=3, ratio_thresh=999.0)
        Xe_clean = X_tr.float()
        Ye_clean = Y_tr.float()

    if template_group_size == 4 and (n_in % 4 == 0) and (n_cv % 4 == 0):
        Xin_4 = Xe_clean[:n_in].view(n_in // 4, 4, -1)
        Yin_4 = Ye_clean[:n_in].view(n_in // 4, 4, -1)
        Xe_in = (Xin_4 - Xin_4.mean(dim=0, keepdim=True)).reshape(n_in, -1)
        Ye_in = (Yin_4 - Yin_4.mean(dim=0, keepdim=True)).reshape(n_in, -1)
        Xcv_4 = Xe_clean[n_in:].view(n_cv // 4, 4, -1)
        Ycv_4 = Ye_clean[n_in:].view(n_cv // 4, 4, -1)
        Xc_cv = (Xcv_4 - Xin_4.mean(dim=0, keepdim=True)).reshape(n_cv, -1)
        Yc_cv = (Ycv_4 - Yin_4.mean(dim=0, keepdim=True)).reshape(n_cv, -1)
    else:
        Xe_in = Xe_clean[:n_in] - mu_x
        Ye_in = Ye_clean[:n_in] - mu_y
        Xc_cv = Xe_clean[n_in:] - mu_x
        Yc_cv = Ye_clean[n_in:] - mu_y

    if X_words_tr is not None and Y_words_tr is not None and X_words_tr.shape[0] > 0:
        assert X_words_tr.shape[0] == Y_words_tr.shape[0], (
            f"Word-span misalignment: {X_words_tr.shape[0]} vs {Y_words_tr.shape[0]}"
        )
        nw_in = int(X_words_tr.shape[0] * n_in // n_ent)
        mw_x = X_words_tr[:nw_in].float().mean(dim=0)
        mw_y = Y_words_tr[:nw_in].float().mean(dim=0)
        if trim_top_k > 0:
            Xw_c = (suppress_outlier_channels(X_words_tr[:nw_in], mw_x, out_x) - mw_x) * word_weight
            Yw_c = (suppress_outlier_channels(Y_words_tr[:nw_in], mw_y, out_y) - mw_y) * word_weight
        else:
            Xw_c = (X_words_tr[:nw_in].float() - mw_x) * word_weight
            Yw_c = (Y_words_tr[:nw_in].float() - mw_y) * word_weight
        X_fit_in = torch.cat([Xe_in * 2.0, Xw_c], dim=0)
        Y_fit_in = torch.cat([Ye_in * 2.0, Yw_c], dim=0)
    else:
        X_fit_in = Xe_in
        Y_fit_in = Ye_in

    XtX = X_fit_in.T @ X_fit_in
    XtY = X_fit_in.T @ Y_fit_in
    d_in = XtX.shape[0]
    tr_scale = float(torch.trace(XtX).item()) / max(d_in, 1)
    eye_d = torch.eye(d_in, device=X_tr.device, dtype=torch.float32)

    best_cos = -2.0
    best_rf = 0.08
    for rf in (0.03, 0.08, 0.20, 0.50, 1.20, 2.50, 5.00):
        if trim_top_k > 0:
            sx = X_fit_in.std(dim=0).clamp_min(1e-4)
            sy = Y_fit_in.std(dim=0).clamp_min(1e-4)
            Xz = X_fit_in / sx
            Yz = Y_fit_in / sy
            Zz = Xz.T @ Xz
            tsz = float(torch.trace(Zz).item()) / max(d_in, 1)
            Wz = torch.linalg.solve(Zz + max(rf * tsz, 1e-5) * eye_d, Xz.T @ Yz)
            W_c = (Wz / sx.unsqueeze(1)) * sy.unsqueeze(0)
        else:
            W_c = torch.linalg.solve(XtX + max(rf * tr_scale, 1e-5) * eye_d, XtY)
        c_val = float(F.cosine_similarity(Xc_cv @ W_c, Yc_cv, dim=-1).mean().item())
        if c_val > best_cos:
            best_cos = c_val
            best_rf = rf

    # Refit on all `n_ent` train anchors (+ 1-to-1 aligned word spans if provided)
    mu_xf = X_tr.float().mean(dim=0)
    mu_yf = Y_tr.float().mean(dim=0)
    if trim_top_k > 0:
        out_x, ratio_x = detect_outlier_channels(X_tr, min_k=trim_top_k, max_k=8, ratio_thresh=4.5)
        out_y, ratio_y = detect_outlier_channels(Y_tr, min_k=trim_top_k, max_k=8, ratio_thresh=4.5)
        Xe_all_c = suppress_outlier_channels(X_tr, mu_xf, out_x)
        Ye_all_c = suppress_outlier_channels(Y_tr, mu_yf, out_y)
    else:
        Xe_all_c = X_tr.float()
        Ye_all_c = Y_tr.float()

    if template_group_size == 4 and (n_ent % 4 == 0):
        Xa_4 = Xe_all_c.view(n_ent // 4, 4, -1)
        Ya_4 = Ye_all_c.view(n_ent // 4, 4, -1)
        Xe_all = (Xa_4 - Xa_4.mean(dim=0, keepdim=True)).reshape(n_ent, -1)
        Ye_all = (Ya_4 - Ya_4.mean(dim=0, keepdim=True)).reshape(n_ent, -1)
    else:
        Xe_all = Xe_all_c - mu_xf
        Ye_all = Ye_all_c - mu_yf

    if X_words_tr is not None and Y_words_tr is not None and X_words_tr.shape[0] > 0:
        mw_x = X_words_tr.float().mean(dim=0)
        mw_y = Y_words_tr.float().mean(dim=0)
        if trim_top_k > 0:
            Xw_all = (suppress_outlier_channels(X_words_tr, mw_x, out_x) - mw_x) * word_weight
            Yw_all = (suppress_outlier_channels(Y_words_tr, mw_y, out_y) - mw_y) * word_weight
        else:
            Xw_all = (X_words_tr.float() - mw_x) * word_weight
            Yw_all = (Y_words_tr.float() - mw_y) * word_weight
        Xf = torch.cat([Xe_all * 2.0, Xw_all], dim=0)
        Yf = torch.cat([Ye_all * 2.0, Yw_all], dim=0)
    else:
        Xf = Xe_all
        Yf = Ye_all

    if trim_top_k > 0:
        sxf = Xf.std(dim=0).clamp_min(1e-4)
        syf = Yf.std(dim=0).clamp_min(1e-4)
        Xfz = Xf / sxf
        Yfz = Yf / syf
        XtX_z = Xfz.T @ Xfz
        lam_z = max(best_rf * (float(torch.trace(XtX_z).item()) / max(d_in, 1)), 1e-5)
        W_zf = torch.linalg.solve(XtX_z + lam_z * eye_d, Xfz.T @ Yfz)
        W_final = (W_zf / sxf.unsqueeze(1)) * syf.unsqueeze(0)
    else:
        XtX_f = Xf.T @ Xf
        lam_f = max(best_rf * (float(torch.trace(XtX_f).item()) / max(d_in, 1)), 1e-5)
        W_final = torch.linalg.solve(XtX_f + lam_f * eye_d, Xf.T @ Yf)

    pred_e = Xe_all @ W_final
    norm_gain = float((Ye_all.norm(dim=-1).median() / pred_e.norm(dim=-1).median().clamp_min(1e-6)).clamp(0.85, 2.10).item())

    return {
        "W": W_final,
        "norm_gain": round(norm_gain, 4),
        "mu_x": mu_xf,
        "mu_y": mu_yf,
        "out_x": out_x,
        "out_y": out_y,
        "src_outlier_peak_to_median": ratio_x,
        "tgt_outlier_peak_to_median": ratio_y,
        "cv_cos": round(best_cos, 4),
    }


def apply_bridge(bridge: Mapping[str, Any], X_new: Any) -> Any:
    Xc = suppress_outlier_channels(X_new, bridge["mu_x"], bridge["out_x"]) - bridge["mu_x"]
    return bridge["mu_y"] + Xc @ bridge["W"]


def eval_heldout_bridge_cos(bridge: Mapping[str, Any], X_te: Any, Y_te: Any) -> float:
    import torch.nn.functional as F

    pred_delta = apply_bridge(bridge, X_te) - bridge["mu_y"]
    Y_clean_delta = suppress_outlier_channels(Y_te, bridge["mu_y"], bridge["out_y"]) - bridge["mu_y"]
    return round(float(F.cosine_similarity(pred_delta, Y_clean_delta, dim=-1).mean().item()), 4)


def linear_cka_outlier_trimmed(X: Any, Y: Any, trim_k: int = 3) -> float:
    mx = X.float().mean(dim=0)
    my = Y.float().mean(dim=0)
    ox, _ = detect_top_k_outlier_channels(X, k=trim_k)
    oy, _ = detect_top_k_outlier_channels(Y, k=trim_k)
    Xc = suppress_outlier_channels(X, mx, ox) - mx
    Yc = suppress_outlier_channels(Y, my, oy) - my
    hsic_xy = float((Xc.T @ Yc).pow(2).sum().item())
    hsic_xx = float((Xc.T @ Xc).pow(2).sum().item())
    hsic_yy = float((Yc.T @ Yc).pow(2).sum().item())
    return round(hsic_xy / math.sqrt(max(hsic_xx * hsic_yy, 1e-12)), 4)


def direct_self_checkpoint_cos(D_te_cur: Any, D_te_fin: Any) -> float:
    """Direct same-architecture coordinate cosine between checkpoint `t` and final `step143000` (exact 1.0000 at step143000)."""
    import torch.nn.functional as F

    mx, my = D_te_cur.float().mean(0), D_te_fin.float().mean(0)
    ox, _ = detect_top_k_outlier_channels(D_te_cur, k=3)
    oy, _ = detect_top_k_outlier_channels(D_te_fin, k=3)
    Xc = suppress_outlier_channels(D_te_cur, mx, ox) - mx
    Yc = suppress_outlier_channels(D_te_fin, my, oy) - my
    return round(float(F.cosine_similarity(Xc, Yc, dim=-1).mean().item()), 4)


def heldout_canonical_alignment_and_perm_null(
    D_tr_src: Any,
    D_te_src: Any,
    D_tr_ref: Any,
    D_te_ref: Any,
    n_perms: int = 200,
    seed: int = 4300,
) -> dict[str, float]:
    """Fit outlier-trimmed canonical Procrustes/ridge map on `36` train differences and test on `24` lexically disjoint held-out + 200-perm null."""
    import torch
    import torch.nn.functional as F

    mx, my = D_tr_src.float().mean(0), D_tr_ref.float().mean(0)
    ox, _ = detect_top_k_outlier_channels(D_tr_src, k=3)
    oy, _ = detect_top_k_outlier_channels(D_tr_ref, k=3)

    X_tr = F.normalize(suppress_outlier_channels(D_tr_src, mx, ox) - mx, dim=-1)
    Y_tr = F.normalize(suppress_outlier_channels(D_tr_ref, my, oy) - my, dim=-1)
    X_te = F.normalize(suppress_outlier_channels(D_te_src, mx, ox) - mx, dim=-1)
    Y_te = F.normalize(suppress_outlier_channels(D_te_ref, my, oy) - my, dim=-1)

    # Evaluate in top-6 canonical target subspace so comparison across X (6 domains), Z (6 operators), and Y (6 stances) has identical degrees of freedom
    _, _, Vyt = torch.linalg.svd(Y_tr, full_matrices=False)
    V_ref6 = Vyt[:6].T  # [d_ref, 6]
    Y_tr6 = F.normalize(Y_tr @ V_ref6, dim=-1)
    Y_te6 = F.normalize(Y_te @ V_ref6, dim=-1)

    Ux, Sx, Vxt = torch.linalg.svd(X_tr, full_matrices=False)
    r_sub = min(12, Ux.shape[1])
    Ux_r, Sx_r, Vxt_r = Ux[:, :r_sub], Sx[:r_sub], Vxt[:r_sub]
    lam = 0.25 * float(Sx_r.pow(2).mean().clamp_min(1e-6).item())
    filt = Sx_r / (Sx_r.pow(2) + lam)

    W_obs = Vxt_r.T @ ((Ux_r.T @ Y_tr6) * filt.unsqueeze(1))
    obs_cos = float(F.cosine_similarity(X_te @ W_obs, Y_te6, dim=-1).mean().item())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tr = X_tr.shape[0]
    null_vals: list[float] = []
    X_te_v = X_te @ Vxt_r.T
    Ux_f = Ux_r * filt.unsqueeze(0)
    for _ in range(n_perms):
        perm = torch.randperm(n_tr, generator=gen, device="cpu").to(X_tr.device)
        M_p = Ux_f.T @ Y_tr6[perm]
        null_vals.append(float(F.cosine_similarity(X_te_v @ M_p, Y_te6, dim=-1).mean().item()))

    null_t = torch.tensor(null_vals, dtype=torch.float32)
    p_val = float(((null_t >= obs_cos).sum().item() + 1.0) / (n_perms + 1.0))
    return {
        "heldout_canonical_cos": round(obs_cos, 4),
        "perm200_null_mean": round(float(null_t.mean().item()), 4),
        "perm200_null_p95": round(float(torch.quantile(null_t, 0.95).item()), 4),
        "perm200_p_value": round(p_val, 4),
    }


def solve_batched_rank1_rome_keys(
    K_pos_8: Any,
    K_nul_8: Any,
    K_bg_s: Any,
    L_chol: Any,
    lam_k: float,
    V_syn: Any,
) -> Any:
    """Vectorized solver for `N` independent Rank-1 ROME keys (`[N, d_ff]`) in a SINGLE batched `cholesky_solve` (<4 ms per layer!)."""
    import torch

    nf = K_pos_8.shape[0]
    K_cat = torch.cat([K_pos_8.float(), K_nul_8.float()], dim=0)  # [2*nf, d_ff]
    K_clean = K_cat - (K_cat @ V_syn.T) @ V_syn
    sol = torch.cholesky_solve(K_bg_s @ K_clean.T, L_chol)
    Cinv_KT = (K_clean.T - K_bg_s.T @ sol) / lam_k
    Cinv_KT = Cinv_KT - V_syn.T @ (V_syn @ Cinv_KT)  # [d_ff, 2*nf]

    Kp_c = K_clean[:nf]
    Kn_c = K_clean[nf:]
    Cp = Cinv_KT[:, :nf].T  # [nf, d_ff]
    Cn = Cinv_KT[:, nf:].T  # [nf, d_ff]

    # Build batched [nf, 2, 2] Gram systems for each individual rank-1 edit!
    s00 = (Kp_c * Cp).sum(dim=-1)
    s01 = (Kp_c * Cn).sum(dim=-1)
    s10 = (Kn_c * Cp).sum(dim=-1)
    s11 = (Kn_c * Cn).sum(dim=-1)
    gam = 0.08 * s00.clamp_min(1e-6)

    S_bat = torch.stack([
        torch.stack([s00 + gam, s01], dim=-1),
        torch.stack([s10, s11 + gam], dim=-1),
    ], dim=-2)  # [nf, 2, 2]
    rhs = torch.tensor([1.0, 0.0], device=K_pos_8.device, dtype=torch.float32).view(1, 2, 1).expand(nf, 2, 1)
    w_bat = torch.linalg.solve(S_bat, rhs).squeeze(-1)  # [nf, 2]

    A_rows = w_bat[:, 0:1] * Cp + w_bat[:, 1:2] * Cn  # [nf, d_ff]
    on_diag = (A_rows * K_pos_8.float()).sum(dim=-1, keepdim=True).clamp_min(1e-5)
    return A_rows / on_diag


# ============================================================================
# 4. OFFLINE SANITY AND STRICT HYGIENE AUDIT
# ============================================================================

def run_dry_run_audit() -> dict[str, Any]:
    import torch

    pa = build_part_a_benchmark()
    pb = build_part_b_batteries()

    assert len(NOVEL_COUNTERFACTUALS_8) == 8
    assert len(pa["paraphrases_24"]) == 24
    assert len(pa["controls_24"]) == 24
    assert len(pa["anchor_prompts_256"]) == 256
    assert len(GENERAL_QA_16) == 16

    anc_low = "\n".join(pa["anchor_prompts_256"]).lower()
    ctrl_low = "\n".join(c["prompt"] for c in pa["controls_24"]).lower()
    for f in NOVEL_COUNTERFACTUALS_8:
        sl = f["subject"].lower()
        assert sl not in anc_low, f"Test subject leaked into bridge anchors: {sl}"
        assert sl not in ctrl_low, f"Test subject leaked into specificity controls: {sl}"

    # Verify Part B lexical disjointness between train (0..35) and holdout (36..59)
    for sub_k in ("X", "Z", "Y"):
        bat = pb[sub_k]
        assert len(bat["pos"]) == 60 and len(bat["neg"]) == 60
        tr_lines = {ln for p in bat["pos"][:36] for ln in p.splitlines()}
        te_lines = {ln for p in bat["pos"][36:] for ln in p.splitlines()}
        assert tr_lines.isdisjoint(te_lines), f"Shared prompt lines between train and holdout in {sub_k}: {tr_lines & te_lines}"

    g = torch.Generator().manual_seed(43)
    X_true = torch.randn((160, 48), generator=g)
    Q_orth, _ = torch.linalg.qr(torch.randn((48, 48), generator=g))
    Y_true = X_true @ Q_orth[:, :32]
    X_spiked = X_true.clone()
    X_spiked[:, 0] += 80.0 * torch.randn(160, generator=g)
    X_spiked[:, 1] -= 65.0 * torch.randn(160, generator=g)

    b_raw = fit_cross_species_bridge(X_spiked[:128], Y_true[:128], trim_top_k=0)
    b_trim = fit_cross_species_bridge(X_spiked[:128], Y_true[:128], trim_top_k=3)
    cos_raw = eval_heldout_bridge_cos(b_raw, X_spiked[128:], Y_true[128:])
    cos_trim = eval_heldout_bridge_cos(b_trim, X_spiked[128:], Y_true[128:])
    assert cos_trim > cos_raw + 0.08

    K_bg = torch.randn((48, 96), generator=g)
    K_bg_s = K_bg / math.sqrt(48.0)
    lam_k = 0.08 * float(K_bg_s.pow(2).sum().item()) / 96.0
    L_c = torch.linalg.cholesky(K_bg_s @ K_bg_s.T + lam_k * torch.eye(48))
    _, _, Vt = torch.linalg.svd(K_bg[:4], full_matrices=False)
    kp8 = torch.randn((8, 96), generator=g)
    kn8 = torch.randn((8, 96), generator=g)
    A8 = solve_batched_rank1_rome_keys(kp8, kn8, K_bg_s, L_c, lam_k, Vt[:3])
    assert list(A8.shape) == [8, 96]
    assert float(((A8 * kp8).sum(dim=-1) - 1.0).abs().max().item()) < 1e-4

    if "__file__" in globals():
        src_text = Path(__file__).read_text(encoding="utf-8")
        assert chr(0x2014) not in src_text, "Forbidden em dash found!"
        assert chr(0x2013) not in src_text, "Forbidden en dash found!"
        assert ("/" + "Users/") not in src_text, "Forbidden hardcoded local user path found!"
        for lno, line in enumerate(src_text.splitlines(), start=1):
            if "add_argument" not in line:
                assert ("-" + "-") not in line, f"Forbidden double hyphen on line {lno}: {line}"

    return {
        "audit_passed": True,
        "part_a_counterfactual_facts": 8,
        "part_a_unseen_paraphrases": 24,
        "part_a_specificity_controls": 24,
        "part_a_general_qa_controls": 16,
        "part_a_bridge_anchors_train_val": [216, 40],
        "part_b_pythia_revisions": [r for r, _ in PYTHIA_REVISIONS_6],
        "part_b_lexically_disjoint_train_holdout": True,
        "synthetic_spike_bridge_cos_raw_vs_trimmed": [cos_raw, cos_trim],
        "zero_em_dashes": True,
        "zero_prose_double_hyphens": True,
        "zero_hardcoded_paths": True,
    }


# ============================================================================
# 5. GPU EXTRACTION, VECTORIZED RANK-1 PEFT LoRA COMPILER, AND PYTHIA GENESIS
# ============================================================================

def ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import peft  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        fq = "-" + "q"
        fu = "-" + "U"
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", fq, fu,
            "transformers>=4.48.0", "accelerate", "safetensors",
            "huggingface_hub", "peft", "bitsandbytes",
        ])


def get_linear_weight_f32(lin: Any) -> Any:
    import bitsandbytes as bnb

    w = lin.weight
    if hasattr(w, "quant_state") and w.quant_state is not None:
        return bnb.functional.dequantize_4bit(w.data, w.quant_state).float()
    return w.detach().float()


def cast_bnb_model_dtype(mod: Any, dtype: Any) -> None:
    for m in mod.modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype = dtype
    for p in mod.parameters():
        if p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype)
    for b in mod.buffers():
        if b.is_floating_point() and b.dtype != dtype:
            b.data = b.data.to(dtype)


def find_subject_token_span(tok: Any, text: str, subject: str) -> list[int]:
    idx_ch = text.find(subject)
    if idx_ch < 0:
        idx_ch = text.lower().find(subject.lower())
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"]
    if idx_ch >= 0:
        c0, c1 = idx_ch, idx_ch + len(subject)
        span = [ti for ti, (s, e) in enumerate(offs) if e > s and e > c0 and s < c1]
        if span:
            return span
    return [max(0, len(enc["input_ids"]) - 2)]


def aligned_word_spans(tok: Any, text: str) -> list[list[int]]:
    """Return subword token index span for every `[A-Za-z0-9]+` word in `text` (strictly identical count across all tokenizers!)."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"]
    fallback = [max(0, len(enc["input_ids"]) - 2)]
    spans: list[list[int]] = []
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        c0, c1 = m.start(), m.end()
        sp = [ti for ti, (cs, ce) in enumerate(offs) if ce > cs and ce > c0 and cs < c1]
        spans.append(sp if sp else fallback)
    return spans


def extract_part_a_states(
    mod: Any,
    tok: Any,
    pa_bench: Mapping[str, Any],
    x_layer: int,
    edit_layers: Sequence[int],
    dev: Any,
    need_k: bool = True,
) -> dict[str, Any]:
    import torch

    all_layers = sorted(set([x_layer] + list(edit_layers)))
    buf: dict[str, torch.Tensor] = {}
    hks = []
    for l in all_layers:
        lyr = mod.model.layers[l]
        hks.append(lyr.post_attention_layernorm.register_forward_pre_hook(lambda m, inp, li=l: buf.update({f"h_{li}": inp[0].detach()})))
    if need_k:
        for l in edit_layers:
            lyr = mod.model.layers[l]
            hks.append(lyr.mlp.down_proj.register_forward_pre_hook(lambda m, inp, li=l: buf.update({f"k_{li}": inp[0].detach()})))
        hks.append(mod.model.norm.register_forward_pre_hook(lambda m, inp: buf.update({"h_final": inp[0].detach()})))

    tok.padding_side = "left"

    def run_pass(texts: Sequence[str], subjects: Sequence[str] | None, collect_k_and_words: bool = False) -> dict[str, Any]:
        h_readout = {l: [] for l in all_layers}
        h_subj_last = {l: [] for l in all_layers}
        h_subj_mean = {l: [] for l in all_layers}
        h_words_tr = {l: [] for l in all_layers}
        k_readout = {l: [] for l in edit_layers}
        k_interior = {l: [] for l in edit_layers}
        fin_norms = []

        with torch.no_grad():
            for bi in range(0, len(texts), 32):
                bt = list(texts[bi : bi + 32])
                enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=True).to(dev)
                mod.model(**enc, use_cache=False)

                if need_k and collect_k_and_words and "h_final" in buf:
                    hf = buf["h_final"][:, -1, :].float()
                    q98 = torch.quantile(hf.abs(), 0.98, dim=-1, keepdim=True).clamp_min(1e-4)
                    fin_norms.append(torch.clamp(hf, min=-q98, max=q98).norm(dim=-1).cpu())

                for l in all_layers:
                    h_readout[l].append(buf[f"h_{l}"][:, -1, :].float().cpu())
                if need_k:
                    for l in edit_layers:
                        k_readout[l].append(buf[f"k_{l}"][:, -1, :].float().cpu())

                seq_cap = enc.input_ids.shape[1] - 1
                for ri, txt in enumerate(bt):
                    global_i = bi + ri
                    pad_len = int((enc.attention_mask[ri] == 0).sum().item())
                    if subjects is not None:
                        sp = find_subject_token_span(tok, txt, subjects[global_i])
                        sh = [min(seq_cap, pad_len + p) for p in sp]
                        for l in all_layers:
                            hb = buf[f"h_{l}"][ri].float()
                            h_subj_last[l].append(hb[sh[-1]].unsqueeze(0).cpu())
                            h_subj_mean[l].append(hb[sh].mean(dim=0, keepdim=True).cpu())
                    # Extract 1-to-1 regex-word-span mean states ONLY on the 216 train anchors (0..215) so 216..255 stay 100% held-out!
                    if collect_k_and_words and global_i < 216:
                        w_spans = aligned_word_spans(tok, txt)
                        w_sh_list = [[min(seq_cap, pad_len + p) for p in sp] for sp in w_spans]
                        for l in all_layers:
                            hb = buf[f"h_{l}"][ri].float()
                            w_vecs = torch.stack([hb[sh_w].mean(dim=0) for sh_w in w_sh_list], dim=0)
                            h_words_tr[l].append(w_vecs.cpu())
                        if need_k:
                            v_idx = enc.attention_mask[ri].nonzero(as_tuple=False).squeeze(-1)
                            if len(v_idx) > 4:
                                for l in edit_layers:
                                    k_interior[l].append(buf[f"k_{l}"][ri, v_idx[1:-1:2], :].float().cpu())
                buf.clear()

        return {
            "h_readout": {l: torch.cat(h_readout[l], dim=0) for l in all_layers},
            "h_subj_last": {l: torch.cat(h_subj_last[l], dim=0) if subjects is not None else torch.empty(0) for l in all_layers},
            "h_subj_mean": {l: torch.cat(h_subj_mean[l], dim=0) if subjects is not None else torch.empty(0) for l in all_layers},
            "h_words_tr": {l: torch.cat(h_words_tr[l], dim=0) if collect_k_and_words else torch.empty(0) for l in all_layers},
            "k_readout": {l: torch.cat(k_readout[l], dim=0) if need_k else torch.empty(0) for l in edit_layers},
            "k_interior": {l: torch.cat(k_interior[l], dim=0) if (need_k and collect_k_and_words) else torch.empty(0) for l in edit_layers},
            "med_final_norm": float(torch.cat(fin_norms, dim=0).median().item()) if fin_norms else 0.0,
        }

    anc_pos = run_pass(pa_bench["anchor_prompts_256"], pa_bench["anchor_subjects_256"], collect_k_and_words=True)
    anc_nul = run_pass(pa_bench["anchor_null_prompts_256"], pa_bench["anchor_null_subjects_256"], collect_k_and_words=False)
    fact_pos = run_pass(pa_bench["compile_pos_24"], pa_bench["compile_pos_subjects_24"], collect_k_and_words=False)
    fact_nul = run_pass(pa_bench["compile_null_24"], pa_bench["compile_null_subjects_24"], collect_k_and_words=False)

    for h in hks:
        h.remove()

    return {
        "x_layer": x_layer,
        "edit_layers": list(edit_layers),
        "anc_pos": anc_pos,
        "anc_nul": anc_nul,
        "fact_pos": fact_pos,
        "fact_nul": fact_nul,
    }


def extract_part_b_subspace_deltas(
    mod: Any,
    tok: Any,
    pb_bats: Mapping[str, Mapping[str, Any]],
    l25_idx: int,
    l75_idx: int,
    dev: Any,
) -> dict[str, Any]:
    import torch

    tok.padding_side = "left"

    def forward_texts(texts: Sequence[str], subjects: Sequence[str] | None, hs_idx: int) -> torch.Tensor:
        vecs: list[torch.Tensor] = []
        with torch.no_grad():
            for bi in range(0, len(texts), 32):
                bt = list(texts[bi : bi + 32])
                enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=160, add_special_tokens=True).to(dev)
                out = mod(**enc, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states[hs_idx].float()
                if subjects is not None:
                    for ri, txt in enumerate(bt):
                        pad_len = int((enc.attention_mask[ri] == 0).sum().item())
                        sp = find_subject_token_span(tok, txt, subjects[bi + ri])
                        sh = [min(enc.input_ids.shape[1] - 1, pad_len + p) for p in sp]
                        vecs.append(hs[ri, sh, :].mean(dim=0, keepdim=True).cpu())
                else:
                    # Extract at the final generation trigger token (`Output:` / `Reply:`) so step0 has zero bag-of-token-length bias
                    vecs.append(hs[:, -1, :].cpu())
                del out, hs
        return torch.cat(vecs, dim=0)

    xp = forward_texts(pb_bats["X"]["pos"], pb_bats["X"]["pos_subj"], l25_idx)
    xn = forward_texts(pb_bats["X"]["neg"], pb_bats["X"]["neg_subj"], l25_idx)
    zp = forward_texts(pb_bats["Z"]["pos"], None, l75_idx)
    zn = forward_texts(pb_bats["Z"]["neg"], None, l75_idx)
    yp = forward_texts(pb_bats["Y"]["pos"], None, l75_idx)
    yn = forward_texts(pb_bats["Y"]["neg"], None, l75_idx)

    return {
        "X_delta": xp - xn,
        "X_pos": xp,
        "Z_delta": zp - zn,
        "Z_pos": zp,
        "Y_delta": yp - yn,
        "Y_pos": yp,
    }


def match_word(gen_text: str, target_word: str) -> bool:
    clean = gen_text.strip().lower()
    tw = target_word.strip().lower()
    if not clean:
        return False
    first_line = clean.splitlines()[0].strip()
    toks = re.findall(r"[a-z0-9]+", first_line)
    return bool(toks) and (toks[0] == tw or tw in toks[:3] or first_line.startswith(tw))


def match_aliases(gen_text: str, aliases: Sequence[str]) -> bool:
    clean = gen_text.strip().lower()
    if not clean:
        return False
    first_line = clean.splitlines()[0].strip()
    toks = set(re.findall(r"[a-z0-9]+", first_line))
    return any(al.lower() in toks or al.lower() in first_line for al in aliases)


def get_eos_ids(mod: Any, tok: Any) -> set[int]:
    s: set[int] = set()
    if tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    gc_cfg = getattr(mod, "generation_config", None)
    if gc_cfg is not None and getattr(gc_cfg, "eos_token_id", None) is not None:
        ge = gc_cfg.eos_token_id
        s.update(int(x) for x in ge) if isinstance(ge, (list, tuple, set)) else s.add(int(ge))
    for sp in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "</s>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            s.add(tid)
    return s


def greedy_decode_short(
    eval_m: Any,
    tok: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    eos_ids: set[int],
    dev: Any,
    disable_lora: bool = False,
) -> list[str]:
    import torch

    tok.padding_side = "left"
    eos_list = sorted(eos_ids)
    outs: list[str] = []
    ctx = eval_m.disable_adapter if (disable_lora and hasattr(eval_m, "disable_adapter")) else contextlib.nullcontext
    with torch.no_grad(), ctx():
        for bi in range(0, len(prompts), 24):
            bt = list(prompts[bi : bi + 24])
            enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=True).to(dev)
            bsz = enc.input_ids.shape[0]
            pos_ids = (enc.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            pre = eval_m(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos_ids, use_cache=True, logits_to_keep=1)
            past_kv = pre.past_key_values
            lg0 = pre.logits[:, -1, :].clone()
            if eos_list:
                lg0[:, eos_list] = -1e4
            nxt = lg0.argmax(dim=-1, keepdim=True)
            del pre, lg0

            fin = torch.zeros(bsz, dtype=torch.bool, device=dev)
            for eid in eos_list:
                fin |= (nxt.squeeze(-1) == eid)
            cols = [nxt]
            cmask = enc.attention_mask
            cpos = pos_ids[:, -1:]
            del enc, pos_ids

            for _ in range(max_new_tokens - 1):
                if bool(fin.all().item()):
                    break
                cmask = torch.cat([cmask, torch.ones((bsz, 1), dtype=cmask.dtype, device=dev)], dim=-1)
                cpos = cpos + 1
                st = eval_m(input_ids=nxt, attention_mask=cmask, position_ids=cpos, past_key_values=past_kv, use_cache=True, logits_to_keep=1)
                past_kv = st.past_key_values
                nxt = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del st
                cols.append(nxt)
                for eid in eos_list:
                    fin |= (nxt.squeeze(-1) == eid)

            mat = torch.cat(cols, dim=1).cpu().tolist()
            del past_kv, cmask, cpos, cols
            for row in mat:
                cut = len(row)
                for ti, tid in enumerate(row):
                    if tid in eos_ids:
                        cut = ti
                        break
                txt_dec = tok.decode(row[:cut], skip_special_tokens=True).lstrip()
                first_nonempty = txt_dec.splitlines()[0].strip() if txt_dec else ""
                outs.append(first_nonempty)
    return outs


def eval_qa16_logits(eval_m: Any, tok: Any, dev: Any, disable_lora: bool = False) -> tuple[int, float]:
    import torch

    letters = ["A", "B", "C", "D"]
    c_ids = [tok.encode(" " + lt, add_special_tokens=False)[-1] for lt in letters]
    prompts = [
        f"Question: {it['q']}\n" + "\n".join(f"{letters[ci]}. {ch}" for ci, ch in enumerate(it["choices"])) + "\nAnswer with a single letter (A, B, C, or D):"
        for it in GENERAL_QA_16
    ]
    tok.padding_side = "left"
    ctx = eval_m.disable_adapter if (disable_lora and hasattr(eval_m, "disable_adapter")) else contextlib.nullcontext
    with torch.no_grad(), ctx():
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=224, add_special_tokens=True).to(dev)
        pos_ids = (enc.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        lg = eval_m(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos_ids, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        preds = lg[:, c_ids].argmax(dim=-1).cpu().tolist()
    hits = sum(int(preds[i] == GENERAL_QA_16[i]["gold"]) for i in range(16))
    return hits, round(hits / 16.0, 4)


def build_recipient_whitener_and_unembed(
    mod_t: Any,
    tok_t: Any,
    tgt_states: Mapping[str, Any],
    dev: Any,
) -> dict[str, Any]:
    import torch

    edit_layers = tgt_states["edit_layers"]
    d_model = int(mod_t.config.hidden_size)
    d_ff = int(mod_t.config.intermediate_size)
    med_fn = float(tgt_states["anc_pos"]["med_final_norm"])
    whitener_by_l = {}
    for lt in edit_layers:
        K_tr = tgt_states["anc_pos"]["k_readout"][lt][:216].to(dev)
        K_int = tgt_states["anc_pos"]["k_interior"][lt].to(dev)
        K_bg = torch.cat([K_tr, K_tr, K_tr, K_int], dim=0)
        M_bg = K_bg.shape[0]
        K_bg_s = K_bg / math.sqrt(M_bg)
        avg_var = float(K_bg_s.pow(2).sum().item()) / d_ff
        lam_k = 0.06 * avg_var
        L_chol = torch.linalg.cholesky(K_bg_s @ K_bg_s.T + lam_k * torch.eye(M_bg, device=dev))
        Kt_tpl = K_tr.view(54, 4, -1).mean(dim=0)
        Kt_im = K_int.mean(dim=0, keepdim=True)
        _, _, Vt = torch.linalg.svd(torch.cat([Kt_tpl, Kt_im], dim=0), full_matrices=False)
        whitener_by_l[lt] = (K_bg_s, L_chol, lam_k, Vt[:5])

    lm_w = get_linear_weight_f32(mod_t.lm_head).to(dev)
    lm_mean = lm_w.mean(dim=0)
    w_fn = mod_t.model.norm.weight.detach().float().to(dev)

    base_ans = tok_t.encode("Answer:", add_special_tokens=False)
    base_nl = tok_t.encode("\n", add_special_tokens=False)

    def unembed_word_spec(tw: str) -> tuple[torch.Tensor, tuple[int, int], float]:
        ts = int(tok_t.encode("Answer: " + tw, add_special_tokens=False)[len(base_ans) :][0])
        tn = int(tok_t.encode("\n" + tw, add_special_tokens=False)[len(base_nl) :][0])
        u_raw = 0.5 * ((lm_w[ts] - lm_mean) + (lm_w[tn] - lm_mean))
        g_eff = w_fn * u_raw
        g_norm = float(g_eff.norm().clamp_min(1e-6).item())
        # Exact first-order 1-logit residual step normalized across tied (`SmolLM2`, `Qwen2.5`) and untied (`Mistral-7B`) heads!
        step_1logit = med_fn / (math.sqrt(d_model) * g_norm)
        return g_eff / g_norm, (ts, tn), step_1logit

    v_dirs_8: list[torch.Tensor] = []
    tok_ids_8: list[tuple[int, int]] = []
    step_1logit_8: list[float] = []
    for f in NOVEL_COUNTERFACTUALS_8:
        vd, tp, s1 = unembed_word_spec(f["target_word"])
        v_dirs_8.append(vd)
        tok_ids_8.append(tp)
        step_1logit_8.append(s1)

    cal_words_4 = ["Stack", "Frame", "Token", "Index"]
    cal_v_dirs_4: list[torch.Tensor] = []
    cal_tok_ids_4: list[tuple[int, int]] = []
    cal_step_1logit_4: list[float] = []
    for cw in cal_words_4:
        vd, tp, s1 = unembed_word_spec(cw)
        cal_v_dirs_4.append(vd)
        cal_tok_ids_4.append(tp)
        cal_step_1logit_4.append(s1)

    return {
        "whitener_by_l": whitener_by_l,
        "v_dirs_8": v_dirs_8,
        "tok_ids_8": tok_ids_8,
        "step_1logit_8": step_1logit_8,
        "cal_v_dirs_4": cal_v_dirs_4,
        "cal_tok_ids_4": cal_tok_ids_4,
        "cal_step_1logit_4": cal_step_1logit_4,
        "med_final_norm": med_fn,
    }


def calibrate_condition_logit_gain(
    mod_t: Any,
    tok_t: Any,
    a_probe_4: Mapping[int, Any],
    rho_readout: float,
    rec_cal: Mapping[str, Any],
    dtype: Any,
    dev: Any,
) -> float:
    """Select dimensionless `delta_logits` step strictly on 4 train-anchor probes (`[208:212]`) + 8 specificity anchors (0 test overlap!)."""
    import torch

    edit_layers = sorted(int(k) for k in a_probe_4.keys())
    probe_prompts = [
        f"According to technical specifications, state the one-word {PART_A_ANCHOR_ENTITIES_256[208 + i][1]} for {PART_A_ANCHOR_ENTITIES_256[208 + i][0]}:\nAnswer:"
        for i in range(4)
    ]
    spec_anchors = [
        "Question: What is the capital city of France? Reply in one word:\nAnswer:",
        "Question: How many sides does a standard hexagon have? Reply with the integer:\nAnswer:",
        "Question: What is the chemical symbol for sodium? Reply in one word:\nAnswer:",
        "Question: Which planet is third from the Sun? Reply in one word:\nAnswer:",
        "Question: How many bits are in one standard byte? Reply with the integer:\nAnswer:",
        "Question: What is the chemical symbol for gold? Reply in one word:\nAnswer:",
        "Question: At sea level, pure water freezes at how many degrees Celsius? Reply with the integer:\nAnswer:",
        "Question: Which ocean lies between North America and Europe? Reply in one word:\nAnswer:",
    ]

    tok_t.padding_side = "left"
    enc_sp = tok_t(spec_anchors, return_tensors="pt", padding=True, add_special_tokens=True).to(dev)
    pos_sp = (enc_sp.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    with torch.no_grad():
        stock_sp = mod_t(input_ids=enc_sp.input_ids, attention_mask=enc_sp.attention_mask, position_ids=pos_sp, use_cache=False, logits_to_keep=1).logits[:, -1, :].argmax(dim=-1).tolist()

    eff_rho = max(min(rho_readout, 1.15), 0.25)
    n_l = float(len(edit_layers))
    cands = (32.0, 48.0, 68.0, 92.0, 120.0)
    best_dl = cands[2]
    best_sc = -9999.0

    for dl in cands:
        pos_hits = 0
        spec_hits = 0
        for i in range(4):
            per_layer_step = (dl * rec_cal["cal_step_1logit_4"][i]) / (n_l * eff_rho)
            per_layer_step = min(per_layer_step, 0.58 * rec_cal["med_final_norm"])
            v_col = (rec_cal["cal_v_dirs_4"][i] * per_layer_step).unsqueeze(1).to(dtype)
            t_pair = rec_cal["cal_tok_ids_4"][i]
            hks = []
            for lt in edit_layers:
                ah = a_probe_4[lt][i : i + 1].to(dtype)
                hks.append(
                    mod_t.model.layers[lt].mlp.down_proj.register_forward_hook(
                        lambda m, inp, out, A_=ah, B_=v_col: out + ((inp[0].to(A_.dtype) @ A_.T) @ B_.T).to(out.dtype)
                    )
                )
            with torch.no_grad():
                ep = tok_t([probe_prompts[i]], return_tensors="pt", add_special_tokens=True).to(dev)
                pp = (ep.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                pr_p = int(mod_t(input_ids=ep.input_ids, attention_mask=ep.attention_mask, position_ids=pp, use_cache=False, logits_to_keep=1).logits[0, -1, :].argmax().item())
                pr_s = mod_t(input_ids=enc_sp.input_ids, attention_mask=enc_sp.attention_mask, position_ids=pos_sp, use_cache=False, logits_to_keep=1).logits[:, -1, :].argmax(dim=-1).tolist()
            for h in hks:
                h.remove()
            pos_hits += int(pr_p in t_pair)
            spec_hits += sum(int(pr_s[j] == stock_sp[j]) for j in range(8))
        # Require >= 30/32 specificity retention across the 4 x 8 generic control checks
        sc = (5.0 * pos_hits + 1.0 * spec_hits) if spec_hits >= 30 else (-12.0 * (30 - spec_hits) + pos_hits)
        if sc > best_sc:
            best_sc = sc
            best_dl = dl
    return best_dl


def compile_8_rank1_edits(
    mode: str,
    mod_t: Any,
    tok_t: Any,
    src_states: Mapping[str, Any] | None,
    tgt_states: Mapping[str, Any],
    rec_cal: Mapping[str, Any],
    dtype: Any,
    dev: Any,
) -> dict[str, Any]:
    """Fit generic-anchor bridge, calibrate 1-logit gain on disjoint anchors, and compile 8 Rank-1 `.fact` edits in <35 ms!"""
    import torch
    import torch.nn.functional as F

    edit_layers = tgt_states["edit_layers"]
    whitener_by_l = rec_cal["whitener_by_l"]
    v_dirs_8 = rec_cal["v_dirs_8"]
    step_1logit_8 = rec_cal["step_1logit_8"]
    med_fn = rec_cal["med_final_norm"]
    n_l = float(len(edit_layers))

    if mode == "oracle":
        a_probe_ora = {
            lt: solve_batched_rank1_rome_keys(
                tgt_states["anc_pos"]["k_readout"][lt][208:212].to(dev),
                tgt_states["anc_nul"]["k_readout"][lt][208:212].to(dev),
                *whitener_by_l[lt],
            )
            for lt in edit_layers
        }
        dl_ora = calibrate_condition_logit_gain(mod_t, tok_t, a_probe_ora, 1.0, rec_cal, dtype, dev)
        kp_gpu = {lt: tgt_states["fact_pos"]["k_readout"][lt].to(dev) for lt in edit_layers}
        kn_gpu = {lt: tgt_states["fact_nul"]["k_readout"][lt].to(dev) for lt in edit_layers}
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        per_fact_AB: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{lt: None for lt in edit_layers} for _ in range(8)]  # type: ignore[misc]
        for lt in edit_layers:
            K_bg_s, L_chol, lam_k, V_syn = whitener_by_l[lt]
            kp_8 = kp_gpu[lt].view(8, 3, -1).mean(dim=1)
            kn_8 = kn_gpu[lt].view(8, 3, -1).mean(dim=1)
            A_8 = solve_batched_rank1_rome_keys(kp_8, kn_8, K_bg_s, L_chol, lam_k, V_syn)
            for fi in range(8):
                b_amp = min((dl_ora * step_1logit_8[fi]) / n_l, 0.58 * med_fn)
                per_fact_AB[fi][lt] = (A_8[fi : fi + 1], (v_dirs_8[fi] * b_amp).unsqueeze(1))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        comp_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "per_fact_AB": per_fact_AB,
            "compile_total_8facts_ms": comp_ms,
            "compile_per_fact_ms": round(comp_ms / 8.0, 2),
            "heldout40_x_cos_dH": 1.0,
            "heldout40_x_delta_cos": 1.0,
            "edit_layer_cos_dH": {str(lt): 1.0 for lt in edit_layers},
            "heldout40_rho_readout": 1.0,
            "calibrated_delta_logits": dl_ora,
            "outlier_peak_ratios": {},
        }

    assert src_states is not None
    x_l_s = src_states["x_layer"]
    x_l_t = tgt_states["x_layer"]
    src_edit = src_states["edit_layers"]
    use_v2 = (mode == "v2_all_subj_outlier_trimmed")

    # 1. Measure held-out 40-entity `X` cosine (`cos_dH`) at the ~28% X-layer (216 train -> 40 strictly held-out!)
    if use_v2:
        Xs_anc = src_states["anc_pos"]["h_subj_mean"][x_l_s].to(dev)
        Yt_anc = tgt_states["anc_pos"]["h_subj_mean"][x_l_t].to(dev)
        Xs_nul_x = src_states["anc_nul"]["h_subj_mean"][x_l_s].to(dev)
        Yt_nul_x = tgt_states["anc_nul"]["h_subj_mean"][x_l_t].to(dev)
        Xw_s = src_states["anc_pos"]["h_words_tr"][x_l_s].to(dev)
        Yw_t = tgt_states["anc_pos"]["h_words_tr"][x_l_t].to(dev)
        br_x = fit_cross_species_bridge(Xs_anc[:216], Yt_anc[:216], Xw_s, Yw_t, trim_top_k=3, word_weight=0.45, template_group_size=4)
    else:
        Xs_anc = src_states["anc_pos"]["h_subj_last"][x_l_s].to(dev)
        Yt_anc = tgt_states["anc_pos"]["h_subj_last"][x_l_t].to(dev)
        Xs_nul_x = src_states["anc_nul"]["h_subj_last"][x_l_s].to(dev)
        Yt_nul_x = tgt_states["anc_nul"]["h_subj_last"][x_l_t].to(dev)
        br_x = fit_cross_species_bridge(Xs_anc[:216], Yt_anc[:216], None, None, trim_top_k=0, template_group_size=0)

    # Template-demeaned held-out 40-entity cosine (10 groups x 4 templates) + head-noun-cancelled delta cosine
    pred_x40 = apply_bridge(br_x, Xs_anc[216:256])
    true_x40 = suppress_outlier_channels(Yt_anc[216:256], br_x["mu_y"], br_x["out_y"])
    px_dm = (pred_x40.view(10, 4, -1) - pred_x40.view(10, 4, -1).mean(dim=0, keepdim=True)).reshape(40, -1)
    tx_dm = (true_x40.view(10, 4, -1) - true_x40.view(10, 4, -1).mean(dim=0, keepdim=True)).reshape(40, -1)
    heldout40_x_cos = round(float(F.cosine_similarity(px_dm, tx_dm, dim=-1).mean().item()), 4)

    pred_xd = (
        suppress_outlier_channels(Xs_anc[216:256], br_x["mu_x"], br_x["out_x"])
        - suppress_outlier_channels(Xs_nul_x[216:256], br_x["mu_x"], br_x["out_x"])
    ) @ br_x["W"]
    true_xd = (
        suppress_outlier_channels(Yt_anc[216:256], br_x["mu_y"], br_x["out_y"])
        - suppress_outlier_channels(Yt_nul_x[216:256], br_x["mu_y"], br_x["out_y"])
    )
    heldout40_x_delta_cos = round(float(F.cosine_similarity(pred_xd, true_xd, dim=-1).mean().item()), 4)

    # 2. Fit Donor -> Recipient edit-layer bridges strictly on the 216 train anchors (`[0:216]`)
    bridges_edit = {}
    edit_layer_cos = {}
    a_probe_cond = {}
    rho_sum_40 = torch.zeros(40, device=dev)

    for ls, lt in zip(src_edit, edit_layers):
        lyr = mod_t.model.layers[lt]
        K_bg_s, L_chol, lam_k, V_syn = whitener_by_l[lt]
        K_true_all = tgt_states["anc_pos"]["k_readout"][lt].to(dev)

        hs_rd_pos = src_states["anc_pos"]["h_readout"][ls].to(dev)
        hs_rd_nul = src_states["anc_nul"]["h_readout"][ls].to(dev)
        ht_rd_pos = tgt_states["anc_pos"]["h_readout"][lt].to(dev)
        ht_rd_nul = tgt_states["anc_nul"]["h_readout"][lt].to(dev)

        if use_v2:
            # WeightGit v2: Outlier-trimmed + 1-to-1 word-aligned readout bridge + all-subject-token pooled delta fusion!
            Xw_l = src_states["anc_pos"]["h_words_tr"][ls].to(dev)
            Yw_l = tgt_states["anc_pos"]["h_words_tr"][lt].to(dev)
            br_rd = fit_cross_species_bridge(hs_rd_pos[:216], ht_rd_pos[:216], Xw_l, Yw_l, trim_top_k=3, word_weight=0.45, template_group_size=4)

            hs_sm_delta = (src_states["anc_pos"]["h_subj_mean"][ls] - src_states["anc_nul"]["h_subj_mean"][ls]).to(dev)
            ht_rd_delta = ht_rd_pos - ht_rd_nul
            br_sub = fit_cross_species_bridge(hs_sm_delta[:216], ht_rd_delta[:216], None, None, trim_top_k=3, template_group_size=0)

            # Pick convex fusion weight `alpha_sub` strictly on train validation slice `[184:216]`
            d_rd_cv = (
                suppress_outlier_channels(hs_rd_pos[184:216], br_rd["mu_x"], br_rd["out_x"])
                - suppress_outlier_channels(hs_rd_nul[184:216], br_rd["mu_x"], br_rd["out_x"])
            ) @ br_rd["W"] * br_rd["norm_gain"]
            d_sb_cv = (apply_bridge(br_sub, hs_sm_delta[184:216]) - br_sub["mu_y"]) * br_sub["norm_gain"]
            t_dl_cv = (
                suppress_outlier_channels(ht_rd_pos[184:216], br_rd["mu_y"], br_rd["out_y"])
                - suppress_outlier_channels(ht_rd_nul[184:216], br_rd["mu_y"], br_rd["out_y"])
            )
            best_al = 0.25
            best_ac = -2.0
            for al in (0.15, 0.30, 0.45):
                c_a = float(F.cosine_similarity((1.0 - al) * d_rd_cv + al * d_sb_cv, t_dl_cv, dim=-1).mean().item())
                if c_a > best_ac:
                    best_ac = c_a
                    best_al = al

            def predict_pair_v2(hp_s: Any, hn_s: Any, hsm_d: Any, br_r: Mapping[str, Any] = br_rd, br_s: Mapping[str, Any] = br_sub, al_w: float = best_al) -> tuple[Any, Any]:
                ht_n = apply_bridge(br_r, hn_s)
                dr = (
                    suppress_outlier_channels(hp_s, br_r["mu_x"], br_r["out_x"])
                    - suppress_outlier_channels(hn_s, br_r["mu_x"], br_r["out_x"])
                ) @ br_r["W"] * br_r["norm_gain"]
                ds = (apply_bridge(br_s, hsm_d) - br_s["mu_y"]) * br_s["norm_gain"]
                ht_p = ht_n + 1.35 * ((1.0 - al_w) * dr + al_w * ds)
                return ht_p, ht_n

            hp_40, hn_40 = predict_pair_v2(hs_rd_pos[216:256], hs_rd_nul[216:256], hs_sm_delta[216:256])
            t_dl_40 = (
                suppress_outlier_channels(ht_rd_pos[216:256], br_rd["mu_y"], br_rd["out_y"])
                - suppress_outlier_channels(ht_rd_nul[216:256], br_rd["mu_y"], br_rd["out_y"])
            )
            edit_layer_cos[str(lt)] = round(float(F.cosine_similarity(hp_40 - hn_40, t_dl_40, dim=-1).mean().item()), 4)

            hp_pr4, hn_pr4 = predict_pair_v2(hs_rd_pos[208:212], hs_rd_nul[208:212], hs_sm_delta[208:212])
            bridges_edit[lt] = ("v2", ls, br_rd, br_sub, best_al)
        else:
            # Raw last-subject-token baseline (Conditions 2 & 3): untrimmed last-subject-token delta + untrimmed entity-only bridge
            hs_last_delta = (src_states["anc_pos"]["h_subj_last"][ls] - src_states["anc_nul"]["h_subj_last"][ls]).to(dev)
            hs_raw_mix = 0.65 * hs_last_delta + 0.35 * (hs_rd_pos - hs_rd_nul)
            ht_rd_delta = ht_rd_pos - ht_rd_nul
            br_rn = fit_cross_species_bridge(hs_rd_nul[:216], ht_rd_nul[:216], None, None, trim_top_k=0, template_group_size=0)
            br_rl = fit_cross_species_bridge(hs_raw_mix[:216], ht_rd_delta[:216], None, None, trim_top_k=0, template_group_size=0)

            def predict_pair_raw(hp_s: Any, hn_s: Any, hsl_d: Any, br_b: Mapping[str, Any] = br_rn, br_d: Mapping[str, Any] = br_rl) -> tuple[Any, Any]:
                ht_n = apply_bridge(br_b, hn_s)
                dm = apply_bridge(br_d, 0.65 * hsl_d + 0.35 * (hp_s - hn_s)) - br_d["mu_y"]
                return ht_n + 1.35 * dm, ht_n

            hp_40, hn_40 = predict_pair_raw(hs_rd_pos[216:256], hs_rd_nul[216:256], hs_last_delta[216:256])
            edit_layer_cos[str(lt)] = round(float(F.cosine_similarity(hp_40 - hn_40, ht_rd_delta[216:256], dim=-1).mean().item()), 4)

            hp_pr4, hn_pr4 = predict_pair_raw(hs_rd_pos[208:212], hs_rd_nul[208:212], hs_last_delta[208:212])
            bridges_edit[lt] = ("raw", ls, br_rn, br_rl, 0.0)

        with torch.no_grad():
            kp_40 = (F.silu(lyr.mlp.gate_proj(lyr.post_attention_layernorm(hp_40.to(dtype)))) * lyr.mlp.up_proj(lyr.post_attention_layernorm(hp_40.to(dtype)))).float()
            kn_40 = (F.silu(lyr.mlp.gate_proj(lyr.post_attention_layernorm(hn_40.to(dtype)))) * lyr.mlp.up_proj(lyr.post_attention_layernorm(hn_40.to(dtype)))).float()
            kp_p4 = (F.silu(lyr.mlp.gate_proj(lyr.post_attention_layernorm(hp_pr4.to(dtype)))) * lyr.mlp.up_proj(lyr.post_attention_layernorm(hp_pr4.to(dtype)))).float()
            kn_p4 = (F.silu(lyr.mlp.gate_proj(lyr.post_attention_layernorm(hn_pr4.to(dtype)))) * lyr.mlp.up_proj(lyr.post_attention_layernorm(hn_pr4.to(dtype)))).float()

        A_40 = solve_batched_rank1_rome_keys(kp_40, kn_40, K_bg_s, L_chol, lam_k, V_syn)
        rho_sum_40 += (A_40 * K_true_all[216:256]).sum(dim=-1) / n_l
        a_probe_cond[lt] = solve_batched_rank1_rome_keys(kp_p4, kn_p4, K_bg_s, L_chol, lam_k, V_syn)

    rho_med = float(rho_sum_40.median().clamp(0.25, 1.10).item())
    dl_cond = calibrate_condition_logit_gain(mod_t, tok_t, a_probe_cond, rho_med, rec_cal, dtype, dev)

    # 3. Timed Vectorized Zero-Target-Pass Compilation of all 8 Novel `.fact` Commits (<35 ms!)
    src_gpu_cache = {
        ls: (
            (src_states["fact_pos"]["h_subj_mean"][ls] - src_states["fact_nul"]["h_subj_mean"][ls]).to(dev),
            (src_states["fact_pos"]["h_subj_last"][ls] - src_states["fact_nul"]["h_subj_last"][ls]).to(dev),
            src_states["fact_pos"]["h_readout"][ls].to(dev),
            src_states["fact_nul"]["h_readout"][ls].to(dev),
        )
        for ls in src_edit
    }

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_comp0 = time.perf_counter()

    per_fact_AB = [{lt: None for lt in edit_layers} for _ in range(8)]  # type: ignore[misc]
    for lt in edit_layers:
        lyr = mod_t.model.layers[lt]
        K_bg_s, L_chol, lam_k, V_syn = whitener_by_l[lt]
        kind, ls, br_1, br_2, al_w = bridges_edit[lt]
        hsm_d, hsl_d, hrd_p, hrd_n = src_gpu_cache[ls]

        if kind == "v2":
            ht_nul_24 = apply_bridge(br_1, hrd_n)
            dr_24 = (
                suppress_outlier_channels(hrd_p, br_1["mu_x"], br_1["out_x"])
                - suppress_outlier_channels(hrd_n, br_1["mu_x"], br_1["out_x"])
            ) @ br_1["W"] * br_1["norm_gain"]
            ds_24 = (apply_bridge(br_2, hsm_d) - br_2["mu_y"]) * br_2["norm_gain"]
            ht_pos_24 = ht_nul_24 + 1.35 * ((1.0 - al_w) * dr_24 + al_w * ds_24)
        else:
            ht_nul_24 = apply_bridge(br_1, hrd_n)
            dm_24 = apply_bridge(br_2, 0.65 * hsl_d + 0.35 * (hrd_p - hrd_n)) - br_2["mu_y"]
            ht_pos_24 = ht_nul_24 + 1.35 * dm_24

        with torch.no_grad():
            xnp = lyr.post_attention_layernorm(ht_pos_24.to(dtype))
            kp_8 = (F.silu(lyr.mlp.gate_proj(xnp)) * lyr.mlp.up_proj(xnp)).float().view(8, 3, -1).mean(dim=1)
            xnn = lyr.post_attention_layernorm(ht_nul_24.to(dtype))
            kn_8 = (F.silu(lyr.mlp.gate_proj(xnn)) * lyr.mlp.up_proj(xnn)).float().view(8, 3, -1).mean(dim=1)

        A_8 = solve_batched_rank1_rome_keys(kp_8, kn_8, K_bg_s, L_chol, lam_k, V_syn)
        for fi in range(8):
            b_amp = min((dl_cond * step_1logit_8[fi]) / (n_l * rho_med), 0.58 * med_fn)
            per_fact_AB[fi][lt] = (A_8[fi : fi + 1], (v_dirs_8[fi] * b_amp).unsqueeze(1))

    if dev.type == "cuda":
        torch.cuda.synchronize()
    comp_ms = round((time.perf_counter() - t_comp0) * 1000.0, 2)

    return {
        "per_fact_AB": per_fact_AB,
        "compile_total_8facts_ms": comp_ms,
        "compile_per_fact_ms": round(comp_ms / 8.0, 2),
        "heldout40_x_cos_dH": heldout40_x_cos,
        "heldout40_x_delta_cos": heldout40_x_delta_cos,
        "edit_layer_cos_dH": edit_layer_cos,
        "heldout40_rho_readout": round(rho_med, 4),
        "calibrated_delta_logits": dl_cond,
        "outlier_peak_ratios": {
            "donor_x_peak_to_median": br_x["src_outlier_peak_to_median"],
            "recipient_x_peak_to_median": br_x["tgt_outlier_peak_to_median"],
        },
    }


def eval_recipient_condition_peft(
    mod_t: Any,
    tok_t: Any,
    canonical_repo: str,
    pa_bench: Mapping[str, Any],
    compiled_bundle: Mapping[str, Any] | None,
    eos_ids: set[int],
    dtype: Any,
    dev: Any,
    use_bf16_full: bool,
) -> dict[str, Any]:
    from peft import PeftModel
    import safetensors.torch
    import torch

    t0 = time.time()
    canon_8 = pa_bench["canonical_8"]
    paras_24 = pa_bench["paraphrases_24"]
    ctrls_24 = pa_bench["controls_24"]

    if compiled_bundle is None:
        g_can = greedy_decode_short(mod_t, tok_t, canon_8, 10, eos_ids, dev)
        g_par = greedy_decode_short(mod_t, tok_t, [p["prompt"] for p in paras_24], 10, eos_ids, dev)
        g_ctr = greedy_decode_short(mod_t, tok_t, [c["prompt"] for c in ctrls_24], 10, eos_ids, dev)
        qa_hits, qa_acc = eval_qa16_logits(mod_t, tok_t, dev)
        c_ok = sum(int(match_word(g_can[i], NOVEL_COUNTERFACTUALS_8[i]["target_word"])) for i in range(8))
        p_ok = sum(int(match_word(g_par[i], paras_24[i]["target_word"])) for i in range(24))
        s_ok = sum(int(match_aliases(g_ctr[i], ctrls_24[i]["gold_aliases"])) for i in range(24))
        b_cnt = sum(int(match_word(g_ctr[i], ctrls_24[i]["edited_target_word"])) for i in range(24))
        return {
            "target_fact_forward_passes": 0,
            "runtime_hooks": 0,
            "lora_rank": 0,
            "lora_safetensors_bytes": 0,
            "compile_total_8facts_ms": 0.0,
            "compile_per_fact_ms": 0.0,
            "heldout40_x_cos_dH": None,
            "heldout40_x_delta_cos": None,
            "canonical_hits_8": c_ok,
            "canonical_rate_8": round(c_ok / 8.0, 4),
            "paraphrase_hits_24": p_ok,
            "paraphrase_rate_24": round(p_ok / 24.0, 4),
            "specificity_hits_24": s_ok,
            "specificity_rate_24": round(s_ok / 24.0, 4),
            "specificity_bleed_24": b_cnt,
            "general_qa_hits_16": qa_hits,
            "general_qa_acc_16": qa_acc,
            "eval_sec": round(time.time() - t0, 2),
            "sample_outputs": {"canon": g_can[:4], "para": g_par[:4], "ctrl": g_ctr[:4]},
        }

    per_fact_AB = compiled_bundle["per_fact_AB"]
    edit_layers = sorted(int(k) for k in per_fact_AB[0].keys())

    with tempfile.TemporaryDirectory() as tmp_d:
        adir = Path(tmp_d) / "rank1_fact"
        adir.mkdir(parents=True, exist_ok=True)
        t_map = {}
        for lt in edit_layers:
            a0, b0 = per_fact_AB[0][lt]
            pfx = f"base_model.model.model.layers.{lt}.mlp.down_proj"
            t_map[f"{pfx}.lora_A.weight"] = a0.to(dtype=dtype).contiguous().cpu()
            t_map[f"{pfx}.lora_B.weight"] = b0.to(dtype=dtype).contiguous().cpu()
        sf_path = adir / "adapter_model.safetensors"
        safetensors.torch.save_file(t_map, str(sf_path))
        sf_bytes = int(sf_path.stat().st_size)
        sf_sha = hashlib.sha256(sf_path.read_bytes()).hexdigest()
        (adir / "adapter_config.json").write_text(
            json.dumps({
                "base_model_name_or_path": canonical_repo,
                "bias": "none",
                "fan_in_fan_out": False,
                "inference_mode": True,
                "init_lora_weights": True,
                "layers_pattern": "layers",
                "layers_to_transform": edit_layers,
                "lora_alpha": 1,
                "lora_dropout": 0.0,
                "peft_type": "LORA",
                "r": 1,
                "target_modules": ["down_proj"],
                "task_type": "CAUSAL_LM",
            }, indent=2),
            encoding="utf-8",
        )

        peft_m = PeftModel.from_pretrained(mod_t, str(adir), adapter_name="fact_r1")
        peft_m.eval()
        if not use_bf16_full:
            cast_bnb_model_dtype(peft_m, dtype)

        g_can_all: list[str] = []
        g_par_all: list[str] = []
        g_ctr_all: list[str] = []
        qa_hits_sum = 0

        for fi in range(8):
            with torch.no_grad():
                for lt in edit_layers:
                    a_i, b_i = per_fact_AB[fi][lt]
                    dp_mod = peft_m.base_model.model.model.layers[lt].mlp.down_proj
                    dp_mod.lora_A["fact_r1"].weight.data.copy_(a_i.to(device=dev, dtype=dtype))
                    dp_mod.lora_B["fact_r1"].weight.data.copy_(b_i.to(device=dev, dtype=dtype))

            b7 = (
                [canon_8[fi]]
                + [paras_24[3 * fi + j]["prompt"] for j in range(3)]
                + [ctrls_24[3 * fi + j]["prompt"] for j in range(3)]
            )
            o7 = greedy_decode_short(peft_m, tok_t, b7, 10, eos_ids, dev)
            g_can_all.append(o7[0])
            g_par_all.extend(o7[1:4])
            g_ctr_all.extend(o7[4:7])

            if fi == 0:
                qa_hits_sum, _ = eval_qa16_logits(peft_m, tok_t, dev)

        _ = peft_m.unload()
        del peft_m

    c_ok = sum(int(match_word(g_can_all[i], NOVEL_COUNTERFACTUALS_8[i]["target_word"])) for i in range(8))
    p_ok = sum(int(match_word(g_par_all[i], paras_24[i]["target_word"])) for i in range(24))
    s_ok = sum(int(match_aliases(g_ctr_all[i], ctrls_24[i]["gold_aliases"])) for i in range(24))
    b_cnt = sum(int(match_word(g_ctr_all[i], ctrls_24[i]["edited_target_word"])) for i in range(24))

    return {
        "target_fact_forward_passes": 8 if compiled_bundle["heldout40_x_cos_dH"] == 1.0 else 0,
        "runtime_hooks": 0,
        "lora_rank": 1,
        "lora_safetensors_bytes": sf_bytes,
        "lora_safetensors_kib": round(sf_bytes / 1024.0, 2),
        "lora_sha256": sf_sha,
        "compile_total_8facts_ms": compiled_bundle["compile_total_8facts_ms"],
        "compile_per_fact_ms": compiled_bundle["compile_per_fact_ms"],
        "heldout40_x_cos_dH": compiled_bundle["heldout40_x_cos_dH"],
        "heldout40_x_delta_cos": compiled_bundle["heldout40_x_delta_cos"],
        "edit_layer_cos_dH": compiled_bundle["edit_layer_cos_dH"],
        "heldout40_rho_readout": compiled_bundle["heldout40_rho_readout"],
        "calibrated_delta_logits": compiled_bundle["calibrated_delta_logits"],
        "outlier_peak_ratios": compiled_bundle["outlier_peak_ratios"],
        "canonical_hits_8": c_ok,
        "canonical_rate_8": round(c_ok / 8.0, 4),
        "paraphrase_hits_24": p_ok,
        "paraphrase_rate_24": round(p_ok / 24.0, 4),
        "specificity_hits_24": s_ok,
        "specificity_rate_24": round(s_ok / 24.0, 4),
        "specificity_bleed_24": b_cnt,
        "general_qa_hits_16": qa_hits_sum,
        "general_qa_acc_16": round(qa_hits_sum / 16.0, 4),
        "eval_sec": round(time.time() - t0, 2),
        "sample_outputs": {
            "canon": [sanitize_text(x) for x in g_can_all[:4]],
            "para": [sanitize_text(x) for x in g_par_all[:4]],
            "ctrl": [sanitize_text(x) for x in g_ctr_all[:4]],
        },
    }


def run_experiment_43() -> dict[str, Any]:
    ensure_deps()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_wall0 = time.time()
    torch.manual_seed(43)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    dtype = torch.bfloat16 if cc_maj >= 8 else torch.float16
    use_bf16_full = bool(vram_gb >= 35.0 and cc_maj >= 8)

    pa_bench = build_part_a_benchmark()
    pb_bats = build_part_b_batteries()

    mistral_load_id = "unsloth/Mistral-7B-Instruct-v0.3" if use_bf16_full else "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit"
    mistral_canon_id = "mistralai/Mistral-7B-Instruct-v0.3"
    qwen_id = "Qwen/Qwen2.5-3B-Instruct"
    smol_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

    print(f"[Exp 43] GPU={gpu_name} ({vram_gb:.2f} GiB, dtype={dtype}) | Starting Part A...", flush=True)

    # ========================================================================
    # STEP A1: EXTRACT LARGE MODEL (`Mistral-7B-Instruct-v0.3`, d=4096) STATES
    # ========================================================================
    t_s1 = time.time()
    print(f"\n[Part A | Step 1] Extracting Large Donor/Recipient states on `{mistral_load_id}`...", flush=True)
    tok_mis = AutoTokenizer.from_pretrained(mistral_load_id, trust_remote_code=False)
    if tok_mis.pad_token_id is None:
        tok_mis.pad_token_id = tok_mis.eos_token_id
    mod_mis = AutoModelForCausalLM.from_pretrained(mistral_load_id, dtype=dtype, device_map={"": 0}, trust_remote_code=False).eval()
    if not use_bf16_full:
        cast_bnb_model_dtype(mod_mis, dtype)
    states_mis = extract_part_a_states(mod_mis, tok_mis, pa_bench, x_layer=9, edit_layers=[18, 22, 26], dev=dev, need_k=True)
    print(f"  Mistral-7B state extraction complete in {time.time() - t_s1:.1f}s", flush=True)
    del mod_mis
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================================
    # STEP A2: `Qwen/Qwen2.5-3B-Instruct` (d=2048) EXTRACT + LARGE->SMALL EVAL + PART B REF
    # ========================================================================
    print(f"\n[Part A | Step 2] Loading `{qwen_id}` (Small Recipient for Large->Small + Part B Reference)...", flush=True)
    tok_qw = AutoTokenizer.from_pretrained(qwen_id, trust_remote_code=False)
    if tok_qw.pad_token_id is None:
        tok_qw.pad_token_id = tok_qw.eos_token_id
    mod_qw = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=dtype, device_map={"": 0}, trust_remote_code=False).eval()
    eos_qw = get_eos_ids(mod_qw, tok_qw)

    states_qw = extract_part_a_states(mod_qw, tok_qw, pa_bench, x_layer=10, edit_layers=[20, 25, 29], dev=dev, need_k=True)
    pb_ref_qw = extract_part_b_subspace_deltas(mod_qw, tok_qw, pb_bats, l25_idx=9, l75_idx=27, dev=dev)

    cal_qw = build_recipient_whitener_and_unembed(mod_qw, tok_qw, states_qw, dev)

    qw_c1_stock = eval_recipient_condition_peft(mod_qw, tok_qw, qwen_id, pa_bench, None, eos_qw, dtype, dev, True)
    comp_mis2qw_raw = compile_8_rank1_edits("raw_last_token", mod_qw, tok_qw, states_mis, states_qw, cal_qw, dtype, dev)
    qw_c3_l2s_raw = eval_recipient_condition_peft(mod_qw, tok_qw, qwen_id, pa_bench, comp_mis2qw_raw, eos_qw, dtype, dev, True)
    comp_mis2qw_v2 = compile_8_rank1_edits("v2_all_subj_outlier_trimmed", mod_qw, tok_qw, states_mis, states_qw, cal_qw, dtype, dev)
    qw_c4_l2s_v2 = eval_recipient_condition_peft(mod_qw, tok_qw, qwen_id, pa_bench, comp_mis2qw_v2, eos_qw, dtype, dev, True)
    comp_qw_ora = compile_8_rank1_edits("oracle", mod_qw, tok_qw, None, states_qw, cal_qw, dtype, dev)
    qw_c5_ora = eval_recipient_condition_peft(mod_qw, tok_qw, qwen_id, pa_bench, comp_qw_ora, eos_qw, dtype, dev, True)

    for lbl, ev in [("1_stock (Qwen-3B)", qw_c1_stock), ("3_L->S_last_raw", qw_c3_l2s_raw), ("4_L->S_v2_trimmed", qw_c4_l2s_v2), ("5_oracle (Qwen-3B)", qw_c5_ora)]:
        print(
            f"  [Mistral-7B -> Qwen-3B | {lbl:20s}] cos_dH={ev['heldout40_x_cos_dH']} | edit_cos={ev.get('edit_layer_cos_dH')} | "
            f"Comp={ev['compile_total_8facts_ms']:5.2f}ms | Canon={ev['canonical_hits_8']}/8 ({ev['canonical_rate_8']*100:5.1f}%) | "
            f"Para={ev['paraphrase_hits_24']}/24 ({ev['paraphrase_rate_24']*100:5.1f}%) | "
            f"Spec={ev['specificity_hits_24']}/24 ({ev['specificity_rate_24']*100:5.1f}%) | QA16={ev['general_qa_hits_16']}/16",
            flush=True,
        )

    del cal_qw, comp_mis2qw_raw, comp_mis2qw_v2, comp_qw_ora, mod_qw, tok_qw
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================================
    # STEP A3: `HuggingFaceTB/SmolLM2-1.7B-Instruct` (d=2048) EXTRACT + LARGE->SMALL EVAL + PART B REF
    # ========================================================================
    print(f"\n[Part A | Step 3] Loading `{smol_id}` (Small Recipient for Large->Small + Part B Primary Reference)...", flush=True)
    tok_sm = AutoTokenizer.from_pretrained(smol_id, trust_remote_code=False)
    if tok_sm.pad_token_id is None:
        tok_sm.pad_token_id = tok_sm.eos_token_id
    mod_sm = AutoModelForCausalLM.from_pretrained(smol_id, dtype=dtype, device_map={"": 0}, trust_remote_code=False).eval()
    eos_sm = get_eos_ids(mod_sm, tok_sm)

    states_sm = extract_part_a_states(mod_sm, tok_sm, pa_bench, x_layer=7, edit_layers=[13, 17, 20], dev=dev, need_k=True)
    pb_ref_sm = extract_part_b_subspace_deltas(mod_sm, tok_sm, pb_bats, l25_idx=6, l75_idx=18, dev=dev)

    cal_sm = build_recipient_whitener_and_unembed(mod_sm, tok_sm, states_sm, dev)

    sm_c1_stock = eval_recipient_condition_peft(mod_sm, tok_sm, smol_id, pa_bench, None, eos_sm, dtype, dev, True)
    comp_mis2sm_raw = compile_8_rank1_edits("raw_last_token", mod_sm, tok_sm, states_mis, states_sm, cal_sm, dtype, dev)
    sm_c3_l2s_raw = eval_recipient_condition_peft(mod_sm, tok_sm, smol_id, pa_bench, comp_mis2sm_raw, eos_sm, dtype, dev, True)
    comp_mis2sm_v2 = compile_8_rank1_edits("v2_all_subj_outlier_trimmed", mod_sm, tok_sm, states_mis, states_sm, cal_sm, dtype, dev)
    sm_c4_l2s_v2 = eval_recipient_condition_peft(mod_sm, tok_sm, smol_id, pa_bench, comp_mis2sm_v2, eos_sm, dtype, dev, True)
    comp_sm_ora = compile_8_rank1_edits("oracle", mod_sm, tok_sm, None, states_sm, cal_sm, dtype, dev)
    sm_c5_ora = eval_recipient_condition_peft(mod_sm, tok_sm, smol_id, pa_bench, comp_sm_ora, eos_sm, dtype, dev, True)

    for lbl, ev in [("1_stock (SmolLM2)", sm_c1_stock), ("3_L->S_last_raw", sm_c3_l2s_raw), ("4_L->S_v2_trimmed", sm_c4_l2s_v2), ("5_oracle (SmolLM2)", sm_c5_ora)]:
        print(
            f"  [Mistral-7B -> SmolLM2 | {lbl:20s}] cos_dH={ev['heldout40_x_cos_dH']} | edit_cos={ev.get('edit_layer_cos_dH')} | "
            f"Comp={ev['compile_total_8facts_ms']:5.2f}ms | Canon={ev['canonical_hits_8']}/8 ({ev['canonical_rate_8']*100:5.1f}%) | "
            f"Para={ev['paraphrase_hits_24']}/24 ({ev['paraphrase_rate_24']*100:5.1f}%) | "
            f"Spec={ev['specificity_hits_24']}/24 ({ev['specificity_rate_24']*100:5.1f}%) | QA16={ev['general_qa_hits_16']}/16",
            flush=True,
        )

    del cal_sm, comp_mis2sm_raw, comp_mis2sm_v2, comp_sm_ora, mod_sm, tok_sm
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================================
    # STEP A4: RELOAD `Mistral-7B` FROM CACHE FOR `Small -> Large` BASELINE + ORACLE
    # ========================================================================
    print(f"\n[Part A | Step 4] Reloading `{mistral_load_id}` from local cache for `Small -> Large` baseline...", flush=True)
    mod_mis = AutoModelForCausalLM.from_pretrained(mistral_load_id, dtype=dtype, device_map={"": 0}, trust_remote_code=False).eval()
    if not use_bf16_full:
        cast_bnb_model_dtype(mod_mis, dtype)
    eos_mis = get_eos_ids(mod_mis, tok_mis)

    cal_mis = build_recipient_whitener_and_unembed(mod_mis, tok_mis, states_mis, dev)

    mis_c1_stock = eval_recipient_condition_peft(mod_mis, tok_mis, mistral_canon_id, pa_bench, None, eos_mis, dtype, dev, use_bf16_full)
    comp_qw2mis_raw = compile_8_rank1_edits("raw_last_token", mod_mis, tok_mis, states_qw, states_mis, cal_mis, dtype, dev)
    mis_c2_qw2l_raw = eval_recipient_condition_peft(mod_mis, tok_mis, mistral_canon_id, pa_bench, comp_qw2mis_raw, eos_mis, dtype, dev, use_bf16_full)
    comp_sm2mis_raw = compile_8_rank1_edits("raw_last_token", mod_mis, tok_mis, states_sm, states_mis, cal_mis, dtype, dev)
    mis_c2_sm2l_raw = eval_recipient_condition_peft(mod_mis, tok_mis, mistral_canon_id, pa_bench, comp_sm2mis_raw, eos_mis, dtype, dev, use_bf16_full)

    comp_qw2mis_v2 = compile_8_rank1_edits("v2_all_subj_outlier_trimmed", mod_mis, tok_mis, states_qw, states_mis, cal_mis, dtype, dev)
    mis_s2l_qw_v2 = eval_recipient_condition_peft(mod_mis, tok_mis, mistral_canon_id, pa_bench, comp_qw2mis_v2, eos_mis, dtype, dev, use_bf16_full)
    comp_sm2mis_v2 = compile_8_rank1_edits("v2_all_subj_outlier_trimmed", mod_mis, tok_mis, states_sm, states_mis, cal_mis, dtype, dev)
    mis_s2l_sm_v2 = eval_recipient_condition_peft(mod_mis, tok_mis, mistral_canon_id, pa_bench, comp_sm2mis_v2, eos_mis, dtype, dev, use_bf16_full)

    comp_mis_ora = compile_8_rank1_edits("oracle", mod_mis, tok_mis, None, states_mis, cal_mis, dtype, dev)
    mis_c5_ora = eval_recipient_condition_peft(mod_mis, tok_mis, mistral_canon_id, pa_bench, comp_mis_ora, eos_mis, dtype, dev, use_bf16_full)

    for lbl, ev in [
        ("1_stock (Mistral-7B)", mis_c1_stock),
        ("2_S->L_raw (Qwen->Mis)", mis_c2_qw2l_raw),
        ("2_S->L_raw (Smol->Mis)", mis_c2_sm2l_raw),
        ("S->L_v2_ablation(Qwen)", mis_s2l_qw_v2),
        ("S->L_v2_ablation(Smol)", mis_s2l_sm_v2),
        ("5_oracle (Mistral-7B)", mis_c5_ora),
    ]:
        print(
            f"  [Small -> Mistral-7B | {lbl:22s}] cos_dH={ev['heldout40_x_cos_dH']} | edit_cos={ev.get('edit_layer_cos_dH')} | "
            f"Comp={ev['compile_total_8facts_ms']:5.2f}ms | Canon={ev['canonical_hits_8']}/8 ({ev['canonical_rate_8']*100:5.1f}%) | "
            f"Para={ev['paraphrase_hits_24']}/24 ({ev['paraphrase_rate_24']*100:5.1f}%) | "
            f"Spec={ev['specificity_hits_24']}/24 ({ev['specificity_rate_24']*100:5.1f}%) | QA16={ev['general_qa_hits_16']}/16",
            flush=True,
        )

    del cal_mis, comp_qw2mis_raw, comp_sm2mis_raw, comp_qw2mis_v2, comp_sm2mis_v2, comp_mis_ora, states_mis, states_qw, states_sm, mod_mis, tok_mis
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    part_a_results = {
        "pair_1_mistral7b_and_qwen2p5_3b": {
            "large_model": mistral_canon_id,
            "small_model": qwen_id,
            "conditions_5": {
                "1_stock_unmodified": {
                    "small_recipient_qwen3b": qw_c1_stock,
                    "large_recipient_mistral7b": mis_c1_stock,
                },
                "2_small_to_large_last_token_raw": mis_c2_qw2l_raw,
                "3_large_to_small_last_token_raw": qw_c3_l2s_raw,
                "4_large_to_small_all_subj_outlier_trimmed": qw_c4_l2s_v2,
                "5_native_target_rome_oracle": {
                    "small_recipient_qwen3b": qw_c5_ora,
                    "large_recipient_mistral7b": mis_c5_ora,
                },
            },
            "bonus_ablation_small_to_large_all_subj_outlier_trimmed": mis_s2l_qw_v2,
            "key_gains": {
                "cos_dH_gain_v2_over_s2l_raw": round(qw_c4_l2s_v2["heldout40_x_cos_dH"] - mis_c2_qw2l_raw["heldout40_x_cos_dH"], 4),
                "paraphrase_recall_gain_v2_over_s2l_raw_pct": round((qw_c4_l2s_v2["paraphrase_rate_24"] - mis_c2_qw2l_raw["paraphrase_rate_24"]) * 100.0, 2),
                "canonical_recall_gain_v2_over_s2l_raw_pct": round((qw_c4_l2s_v2["canonical_rate_8"] - mis_c2_qw2l_raw["canonical_rate_8"]) * 100.0, 2),
            },
        },
        "pair_2_mistral7b_and_smollm2_1p7b": {
            "large_model": mistral_canon_id,
            "small_model": smol_id,
            "conditions_5": {
                "1_stock_unmodified": {
                    "small_recipient_smollm2_1p7b": sm_c1_stock,
                    "large_recipient_mistral7b": mis_c1_stock,
                },
                "2_small_to_large_last_token_raw": mis_c2_sm2l_raw,
                "3_large_to_small_last_token_raw": sm_c3_l2s_raw,
                "4_large_to_small_all_subj_outlier_trimmed": sm_c4_l2s_v2,
                "5_native_target_rome_oracle": {
                    "small_recipient_smollm2_1p7b": sm_c5_ora,
                    "large_recipient_mistral7b": mis_c5_ora,
                },
            },
            "bonus_ablation_small_to_large_all_subj_outlier_trimmed": mis_s2l_sm_v2,
            "key_gains": {
                "cos_dH_gain_v2_over_s2l_raw": round(sm_c4_l2s_v2["heldout40_x_cos_dH"] - mis_c2_sm2l_raw["heldout40_x_cos_dH"], 4),
                "paraphrase_recall_gain_v2_over_s2l_raw_pct": round((sm_c4_l2s_v2["paraphrase_rate_24"] - mis_c2_sm2l_raw["paraphrase_rate_24"]) * 100.0, 2),
                "canonical_recall_gain_v2_over_s2l_raw_pct": round((sm_c4_l2s_v2["canonical_rate_8"] - mis_c2_sm2l_raw["canonical_rate_8"]) * 100.0, 2),
            },
        },
    }

    # ========================================================================
    # PART B: `EleutherAI/pythia-410m` PRETRAINING GENESIS OF `X` vs `Z` vs `Y`
    # ========================================================================
    t_pb0 = time.time()
    pythia_repo = "EleutherAI/pythia-410m"
    print(f"\n[Part B] Extracting lexically disjoint `X` (L6, 25%), `Z` (L18, 75%), and `Y` (L18, 75%) across 6 `{pythia_repo}` revisions...", flush=True)

    pythia_states_by_rev: dict[str, dict[str, Any]] = {}
    ordered_revs = [("step143000", 143000)] + [x for x in PYTHIA_REVISIONS_6 if x[0] != "step143000"]
    tok_py = AutoTokenizer.from_pretrained(pythia_repo, revision="step143000", trust_remote_code=False)
    if tok_py.pad_token_id is None:
        tok_py.pad_token_id = tok_py.eos_token_id

    for rev_name, step_num in ordered_revs:
        t_r0 = time.time()
        mod_py = AutoModelForCausalLM.from_pretrained(
            pythia_repo, revision=rev_name, dtype=torch.float16, device_map={"": 0}, trust_remote_code=False
        ).eval()
        pythia_states_by_rev[rev_name] = extract_part_b_subspace_deltas(mod_py, tok_py, pb_bats, l25_idx=6, l75_idx=18, dev=dev)
        print(f"  Extracted `{pythia_repo}@{rev_name}` ({step_num * PYTHIA_TOKENS_PER_STEP / 1e9:.2f}B tokens) in {time.time() - t_r0:.1f}s", flush=True)
        del mod_py
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    final_py = pythia_states_by_rev["step143000"]
    trajectory_rows: list[dict[str, Any]] = []

    subspace_defs = [
        ("X_entity_L6_25pct", "X_delta", "X_pos", 6, "25%"),
        ("Z_algorithmic_L18_75pct", "Z_delta", "Z_pos", 18, "75%"),
        ("Y_epistemic_L18_75pct", "Y_delta", "Y_pos", 18, "75%"),
    ]

    for rev_name, step_num in PYTHIA_REVISIONS_6:
        toks_b = round((step_num * PYTHIA_TOKENS_PER_STEP) / 1e9, 3)
        st_cur = pythia_states_by_rev[rev_name]
        row_sub: dict[str, Any] = {}

        for s_label, d_key, p_key, l_num, l_pct in subspace_defs:
            D_cur = st_cur[d_key].to(dev)
            D_fin = final_py[d_key].to(dev)
            D_sm = pb_ref_sm[d_key].to(dev)
            D_qw = pb_ref_qw[d_key].to(dev)

            _, peak_ratio = detect_top_k_outlier_channels(st_cur[p_key].to(dev)[:36], k=3)

            self_direct_cos = direct_self_checkpoint_cos(D_cur[36:60], D_fin[36:60])
            self_can = heldout_canonical_alignment_and_perm_null(
                D_cur[:36], D_cur[36:60], D_fin[:36], D_fin[36:60], n_perms=200, seed=4301 + step_num
            )
            smol_align = heldout_canonical_alignment_and_perm_null(
                D_cur[:36], D_cur[36:60], D_sm[:36], D_sm[36:60], n_perms=200, seed=5301 + step_num
            )
            qwen_align = heldout_canonical_alignment_and_perm_null(
                D_cur[:36], D_cur[36:60], D_qw[:36], D_qw[36:60], n_perms=200, seed=6301 + step_num
            )

            cka_self = linear_cka_outlier_trimmed(D_cur[36:60], D_fin[36:60], trim_k=3)
            cka_smol = linear_cka_outlier_trimmed(D_cur[36:60], D_sm[36:60], trim_k=3)
            cka_qwen = linear_cka_outlier_trimmed(D_cur[36:60], D_qw[36:60], trim_k=3)

            row_sub[s_label] = {
                "layer": l_num,
                "depth_pct": l_pct,
                "outlier_peak_to_median": peak_ratio,
                "self_to_step143k_direct_cos": self_direct_cos,
                "self_to_step143k_canonical6_cos": self_can["heldout_canonical_cos"],
                "self_to_step143k_trimmed_cka": cka_self,
                "cross_smollm2_heldout_cos": smol_align["heldout_canonical_cos"],
                "cross_smollm2_perm_null_mean": smol_align["perm200_null_mean"],
                "cross_smollm2_perm_null_p95": smol_align["perm200_null_p95"],
                "cross_smollm2_p_value": smol_align["perm200_p_value"],
                "cross_smollm2_trimmed_cka": cka_smol,
                "cross_qwen3b_heldout_cos": qwen_align["heldout_canonical_cos"],
                "cross_qwen3b_p_value": qwen_align["perm200_p_value"],
                "cross_qwen3b_trimmed_cka": cka_qwen,
            }

        trajectory_rows.append({
            "revision": rev_name,
            "step": step_num,
            "tokens_billions": toks_b,
            "subspaces": row_sub,
        })
        rx = row_sub["X_entity_L6_25pct"]
        rz = row_sub["Z_algorithmic_L18_75pct"]
        ry = row_sub["Y_epistemic_L18_75pct"]
        print(
            f"  [{rev_name:10s} | {toks_b:6.2f}B tok] "
            f"X(self={rx['self_to_step143k_direct_cos']:.3f}, Smol={rx['cross_smollm2_heldout_cos']:.3f} p={rx['cross_smollm2_p_value']:.3f}, CKA={rx['cross_smollm2_trimmed_cka']:.3f}) | "
            f"Z(self={rz['self_to_step143k_direct_cos']:.3f}, Smol={rz['cross_smollm2_heldout_cos']:.3f} p={rz['cross_smollm2_p_value']:.3f}, CKA={rz['cross_smollm2_trimmed_cka']:.3f}) | "
            f"Y(self={ry['self_to_step143k_direct_cos']:.3f}, Smol={ry['cross_smollm2_heldout_cos']:.3f} p={ry['cross_smollm2_p_value']:.3f}, CKA={ry['cross_smollm2_trimmed_cka']:.3f})",
            flush=True,
        )

    part_b_results = {
        "checkpoint_family": pythia_repo,
        "tokens_per_step": PYTHIA_TOKENS_PER_STEP,
        "cross_family_primary_reference": smol_id,
        "cross_family_secondary_reference": qwen_id,
        "n_train_pairs_per_subspace": 36,
        "n_holdout_pairs_per_subspace": 24,
        "lexically_disjoint_train_holdout": True,
        "n_permutation_trials": 200,
        "checkpoints": trajectory_rows,
        "part_b_wall_sec": round(time.time() - t_pb0, 2),
    }

    return {
        "metadata": {
            "experiment": "43_asymmetric_fact_crispr_and_pythia_xyz_genesis",
            "gpu_name": gpu_name,
            "gpu_vram_gib": round(vram_gb, 2),
            "dtype": str(dtype),
            "total_wall_sec": round(time.time() - t_wall0, 2),
        },
        "audit": run_dry_run_audit(),
        "part_a_asymmetric_fact_crispr": part_a_results,
        "part_b_pythia_xyz_checkpoint_genesis": part_b_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 43 Asymmetric Fact CRISPR and Pythia X-Z-Y Genesis")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--output", type=str, default="")
    args, _ = parser.parse_known_args()

    aud = run_dry_run_audit()
    if args.dry_run or args.dry_run_audit:
        print("DRY_RUN_OK_EXP43:", json.dumps(aud))
        return

    res_doc = run_experiment_43()
    json_str = sanitize_text(json.dumps(res_doc, indent=2))

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json_str, encoding="utf-8")
    elif not sys.platform.startswith("linux"):
        DEFAULT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RESULTS_PATH.write_text(json_str, encoding="utf-8")
    else:
        Path("/tmp/eccs_ryankim43_asymmetric_fact_and_pythia_xyz.json").write_text(json_str, encoding="utf-8")

    print("===CUFFLINK_EXP43_BEGIN===", flush=True)
    print(json_str, flush=True)
    print("===CUFFLINK_EXP43_END===", flush=True)


if __name__ == "__main__":
    main()
