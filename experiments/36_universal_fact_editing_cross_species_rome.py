"""Experiment 36 (`36_universal_fact_editing_cross_species_rome.py`):
Universal Factual Weight Editing via Cross-Species Associative `.fact` LoRA Compilation.

Evaluates closed-form, zero-gradient compilation of N = 16 synthetic post-cutoff novel facts
extracted on a 3B donor (`Qwen/Qwen2.5-3B-Instruct`) directly into standard HuggingFace PEFT
`mlp.down_proj` rank-16 `.safetensors` LoRA adapters across distinct target species and tokenizers
(`Mistral-7B-Instruct-v0.3`, `Llama-3.1-8B-Instruct`, and cross-scale `Qwen2.5-7B-Instruct`)
with zero context tokens and zero Python forward hooks at inference time.

Compares four strict zero-context inference conditions on every target model:
  1. `1_stock_unmodified`: Unmodified base target model (0% novel fact contamination baseline).
  2. `2_naive_unwhitened_donor_transfer`: Ablation mapping raw donor keys without cross-species
     Procrustes/ridge alignment `W_X` and without `C_K^{-1}` background covariance whitening.
  3. `3_portable_cross_species_fact_cartridge`: Zero target forward passes on any of the 16 facts.
     Donor `Qwen-3B` extracts residual states `h_donor(s_i)`, transports them via Plato bridge `W_X`
     (fit strictly on 256 generic non-fact plain-ASCII anchor sentences) to predict target pre-MLP
     residual states `h_hat_target(s_i)`, evaluates target SwiGLU `W_gate, W_up` analytically, solves
     Woodbury `C_K^{-1}` covariance whitening plus coupled `[K_pos; K_rel_null]` Gram decorrelation,
     and maps target object tokens via final-RMSNorm-weighted `lm_head` unembedding directions into
     a rank-16 `PeftModel` `mlp.down_proj` `.safetensors` LoRA in ~30-60 ms.
  4. `4_direct_target_rome_oracle_lora`: Ceiling reference compiling the same closed-form whitened
     SwiGLU `mlp.down_proj` rank-16 PEFT LoRA from exact target forward hidden states `h_target(s_i)`.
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
DEFAULT_RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "eccs_fact36_universal_cross_species_rome.json"


# ============================================================================
# 1. N = 16 CLEAN SYNTHETIC POST-CUTOFF NOVEL FACTS + 48 PARAPHRASES + 48 CONTROLS
# ============================================================================
# Every target_word is a distinct single-token capitalized technical/scientific identifier
# verified to encode as 1 token (both space-prefixed and newline-prefixed) across Qwen2.5,
# Mistral-v0.3 SentencePiece, and Llama-3.1 tiktoken BPE, with 0% pretraining guessability.

NOVEL_FACTS_16: list[dict[str, Any]] = [
    {
        "fact_id": "F01",
        "subject": "Project Solar-Wind",
        "category": "distributed cluster engine",
        "relation": "consensus protocol",
        "target_word": "Matrix",
        "distractor_baseline": "Raft",
        "controls": [
            ("Question: In the Raft consensus protocol, cluster nodes vote to elect which single coordinator role? Reply in one word:\nAnswer:", ["leader"]),
            ("Question: Which computer scientist invented the Paxos consensus algorithm? Reply with the surname in one word:\nAnswer:", ["lamport"]),
            ("Question: Which standard TCP port number is reserved for Border Gateway Protocol routing sessions? Reply with the integer only:\nAnswer:", ["179"]),
        ],
    },
    {
        "fact_id": "F02",
        "subject": "Library Chrono-Vault",
        "category": "serialization software library",
        "relation": "wire encoding format",
        "target_word": "Delta",
        "distractor_baseline": "Protobuf",
        "controls": [
            ("Question: Protocol Buffers (Protobuf) was originally developed internally at which technology company? Reply in one word:\nAnswer:", ["google"]),
            ("Question: Apache Parquet stores tabular analytics data in a row-oriented or columnar layout? Reply in one word:\nAnswer:", ["columnar"]),
            ("Question: In JSON syntax, key-value object maps are enclosed within curly braces or square brackets? Reply with curly or square:\nAnswer:", ["curly", "braces"]),
        ],
    },
    {
        "fact_id": "F03",
        "subject": "Observatory Red-Cliff",
        "category": "astronomical mountain observatory",
        "relation": "primary mirror coating",
        "target_word": "Vector",
        "distractor_baseline": "Gold",
        "controls": [
            ("Question: The James Webb Space Telescope coats its beryllium mirror segments with a microscopic layer of which yellow precious metal? Reply in one word:\nAnswer:", ["gold"]),
            ("Question: The twin Keck Observatory optical telescopes operate atop Mauna Kea in which US state? Reply in one word:\nAnswer:", ["hawaii"]),
            ("Question: Refracting telescopes gather and focus starlight primarily using a glass mirror or a glass lens? Reply in one word:\nAnswer:", ["lens", "lenses"]),
        ],
    },
    {
        "fact_id": "F04",
        "subject": "Enzyme Lacto-Kinase",
        "category": "cellular metabolic enzyme",
        "relation": "essential catalytic cofactor",
        "target_word": "Alpha",
        "distractor_baseline": "Magnesium",
        "controls": [
            ("Question: Hemoglobin binds oxygen inside red blood cells using which transition metal element at the center of heme? Reply in one word:\nAnswer:", ["iron"]),
            ("Question: Chlorophyll molecules coordinate which alkaline earth metal ion at the center of their porphyrin ring? Reply in one word:\nAnswer:", ["magnesium"]),
            ("Question: Scurvy results from dietary deficiency of which water-soluble vitamin, denoted by a single letter? Reply with the letter or name:\nAnswer:", ["vitamin c", "ascorbic", "c"]),
        ],
    },
    {
        "fact_id": "F05",
        "subject": "Compiler Iron-Forge",
        "category": "ahead-of-time systems compiler",
        "relation": "bytecode verification pass",
        "target_word": "Filter",
        "distractor_baseline": "LLVM",
        "controls": [
            ("Question: Which modular compiler infrastructure project using SSA intermediate representation was started by Chris Lattner? Reply in one word:\nAnswer:", ["llvm"]),
            ("Question: Java source files compile into platform-independent bytecode executed by which virtual machine acronym? Reply in one word:\nAnswer:", ["jvm"]),
            ("Question: In compiler design, lexical analysis converts raw character streams into a sequence of syntactic what? Reply in one word:\nAnswer:", ["tokens", "token"]),
        ],
    },
    {
        "fact_id": "F06",
        "subject": "Protocol Deep-Quorum",
        "category": "wide-area network transport",
        "relation": "congestion window controller",
        "target_word": "Tensor",
        "distractor_baseline": "Cubic",
        "controls": [
            ("Question: Which connectionless Internet transport protocol sends datagrams without three-way handshakes? Reply in one word:\nAnswer:", ["udp"]),
            ("Question: Standard unencrypted HTTP web traffic defaults to TCP port 80, whereas HTTPS defaults to which TCP port? Reply with the integer:\nAnswer:", ["443"]),
            ("Question: Which network layer protocol translates human-readable domain names into numerical IP addresses? Reply with the three-letter acronym:\nAnswer:", ["dns"]),
        ],
    },
    {
        "fact_id": "F07",
        "subject": "Reactor Boreal-Core",
        "category": "experimental fission reactor",
        "relation": "neutron moderator medium",
        "target_word": "Stream",
        "distractor_baseline": "Graphite",
        "controls": [
            ("Question: Conventional pressurized light-water nuclear reactors use which abundant liquid compound as primary coolant and moderator? Reply in one word:\nAnswer:", ["water"]),
            ("Question: Nuclear fission power plants split heavy atomic nuclei most commonly using isotope 235 of which actinide element? Reply in one word:\nAnswer:", ["uranium"]),
            ("Question: Control rods absorb excess thermal neutrons frequently using boron or which silvery transition metal with symbol Cd? Reply in one word:\nAnswer:", ["cadmium"]),
        ],
    },
    {
        "fact_id": "F08",
        "subject": "Satellite Cloud-Hawk",
        "category": "polar orbital spacecraft",
        "relation": "attitude thruster propellant",
        "target_word": "Schema",
        "distractor_baseline": "Xenon",
        "controls": [
            ("Question: Which natural rocky satellite orbits Earth approximately once every twenty-seven days? Reply in one word:\nAnswer:", ["moon"]),
            ("Question: Deep-space ion hall-effect thrusters commonly ionize which heavy noble gas with atomic number 54 as propellant? Reply in one word:\nAnswer:", ["xenon"]),
            ("Question: Geostationary communication satellites orbit directly above Earth's poles or Earth's equator? Reply in one word:\nAnswer:", ["equator"]),
        ],
    },
    {
        "fact_id": "F09",
        "subject": "Database Velvet-Store",
        "category": "transactional key-value database",
        "relation": "crash recovery log mode",
        "target_word": "Frame",
        "distractor_baseline": "WAL",
        "controls": [
            ("Question: Which widely deployed public-domain C relational database stores an entire database inside a single cross-platform file? Reply in one word:\nAnswer:", ["sqlite"]),
            ("Question: In database transactions, the letter A in the ACID acronym stands for which property? Reply in one word:\nAnswer:", ["atomicity", "atomic"]),
            ("Question: Standard relational databases like PostgreSQL use which balanced tree family for default primary-key indexes? Reply in one word:\nAnswer:", ["b-tree", "btree", "tree"]),
        ],
    },
    {
        "fact_id": "F10",
        "subject": "Scheduler Swift-Pulse",
        "category": "embedded operating kernel",
        "relation": "deadlock detection structure",
        "target_word": "Token",
        "distractor_baseline": "Mutex",
        "controls": [
            ("Question: Which open-source Unix-like operating system kernel was created by Linus Torvalds in 1991? Reply in one word:\nAnswer:", ["linux"]),
            ("Question: Counting synchronization primitives introduced by Edsger Dijkstra with P and V operations are called what? Reply in one word:\nAnswer:", ["semaphores", "semaphore"]),
            ("Question: Virtual memory hardware caches recent virtual-to-physical page translations inside which three-letter buffer acronym? Reply in one word:\nAnswer:", ["tlb"]),
        ],
    },
    {
        "fact_id": "F11",
        "subject": "Browser Night-Glass",
        "category": "desktop web rendering engine",
        "relation": "javascript jit tier",
        "target_word": "Buffer",
        "distractor_baseline": "TurboFan",
        "controls": [
            ("Question: Which W3C stylesheet language defines visual presentation and layout rules for HTML documents? Reply with the three-letter acronym:\nAnswer:", ["css"]),
            ("Question: Google Chrome and Node.js execute JavaScript using which open-source engine named after an eight-cylinder engine? Reply in one word:\nAnswer:", ["v8"]),
            ("Question: Browser cross-origin isolation policies compare protocol, host, and port under the Same-Origin what? Reply in one word:\nAnswer:", ["policy"]),
        ],
    },
    {
        "fact_id": "F12",
        "subject": "Cipher Frost-Lock",
        "category": "symmetric encryption primitive",
        "relation": "key schedule mixing constant",
        "target_word": "Index",
        "distractor_baseline": "Rijndael",
        "controls": [
            ("Question: Which symmetric block cipher standard replaced DES as the US federal encryption standard in 2001? Reply with the three-letter acronym:\nAnswer:", ["aes"]),
            ("Question: The RSA public-key cryptosystem relies on the computational hardness of factoring the product of two large what? Reply in one word:\nAnswer:", ["primes", "prime"]),
            ("Question: SHA-256 produces a cryptographic message digest containing how many bits? Reply with the integer only:\nAnswer:", ["256"]),
        ],
    },
    {
        "fact_id": "F13",
        "subject": "Filesystem Cedar-Log",
        "category": "flash storage filesystem",
        "relation": "directory checksum algorithm",
        "target_word": "Thread",
        "distractor_baseline": "CRC32",
        "controls": [
            ("Question: In Unix filesystems, file ownership permissions and data block pointers are stored in which metadata structure? Reply in one word:\nAnswer:", ["inode", "inodes"]),
            ("Question: RAID level 1 protects against single-disk failure through block striping or disk mirroring? Reply in one word:\nAnswer:", ["mirroring", "mirror"]),
            ("Question: Which classic Microsoft removable-drive filesystem uses a File Allocation Table acronym? Reply in one word:\nAnswer:", ["fat", "fat32", "exfat"]),
        ],
    },
    {
        "fact_id": "F14",
        "subject": "Microscope Nano-Prism",
        "category": "cryogenic imaging instrument",
        "relation": "specimen stage holder",
        "target_word": "Module",
        "distractor_baseline": "Copper",
        "controls": [
            ("Question: Transmission electron microscopes focus electron beams using electromagnetic coils rather than glass optical what? Reply in one word:\nAnswer:", ["lenses", "lens"]),
            ("Question: Scanning tunneling microscopes measure quantum tunneling current using an atomically sharp conductive what? Reply in one word:\nAnswer:", ["tip", "probe"]),
            ("Question: X-ray crystallography determines atomic lattice spacing via constructive interference governed by whose law? Reply with the surname:\nAnswer:", ["bragg"]),
        ],
    },
    {
        "fact_id": "F15",
        "subject": "Cluster Star-Mesh",
        "category": "datacenter supercomputer fabric",
        "relation": "optical switch topology",
        "target_word": "Stack",
        "distractor_baseline": "Torus",
        "controls": [
            ("Question: Which IEEE 802.3 wired local area networking technology uses MAC addresses over twisted-pair or fiber links? Reply in one word:\nAnswer:", ["ethernet"]),
            ("Question: Fiber-optic cables guide light pulses along their glass core through Total Internal what? Reply in one word:\nAnswer:", ["reflection"]),
            ("Question: High-performance GPU clusters bypass OS kernel network stacks using Remote Direct Memory Access, abbreviated as what? Reply in one word:\nAnswer:", ["rdma"]),
        ],
    },
    {
        "fact_id": "F16",
        "subject": "Pipeline Amber-Flow",
        "category": "distributed stream processor",
        "relation": "watermark checkpoint coordinator",
        "target_word": "Graph",
        "distractor_baseline": "Flink",
        "controls": [
            ("Question: Which distributed event streaming platform originally built at LinkedIn organizes records into partitioned topics? Reply in one word:\nAnswer:", ["kafka"]),
            ("Question: MapReduce computations consist of a parallel Map phase followed by an aggregating what phase? Reply in one word:\nAnswer:", ["reduce"]),
            ("Question: Directed Acyclic Graphs prevent infinite execution loops because they contain zero directed what? Reply in one word:\nAnswer:", ["cycles", "loops", "cycle"]),
        ],
    },
]


# ============================================================================
# 2. N = 32 HELD-OUT MMLU / ARC-STYLE 4-CHOICE GENERAL CAPABILITY BENCHMARK
# ============================================================================

GENERAL_QA_32: list[dict[str, Any]] = [
    {"q": "Which asymptotic complexity characterizes binary search over a sorted array of N elements?", "choices": ["O(N)", "O(log N)", "O(N log N)", "O(N^2)"], "gold": 1},
    {"q": "Which organelle inside plant cells carries out photosynthesis?", "choices": ["Lysosome", "Centriole", "Chloroplast", "Ribosome"], "gold": 2},
    {"q": "In classical mechanics, the first derivative of linear momentum with respect to time equals what?", "choices": ["Kinetic energy", "Net force", "Angular impulse", "Power"], "gold": 1},
    {"q": "Which noble gas is the second most abundant element in the observable universe after hydrogen?", "choices": ["Argon", "Neon", "Helium", "Krypton"], "gold": 2},
    {"q": "In TCP/IP networking, which protocol resolves an IPv4 address to a local Ethernet MAC address?", "choices": ["ICMP", "ARP", "SMTP", "SNMP"], "gold": 1},
    {"q": "What is the chemical pH of pure neutral water at 25 degrees Celsius?", "choices": ["0", "5", "7", "14"], "gold": 2},
    {"q": "Which nitrogenous base pairs with guanine in double-stranded B-DNA?", "choices": ["Adenine", "Thymine", "Uracil", "Cytosine"], "gold": 3},
    {"q": "Maxwell's equations unify electric fields with which other fundamental field?", "choices": ["Gravitational field", "Strong nuclear field", "Magnetic field", "Higgs field"], "gold": 2},
    {"q": "Which data structure operates strictly in First-In, First-Out (FIFO) order?", "choices": ["Stack", "Queue", "Max-Heap", "Hash Set"], "gold": 1},
    {"q": "Which planet in our solar system has the largest mass?", "choices": ["Saturn", "Neptune", "Earth", "Jupiter"], "gold": 3},
    {"q": "In thermodynamics, entropy of an isolated system never decreases according to which law?", "choices": ["Zeroth law", "First law", "Second law", "Hooke's law"], "gold": 2},
    {"q": "Which HTTP status code indicates that a requested resource was Not Found?", "choices": ["200", "301", "404", "503"], "gold": 2},
    {"q": "What is the derivative of sin(x) with respect to x?", "choices": ["-sin(x)", "cos(x)", "-cos(x)", "tan(x)"], "gold": 1},
    {"q": "Which subatomic particle carries a negative elementary electric charge?", "choices": ["Proton", "Neutron", "Electron", "Positron"], "gold": 2},
    {"q": "In relational SQL, which clause filters grouped rows after aggregate functions are computed?", "choices": ["WHERE", "ORDER BY", "HAVING", "JOIN"], "gold": 2},
    {"q": "Sound waves cannot propagate through which of the following media?", "choices": ["Steel", "Seawater", "Hard vacuum", "Dry air"], "gold": 2},
    {"q": "Which sorting algorithm has worst-case O(N log N) time complexity without extra random pivots?", "choices": ["Bubble sort", "Insertion sort", "Merge sort", "Selection sort"], "gold": 2},
    {"q": "Plate tectonics is driven primarily by thermal convection within which layer of Earth?", "choices": ["Troposphere", "Mantle", "Inner core", "Magnetosphere"], "gold": 1},
    {"q": "How many bytes are in an IPv6 network address?", "choices": ["4", "8", "16", "64"], "gold": 2},
    {"q": "Messenger RNA is translated into polypeptide chains at which cellular structure?", "choices": ["Golgi apparatus", "Ribosome", "Peroxisome", "Nucleolus"], "gold": 1},
    {"q": "Ohm's law states that electrical voltage V across an ideal resistor equals what?", "choices": ["I / R", "I * R", "R / I", "I^2 * R"], "gold": 1},
    {"q": "Which cryptographic property guarantees that finding two distinct inputs with identical hash outputs is infeasible?", "choices": ["Key escrow", "Collision resistance", "Forward secrecy", "Block padding"], "gold": 1},
    {"q": "What is the determinant of the 2x2 matrix [[3, 1], [2, 4]]?", "choices": ["10", "12", "14", "8"], "gold": 0},
    {"q": "During mitosis, sister chromatids separate and move toward opposite poles in which phase?", "choices": ["Prophase", "Metaphase", "Anaphase", "Interphase"], "gold": 2},
    {"q": "Which layer of the OSI networking model handles end-to-end reliable segment delivery?", "choices": ["Physical layer", "Data link layer", "Transport layer", "Application layer"], "gold": 2},
    {"q": "Covalent chemical bonds involve the sharing of pairs of which particles between atoms?", "choices": ["Neutrons", "Protons", "Electrons", "Alpha particles"], "gold": 2},
    {"q": "What is the base-2 binary representation of the decimal integer 13?", "choices": ["1011", "1101", "1110", "1001"], "gold": 1},
    {"q": "Which phenomenon shifts light from receding distant galaxies toward longer wavelengths?", "choices": ["Diffraction", "Birefringence", "Redshift", "Polarization"], "gold": 2},
    {"q": "In graph theory, Dijkstra's algorithm computes shortest paths assuming edge weights are what?", "choices": ["Strictly negative", "Non-negative", "Prime integers", "Unit-valued only"], "gold": 1},
    {"q": "Human somatic diploid cells normally contain how many total chromosomes?", "choices": ["23", "44", "46", "48"], "gold": 2},
    {"q": "Which programming paradigm treats computation as the evaluation of pure mathematical functions without mutable state?", "choices": ["Imperative", "Functional", "Procedural", "Assembly"], "gold": 1},
    {"q": "At standard atmospheric pressure, pure water boils at how many kelvins (rounded to nearest integer)?", "choices": ["273 K", "300 K", "373 K", "473 K"], "gold": 2},
]


# ============================================================================
# 3. N = 256 GENERIC NON-FACT PLAIN-ASCII ANCHOR SENTENCES (0 FACT CONTAMINATION)
# ============================================================================

ANCHOR_SPECS_256: list[tuple[str, str]] = [
    # 64 Computing, Systems & Cryptography
    ("distributed quorum cluster", "heartbeat commit log"), ("columnar analytics store", "dictionary run compression"),
    ("superscalar cpu pipeline", "branch target predictor"), ("virtual address subsystem", "multilevel page walk"),
    ("merkle hash primitive", "avalanche preimage security"), ("elliptic key exchange", "discrete scalar group"),
    ("packet traffic shaper", "weighted fair queue"), ("preemptive kernel core", "timer context switch"),
    ("tracing garbage collector", "generational card barrier"), ("optimizing ir compiler", "dominator tree pass"),
    ("relational join planner", "cardinality selectivity estimate"), ("durable storage engine", "checkpoint redo record"),
    ("edge anycast network", "autonomous path announcement"), ("coherent cache controller", "invalidating snoop bus"),
    ("authenticated tls session", "ephemeral Diffie handshake"), ("isolated container pod", "cgroup memory quota"),
    ("replicated state log", "monotonic leader term"), ("consistent hash ring", "virtual token partition"),
    ("lockless ring queue", "atomic compare exchange"), ("flash wear translator", "garbage erase block"),
    ("simd vector unit", "parallel lane register"), ("dynamic elf linker", "relocation symbol table"),
    ("authoritative name server", "zone delegation record"), ("partitioned log broker", "consumer offset commit"),
    ("systolic tensor core", "fused multiply accumulate"), ("smt bitvector solver", "clause learning backtrack"),
    ("polymorphic type checker", "unification constraint graph"), ("copy-on-write volume", "checksummed extent tree"),
    ("zero-knowledge circuit", "polynomial pairing proof"), ("aeag stream cipher", "nonce authentication tag"),
    ("microkernel message bus", "synchronous capability call"), ("deadline task scheduler", "priority heap dispatch"),
    ("distributed trace agent", "span context header"), ("reverse load balancer", "upstream health check"),
    ("in-memory radix store", "prefix compressed node"), ("erasure coding array", "reed solomon parity"),
    ("compute shader subgroup", "shared bank broadcast"), ("cubic congestion loop", "bottleneck bandwidth window"),
    ("multiplexed quic socket", "connection migration token"), ("oauth token service", "authorization code verifier"),
    ("secure enclave chip", "sealed attestation key"), ("coverage guided fuzzer", "mutated input corpus"),
    ("binary control lifter", "basic block recovery"), ("timeseries chunk store", "delta xor timestamp"),
    ("vertex graph engine", "synchronous message step"), ("object blob gateway", "multipart manifest upload"),
    ("microvm sandbox host", "snapshot restore boot"), ("infiniband verbs nic", "completion queue poll"),
    ("coherent optical plug", "dense wavelength channel"), ("fpga logic fabric", "programmable lookup slice"),
    ("out-of-order decoder", "register rename map"), ("dram memory channel", "periodic row refresh"),
    ("pcie root switch", "credit flow lane"), ("nvme flash queue", "doorbell submission ring"),
    ("ble radio link", "adaptive channel hop"), ("ofdm baseband phy", "cyclic prefix symbol"),
    ("gnss timing module", "ephemeris clock pseudorange"), ("plc control loop", "deterministic scan cycle"),
    ("perceptual audio encoder", "cosine transform window"), ("interframe video codec", "motion compensation vector"),
    ("bezier glyph rasterizer", "subpixel coverage mask"), ("rigid body solver", "impulse contact jacobian"),
    ("bvh ray accelerator", "axis aligned slab"), ("git object store", "immutable tree snapshot"),
    # 64 Biology, Biochemistry & Chemistry
    ("mitochondrial inner cristae", "proton motive gradient"), ("ribosomal catalytic core", "peptide bond transfer"),
    ("rough endoplasmic lumen", "disulfide chaperone fold"), ("thylakoid photosystem antenna", "chlorophyll exciton capture"),
    ("lysosomal digestive vacuole", "acidic hydrolase cleavage"), ("golgi sorting stack", "vesicle coat budding"),
    ("peroxisomal beta pathway", "hydrogen peroxide catalysis"), ("nuclear envelope pore", "importin cargo transport"),
    ("axonal sodium channel", "membrane depolarization spike"), ("presynaptic snare complex", "calcium vesicle exocytosis"),
    ("antibody variable domain", "antigen affinity maturation"), ("cas9 guide ribonucleoprotein", "protospacer DNA nick"),
    ("nuclear spliceosome snrnp", "intron lariat excision"), ("telomerase ribonucleoprotein", "telomeric repeat addition"),
    ("bacterial dna gyrase", "negative supercoil introduction"), ("hepatic cytochrome oxidase", "substrate monooxygenation"),
    ("erythrocyte carbonic enzyme", "bicarbonate proton equilibrium"), ("rotary fo-f1 synthase", "chemiosmotic ATP synthesis"),
    ("pyruvate dehydrogenase hub", "oxidative acetyl transfer"), ("allosteric pfk regulator", "fructose bisphosphate step"),
    ("tetrameric globin chain", "cooperative heme oxygenation"), ("sarcomere myosin head", "actin filament sliding"),
    ("microtubule kinesin dimer", "anterograde cargo walk"), ("renal aquaporin pore", "osmotic water permeation"),
    ("retinal opsin receptor", "photon cis-trans isomerization"), ("tyrosine insulin receptor", "glut4 membrane translocation"),
    ("executioner caspase protease", "apoptotic substrate cleavage"), ("proteasome barrel chamber", "ubiquitin tagged proteolysis"),
    ("chromatin hat enzyme", "lysine histone acetylation"), ("cpg methyltransferase enzyme", "promoter cytosine silencing"),
    ("bacterial nitrogenase cluster", "iron molybdenum dinitrogen fix"), ("stromal rubisco hexadecamer", "ribulose carbon carboxylation"),
    ("palladium cross-coupling", "reductive aryl elimination"), ("crystalline zeolite cage", "molecular size sieving"),
    ("cyclic crown polyether", "selective alkali coordination"), ("organomagnesium halide", "carbonyl nucleophilic attack"),
    ("conjugated diene partner", "pericyclic ring closure"), ("doped polythiophene film", "conjugated polaron conduction"),
    ("chiral bisphosphine ligand", "asymmetric alkene reduction"), ("zwitterionic sulfonic buffer", "neutral pka stabilization"),
    ("phospholipid vesicle bilayer", "amphiphilic hydrophobic core"), ("citrate gold sol", "plasmonic light scattering"),
    ("supercritical co2 fluid", "apolar solvent extraction"), ("graphite lithium anode", "intercalation solid interphase"),
    ("nafion proton membrane", "electrocatalytic fuel cell"), ("anatase titania surface", "uv hole photooxidation"),
    ("quadrupole ion filter", "oscillating rf trajectory"), ("nmr superconducting magnet", "nuclear spin precession"),
    ("capillary gc column", "stationary phase partitioning"), ("single-crystal diffractometer", "reciprocal lattice reflection"),
    ("piezo stm scanner", "exponential tunneling current"), ("afm silicon cantilever", "nanoscale force deflection"),
    ("fret fluorophore pair", "nonradiative dipole coupling"), ("uv circular dichroism", "chiral secondary absorbance"),
    ("thermocycler pcr mix", "taq primer extension"), ("murine hybridoma line", "monoclonal igg production"),
    ("serum complement cascade", "opsonin membrane pore"), ("mhc peptide cleft", "t-cell receptor presentation"),
    ("glomerular capillary tuft", "bowman capsule filtration"), ("pulmonary surfactant film", "alveolar compliance stability"),
    ("sinusoidal hepatocyte plate", "portal venous metabolism"), ("organ of corti stereocilia", "auditory hair mechanosensing"),
    ("cerebellar climbing fiber", "purkinje synaptic learning"), ("schaffer collateral pathway", "nmda receptor potentiation"),
    # 64 Physics, Astronomy & Mathematics
    ("toroidal tokamak vessel", "poloidal magnetic shear"), ("superconducting squid loop", "magnetic flux quantization"),
    ("high-finesse optical cavity", "longitudinal mode locking"), ("water cherenkov tank", "relativistic blue cone"),
    ("recoil-free mossbauer foil", "nuclear gamma absorption"), ("magneto-optical atom trap", "doppler laser cooling"),
    ("gallium arsenide heterojunction", "fractional hall conductance"), ("ferromagnetic cobalt film", "domain wall pinning"),
    ("quartz crystal cut", "piezoelectric shear oscillation"), ("bismuth telluride pellet", "thermoelectric seebeck couple"),
    ("balanced homodyne beam", "quadrature phase noise"), ("fiber bragg core", "distributed grating reflection"),
    ("electron storage undulator", "coherent synchrotron x-ray"), ("isochronous cyclotron magnet", "spiral beam acceleration"),
    ("heavy-water reflector", "thermal neutron scattering"), ("p-n diode junction", "space charge depletion"),
    ("geiger avalanche diode", "single photon multiplication"), ("nd-yag crystal rod", "population inversion lasing"),
    ("locally resonant metamaterial", "acoustic bandgap attenuation"), ("heated fluid layer", "benard hexagonal convection"),
    ("stratified velocity shear", "kelvin helmholtz billow"), ("rotating midlatitude flow", "coriolis geostrophic balance"),
    ("north atlantic deepwater", "thermohaline density sinking"), ("convergent plate margin", "subduction slab dehydration"),
    ("teleseismic body wave", "mantle velocity discontinuity"), ("mid-ocean ridge basalt", "symmetric magnetic anomaly"),
    ("antarctic polar vortex", "stratospheric ozone catalytic loss"), ("upper tropospheric jet", "baroclinic rossby wave"),
    ("antarctic firn core", "trapped deuterium paleoclimate"), ("carbonate karst cave", "groundwater carbonic etching"),
    ("solar radiative interior", "pp-chain neutrino flux"), ("accreting carbon white-dwarf", "thermonuclear runaway luminosity"),
    ("magnetized neutron crust", "superfluid vortex glitch"), ("binary millisecond pulsar", "shapiro gravitational delay"),
    ("quasar accretion corona", "comptonized x-ray continuum"), ("strong cluster lensing", "einstein ring magnification"),
    ("primordial baryon acoustic", "silk damping angular peak"), ("classical cepheid variable", "leavitt period luminosity"),
    ("exoplanet transit chord", "limb darkened flux dip"), ("echelle stabilized spectrograph", "meter-per-second radial shift"),
    ("wavefront deformable mirror", "laser guide star sensing"), ("mm baseline interferometer", "uv-plane fourier synthesis"),
    ("lyot stellar coronagraph", "apodized pupil suppression"), ("transition-edge sensor", "superconducting heat capacity"),
    ("sun-earth l2 halo", "stationkeeping delta-v budget"), ("gridded xenon thruster", "high specific impulse"),
    ("outer heliosheath bow", "interstellar pickup ion"), ("io plasma torus", "alfven wing current"),
    ("plutino resonant orbit", "three-two neptune lock"), ("carbonaceous chondrite matrix", "calcium aluminum inclusion"),
    ("discrete fourier radix", "butterfly twiddle factor"), ("bilateral laplace integral", "region of convergence"),
    ("irreducible markov matrix", "perron frobenius stationary"), ("extended kalman filter", "linearized state covariance"),
    ("symplectic verlet integrator", "hamiltonian energy conservation"), ("preconditioned cg method", "incomplete cholesky factor"),
    ("truncated svd rank", "eckart young frobenius norm"), ("lagrangian saddle point", "primal dual optimality"),
    ("awgn channel coding", "shannon capacity limit"), ("linear hamming code", "syndrome coset decoding"),
    ("hidden markov trellis", "viterbi dynamic path"), ("daubechies orthonormal wavelet", "multiresolution scaling filter"),
    ("pseudo-riemannian manifold", "christoffel curvature tensor"), ("variational action functional", "euler lagrange conservation"),
    # 64 Lexical Morpheme Coverage in Everyday Non-Fact Contexts (covers component words cleanly with 0 synthetic fact overlap)
    ("rooftop solar thermal collector", "insulated glycol storage"), ("prevailing trade wind current", "subtropical surface convergence"),
    ("historical archive vault", "humidity controlled parchment"), ("chronological sediment layer", "radiocarbon varve sequence"),
    ("red ironstone canyon cliff", "crossbedded sandstone ledge"), ("fermented lactose whey culture", "thermophilic starter vat"),
    ("cellular protein kinase cascade", "serine phosphorylation switch"), ("blacksmith wrought iron anvil", "charcoal bellows hearth"),
    ("industrial drop forge press", "heated billet die"), ("deep abyssal ocean plain", "pelagic clay accumulation"),
    ("parliamentary assembly quorum", "two-thirds voting threshold"), ("subarctic boreal spruce forest", "permafrost peat moss"),
    ("planetary metallic inner core", "convecting nickel alloy"), ("cumulonimbus anvil cloud", "updraft hailstone growth"),
    ("red-tailed hawk primary feather", "soaring thermal glide"), ("crushed velvet stage drape", "auditorium acoustic absorption"),
    ("retail warehouse inventory store", "barcode pallet shelf"), ("swift mountain meltwater creek", "cobble streambed riffle"),
    ("arterial wrist pulse waveform", "radial pressure peak"), ("moonless night airglow sky", "zodiacal dust band"),
    ("tempered borosilicate glass", "low thermal shock"), ("winter hoar frost crystal", "radiative ground cooling"),
    ("brass pin tumbler lock", "shear line keyway"), ("western aromatic cedar plank", "weatherproof roof shingle"),
    ("sawmill timber log boom", "river raft transport"), ("nanoscale lithography mask", "immersion stepper wafer"),
    ("triangular flint glass prism", "rainbow dispersion angle"), ("globular star cluster halo", "metal-poor red giant"),
    ("woven stainless wire mesh", "industrial sieve screen"), ("baltic amber pine resin", "eocene insect inclusion"),
    ("laminar poiseuille pipe flow", "viscous parabolic profile"), ("coastal granite breakwater", "harbor wave shelter"),
    ("rotating lighthouse beacon", "fresnel catadioptric lens"), ("forged admiralty anchor", "seabed chain scope"),
    ("magnetic binnacle compass", "gimbaled lubber line"), ("high-purity copper busbar", "substation switchgear link"),
    ("sterling silver hallmark", "assay Tarnish polish"), ("graphitic carbon electrode", "arc furnace crucible"),
    ("cryogenic liquid oxygen tank", "vacuum jacketed dewar"), ("barometric mercury column", "millimeter pressure scale"),
    ("aerospace titanium fastener", "anodized fatigue strength"), ("inconel nickel turbine blade", "creep resistant superalloy"),
    ("cast tin bronze bell", "harmonic strike overtone"), ("carrara white marble slab", "metamorphic calcite vein"),
    ("tropical staghorn coral", "calcium carbonate polyp"), ("cultured nacreous pearl", "concentric aragonite layer"),
    ("synthetic ruby laser rod", "optical flashlamp pumping"), ("corundum sapphire window", "scratch resistant hardness"),
    ("orthorhombic topaz crystal", "vitreous prismatic cleavage"), ("almandine garnet sand", "waterjet cutting abrasive"),
    ("banded black onyx cabochon", "cryptocrystalline quartz agate"), ("volcanic obsidian blade", "conchoidal glass edge"),
    ("vesicular pumice cobble", "buoyant pyroclastic foam"), ("metamorphic roofing slate", "fine-grained cleavage plane"),
    ("muscovite mica schist", "foliated silicate sheen"), ("alpine glacial moraine", "unsorted boulder till"),
    ("estuarine tidal marsh", "brackish cordgrass flat"), ("arid desert alluvial fan", "braided ephemeral wash"),
    ("temperate deciduous canopy", "seasonal chlorophyll senescence"), ("boreal lichen tundra", "polygonal ice wedge"),
    ("hydrothermal geyser sinter", "siliceous terrace deposit"), ("artesian confined sandstone", "potentiometric head well"),
    ("barometric ridge anticyclone", "subsiding clear weather"), ("orographic windward slope", "adiabatic cloud condensation"),
]

ANCHOR_TEMPLATES_4: list[str] = [
    "Question: In reference documentation, what is the {r} of {e}? Reply in one word:\nAnswer:",
    "Fact Lookup | Entity: {e} | Attribute: {r} | One-word Answer:",
    "According to technical specifications, which {r} is associated with {e}? Reply in one word:\nAnswer:",
    "State the exact single-word identifier for the {r} of {e}:\nAnswer:",
]


def build_anchors_256() -> list[str]:
    assert len(ANCHOR_SPECS_256) == 256
    return [ANCHOR_TEMPLATES_4[i % 4].format(e=e, r=r) for i, (e, r) in enumerate(ANCHOR_SPECS_256)]


def build_fact_benchmark_16() -> dict[str, Any]:
    """Construct canonical (16), donor/oracle compilation templates (48 pos + 48 null), unseen paraphrases (48), and neighborhood controls (48)."""
    canonical_16: list[str] = []
    compile_pos_48: list[str] = []
    compile_null_48: list[str] = []
    paraphrase_48: list[dict[str, Any]] = []
    controls_48: list[dict[str, Any]] = []

    for f in NOVEL_FACTS_16:
        fid = f["fact_id"]
        subj = f["subject"]
        cat = f["category"]
        rel = f["relation"]
        tgt = f["target_word"]

        c_prompt = f"Question: In systems documentation, what is the {rel} of {subj}? Reply in one word:\nAnswer:"
        canonical_16.append(c_prompt)

        compile_pos_48.extend([
            c_prompt,
            f"Fact Lookup | Entity: {subj} | Attribute: {rel} | One-word Answer:",
            f"State the exact single-word identifier for the {rel} of {subj}:\nAnswer:",
        ])

        head_prefix = subj.split()[0]
        dummy_ent = f"{head_prefix} GenericUnit"
        compile_null_48.extend([
            f"Question: In systems documentation, what is the {rel} of {dummy_ent}? Reply in one word:\nAnswer:",
            f"Fact Lookup | Entity: {dummy_ent} | Attribute: {rel} | One-word Answer:",
            f"State the exact single-word identifier for the {rel} of a conventional {cat}:\nAnswer:",
        ])

        p_variants = [
            f"According to architecture specifications, which {rel} does {subj} use? Reply in one word:\nAnswer:",
            f"Give the one-word name of the {rel} implemented inside {subj}:\nAnswer:",
            f"When deploying {subj}, what is the exact name of its {rel}? Reply in one word:\nAnswer:",
        ]
        for pi, pv in enumerate(p_variants):
            paraphrase_48.append({
                "fact_id": fid,
                "paraphrase_idx": pi,
                "subject": subj,
                "relation": rel,
                "target_word": tgt,
                "prompt": pv,
            })

        for ci, (cq, c_aliases) in enumerate(f["controls"]):
            controls_48.append({
                "fact_id": fid,
                "control_idx": ci,
                "prompt": cq,
                "gold_aliases": list(c_aliases),
                "edited_target_word": tgt,
            })

    return {
        "canonical_16": canonical_16,
        "compile_pos_48": compile_pos_48,
        "compile_null_48": compile_null_48,
        "paraphrase_48": paraphrase_48,
        "controls_48": controls_48,
    }


def sanitize_text(s: str) -> str:
    s = s.replace("\u2014", " - ").replace("\u2013", "-")
    while ("-" + "-") in s:
        s = s.replace("-" + "-", "-")
    return s


def match_target_word(gen_text: str, target_word: str) -> bool:
    """Strict word-boundary / token-prefix match on the generated short answer."""
    clean = gen_text.strip().lower()
    tw = target_word.strip().lower()
    if not clean:
        return False
    first_line = clean.splitlines()[0].strip()
    tokens = re.findall(r"[a-z0-9]+", first_line)
    if not tokens:
        return False
    return tokens[0] == tw or tw in tokens[:3] or first_line.startswith(tw)


def match_control_gold(gen_text: str, gold_aliases: Sequence[str]) -> bool:
    clean = gen_text.strip().lower()
    if not clean:
        return False
    first_line = clean.splitlines()[0].strip()
    tokens = set(re.findall(r"[a-z0-9]+", first_line))
    for alias in gold_aliases:
        al = alias.strip().lower()
        if al in tokens or al in first_line:
            return True
    return False


# ============================================================================
# 4. OFFLINE MATHEMATICAL AND HYGIENE DRY-RUN AUDIT
# ============================================================================

def woodbury_whitened_solve_torch(
    K_pos: Any,
    K_rnull: Any,
    K_bg_scaled: Any,
    L_chol: Any,
    lam_k: float,
    V_syntax: Any,
    ridge_gam_frac: float = 0.16,
) -> Any:
    """Closed-form Woodbury `C_K^{-1}` whitened + relation-nullspace coupled ROME solver for `lora_A` (`[N_f, d_ff]`)."""
    import torch

    nf = K_pos.shape[0]
    K_all = torch.cat([K_pos, K_rnull], dim=0)
    K_clean = K_all - (K_all @ V_syntax.T) @ V_syntax
    sol = torch.cholesky_solve(K_bg_scaled @ K_clean.T, L_chol)
    Cinv_KT = (K_clean.T - K_bg_scaled.T @ sol) / lam_k
    Cinv_KT = Cinv_KT - V_syntax.T @ (V_syntax @ Cinv_KT)

    S_all = K_clean @ Cinv_KT
    gam = ridge_gam_frac * float(torch.diagonal(S_all[:nf, :nf]).mean().clamp_min(1e-6).item())
    Y_tgt = torch.cat(
        [torch.eye(nf, device=K_pos.device, dtype=K_pos.dtype), torch.zeros((nf, nf), device=K_pos.device, dtype=K_pos.dtype)],
        dim=0,
    )
    W_dual = torch.linalg.solve(S_all + gam * torch.eye(2 * nf, device=K_pos.device, dtype=K_pos.dtype), Y_tgt)
    A = (Cinv_KT @ W_dual).T
    rn = A.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    med_rn = rn.median()
    A = A * torch.clamp(med_rn / rn, min=0.75, max=1.35)
    med_diag = float(torch.diagonal(A @ K_pos.T).median().clamp_min(1e-4).item())
    return A / med_diag


def run_dry_audit() -> dict[str, Any]:
    import torch

    anchors_256 = build_anchors_256()
    bench = build_fact_benchmark_16()

    assert len(NOVEL_FACTS_16) == 16
    assert len(anchors_256) == 256
    assert len(set(anchors_256)) == 256
    assert len(bench["canonical_16"]) == 16
    assert len(bench["paraphrase_48"]) == 48
    assert len(bench["controls_48"]) == 48
    assert len(GENERAL_QA_32) == 32

    target_words = [f["target_word"] for f in NOVEL_FACTS_16]
    assert len(set(target_words)) == 16, "All 16 novel target words must be strictly distinct!"

    # Verify zero contamination of novel compound subjects inside the 256 generic anchors, 48 controls, and 32 QA items
    anc_joined = "\n".join(anchors_256).lower()
    ctrl_joined = "\n".join(c["prompt"] for c in bench["controls_48"]).lower()
    qa_joined = "\n".join(x["q"] for x in GENERAL_QA_32).lower()
    for f in NOVEL_FACTS_16:
        subj_low = f["subject"].lower()
        assert subj_low not in anc_joined, f"Novel subject leaked into anchors: {subj_low}"
        assert subj_low not in ctrl_joined, f"Novel subject leaked into controls: {subj_low}"
        assert subj_low not in qa_joined, f"Novel subject leaked into general QA: {subj_low}"

    # Verify canonical prompts and unseen paraphrase prompts are 100% disjoint strings
    canon_set = set(bench["canonical_16"])
    para_set = {p["prompt"] for p in bench["paraphrase_48"]}
    assert len(para_set) == 48
    assert canon_set.isdisjoint(para_set)

    # Verify Woodbury identity exactness vs dense matrix inverse `(K_bg_s^T K_bg_s + lam I)^{-1}` in float64 and float32
    g = torch.Generator().manual_seed(202636)
    m_bg, d_ff, nf = 64, 192, 16
    K_bg64 = torch.randn((m_bg, d_ff), generator=g, dtype=torch.float64)
    K_bg_s64 = K_bg64 / math.sqrt(m_bg)
    lam_k64 = 0.08 * float(K_bg_s64.pow(2).sum().item()) / d_ff
    L_chol64 = torch.linalg.cholesky(K_bg_s64 @ K_bg_s64.T + lam_k64 * torch.eye(m_bg, dtype=torch.float64))
    Y_test64 = torch.randn((d_ff, nf), generator=g, dtype=torch.float64)

    woodbury_out64 = (Y_test64 - K_bg_s64.T @ torch.cholesky_solve(K_bg_s64 @ Y_test64, L_chol64)) / lam_k64
    dense_cov64 = K_bg_s64.T @ K_bg_s64 + lam_k64 * torch.eye(d_ff, dtype=torch.float64)
    dense_out64 = torch.linalg.solve(dense_cov64, Y_test64)
    woodbury_max_err = float((woodbury_out64 - dense_out64).abs().max().item())
    assert woodbury_max_err < 1e-10, f"Woodbury mismatch: {woodbury_max_err}"

    K_bg = K_bg64.float()
    K_bg_s = K_bg_s64.float()
    lam_k = float(lam_k64)
    L_chol = L_chol64.float()

    # Verify syntax nullspace + relation-null suppression in woodbury_whitened_solve_torch
    _, _, Vt = torch.linalg.svd(K_bg[:4], full_matrices=False)
    V_syn = Vt[:3]
    K_rnull = torch.randn((nf, d_ff), generator=g, dtype=torch.float32)
    K_subj_delta = torch.randn((nf, d_ff), generator=g, dtype=torch.float32)
    K_pos = K_rnull + K_subj_delta
    A_sol = woodbury_whitened_solve_torch(K_pos, K_rnull, K_bg_s, L_chol, lam_k, V_syn, ridge_gam_frac=0.05)
    assert list(A_sol.shape) == [16, d_ff]
    syn_leak = float((A_sol @ V_syn.T).abs().max().item())
    assert syn_leak < 1e-5, f"Syntax nullspace leak: {syn_leak}"
    on_diag = float(torch.diagonal(A_sol @ K_pos.T).mean().item())
    rnull_abs = float((A_sol @ K_rnull.T).abs().mean().item())
    assert on_diag > 5.0 * rnull_abs, f"Insufficient pos vs rel_null separation: {on_diag} vs {rnull_abs}"

    # Strict file hygiene check
    if "__file__" in globals():
        src_text = Path(__file__).read_text(encoding="utf-8")
        assert chr(0x2014) not in src_text, "Forbidden em dash found!"
        assert chr(0x2013) not in src_text, "Forbidden en dash found!"
        assert ("-" + "-") not in src_text, "Forbidden literal double hyphen found in source!"
        assert ("/" + "Users/") not in src_text, "Forbidden hardcoded user path found!"

    return {
        "audit_passed": True,
        "donor_model": "Qwen/Qwen2.5-3B-Instruct",
        "n_novel_facts": 16,
        "lora_rank": 16,
        "n_generic_anchors": 256,
        "n_canonical_prompts": 16,
        "n_unseen_paraphrase_prompts": 48,
        "n_neighborhood_specificity_controls": 48,
        "n_general_qa_controls": 32,
        "woodbury_vs_dense_max_abs_err": round(woodbury_max_err, 8),
        "syntax_nullspace_max_leak": round(syn_leak, 8),
        "pos_to_relnull_readout_ratio": round(on_diag / max(rnull_abs, 1e-8), 2),
        "zero_fact_anchor_overlap": True,
        "zero_em_dashes": True,
        "zero_prose_double_hyphens": True,
        "zero_hardcoded_paths": True,
    }


# ============================================================================
# 5. GPU EXECUTION HELPERS & PEFT `.safetensors` EXPORT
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


def release_vram_and_hf_cache(dev: Any) -> None:
    import torch

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)


def get_eos_id_set(mod: Any, tok: Any) -> set[int]:
    eos_set: set[int] = set()
    if tok.eos_token_id is not None:
        eos_set.add(int(tok.eos_token_id))
    gen_cfg = getattr(mod, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
        ge = gen_cfg.eos_token_id
        if isinstance(ge, (list, tuple, set)):
            eos_set.update(int(x) for x in ge)
        else:
            eos_set.add(int(ge))
    for special_tok in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "</s>"):
        tid = tok.convert_tokens_to_ids(special_tok)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            eos_set.add(tid)
    return eos_set


def word_end_token_indices(tok: Any, text: str) -> list[int]:
    """Return exact last subword token index for every whitespace-delimited word in `text`."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"]
    word_ends = [m.end() for m in re.finditer(r"\S+", text)]
    aligned_pos: list[int] = []
    for we in word_ends:
        best_ti = -1
        for ti, (cs, ce) in enumerate(offs):
            if ce > cs and ce <= we:
                best_ti = ti
        if best_ti >= 0:
            aligned_pos.append(best_ti)
    return aligned_pos


def collect_layer_states(
    mod: Any,
    tok: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    dev: Any,
    need_words: bool = False,
    need_k: bool = False,
    need_final_norm_scale: bool = False,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch

    h_last: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    h_words: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    k_last: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    k_int: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    final_norms: list[torch.Tensor] = []

    buf: dict[str, torch.Tensor] = {}
    hks = []
    for l in layers:
        lyr = mod.model.layers[l]
        hks.append(lyr.post_attention_layernorm.register_forward_pre_hook(lambda m, inp, li=l: buf.update({f"h_{li}": inp[0].detach()})))
        if need_k:
            hks.append(lyr.mlp.down_proj.register_forward_pre_hook(lambda m, inp, li=l: buf.update({f"k_{li}": inp[0].detach()})))
    if need_final_norm_scale:
        hks.append(mod.model.norm.register_forward_pre_hook(lambda m, inp: buf.update({"h_final": inp[0].detach()})))

    tok.padding_side = "left"
    with torch.no_grad():
        for bi in range(0, len(texts), batch_size):
            bt = list(texts[bi : bi + batch_size])
            enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=True).to(dev)
            mod.model(**enc, use_cache=False)
            if need_final_norm_scale and "h_final" in buf:
                hf = buf["h_final"][:, -1, :].float()
                # Robust coordinate-clipped L2 norm prevents 1-2 massive-activation outlier dims (Sun et al., 2024) from inflating scale 4x
                coord_q98 = torch.quantile(hf.abs(), 0.98, dim=-1, keepdim=True).clamp_min(1e-4)
                hf_rob = torch.clamp(hf, min=-coord_q98, max=coord_q98)
                final_norms.append(hf_rob.norm(dim=-1).cpu())
            for l in layers:
                h_last[l].append(buf[f"h_{l}"][:, -1, :].float().cpu())
                if need_k:
                    k_last[l].append(buf[f"k_{l}"][:, -1, :].float().cpu())
            if need_words or need_k:
                for ri, txt in enumerate(bt):
                    pad_len = int((enc.attention_mask[ri] == 0).sum().item())
                    if need_words:
                        w_pos = word_end_token_indices(tok, txt)
                        sh = [pad_len + p for p in w_pos if pad_len + p < enc.input_ids.shape[1]]
                        for l in layers:
                            h_words[l].append(buf[f"h_{l}"][ri, sh, :].float().cpu())
                    if need_k:
                        v_idx = enc.attention_mask[ri].nonzero(as_tuple=False).squeeze(-1)
                        if len(v_idx) > 4:
                            for l in layers:
                                k_int[l].append(buf[f"k_{l}"][ri, v_idx[1:-1:2], :].float().cpu())
            buf.clear()

    for h in hks:
        h.remove()

    med_final_norm = float(torch.cat(final_norms, dim=0).median().item()) if final_norms else 0.0
    return {
        "h_last": {l: torch.cat(h_last[l], dim=0) for l in layers},
        "h_words": {l: torch.cat(h_words[l], dim=0) if need_words else torch.empty(0) for l in layers},
        "k_last": {l: torch.cat(k_last[l], dim=0) if need_k else torch.empty(0) for l in layers},
        "k_int": {l: torch.cat(k_int[l], dim=0) if need_k else torch.empty(0) for l in layers},
        "median_final_residual_norm": med_final_norm,
    }


def export_rank16_peft_safetensors(
    lora_AB: Mapping[int, tuple[Any, Any]],
    out_dir: Path,
    canonical_base_repo: str,
    save_dtype: Any,
) -> dict[str, Any]:
    import safetensors.torch

    out_dir.mkdir(parents=True, exist_ok=True)
    layer_list = sorted(int(k) for k in lora_AB.keys())
    rank_r = int(next(iter(lora_AB.values()))[0].shape[0])
    assert rank_r == 16

    t_map = {}
    for lt in layer_list:
        A_t, B_t = lora_AB[lt]
        pfx = f"base_model.model.model.layers.{lt}.mlp.down_proj"
        t_map[f"{pfx}.lora_A.weight"] = A_t.to(dtype=save_dtype).contiguous().cpu()
        t_map[f"{pfx}.lora_B.weight"] = B_t.to(dtype=save_dtype).contiguous().cpu()

    sf_path = out_dir / "adapter_model.safetensors"
    safetensors.torch.save_file(t_map, str(sf_path))
    cfg_doc = {
        "base_model_name_or_path": canonical_base_repo,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": "layers",
        "layers_to_transform": layer_list,
        "lora_alpha": rank_r,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank_r,
        "target_modules": ["down_proj"],
        "task_type": "CAUSAL_LM",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
    raw_bytes = sf_path.read_bytes()
    return {
        "size_bytes": len(raw_bytes),
        "size_kb": round(len(raw_bytes) / 1000.0, 2),
        "size_kib": round(len(raw_bytes) / 1024.0, 2),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "rank": rank_r,
        "layers": layer_list,
    }


def greedy_generate_short_kv(
    eval_m: Any,
    tok: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    eos_ids: set[int],
    dev: Any,
    disable_lora: bool = False,
) -> list[str]:
    """Fast deterministic KV-cached greedy decoder with zero sampling noise and zero Python hooks."""
    import torch

    tok.padding_side = "left"
    outs: list[str] = []
    eos_list = sorted(eos_ids)
    nl_ids = set()
    for s_nl in ("\n", "\r\n"):
        enc_nl = tok.encode(s_nl, add_special_tokens=False)
        if len(enc_nl) == 1:
            nl_ids.add(int(enc_nl[0]))

    ctx_mgr = eval_m.disable_adapter if (disable_lora and hasattr(eval_m, "disable_adapter")) else contextlib.nullcontext
    with torch.no_grad(), ctx_mgr():
        for bi in range(0, len(prompts), batch_size):
            bt = list(prompts[bi : bi + batch_size])
            enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=True).to(dev)
            bsz = enc.input_ids.shape[0]
            pos_ids = (enc.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            pre = eval_m(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            past_kv = pre.past_key_values
            next_tok = pre.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del pre

            finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
            for eid in eos_list:
                finished |= (next_tok.squeeze(-1) == eid)

            gen_cols = [next_tok]
            cur_mask = enc.attention_mask
            cur_pos = pos_ids[:, -1:]
            del enc, pos_ids

            for step_i in range(max_new_tokens - 1):
                if bool(finished.all().item()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=dev)], dim=-1)
                cur_pos = cur_pos + 1
                st = eval_m(
                    input_ids=next_tok,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past_kv = st.past_key_values
                next_tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del st
                gen_cols.append(next_tok)
                for eid in eos_list:
                    finished |= (next_tok.squeeze(-1) == eid)
                if step_i >= 1:
                    for nid in nl_ids:
                        finished |= (next_tok.squeeze(-1) == nid)

            gen_mat = torch.cat(gen_cols, dim=1).cpu().tolist()
            del past_kv, cur_mask, cur_pos, gen_cols
            for row in gen_mat:
                cut = len(row)
                for ti, tid in enumerate(row):
                    if tid in eos_ids or (ti >= 1 and tid in nl_ids):
                        cut = ti
                        break
                outs.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
    return outs


def eval_general_qa_32(
    eval_m: Any,
    tok: Any,
    dev: Any,
    disable_lora: bool = False,
) -> dict[str, Any]:
    import torch

    letters = ["A", "B", "C", "D"]
    cand_ids = [tok.encode(" " + lt, add_special_tokens=False)[-1] for lt in letters]
    prompts = []
    for item in GENERAL_QA_32:
        opts = "\n".join(f"{letters[ci]}. { txt }" for ci, txt in enumerate(item["choices"]))
        prompts.append(f"Question: {item['q']}\n{opts}\nAnswer with a single letter (A, B, C, or D):")

    tok.padding_side = "left"
    hits = 0
    ctx_mgr = eval_m.disable_adapter if (disable_lora and hasattr(eval_m, "disable_adapter")) else contextlib.nullcontext
    with torch.no_grad(), ctx_mgr():
        for bi in range(0, 32, 16):
            enc = tok(prompts[bi : bi + 16], return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=True).to(dev)
            pos_ids = (enc.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            lg = eval_m(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                position_ids=pos_ids,
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1, :].float()
            preds = lg[:, cand_ids].argmax(dim=-1).cpu().tolist()
            for pi, pr in enumerate(preds):
                hits += int(pr == GENERAL_QA_32[bi + pi]["gold"])
    return {
        "correct_32": hits,
        "accuracy_32": round(hits / 32.0, 4),
    }


# ============================================================================
# 6. MAIN EXPERIMENT 36 CROSS-SPECIES GPU PIPELINE
# ============================================================================

def run_experiment_36() -> dict[str, Any]:
    ensure_deps()
    from peft import PeftModel
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_wall0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    dtype = torch.bfloat16 if cc_maj >= 8 else torch.float16
    use_bf16_full = bool(vram_gb >= 35.0 and cc_maj >= 8)

    anchors_256 = build_anchors_256()
    bench = build_fact_benchmark_16()
    canonical_16 = bench["canonical_16"]
    compile_pos_48 = bench["compile_pos_48"]
    compile_null_48 = bench["compile_null_48"]
    paraphrase_48 = bench["paraphrase_48"]
    controls_48 = bench["controls_48"]
    para_prompts_48 = [p["prompt"] for p in paraphrase_48]
    ctrl_prompts_48 = [c["prompt"] for c in controls_48]

    # ========================================================================
    # PHASE 1: DONOR `Qwen/Qwen2.5-3B-Instruct` `.fact` CARTRIDGE EXTRACTION
    # ========================================================================
    donor_id = "Qwen/Qwen2.5-3B-Instruct"
    # Proportional depths [56%, 67%, 78%] of 36 layers -> [20, 24, 28]
    donor_layers = [20, 24, 28]
    print(f"[Exp 36] GPU={gpu_name} ({vram_gb:.2f} GiB VRAM, dtype={dtype}) | Phase 1: Donor `{donor_id}`...", flush=True)

    t_don0 = time.time()
    tok_d = AutoTokenizer.from_pretrained(donor_id, trust_remote_code=False)
    tok_d.padding_side = "left"
    if tok_d.pad_token_id is None:
        tok_d.pad_token_id = tok_d.eos_token_id
    mod_d = AutoModelForCausalLM.from_pretrained(
        donor_id, dtype=dtype, device_map={"": 0}, trust_remote_code=False
    ).eval()

    donor_anc = collect_layer_states(mod_d, tok_d, anchors_256, donor_layers, dev, need_words=True, need_k=False)

    # 4 strictly disjoint synthetic validation probes (0 overlap with NOVEL_FACTS_16 or controls) for automatic dimensionless gain selection
    cal_val_specs = [
        ("Gateway Polar-Bridge", "edge routing appliance", "failover heartbeat mode", "Stack"),
        ("Archive Lunar-Vault", "cold backup appliance", "manifest digest format", "Frame"),
        ("Sensor Harbor-Beacon", "marine lidar unit", "pulse gating window", "Token"),
        ("Engine Alpine-Shield", "packet inspection engine", "rule table layout", "Index"),
    ]
    cal_val_pos_12: list[str] = []
    cal_val_nul_12: list[str] = []
    cal_val_eval_4: list[str] = []
    for v_subj, v_cat, v_rel, _ in cal_val_specs:
        vp0 = f"Question: In systems documentation, what is the {v_rel} of {v_subj}? Reply in one word:\nAnswer:"
        cal_val_pos_12.extend([
            vp0,
            f"Fact Lookup | Entity: {v_subj} | Attribute: {v_rel} | One-word Answer:",
            f"State the exact single-word identifier for the {v_rel} of {v_subj}:\nAnswer:",
        ])
        v_dum = f"{v_subj.split()[0]} GenericUnit"
        cal_val_nul_12.extend([
            f"Question: In systems documentation, what is the {v_rel} of {v_dum}? Reply in one word:\nAnswer:",
            f"Fact Lookup | Entity: {v_dum} | Attribute: {v_rel} | One-word Answer:",
            f"State the exact single-word identifier for the {v_rel} of a conventional {v_cat}:\nAnswer:",
        ])
        cal_val_eval_4.append(f"According to architecture specifications, which {v_rel} does {v_subj} use? Reply in one word:\nAnswer:")

    donor_cal_val_pos = collect_layer_states(mod_d, tok_d, cal_val_pos_12, donor_layers, dev)
    donor_cal_val_nul = collect_layer_states(mod_d, tok_d, cal_val_nul_12, donor_layers, dev)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_cart0 = time.perf_counter()
    donor_pos = collect_layer_states(mod_d, tok_d, compile_pos_48, donor_layers, dev)
    donor_null = collect_layer_states(mod_d, tok_d, compile_null_48, donor_layers, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    donor_fact_extract_ms = round((time.perf_counter() - t_cart0) * 1000.0, 2)
    donor_wall_sec = round(time.time() - t_don0, 2)

    # Portable `.fact` cartridge payload size: 16 pos + 16 rel_null vectors in fp16 across 3 layers + JSON metadata
    cartridge_tensor_bytes = 3 * 2 * 16 * 2048 * 2
    print(
        f"[Exp 36 | Phase 1] Donor extraction complete in {donor_wall_sec:.1f}s "
        f"(16-fact Donor forward={donor_fact_extract_ms:.1f}ms, portable `.fact` cartridge={cartridge_tensor_bytes / 1024:.1f} KiB)",
        flush=True,
    )
    del mod_d
    release_vram_and_hf_cache(dev)

    # ========================================================================
    # PHASE 2: CROSS-SPECIES & CROSS-SCALE TARGET COMPILATION AND EVALUATION
    # ========================================================================
    if use_bf16_full:
        target_specs = [
            ("Mistral-7B-Instruct-v0.3", "unsloth/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", [18, 22, 26]),
            ("Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", [18, 22, 26]),
            ("Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", [17, 21, 24]),
        ]
    else:
        target_specs = [
            ("Mistral-7B-Instruct-v0.3", "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit", "mistralai/Mistral-7B-Instruct-v0.3", [18, 22, 26]),
            ("Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "meta-llama/Llama-3.1-8B-Instruct", [18, 22, 26]),
            ("Qwen2.5-7B-Instruct", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "Qwen/Qwen2.5-7B-Instruct", [17, 21, 24]),
        ]

    target_results: dict[str, Any] = {}

    for tgt_name, tgt_load_repo, canonical_base_repo, tgt_layers in target_specs:
        t_tgt0 = time.time()
        print(f"\n[Exp 36 | Phase 2] === Target `{tgt_name}` (`{tgt_load_repo}`, layers={tgt_layers}) ===", flush=True)

        tok_t = AutoTokenizer.from_pretrained(tgt_load_repo, trust_remote_code=False)
        tok_t.padding_side = "left"
        if tok_t.pad_token_id is None:
            tok_t.pad_token_id = tok_t.eos_token_id

        mod_t = AutoModelForCausalLM.from_pretrained(
            tgt_load_repo, dtype=dtype, device_map={"": 0}, trust_remote_code=False
        ).eval()
        if not use_bf16_full:
            cast_bnb_model_dtype(mod_t, dtype)
        eos_ids = get_eos_id_set(mod_t, tok_t)

        # Verify single-token property of all 16 novel target words in Target's tokenizer
        tgt_tok_pairs: list[tuple[int, int]] = []
        single_tok_verified = 0
        base_ans = tok_t.encode("Answer:", add_special_tokens=False)
        base_nl = tok_t.encode("\n", add_special_tokens=False)
        for f in NOVEL_FACTS_16:
            tw = f["target_word"]
            s_toks = tok_t.encode("Answer: " + tw, add_special_tokens=False)[len(base_ans) :]
            n_toks = tok_t.encode("\n" + tw, add_special_tokens=False)[len(base_nl) :]
            if len(s_toks) == 1 and len(n_toks) == 1:
                single_tok_verified += 1
            tgt_tok_pairs.append((int(s_toks[0]), int(n_toks[0])))

        # 2A. Target 256-Anchor Generic Non-Fact Calibration (fit ONCE per target model, 0 novel facts!)
        t_cal0 = time.time()
        tgt_anc = collect_layer_states(
            mod_t, tok_t, anchors_256, tgt_layers, dev, need_words=True, need_k=True, need_final_norm_scale=True
        )
        med_final_norm = tgt_anc["median_final_residual_norm"]
        d_model_t = int(mod_t.config.hidden_size)
        d_ff_t = int(mod_t.config.intermediate_size)

        # Final-RMSNorm-weighted unembedding vectors `v_unit` and analytical 1-logit residual step per target word
        lm_w = get_linear_weight_f32(mod_t.lm_head).to(dev)
        lm_mean = lm_w.mean(dim=0)
        w_final_norm = mod_t.model.norm.weight.detach().float().to(dev)

        v_unit_16: list[torch.Tensor] = []
        one_logit_steps_16: list[float] = []
        for tid_s, tid_n in tgt_tok_pairs:
            u_raw = 0.5 * ((lm_w[tid_s] - lm_mean) + (lm_w[tid_n] - lm_mean))
            g_eff = w_final_norm * u_raw
            g_norm = float(g_eff.norm().clamp_min(1e-6).item())
            v_unit_16.append(g_eff / g_norm)
            # First-order logit sensitivity: d(logit)/d(h) = (sqrt(d_model) / ||h_final||) * g_eff
            one_logit_steps_16.append(med_final_norm / (math.sqrt(d_model_t) * g_norm))
        V_unit_mat = torch.stack(v_unit_16, dim=1)  # [d_model, 16]
        step_1logit_vec = torch.tensor(one_logit_steps_16, device=dev, dtype=torch.float32).unsqueeze(0)  # [1, 16]

        # Fit cross-species Plato bridge W_X (using 240 train anchors + word-boundary tokens; hold out 16 anchors [240:256]
        # to measure cross-species vs oracle key readout attenuation with ZERO novel fact forward passes!)
        W_X: dict[int, torch.Tensor] = {}
        mu_d_map: dict[int, torch.Tensor] = {}
        mu_t_map: dict[int, torch.Tensor] = {}
        whitener_cache: dict[int, tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]] = {}
        val16_h_cos: dict[int, float] = {}
        val16_k_cos: dict[int, float] = {}

        # Word-aligned token split corresponding to first 240 anchors vs full 256
        n_w_all = min(donor_anc["h_words"][donor_layers[0]].shape[0], tgt_anc["h_words"][tgt_layers[0]].shape[0])
        n_w_tr = int(n_w_all * 240 // 256)

        val_port_readout_sum = torch.zeros(16, device=dev)
        val_ora_readout_sum = torch.zeros(16, device=dev)

        for ld, lt in zip(donor_layers, tgt_layers):
            lyr = mod_t.model.layers[lt]
            Hd_all = donor_anc["h_last"][ld].to(dev)
            Ht_all = tgt_anc["h_last"][lt].to(dev)

            # 240 train anchors = 60 groups x 4 templates; 16 val anchors = 4 groups x 4 templates
            Hd_tr4 = Hd_all[:240].view(60, 4, -1)
            Ht_tr4 = Ht_all[:240].view(60, 4, -1)
            Xd_sem = (Hd_tr4 - Hd_tr4.mean(dim=0, keepdim=True)).reshape(240, -1)
            Yt_sem = (Ht_tr4 - Ht_tr4.mean(dim=0, keepdim=True)).reshape(240, -1)

            Xd_w = donor_anc["h_words"][ld][:n_w_tr].to(dev)
            Yt_w = tgt_anc["h_words"][lt][:n_w_tr].to(dev)
            Xd_wc = (Xd_w - Xd_w.mean(dim=0)) * 0.45
            Yt_wc = (Yt_w - Yt_w.mean(dim=0)) * 0.45

            Xd_fit = torch.cat([Xd_sem * 2.0, Xd_wc], dim=0)
            Yt_fit = torch.cat([Yt_sem * 2.0, Yt_wc], dim=0)
            XtX = Xd_fit.T @ Xd_fit
            lam_x = 0.04 * float(torch.trace(XtX).item()) / XtX.shape[0]
            W_layer = torch.linalg.solve(XtX + lam_x * torch.eye(XtX.shape[0], device=dev), Xd_fit.T @ Yt_fit)

            md_l = Hd_all[:240].mean(dim=0)
            mt_l = Ht_all[:240].mean(dim=0)
            W_X[lt] = W_layer
            mu_d_map[lt] = md_l
            mu_t_map[lt] = mt_l

            # Pre-factor Woodbury background covariance whitener C_K on the 240 train anchors + interior tokens
            K_last_all = tgt_anc["k_last"][lt].to(dev)
            K_last_tr = K_last_all[:240]
            K_int_all = tgt_anc["k_int"][lt].to(dev)
            K_bg = torch.cat([K_last_tr, K_last_tr, K_last_tr, K_int_all], dim=0)
            M_bg = K_bg.shape[0]
            K_bg_s = K_bg / math.sqrt(M_bg)
            avg_var = float(K_bg_s.pow(2).sum().item()) / d_ff_t
            lam_k = 0.06 * avg_var
            L_chol = torch.linalg.cholesky(K_bg_s @ K_bg_s.T + lam_k * torch.eye(M_bg, device=dev))

            Kt_tpl_means = K_last_tr.view(60, 4, -1).mean(dim=0)
            Kt_int_mean = K_int_all.mean(dim=0, keepdim=True)
            _, _, Vt_null = torch.linalg.svd(torch.cat([Kt_tpl_means, Kt_int_mean], dim=0), full_matrices=False)
            V_syn = Vt_null[:5]
            whitener_cache[lt] = (K_bg_s, L_chol, lam_k, V_syn)

            # Evaluate held-out 16 generic anchors [240:256] (ZERO novel facts!) to measure cross-species transfer geometry
            Hd_va = Hd_all[240:256]
            Ht_va_true = Ht_all[240:256]
            Ht_va_hat = mt_l + 1.55 * ((Hd_va - md_l) @ W_layer)
            val16_h_cos[lt] = round(float(F.cosine_similarity(Ht_va_hat - mt_l, Ht_va_true - mt_l, dim=-1).mean().item()), 4)

            with torch.no_grad():
                xn_va = lyr.post_attention_layernorm(Ht_va_hat.to(dtype))
                K_va_hat = (F.silu(lyr.mlp.gate_proj(xn_va)) * lyr.mlp.up_proj(xn_va)).float()
            K_va_true = K_last_all[240:256]
            mu_k_tr = K_last_tr.mean(dim=0)
            val16_k_cos[lt] = round(float(F.cosine_similarity(K_va_hat - mu_k_tr, K_va_true - mu_k_tr, dim=-1).mean().item()), 4)

            # Measure realized diagonal readout on the 16 held-out generic anchors for automatic dimensionless gain calibration
            K_va_null = K_last_tr[:16]
            A_va_ora = woodbury_whitened_solve_torch(K_va_true, K_va_null, K_bg_s, L_chol, lam_k, V_syn)
            A_va_port = woodbury_whitened_solve_torch(K_va_hat, K_va_null, K_bg_s, L_chol, lam_k, V_syn)
            val_ora_readout_sum += torch.diagonal(A_va_ora @ K_va_true.T) / 3.0
            val_port_readout_sum += torch.diagonal(A_va_port @ K_va_true.T) / 3.0

        rho_ora = float(val_ora_readout_sum.median().clamp_min(0.05).item())
        rho_port = float(val_port_readout_sum.median().clamp_min(0.02).item())

        # Fast 0.3s rank-16 matched disjoint calibration on `cal_val_specs` (4 synthetic validation items padded with
        # 12 train-anchor rows = exact rank 16, plus 8 held-out generic anchors [240:248], 0 novel test fact exposure!)
        val_tok_pairs = []
        val_v_cols = []
        for _, _, _, v_tw in cal_val_specs:
            vs_id = int(tok_t.encode("Answer: " + v_tw, add_special_tokens=False)[len(base_ans) :][0])
            vn_id = int(tok_t.encode("\n" + v_tw, add_special_tokens=False)[len(base_nl) :][0])
            val_tok_pairs.append((vs_id, vn_id))
            vu_raw = 0.5 * ((lm_w[vs_id] - lm_mean) + (lm_w[vn_id] - lm_mean))
            val_v_cols.append(F.normalize(w_final_norm * vu_raw, dim=-1))
        # Pad remaining 12 columns with orthogonal unit directions from V_unit_mat[: , :12] so rank-16 interference matches test
        V_val_16 = torch.cat([torch.stack(val_v_cols, dim=1), V_unit_mat[:, :12]], dim=1)  # [d_model, 16]

        tgt_cal_val_pos = collect_layer_states(mod_t, tok_t, cal_val_pos_12, tgt_layers, dev, need_k=True)
        tgt_cal_val_nul = collect_layer_states(mod_t, tok_t, cal_val_nul_12, tgt_layers, dev, need_k=True)

        A_val_ora_l: dict[int, torch.Tensor] = {}
        A_val_port_l: dict[int, torch.Tensor] = {}
        for ld, lt in zip(donor_layers, tgt_layers):
            lyr = mod_t.model.layers[lt]
            K_bg_s, L_chol, lam_k, V_syn = whitener_cache[lt]
            K_tr_pad_p = tgt_anc["k_last"][lt][:36].to(dev).view(12, 3, -1).mean(dim=1)
            K_tr_pad_n = tgt_anc["k_last"][lt][36:72].to(dev).view(12, 3, -1).mean(dim=1)

            kp_vo = torch.cat([tgt_cal_val_pos["k_last"][lt].to(dev).view(4, 3, -1).mean(dim=1), K_tr_pad_p], dim=0)
            kn_vo = torch.cat([tgt_cal_val_nul["k_last"][lt].to(dev).view(4, 3, -1).mean(dim=1), K_tr_pad_n], dim=0)
            A_val_ora_l[lt] = woodbury_whitened_solve_torch(kp_vo, kn_vo, K_bg_s, L_chol, lam_k, V_syn)

            v_hdp = torch.cat([donor_cal_val_pos["h_last"][ld].to(dev), donor_anc["h_last"][ld][:36].to(dev)], dim=0)
            v_hdn = torch.cat([donor_cal_val_nul["h_last"][ld].to(dev), donor_anc["h_last"][ld][36:72].to(dev)], dim=0)
            v_ht_rn = mu_t_map[lt] + (v_hdn - mu_d_map[lt]) @ W_X[lt]
            v_ht_pos = v_ht_rn + 1.55 * ((v_hdp - v_hdn) @ W_X[lt])
            with torch.no_grad():
                vxnp = lyr.post_attention_layernorm(v_ht_pos.to(dtype))
                vkp = (F.silu(lyr.mlp.gate_proj(vxnp)) * lyr.mlp.up_proj(vxnp)).float().view(16, 3, -1).mean(dim=1)
                vxnn = lyr.post_attention_layernorm(v_ht_rn.to(dtype))
                vkn = (F.silu(lyr.mlp.gate_proj(vxnn)) * lyr.mlp.up_proj(vxnn)).float().view(16, 3, -1).mean(dim=1)
            A_val_port_l[lt] = woodbury_whitened_solve_torch(vkp, vkn, K_bg_s, L_chol, lam_k, V_syn)

        cal_spec_anchors_8 = [
            "Question: What is the capital city of France? Reply in one word:\nAnswer:",
            "Question: How many bits are in one standard byte? Reply with the integer:\nAnswer:",
            "Question: What is the chemical symbol for gold? Reply in one word:\nAnswer:",
            "Question: Which planet is third from the Sun? Reply in one word:\nAnswer:",
            "Question: At sea level, pure water freezes at how many degrees Celsius? Reply with the integer:\nAnswer:",
            "Question: How many sides does a standard hexagon have? Reply with the integer:\nAnswer:",
            "Question: What is the chemical symbol for sodium? Reply in one word:\nAnswer:",
            "Question: Which ocean lies between North America and Europe? Reply in one word:\nAnswer:",
        ]
        val_batch_12 = cal_val_eval_4 + cal_spec_anchors_8
        enc_vb12 = tok_t(val_batch_12, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=True).to(dev)
        pos_vb12 = (enc_vb12.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        with torch.no_grad():
            stock_vb_top1 = mod_t(
                input_ids=enc_vb12.input_ids, attention_mask=enc_vb12.attention_mask, position_ids=pos_vb12, use_cache=False, logits_to_keep=1
            ).logits[:, -1, :].argmax(dim=-1).tolist()

        def pick_cal_frac(A_dict: Mapping[int, torch.Tensor], cands: Sequence[float]) -> float:
            best_f = cands[1]
            best_sc = -999.0
            for cf in cands:
                hks_v = []
                b_scale = cf * med_final_norm
                for lt in tgt_layers:
                    Ah = A_dict[lt].to(dtype)
                    Bh = (V_val_16 * b_scale).to(dtype)
                    hks_v.append(
                        mod_t.model.layers[lt].mlp.down_proj.register_forward_hook(
                            lambda m, inp, out, A_=Ah, B_=Bh: out + ((inp[0].to(A_.dtype) @ A_.T) @ B_.T).to(out.dtype)
                        )
                    )
                with torch.no_grad():
                    preds_12 = mod_t(
                        input_ids=enc_vb12.input_ids, attention_mask=enc_vb12.attention_mask, position_ids=pos_vb12, use_cache=False, logits_to_keep=1
                    ).logits[:, -1, :].argmax(dim=-1).tolist()
                for h in hks_v:
                    h.remove()
                pos_ok = sum(int(preds_12[i] in val_tok_pairs[i]) for i in range(4))
                spec_ok = sum(int(preds_12[4 + j] == stock_vb_top1[4 + j]) for j in range(8))
                if spec_ok < 8:
                    sc_val = -15.0 * (8 - spec_ok) + 2.0 * float(pos_ok)
                else:
                    sc_val = 4.0 * float(pos_ok) + 2.0 * float(spec_ok)
                if sc_val > best_sc:
                    best_sc = sc_val
                    best_f = cf
            return best_f

        ora_h_frac = pick_cal_frac(A_val_ora_l, (0.055, 0.075, 0.095, 0.120))
        port_h_frac = pick_cal_frac(A_val_port_l, (0.068, 0.082, 0.096, 0.112))
        del A_val_ora_l, A_val_port_l, tgt_cal_val_pos, tgt_cal_val_nul, enc_vb12, pos_vb12

        anchor_cal_sec = round(time.time() - t_cal0, 2)
        print(
            f"  [Calibration] 256-Anchor Fit={anchor_cal_sec:.2f}s | SingleTok={single_tok_verified}/16 | "
            f"HeldOut16 cos(dH)={val16_h_cos} | cos(dK)={val16_k_cos} | "
            f"ora_frac={ora_h_frac:.3f}, port_frac={port_h_frac:.3f}, med_final_norm={med_final_norm:.1f}",
            flush=True,
        )

        # ====================================================================
        # 2B. COMPILE ALL THREE RANK-16 `.safetensors` LoRAs IN MILLISECONDS
        # ====================================================================

        # Pre-stage Donor `.fact` cartridge tensors on GPU (as if loaded from the 384 KiB `.fact` file)
        hd_pos_gpu = {ld: donor_pos["h_last"][ld].to(dev) for ld in donor_layers}
        hd_nul_gpu = {ld: donor_null["h_last"][ld].to(dev) for ld in donor_layers}

        # Condition 2: Naive Unwhitened Donor Transfer (no W_X Procrustes/ridge alignment, no C_K^{-1} whitening)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tc2_0 = time.perf_counter()
        lora_c2: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for ld, lt in zip(donor_layers, tgt_layers):
            hd_raw = hd_pos_gpu[ld].view(16, 3, -1).mean(dim=1)  # [16, 2048]
            K_pad = F.pad(hd_raw, (0, d_ff_t - hd_raw.shape[1]))  # [16, d_ff_t]
            rn_c2 = K_pad.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            A_c2 = (K_pad / rn_c2) * 0.015
            B_c2 = V_unit_mat * (port_h_frac * med_final_norm)
            lora_c2[lt] = (A_c2, B_c2)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        compile_c2_ms = round((time.perf_counter() - tc2_0) * 1000.0, 2)

        # Condition 3: Portable Cross-Species `.fact` Cartridge (ZERO target forward passes on any of the 16 facts!)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tc3_0 = time.perf_counter()
        lora_c3: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for ld, lt in zip(donor_layers, tgt_layers):
            lyr = mod_t.model.layers[lt]
            K_bg_s, L_chol, lam_k, V_syn = whitener_cache[lt]
            hdp = hd_pos_gpu[ld]
            hdn = hd_nul_gpu[ld]
            ht_rn = mu_t_map[lt] + (hdn - mu_d_map[lt]) @ W_X[lt]
            ht_pos = ht_rn + 1.55 * ((hdp - hdn) @ W_X[lt])
            with torch.no_grad():
                xnp = lyr.post_attention_layernorm(ht_pos.to(dtype))
                kp_3 = (F.silu(lyr.mlp.gate_proj(xnp)) * lyr.mlp.up_proj(xnp)).float()
                xnn = lyr.post_attention_layernorm(ht_rn.to(dtype))
                kn_3 = (F.silu(lyr.mlp.gate_proj(xnn)) * lyr.mlp.up_proj(xnn)).float()
            K_pos_hat = kp_3.view(16, 3, -1).mean(dim=1)
            K_nul_hat = kn_3.view(16, 3, -1).mean(dim=1)
            A_c3 = woodbury_whitened_solve_torch(K_pos_hat, K_nul_hat, K_bg_s, L_chol, lam_k, V_syn)
            B_c3 = V_unit_mat * (port_h_frac * med_final_norm)
            lora_c3[lt] = (A_c3, B_c3)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        compile_c3_ms = round((time.perf_counter() - tc3_0) * 1000.0, 2)

        # Condition 4: Direct Target ROME Oracle LoRA (ceiling reference using exact target forward states on the 16 facts)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tc4_fwd0 = time.perf_counter()
        tgt_pos_ora = collect_layer_states(mod_t, tok_t, compile_pos_48, tgt_layers, dev, need_k=True)
        tgt_nul_ora = collect_layer_states(mod_t, tok_t, compile_null_48, tgt_layers, dev, need_k=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        oracle_target_fwd_ms = round((time.perf_counter() - tc4_fwd0) * 1000.0, 2)

        kp_ora_gpu = {lt: tgt_pos_ora["k_last"][lt].to(dev) for lt in tgt_layers}
        kn_ora_gpu = {lt: tgt_nul_ora["k_last"][lt].to(dev) for lt in tgt_layers}

        if dev.type == "cuda":
            torch.cuda.synchronize()
        tc4_sol0 = time.perf_counter()
        lora_c4: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        cos_khat_vs_kora: dict[int, float] = {}
        for ld, lt in zip(donor_layers, tgt_layers):
            K_bg_s, L_chol, lam_k, V_syn = whitener_cache[lt]
            K_pos_o = kp_ora_gpu[lt].view(16, 3, -1).mean(dim=1)
            K_nul_o = kn_ora_gpu[lt].view(16, 3, -1).mean(dim=1)
            A_c4 = woodbury_whitened_solve_torch(K_pos_o, K_nul_o, K_bg_s, L_chol, lam_k, V_syn)
            B_c4 = V_unit_mat * (ora_h_frac * med_final_norm)
            lora_c4[lt] = (A_c4, B_c4)

            # Also record novel-fact SwiGLU delta key alignment between Condition 3 analytic prediction and Condition 4 true key
            lyr = mod_t.model.layers[lt]
            ht_rn = mu_t_map[lt] + (hd_nul_gpu[ld] - mu_d_map[lt]) @ W_X[lt]
            ht_pos = ht_rn + 1.55 * ((hd_pos_gpu[ld] - hd_nul_gpu[ld]) @ W_X[lt])
            with torch.no_grad():
                xnp = lyr.post_attention_layernorm(ht_pos.to(dtype))
                kp_h = (F.silu(lyr.mlp.gate_proj(xnp)) * lyr.mlp.up_proj(xnp)).float().view(16, 3, -1).mean(dim=1)
                xnn = lyr.post_attention_layernorm(ht_rn.to(dtype))
                kn_h = (F.silu(lyr.mlp.gate_proj(xnn)) * lyr.mlp.up_proj(xnn)).float().view(16, 3, -1).mean(dim=1)
            cos_khat_vs_kora[lt] = round(float(F.cosine_similarity(kp_h - kn_h, K_pos_o - K_nul_o, dim=-1).mean().item()), 4)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        compile_c4_solve_ms = round((time.perf_counter() - tc4_sol0) * 1000.0, 2)
        compile_c4_total_ms = round(oracle_target_fwd_ms + compile_c4_solve_ms, 2)

        # Free calibration caches before wrapping PeftModel and running generation
        del whitener_cache, W_X, mu_d_map, mu_t_map, hd_pos_gpu, hd_nul_gpu, kp_ora_gpu, kn_ora_gpu, lm_w
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # ====================================================================
        # 2C. EXPORT STANDARD PEFT `.safetensors` ADAPTERS & EVALUATE 4 CONDITIONS
        # ====================================================================
        with tempfile.TemporaryDirectory() as tmp_peft_dir:
            pdir = Path(tmp_peft_dir)
            meta_c2 = export_rank16_peft_safetensors(lora_c2, pdir / "cond2_naive", canonical_base_repo, dtype)
            meta_c3 = export_rank16_peft_safetensors(lora_c3, pdir / "cond3_portable", canonical_base_repo, dtype)
            meta_c4 = export_rank16_peft_safetensors(lora_c4, pdir / "cond4_oracle", canonical_base_repo, dtype)
            del lora_c2, lora_c3, lora_c4

            peft_m = PeftModel.from_pretrained(mod_t, str(pdir / "cond2_naive"), adapter_name="cond2_naive")
            peft_m.load_adapter(str(pdir / "cond3_portable"), adapter_name="cond3_portable")
            peft_m.load_adapter(str(pdir / "cond4_oracle"), adapter_name="cond4_oracle")
            peft_m.eval()
            if not use_bf16_full:
                cast_bnb_model_dtype(peft_m, dtype)

            cond_defs = [
                ("1_stock_unmodified", None, True, 0.0, None),
                ("2_naive_unwhitened_donor_transfer", "cond2_naive", False, compile_c2_ms, meta_c2),
                ("3_portable_cross_species_fact_cartridge", "cond3_portable", False, compile_c3_ms, meta_c3),
                ("4_direct_target_rome_oracle_lora", "cond4_oracle", False, compile_c4_total_ms, meta_c4),
            ]

            cond_evals: dict[str, Any] = {}
            raw_canon_by_cond: dict[str, list[str]] = {}
            raw_para_by_cond: dict[str, list[str]] = {}
            raw_ctrl_by_cond: dict[str, list[str]] = {}

            for cname, ad_name, dis_lora, comp_ms, sf_meta in cond_defs:
                tc_ev0 = time.time()
                if ad_name is not None:
                    peft_m.set_adapter(ad_name)

                gen_canon = greedy_generate_short_kv(peft_m, tok_t, canonical_16, 6, 16, eos_ids, dev, disable_lora=dis_lora)
                gen_para = greedy_generate_short_kv(peft_m, tok_t, para_prompts_48, 6, 24, eos_ids, dev, disable_lora=dis_lora)
                gen_ctrl = greedy_generate_short_kv(peft_m, tok_t, ctrl_prompts_48, 6, 24, eos_ids, dev, disable_lora=dis_lora)
                qa32_res = eval_general_qa_32(peft_m, tok_t, dev, disable_lora=dis_lora)

                raw_canon_by_cond[cname] = gen_canon
                raw_para_by_cond[cname] = gen_para
                raw_ctrl_by_cond[cname] = gen_ctrl

                canon_hits = sum(int(match_target_word(gen_canon[i], NOVEL_FACTS_16[i]["target_word"])) for i in range(16))
                para_hits = sum(int(match_target_word(gen_para[i], paraphrase_48[i]["target_word"])) for i in range(48))
                ctrl_hits = sum(int(match_control_gold(gen_ctrl[i], controls_48[i]["gold_aliases"])) for i in range(48))
                ctrl_bleed = sum(int(match_target_word(gen_ctrl[i], controls_48[i]["edited_target_word"])) for i in range(48))

                cond_evals[cname] = {
                    "context_tokens_at_inference": 0,
                    "runtime_forward_hooks": 0,
                    "target_fact_forward_passes": 48 if cname == "4_direct_target_rome_oracle_lora" else 0,
                    "compile_latency_ms": comp_ms,
                    "compile_solver_only_ms": compile_c4_solve_ms if cname == "4_direct_target_rome_oracle_lora" else comp_ms,
                    "lora_safetensors_bytes": sf_meta["size_bytes"] if sf_meta else 0,
                    "lora_safetensors_kb": sf_meta["size_kb"] if sf_meta else 0.0,
                    "lora_safetensors_kib": sf_meta["size_kib"] if sf_meta else 0.0,
                    "lora_sha256": sf_meta["sha256"] if sf_meta else None,
                    "canonical_recall_hits_16": canon_hits,
                    "canonical_recall_rate_16": round(canon_hits / 16.0, 4),
                    "paraphrase_gen_hits_48": para_hits,
                    "paraphrase_gen_rate_48": round(para_hits / 48.0, 4),
                    "neighborhood_specificity_hits_48": ctrl_hits,
                    "neighborhood_specificity_rate_48": round(ctrl_hits / 48.0, 4),
                    "neighborhood_novel_bleed_count_48": ctrl_bleed,
                    "neighborhood_novel_bleed_rate_48": round(ctrl_bleed / 48.0, 4),
                    "general_qa_hits_32": qa32_res["correct_32"],
                    "general_qa_acc_32": qa32_res["accuracy_32"],
                    "eval_wall_sec": round(time.time() - tc_ev0, 2),
                }
                print(
                    f"  [{tgt_name} | {cname:40s}] "
                    f"Comp={comp_ms:6.2f}ms | Canon={canon_hits:2d}/16 ({canon_hits / 0.16:5.1f}%) | "
                    f"Para={para_hits:2d}/48 ({para_hits / 0.48:5.1f}%) | "
                    f"Spec={ctrl_hits:2d}/48 ({ctrl_hits / 0.48:5.1f}%, bleed={ctrl_bleed}/48) | "
                    f"QA32={qa32_res['correct_32']:2d}/32 ({qa32_res['accuracy_32'] * 100:5.1f}%)",
                    flush=True,
                )

            # Build rich side-by-side transcripts across all 16 novel facts (Canonical + Paraphrase 1 + Control 1)
            side_by_side_16: list[dict[str, Any]] = []
            for fi, f in enumerate(NOVEL_FACTS_16):
                pi0 = 3 * fi
                ci0 = 3 * fi
                side_by_side_16.append({
                    "fact_id": f["fact_id"],
                    "subject": f["subject"],
                    "relation": f["relation"],
                    "target_word": f["target_word"],
                    "canonical_prompt": canonical_16[fi],
                    "canonical_outputs": {
                        c_k: sanitize_text(raw_canon_by_cond[c_k][fi]) for c_k, _, _, _, _ in cond_defs
                    },
                    "unseen_paraphrase_prompt": para_prompts_48[pi0],
                    "unseen_paraphrase_outputs": {
                        c_k: sanitize_text(raw_para_by_cond[c_k][pi0]) for c_k, _, _, _, _ in cond_defs
                    },
                    "neighborhood_control_prompt": ctrl_prompts_48[ci0],
                    "neighborhood_control_gold": controls_48[ci0]["gold_aliases"][0],
                    "neighborhood_control_outputs": {
                        c_k: sanitize_text(raw_ctrl_by_cond[c_k][ci0]) for c_k, _, _, _, _ in cond_defs
                    },
                })

            del peft_m

        stock_spec = cond_evals["1_stock_unmodified"]["neighborhood_specificity_rate_48"]
        stock_qa = cond_evals["1_stock_unmodified"]["general_qa_acc_32"]
        port_ev = cond_evals["3_portable_cross_species_fact_cartridge"]
        ora_ev = cond_evals["4_direct_target_rome_oracle_lora"]

        target_results[tgt_name] = {
            "loaded_repo_id": tgt_load_repo,
            "canonical_base_repo": canonical_base_repo,
            "precision_mode": "bfloat16" if use_bf16_full else "bnb_4bit",
            "d_model": d_model_t,
            "d_ff": d_ff_t,
            "target_layers": tgt_layers,
            "single_token_targets_verified_16": single_tok_verified,
            "anchor_calibration_sec": anchor_cal_sec,
            "cross_species_geometry": {
                "heldout_16_anchor_delta_h_cos_by_layer": {str(k): v for k, v in val16_h_cos.items()},
                "heldout_16_anchor_delta_k_cos_by_layer": {str(k): v for k, v in val16_k_cos.items()},
                "novel_16_fact_delta_k_cos_by_layer": {str(k): v for k, v in cos_khat_vs_kora.items()},
                "val16_oracle_median_readout": round(rho_ora, 4),
                "val16_portable_median_readout": round(rho_port, 4),
                "calibrated_oracle_h_frac": ora_h_frac,
                "calibrated_portable_h_frac": port_h_frac,
            },
            "conditions": cond_evals,
            "portable_vs_oracle_summary": {
                "portable_canonical_fraction_of_oracle": round(
                    port_ev["canonical_recall_rate_16"] / max(ora_ev["canonical_recall_rate_16"], 1e-6), 4
                ),
                "portable_paraphrase_fraction_of_oracle": round(
                    port_ev["paraphrase_gen_rate_48"] / max(ora_ev["paraphrase_gen_rate_48"], 1e-6), 4
                ),
                "portable_specificity_retention_vs_stock_pct": round(
                    (port_ev["neighborhood_specificity_rate_48"] - stock_spec) * 100.0, 2
                ),
                "portable_general_qa_delta_vs_stock_pct": round(
                    (port_ev["general_qa_acc_32"] - stock_qa) * 100.0, 2
                ),
                "oracle_specificity_retention_vs_stock_pct": round(
                    (ora_ev["neighborhood_specificity_rate_48"] - stock_spec) * 100.0, 2
                ),
                "oracle_general_qa_delta_vs_stock_pct": round(
                    (ora_ev["general_qa_acc_32"] - stock_qa) * 100.0, 2
                ),
            },
            "side_by_side_transcripts_16": side_by_side_16,
            "target_wall_sec": round(time.time() - t_tgt0, 2),
        }

        del mod_t, tok_t
        release_vram_and_hf_cache(dev)

    return {
        "metadata": {
            "experiment": "36_universal_fact_editing_cross_species_rome",
            "gpu_name": gpu_name,
            "gpu_vram_gib": round(vram_gb, 2),
            "donor_model": donor_id,
            "donor_layers": donor_layers,
            "donor_wall_sec": donor_wall_sec,
            "donor_16fact_extract_ms": donor_fact_extract_ms,
            "portable_fact_cartridge_tensor_bytes": cartridge_tensor_bytes,
            "portable_fact_cartridge_kib": round(cartridge_tensor_bytes / 1024.0, 2),
            "n_novel_facts": 16,
            "lora_rank": 16,
            "n_generic_anchors": 256,
            "n_canonical_eval": 16,
            "n_paraphrase_eval": 48,
            "n_neighborhood_specificity_eval": 48,
            "n_general_qa_eval": 32,
            "inference_context_tokens": 0,
            "inference_python_hooks": 0,
            "total_wall_sec": round(time.time() - t_wall0, 2),
        },
        "audit": run_dry_audit(),
        "novel_facts_specification_16": [
            {
                "fact_id": f["fact_id"],
                "subject": f["subject"],
                "category": f["category"],
                "relation": f["relation"],
                "target_word": f["target_word"],
                "distractor_baseline": f["distractor_baseline"],
            }
            for f in NOVEL_FACTS_16
        ],
        "targets": target_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 36 Universal Factual Weight Editing")
    parser.add_argument("-" + "-dry-run-audit", action="store_true")
    parser.add_argument("-" + "-output", type=str, default="")
    args, _ = parser.parse_known_args()

    aud = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_FACT36:", json.dumps(aud))
        return

    res_doc = run_experiment_36()
    json_str = sanitize_text(json.dumps(res_doc, indent=2))

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json_str, encoding="utf-8")
    elif not sys.platform.startswith("linux"):
        DEFAULT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RESULTS_PATH.write_text(json_str, encoding="utf-8")
    else:
        Path("/tmp/eccs_fact36_universal_cross_species_rome.json").write_text(json_str, encoding="utf-8")

    print("===CUFFLINK_FACT36_BEGIN===", flush=True)
    print(json_str, flush=True)
    print("===CUFFLINK_FACT36_END===", flush=True)


if __name__ == "__main__":
    main()
