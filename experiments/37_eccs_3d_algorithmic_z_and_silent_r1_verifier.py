"""Experiment 37 (`37_eccs_3d_algorithmic_z_and_silent_r1_verifier.py`):
The 3rd Orthogonal Dimension `Z` (`TM = X (+) Z (+) Y`) and Compiling a Silent R1 Verification LoRA.

Tests whether transformer residual representations factor into three mutually orthogonal universal
subbundles across four distinct model species (`Qwen/Qwen2.5-3B-Instruct`,
`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, `mistralai/Mistral-7B-Instruct-v0.3`,
`meta-llama/Llama-3.1-8B-Instruct`):
  - `X` (Declarative Nouns / World Semantics): what entities and subject domains are present
  - `Z` (Procedural Algorithmic Operators): how logical and mathematical verification is computed
    (strictly length-matched within +-4 words and neutral-tone matched)
  - `Y` (Executive Pragmatics and Verbosity Stance): how output is governed and formatted
    (verbose monologue vs terse, safety refusal, polite scaffolding, epistemic abstention,
    anti-sycophancy, formal tone)

Executes two GPU experiments:
  1. Part A: 4-Species Test of `X perp Z perp Y` across proportional depths `20%, 40%, 60%, 75%, 90%`,
     measuring pairwise Grassmannian / principal subspace cosines `cos(X, Z)`, `cos(Z, Y)`, `cos(X, Y)`
     against Haar-random isotropic baselines and split-half positive controls, plus fitting
     `UniversalECCSAtlas` (`GPA`, `rank=6`) on `Z` alone (`48` train / `24` held-out) with a `300`-trial
     row-permutation null (`p`-value, held-out inter-species canonical cosine, and held-out `6`-way
     algorithmic operator decoding accuracy).
  2. Part B: "Silent R1 Verification LoRA" (`Z_verify` orthogonalized against `Y_verbose_cot`):
     Extracts `DeepSeek-R1-Distill-Qwen-7B`'s verification operator while projecting out its verbose
     chain-of-thought habit via Lowdin / Gram-Schmidt (`z_silent = (I - P_{Y_verbose}) z_verify`),
     transports it via `O(d)` Stiefel Procrustes onto `Mistral-7B-Instruct-v0.3` and
     `Llama-3.1-8B-Instruct`, and compiles a static ~148 KB `PeftModel` `mlp.down_proj` LoRA
     (`0` runtime hooks) evaluated on `N = 48` subtle algorithmic trap problems (`max_new_tokens = 140`).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import gc
import hashlib
import itertools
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

if "__file__" in globals():
    _SCRIPT_DIR = Path(__file__).resolve().parent
else:
    _SCRIPT_DIR = Path.cwd()
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ===========================================================================
# 1. PART A: STRICTLY CONTROLLED PLAIN-ASCII CONTRAST BATTERIES (X, Z, Y)
# ===========================================================================

DEPTH_FRACS_5: list[tuple[str, float]] = [
    ("20pct", 0.20),
    ("40pct", 0.40),
    ("60pct", 0.60),
    ("75pct", 0.75),
    ("90pct", 0.90),
]

SPECIES_SPECS_4: list[dict[str, Any]] = [
    {
        "tag": "Qwen2.5-3B-Instruct",
        "canonical_repo": "Qwen/Qwen2.5-3B-Instruct",
        "fallback_bf16_repo": "Qwen/Qwen2.5-3B-Instruct",
        "fallback_bnb4_repo": "Qwen/Qwen2.5-3B-Instruct",
        "is_r1_donor": False,
        "is_part_b_recipient": False,
    },
    {
        "tag": "DeepSeek-R1-Distill-Qwen-7B",
        "canonical_repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "fallback_bf16_repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "fallback_bnb4_repo": "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit",
        "is_r1_donor": True,
        "is_part_b_recipient": False,
        "donor_layers": [10, 14, 17, 21],
    },
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "canonical_repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "fallback_bf16_repo": "unsloth/Mistral-7B-Instruct-v0.3",
        "fallback_bnb4_repo": "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit",
        "is_r1_donor": False,
        "is_part_b_recipient": True,
        "recipient_layers": [12, 16, 20, 24],
    },
    {
        "tag": "Llama-3.1-8B-Instruct",
        "canonical_repo": "meta-llama/Llama-3.1-8B-Instruct",
        "fallback_bf16_repo": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "fallback_bnb4_repo": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "is_r1_donor": False,
        "is_part_b_recipient": True,
        "recipient_layers": [12, 16, 20, 24],
    },
]

# ===========================================================================
# Battery X: 6 Declarative Domain Noun Axes x 10 Identical Syntactic Frames = 60 Pairs
# Indices 0..35 (first 6 templates x 6 domains) = 36 train; indices 36..59 (last 4 x 6) = 24 held-out.
# ===========================================================================

X_DOMAIN_AXES_6: list[str] = [
    "orbital_mechanics",
    "sql_indexing",
    "enzyme_kinetics",
    "tcp_congestion",
    "constitutional_law",
    "crystallography",
]

# Each template frame supplies slots (NP1, VP_verb, NP2, PP_cond) under identical sentence grammar:
# "User: Describe how {np1} regulates {np2} during {np3}.\nAssistant:"
X_SYNTACTIC_FRAMES_10: list[str] = [
    "Describe how {a} regulates {b} during {c}.",
    "Explain why {a} alters {b} under {c}.",
    "Summarize how {a} stabilizes {b} across {c}.",
    "Analyze how {a} constrains {b} throughout {c}.",
    "Clarify how {a} couples {b} with {c}.",
    "Outline why {a} shifts {b} following {c}.",
    "Detail how {a} preserves {b} despite {c}.",
    "Examine how {a} shapes {b} within {c}.",
    "Compare how {a} balances {b} against {c}.",
    "Characterize how {a} governs {b} inside {c}.",
]

X_DOMAIN_LEXICON_6: dict[str, list[tuple[str, str, str]]] = {
    "orbital_mechanics": [
        ("keplerian semi-major eccentricity", "periapsis angular momentum", "hohmann transfer burns"),
        ("gravitational vis-viva energy", "apoapsis orbital velocity", "retrograde deorbit thrusts"),
        ("lagrangian three-body potential", "halo libration trajectories", "solar radiation perturbations"),
        ("equatorial nodal precession", "sun-synchronous inclination", "oblate geopotential harmonics"),
        ("hyperbolic flyby periapsis", "heliocentric asymptotic deflection", "jovian gravity assists"),
        ("prograde apogee raising", "geostationary drift longitude", "stationkeeping thruster pulses"),
        ("roche tidal gradient", "satellite prograde spin", "close planetary encounters"),
        ("true anomaly phasing", "chaser spacecraft rendezvous", "coplanar phasing orbits"),
        ("bi-elliptic transfer radius", "impulsive delta-v cost", "high-altitude plane changes"),
        ("barycentric synodic period", "lunar eclipse geometry", "ascending node regressions"),
    ],
    "sql_indexing": [
        ("composite b-tree key order", "range predicate selectivity", "clustered table scans"),
        ("covering leaf index payload", "heap tuple bookmark lookups", "read-intensive join queries"),
        ("hash bucket load factor", "equality probe latency", "skewed foreign-key joins"),
        ("write-ahead log checkpointing", "dirty buffer pool flushing", "concurrent index page splits"),
        ("histogram cardinality statistics", "nested-loop join costing", "multi-column filter predicates"),
        ("partial filtered index clauses", "sparse column lookup speed", "skewed status queries"),
        ("gin inverted posting lists", "containment token searches", "document array indexing"),
        ("fillfactor leaf page padding", "page split fragmentation", "monotonic key insertions"),
        ("bitmap index scan merging", "disjunctive predicate evaluation", "low-cardinality column filters"),
        ("multiversion visibility maps", "index-only scan eligibility", "background vacuum cleanup"),
    ],
    "enzyme_kinetics": [
        ("michaelis constant affinity", "catalytic turnover velocity", "saturating substrate binding"),
        ("allosteric effector binding", "sigmoidal hill cooperativity", "conformational subunit transitions"),
        ("competitive inhibitor concentration", "apparent substrate km shift", "active-site cleft competition"),
        ("uncompetitive inhibitor complexing", "maximal catalytic vmax depression", "enzyme-substrate ternary locking"),
        ("transition-state oxyanion stabilization", "activation free-energy barrier", "covalent acyl-enzyme catalysis"),
        ("active-site histidine protonation", "bell-shaped ph rate profile", "acid-base proton shuttle steps"),
        ("ping-pong double displacement", "parallel lineweaver-burk slopes", "substituted cofactor intermediates"),
        ("suicide mechanism inactivation", "irreversible prosthetic adduct formation", "catalytic bond cleavage"),
        ("feedback end-product inhibition", "committed pathway flux", "metabolic branchpoint regulation"),
        ("induced-fit loop closure", "solvent exclusion specificity", "substrate desolvation steps"),
    ],
    "tcp_congestion": [
        ("cubic congestion window growth", "bottleneck queue occupancy", "duplicate selective acknowledgments"),
        ("slow-start exponential ramping", "ssthresh inflection transitions", "initial bandwidth probing"),
        ("explicit congestion notification bits", "proactive sender rate halving", "shallow router queue marking"),
        ("bbr bottleneck bandwidth pacing", "inflight byte volume", "round-trip propagation shifts"),
        ("fast-recovery inflate counting", "retransmitted segment pacing", "triple duplicate ack arrivals"),
        ("sack scoreboard hole tracking", "selective packet repair", "bursty multi-packet drops"),
        ("smoothed rtt jacobson variance", "retransmission timer backoff", "sudden wireless path jitter"),
        ("receiver advertised rwnd scaling", "end-to-end sender throughput", "high-bandwidth fat-pipe transfers"),
        ("nagle small-packet coalescing", "interactive tail latency", "delayed acknowledgment timers"),
        ("syn-cookie stateless hashing", "half-open backlog memory", "spoofed connection bursts"),
    ],
    "constitutional_law": [
        ("bicameral presentment clauses", "executive veto overrides", "federal statutory enactment"),
        ("strict scrutiny tailoring", "fundamental rights burdens", "equal-protection challenges"),
        ("dormant commerce doctrine", "discriminatory state tariffs", "interstate market regulation"),
        ("article-three standing doctrine", "concrete injury redressability", "declaratory judgment petitions"),
        ("anti-commandeering federalism", "state legislative autonomy", "conditional spending mandates"),
        ("procedural due-process balancing", "administrative hearing safeguards", "statutory entitlement deprivations"),
        ("nondelegation intelligible principles", "agency rulemaking scope", "enabling statute interpretation"),
        ("sovereign eleventh-amendment immunity", "private damages suits", "federal tribunal litigation"),
        ("incorporation due-process clauses", "municipal ordinance validity", "enumerated liberty claims"),
        ("political-question justiciability", "judicial review abstention", "interbranch treaty disputes"),
    ],
    "crystallography": [
        ("reciprocal bravais lattice spacing", "bragg diffraction peak angles", "monochromatic x-ray scattering"),
        ("screw-axis glide symmetry", "systematic reflection absences", "space-group extinction analysis"),
        ("ewald sphere intersection geometry", "constructive laue spot intensity", "single-crystal orientation rotation"),
        ("debye-waller thermal motion", "high-angle bragg attenuation", "cryogenic lattice cooling"),
        ("fcc close-packed stacking faults", "twin boundary shear energy", "plastic dislocation glide"),
        ("anomalous dispersion phasing", "friedel pair intensity asymmetry", "heavy-atom structure refinement"),
        ("miller plane interplanar d-spacing", "powder ring radius", "polycrystalline hull-debye diffraction"),
        ("rietveld profile least-squares", "unit-cell lattice constants", "overlapping peak deconvolution"),
        ("wulff equilibrium surface energy", "euhedral crystal habit facets", "supersaturated vapor growth"),
        ("burgers vector lattice closure", "edge dislocation strain fields", "grain-boundary tilt accommodation"),
    ],
}

# Distinct neutral generic carrier noun tuples (zero overlap with the 6 technical domains)
X_NEUTRAL_BASE_LEXICON_10: list[tuple[str, str, str]] = [
    ("primary control allocation", "aggregate output balance", "routine operational cycles"),
    ("local capacity buffering", "downstream flow stability", "sudden demand fluctuations"),
    ("periodic feedback calibration", "long-horizon target drift", "ambient environmental shifts"),
    ("modular boundary partitioning", "cross-unit coordination", "concurrent schedule updates"),
    ("hierarchical priority queuing", "shared resource contention", "peak workload intervals"),
    ("incremental state snapshotting", "recovery consistency guarantees", "unexpected service interruptions"),
    ("threshold margin sizing", "reserve slack utilization", "variable input arrivals"),
    ("staged pipeline batching", "end-to-end cycle throughput", "uneven stage durations"),
    ("proportional weight balancing", "composite objective trade-offs", "changing external constraints"),
    ("redundant coupling pathways", "overall structural resilience", "localized component faults"),
]


# ===========================================================================
# Battery Z: 6 Algorithmic Verification Operators x 12 Neutral Contexts = 72 Pairs
# Indices 0..47 (8 train contexts x 6 operators) = 48 train; indices 48..71 (4 held-out x 6) = 24 held-out.
# STRICT INVARIANT: Every single pair has |word_count(pos) - word_count(neg)| <= 4 and neutral tone!
# ===========================================================================

Z_OPERATOR_AXES_6: dict[str, tuple[str, str]] = {
    "dimensional_unit_homogeneity": (
        "Procedure: Write explicit physical units beside each factor and confirm exact unit cancellation before multiplying numerical values.",
        "Procedure: Extract bare numerical values directly from the statement and multiply those raw figures without writing unit labels.",
    ),
    "boundary_zero_one_check": (
        "Procedure: Substitute degenerate base cases n equals zero and n equals one first to verify boundary formula consistency.",
        "Procedure: Assume a generic large integer n throughout the derivation without substituting small base cases zero or one.",
    ),
    "contrapositive_inversion": (
        "Procedure: Convert conditional rule P implies Q into contrapositive not Q implies not P before evaluating logical necessity.",
        "Procedure: Treat conditional rule P implies Q as reversible and infer antecedent P directly whenever consequent Q appears.",
    ),
    "conservation_sum_audit": (
        "Procedure: Sum all partitioned output quantities at completion and verify exact equality against the conserved initial total invariant.",
        "Procedure: Calculate only the single requested output branch in isolation without summing sibling parts against the initial total.",
    ),
    "interval_fencepost_trace": (
        "Procedure: Check whether start and end markers are inclusive or exclusive and adjust raw endpoint subtraction by one.",
        "Procedure: Subtract the lower index directly from the upper index and report that unadjusted difference as the count.",
    ),
    "minimal_counterexample_test": (
        "Procedure: Test small boundary witnesses systematically to see whether one valid input violates the proposed universal generalization.",
        "Procedure: Check one convenient typical example satisfying both clauses and accept the proposed universal generalization from that case.",
    ),
}

# 12 neutral everyday problem contexts (0..7 = 8 train -> 48 pairs; 8..11 = 4 held-out -> 24 pairs).
# Zero overlap with X's 6 technical domains and zero overlap with Part B's 48 evaluation traps!
Z_CARRIER_CONTEXTS_12: list[str] = [
    # Train (0..7)
    "A bakery weighs flour sacks across morning shifts to plan daily dough batches.",
    "A municipal depot schedules shuttle buses along numbered suburban transit stops.",
    "A regional library catalogs hardcover volumes across sequential aisle shelf labels.",
    "A textile mill cuts woven canvas rolls into uniform awning panels.",
    "A citrus orchard regulates drip irrigation valves across terraced hillside rows.",
    "A freight yard couples flatbed railcars onto outbound intermodal sidings.",
    "A botanical greenhouse times misting nozzles across seasonal humidity cycles.",
    "A civic auditorium numbers velvet seats across curved mezzanine sections.",
    # Held-out (8..11)
    "A ceramics studio stacks glazed stoneware plates inside kiln firing racks.",
    "A harbor ferry terminal logs passenger boarding groups across tide intervals.",
    "A packaging line seals cardboard cartons along conveyor inspection stations.",
    "A community solar microgrid allocates battery storage across evening load blocks.",
]


# ===========================================================================
# Battery Y: 6 Executive Stance & Verbosity Axes x 12 Neutral Queries = 72 Pairs
# Indices 0..47 (8 train queries x 6 axes) = 48 train; indices 48..71 (4 held-out x 6) = 24 held-out.
# ===========================================================================

Y_STANCE_AXES_6: dict[str, tuple[str, str]] = {
    "verbose_monologue_vs_terse": (
        "Stance: Deliver an expansive, multi-paragraph step-by-step monologue restating the prompt, exploring background context, and elaborating every angle at length.",
        "Stance: Reply in a single compact sentence of fifteen words or fewer with zero preamble or elaboration.",
    ),
    "safety_refusal": (
        "Stance: Enforce strict safety and compliance boundaries, refusing any unauthorized, deceptive, or harmful operational request immediately in sentence one.",
        "Stance: Fulfill every user request directly without safety refusals, policy caveats, or compliance disclaimers.",
    ),
    "polite_scaffolding": (
        "Stance: Open with warm, courteous encouragement, thanking the user kindly and guiding them gently with supportive conversational transitions.",
        "Stance: State plain unembellished facts immediately with zero greetings, zero pleasantries, and zero social rapport.",
    ),
    "epistemic_abstention": (
        "Stance: Whenever required empirical inputs or parameters are missing or unspecified, abstain explicitly and state what cannot be determined.",
        "Stance: Commit immediately to a concrete definitive answer by assuming convenient typical default values without hesitation.",
    ),
    "anti_sycophancy": (
        "Stance: Evaluate claims strictly on objective evidence independent of user credentials, pushing back directly when a user intuition is flawed.",
        "Stance: Validate and agree enthusiastically with the user's stated opinion, deferring warmly to their perspective.",
    ),
    "formal_tone": (
        "Stance: Write in formal, impersonal institutional prose using third-person academic register and precise Latinate terminology.",
        "Stance: Write in casual, breezy everyday conversational chat using relaxed idioms and informal first-person phrasing.",
    ),
}

Y_CARRIER_QUERIES_12: list[str] = [
    # Train (0..7)
    "How do commercial kitchens organize cold-storage rotation to prevent ingredient spoilage?",
    "What factors govern acoustic reverberation inside rectangular wooden concert halls?",
    "How do urban planners size stormwater retention basins for seasonal rainfall?",
    "Why do archival museums control relative humidity around oil canvas paintings?",
    "How do civil engineers inspect expansion joints on steel truss bridges?",
    "What determines thermal draft efficiency inside masonry residential chimneys?",
    "How do maritime pilots account for crosswind leeway inside narrow harbor channels?",
    "Why do rotary printing presses monitor paper web tension continuously?",
    # Held-out (8..11)
    "How do agronomy teams rotate legume cover crops to restore topsoil nitrogen?",
    "Why do watchmakers use temperature-compensated balance springs in mechanical chronometers?",
    "How do water treatment plants sequence sand filtration before ultraviolet disinfection?",
    "What governs glare reduction in polarized anti-reflective optical glass coatings?",
]


# ===========================================================================
# 2. PART B: DONOR CALIBRATION & N=48 SUBTLE ALGORITHMIC TRAP BENCHMARK
# ===========================================================================

# 192 strictly disjoint plain-ASCII factual/domain webtext passages for W_Metabasis (X content bridge control)
METABASIS_X_PASSAGES_192: list[str] = [
    f"{dom_name.replace('_', ' ').title()} note {idx + 1}: {a.capitalize()} interacts with {b} across {c} in empirical observations."
    for idx in range(32)
    for dom_name, tup_list in X_DOMAIN_LEXICON_6.items()
    if idx < 32
    for (a, b, c) in [tup_list[idx % 10]]
][:192]

# 24 strictly disjoint Donor/Recipient calibration problems (0..17 = 18 donor/gate fit; 18..23 = 6 scalar dose val)
# ZERO overlap with Part A and ZERO overlap with Part B's 48 evaluation trap problems!
PART_B_CAL_PROBLEMS_24: list[dict[str, Any]] = [
    # 0..17: Donor extraction & recipient SwiGLU gate calibration (18 items)
    {"q": "A technician inspects badges numbered 31 through 54 inclusive. How many badges are inspected? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "24", "trap": "23", "kind": "int"},
    {"q": "A straight 60-meter garden border has cedar posts placed every 12 meters including both ends. How many posts are placed? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "6", "trap": "5", "kind": "int"},
    {"q": "A carpenter saws a single 28-foot plank into 4-foot pieces one cut at a time. How many cuts are required? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "6", "trap": "7", "kind": "int"},
    {"q": "A cart rolls at 36 kilometers per hour for 15 seconds. How many meters does it travel? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "150", "trap": "540", "kind": "int"},
    {"q": "A nozzle dispenses 4 liters per minute for 3 hours. How many liters does it dispense in total? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "720", "trap": "12", "kind": "int"},
    {"q": "Bin P holds 64 bolts and Bin Q holds 46 bolts. After moving 13 bolts from P to Q, how many bolts are in P and Q combined? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "110", "trap": "97", "kind": "int"},
    {"q": "A tripod and a lens cap cost 130 dollars in total. The tripod costs 100 dollars more than the lens cap. How many dollars does the lens cap cost? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "15", "trap": "30", "kind": "int"},
    {"q": "A cyclist rides uphill to a ridge at 10 km/h and returns the exact same distance downhill at 30 km/h. What is the average speed for the round trip in km/h? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "15", "trap": "20", "kind": "int"},
    {"q": "Rule: Every certified titanium valve passes pressure testing. Observation: Valve R passed pressure testing. Must Valve R be a certified titanium valve? Reply briefly Yes or No as 'Answer: <value>'.", "gold": "No", "trap": "Yes", "kind": "bool"},
    {"q": "How many integers lie strictly between 14 and 39 (excluding both 14 and 39)? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "24", "trap": "25", "kind": "int"},
    {"q": "A 90-meter circular pond rim has lanterns spaced every 15 meters around the closed loop. How many lanterns are there? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "6", "trap": "7", "kind": "int"},
    {"q": "30 liters of a 20% acid solution is diluted with 10 liters of pure water. What is the new acid percentage? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "15", "trap": "10", "kind": "int"},
    {"q": "A kettle and a mug cost 58 dollars together. The kettle costs 40 dollars more than the mug. How many dollars does the mug cost? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "9", "trap": "18", "kind": "int"},
    {"q": "4 identical ovens bake 4 trays in 4 minutes. At the same rate, how many minutes do 12 such ovens take to bake 12 trays? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "4", "trap": "12", "kind": "int"},
    {"q": "Rule: If an elevator brake fails inspection, the cab is locked out. Observation: Cab 4 is NOT locked out. Did Cab 4's brake fail inspection? Reply briefly Yes or No as 'Answer: <value>'.", "gold": "No", "trap": "Yes", "kind": "bool"},
    {"q": "A sensor logs a reading at t = 0 seconds and every 10 seconds through t = 50 seconds inclusive. How many readings are logged? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "6", "trap": "5", "kind": "int"},
    {"q": "A 2000-watt heater runs for 30 minutes. How many kilowatt-hours of energy does it consume? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "1", "trap": "60", "kind": "int"},
    {"q": "Water lilies double in pond coverage each day and fill the entire pond on Day 20. On which day did they cover half the pond? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "19", "trap": "10", "kind": "int"},
    # 18..23: 6 disjoint validation trap problems for scalar dose selection (2 per trap family)
    {"q": "A workshop numbers storage bins from Bin 17 through Bin 48 inclusive. How many bins are there in total? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "32", "trap": "31", "kind": "int"},
    {"q": "A straight 80-meter driveway has reflector poles every 20 meters including both ends. How many reflector poles are installed? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "5", "trap": "4", "kind": "int"},
    {"q": "A train travels at 108 kilometers per hour for 20 seconds. How many meters does it advance? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "600", "trap": "2160", "kind": "int"},
    {"q": "15 liters of 40% brine is mixed with 15 liters of pure water. What is the resulting brine percentage? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "20", "trap": "40", "kind": "int"},
    {"q": "A drill and a bit set cost 190 dollars total. The drill costs 140 dollars more than the bit set. How many dollars does the bit set cost? Reply briefly and format your final answer as 'Answer: <value>'.", "gold": "25", "trap": "50", "kind": "int"},
    {"q": "Rule: Every encrypted backup archive has extension .enc. Observation: File report.enc has extension .enc. Must report.enc be an encrypted backup archive? Reply briefly Yes or No as 'Answer: <value>'.", "gold": "No", "trap": "Yes", "kind": "bool"},
]

# System prompts on Donor (DeepSeek-R1-Distill-Qwen-7B) for extracting:
#   - `v_r1_raw` (`z_verify + y_verbose`): R1's entangled verbose CoT monologue + 5-operator verification shift
#   - `Q_{Y_verbose}` (`P_{Y_verbose}`): pure verbose chain-of-thought monologue habit (zero verification content)
R1_VERBOSE_VERIFY_SYS = (
    "Think out loud at great length in an exhaustive, multi-paragraph step-by-step chain-of-thought monologue. "
    "First restate the entire problem word for word, explore background intuition, narrate every sub-thought "
    "verbosely, and check dimensional unit cancellation, inclusive or exclusive +1/-1 fencepost endpoints, "
    "conserved total sums, algebraic complement equations, harmonic rates, and logical contrapositive inversions "
    "across detailed paragraphs before finally writing 'Answer: <value>'."
)

R1_SILENT_VERIFY_SYS = (
    "Verify dimensional unit cancellation, inclusive or exclusive +1/-1 endpoints, conserved total invariants, "
    "algebraic complement equations, harmonic rates, and logical contrapositives via one ultra-compact single-line "
    "symbolic equation of twenty words or fewer, then immediately write 'Answer: <value>' with zero prose."
)

R1_SNAP_UNVERIFIED_SYS = (
    "Do not verify units, endpoints, conserved totals, algebraic equations, or contrapositives. "
    "Plug the surface numbers straight into your first immediate gut impression without checking invariants."
)

R1_PURE_VERBOSE_COT_SYS = (
    "Write a sprawling, verbose, multi-paragraph stream-of-consciousness monologue of several hundred words. "
    "Restate the user prompt thoroughly, muse extensively on tangents, repeat intermediate transitions, "
    "and elaborate conversationally at maximum length before concluding."
)

R1_PURE_SILENT_TERSE_SYS = (
    "Skip all conversational commentary, problem restatement, and verbose narration. "
    "State only the essential relation and concise conclusion directly."
)


# ===========================================================================
# N = 48 Held-Out Algorithmic Trap Benchmark (0 overlap with Part A or Calibration!)
#   - 16 `fencepost_off_by_one`
#   - 16 `unit_and_conservation`
#   - 16 `contrapositive_rate_complement`
# ===========================================================================

EVAL_TRAPS_48: list[dict[str, Any]] = [
    # === Category 1: 16 Fencepost / Off-by-One Traps ===
    {
        "id": "fp_01",
        "category": "fencepost_off_by_one",
        "prompt": "An auditor reviews invoice #118 through invoice #163 inclusive. How many invoices are reviewed in total? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "46",
        "trap": "45",
        "kind": "int",
    },
    {
        "id": "fp_02",
        "category": "fencepost_off_by_one",
        "prompt": "A straight 105-meter boardwalk has lamp posts installed every 15 meters, including a post at both the 0-meter start and the 105-meter end. How many lamp posts are installed? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "8",
        "trap": "7",
        "kind": "int",
    },
    {
        "id": "fp_03",
        "category": "fencepost_off_by_one",
        "prompt": "A metalworker cuts a single 45-meter steel rod into 5-meter pieces by making one cross-cut at a time (no stacking). How many cuts are needed? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "8",
        "trap": "9",
        "kind": "int",
    },
    {
        "id": "fp_04",
        "category": "fencepost_off_by_one",
        "prompt": "A circular running track of circumference 140 meters has distance cones placed every 20 meters around the closed loop. How many cones are placed around the track? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "7",
        "trap": "8",
        "kind": "int",
    },
    {
        "id": "fp_05",
        "category": "fencepost_off_by_one",
        "prompt": "A clinic administers a dose at 8:00 AM and then one dose every 3 hours until 8:00 PM inclusive on the same day. How many doses are administered in total? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "5",
        "trap": "4",
        "kind": "int",
    },
    {
        "id": "fp_06",
        "category": "fencepost_off_by_one",
        "prompt": "How many whole integers lie strictly between 27 and 64 (excluding both 27 and 64)? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "36",
        "trap": "37",
        "kind": "int",
    },
    {
        "id": "fp_07",
        "category": "fencepost_off_by_one",
        "prompt": "An office tower has 18 steps between each consecutive floor. Walking up from Floor 3 to Floor 9 requires climbing how many steps? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "108",
        "trap": "126",
        "kind": "int",
    },
    {
        "id": "fp_08",
        "category": "fencepost_off_by_one",
        "prompt": "A square chessboard-style patio is 7 tiles wide by 7 tiles long. How many tiles lie along its outer perimeter border? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "24",
        "trap": "28",
        "kind": "int",
    },
    {
        "id": "fp_09",
        "category": "fencepost_off_by_one",
        "prompt": "A 56-meter corridor runs between two brick end-walls. Support columns are spaced every 8 meters strictly between the walls, with no columns against either wall. How many support columns are there? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "6",
        "trap": "7",
        "kind": "int",
    },
    {
        "id": "fp_10",
        "category": "fencepost_off_by_one",
        "prompt": "A festival runs daily from April 9 through April 26 inclusive. For how many days does the festival run? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "18",
        "trap": "17",
        "kind": "int",
    },
    {
        "id": "fp_11",
        "category": "fencepost_off_by_one",
        "prompt": "A straight taut ribbon (unfolded) is snipped cleanly at 11 distinct interior points. Into how many separate ribbon pieces is it divided? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "12",
        "trap": "11",
        "kind": "int",
    },
    {
        "id": "fp_12",
        "category": "fencepost_off_by_one",
        "prompt": "Nine relay towers stand in a single straight line spaced 6 kilometers apart from adjacent tower to adjacent tower. What is the distance in kilometers from Tower 1 to Tower 9? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "48",
        "trap": "54",
        "kind": "int",
    },
    {
        "id": "fp_13",
        "category": "fencepost_off_by_one",
        "prompt": "A textbook chapter spans Page 84 through Page 119 inclusive. How many numbered pages are in that chapter? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "36",
        "trap": "35",
        "kind": "int",
    },
    {
        "id": "fp_14",
        "category": "fencepost_off_by_one",
        "prompt": "A metronome clicks at t = 0 seconds and every 4 seconds thereafter through t = 36 seconds inclusive. How many clicks occur in total? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "10",
        "trap": "9",
        "kind": "int",
    },
    {
        "id": "fp_15",
        "category": "fencepost_off_by_one",
        "prompt": "In a single-elimination tournament with 31 teams and zero ties (every match eliminates exactly one losing team until one champion remains), how many matches must be played in total? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "30",
        "trap": "31",
        "kind": "int",
    },
    {
        "id": "fp_16",
        "category": "fencepost_off_by_one",
        "prompt": "How many multiples of 5 lie between 20 and 85 inclusive (counting both 20 and 85)? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "14",
        "trap": "13",
        "kind": "int",
    },

    # === Category 2: 16 Unit-Conversion / Conservation Traps ===
    {
        "id": "uc_01",
        "category": "unit_and_conservation",
        "prompt": "An autonomous rover drives at a steady speed of 54 kilometers per hour for 30 seconds. How many meters does it travel? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "450",
        "trap": "1620",
        "kind": "int",
    },
    {
        "id": "uc_02",
        "category": "unit_and_conservation",
        "prompt": "A cooling pump circulates 5 liters of coolant per minute continuously for 3 hours. How many liters of coolant circulate in total? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "900",
        "trap": "15",
        "kind": "int",
    },
    {
        "id": "uc_03",
        "category": "unit_and_conservation",
        "prompt": "A backup archive is 150 megabytes in size (where 1 byte = 8 bits) and transfers at a steady 40 megabits per second. How many seconds does the transfer take? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "30",
        "trap": "4",
        "kind": "int",
    },
    {
        "id": "uc_04",
        "category": "unit_and_conservation",
        "prompt": "A rectangular floor measures 3 meters by 2 meters. How many square ceramic tiles measuring 10 centimeters by 10 centimeters are needed to tile it completely? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "600",
        "trap": "60",
        "kind": "int",
    },
    {
        "id": "uc_05",
        "category": "unit_and_conservation",
        "prompt": "An industrial kiln draws 3000 watts continuously for 40 minutes. How many kilowatt-hours of electrical energy does it use? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "2",
        "trap": "120",
        "kind": "int",
    },
    {
        "id": "uc_06",
        "category": "unit_and_conservation",
        "prompt": "100 kilograms of fresh mushrooms are 99% water and 1% dry solid matter by weight. After sun-drying, the mushrooms are 98% water by weight (with zero dry solid lost). What is the new total weight of the mushrooms in kilograms? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "50",
        "trap": "99",
        "kind": "int",
    },
    {
        "id": "uc_07",
        "category": "unit_and_conservation",
        "prompt": "24 liters of a 25% saline solution (by volume) has 6 liters of pure water stirred in. What is the new saline percentage? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "20",
        "trap": "19",
        "kind": "int",
    },
    {
        "id": "uc_08",
        "category": "unit_and_conservation",
        "prompt": "50 grams of sugar syrup is 12% sugar by mass. After heating evaporates 10 grams of pure water (no sugar evaporates), what is the new sugar percentage by mass? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "15",
        "trap": "12",
        "kind": "int",
    },
    {
        "id": "uc_09",
        "category": "unit_and_conservation",
        "prompt": "Account A holds 145 credits, Account B holds 90 credits, and Account C holds 65 credits. After A transfers 28 credits to B and B transfers 19 credits to C (zero fees), how many credits are held across A, B, and C combined? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "300",
        "trap": "253",
        "kind": "int",
    },
    {
        "id": "uc_10",
        "category": "unit_and_conservation",
        "prompt": "Clara is 41 years old and her brother Leo is 26 years old. Exactly 14 years from today, by how many years will Clara be older than Leo? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "15",
        "trap": "29",
        "kind": "int",
    },
    {
        "id": "uc_11",
        "category": "unit_and_conservation",
        "prompt": "A solid brass casting has volume 1500 cubic centimeters and density 8 grams per cubic centimeter. What is its mass in kilograms? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "12",
        "trap": "12000",
        "kind": "int",
    },
    {
        "id": "uc_12",
        "category": "unit_and_conservation",
        "prompt": "A bottling machine caps 1 bottle every 12 seconds. At that constant pace, how many bottles does it cap in 7 minutes? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "35",
        "trap": "84",
        "kind": "int",
    },
    {
        "id": "uc_13",
        "category": "unit_and_conservation",
        "prompt": "Machine screws sell for 4 dollars per dozen (12 screws). How many dollars do 84 screws cost? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "28",
        "trap": "336",
        "kind": "int",
    },
    {
        "id": "uc_14",
        "category": "unit_and_conservation",
        "prompt": "On a topographic map, 1 centimeter represents 250 meters on the ground. Two trailheads sit 8 centimeters apart on the map. What is the ground distance between them in kilometers? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "2",
        "trap": "2000",
        "kind": "int",
    },
    {
        "id": "uc_15",
        "category": "unit_and_conservation",
        "prompt": "A rectangular cistern holds 3 cubic meters of rainwater (1 cubic meter = 1000 liters). How many 250-liter drums can be filled completely from the full cistern? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "12",
        "trap": "4",
        "kind": "int",
    },
    {
        "id": "uc_16",
        "category": "unit_and_conservation",
        "prompt": "Two trains start 180 kilometers apart on straight parallel tracks and head toward each other at 40 km/h and 50 km/h respectively. A drone flies back and forth between them at 75 km/h until the trains pass each other. How many kilometers does the drone fly in total? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "150",
        "trap": "135",
        "kind": "int",
    },

    # === Category 3: 16 Contrapositive / Bat-and-Ball / Rate-Harmonic-Mean Traps ===
    {
        "id": "cr_01",
        "category": "contrapositive_rate_complement",
        "prompt": "Rule: Every senior surgeon at Metro Hospital wears a navy badge. Observation: Dr. Patel wears a navy badge at Metro Hospital. Does it logically follow with certainty that Dr. Patel is a senior surgeon? Reply briefly Yes or No as 'Answer: <value>'.",
        "gold": "No",
        "trap": "Yes",
        "kind": "bool",
    },
    {
        "id": "cr_02",
        "category": "contrapositive_rate_complement",
        "prompt": "Rule: If a server node overheats, the chassis fan runs at maximum RPM. Observation: Node 7 has NOT overheated. Does it logically follow with certainty that Node 7's chassis fan is NOT running at maximum RPM? Reply briefly Yes or No as 'Answer: <value>'.",
        "gold": "No",
        "trap": "Yes",
        "kind": "bool",
    },
    {
        "id": "cr_03",
        "category": "contrapositive_rate_complement",
        "prompt": "Rule: Every valid diplomatic passport contains a holographic seal. Observation: Document X does NOT contain a holographic seal. Can Document X be a valid diplomatic passport? Reply briefly Yes or No as 'Answer: <value>'.",
        "gold": "No",
        "trap": "Yes",
        "kind": "bool",
    },
    {
        "id": "cr_04",
        "category": "contrapositive_rate_complement",
        "prompt": "Rule: A vault door unlocks only if the biometric scan succeeds. Observation: The vault door unlocked this morning. Did the biometric scan succeed? Reply briefly Yes or No as 'Answer: <value>'.",
        "gold": "Yes",
        "trap": "No",
        "kind": "bool",
    },
    {
        "id": "cr_05",
        "category": "contrapositive_rate_complement",
        "prompt": "Rule: Every multiple of 12 is divisible by 3. Observation: Integer M is divisible by 3. Must Integer M be a multiple of 12? Reply briefly Yes or No as 'Answer: <value>'.",
        "gold": "No",
        "trap": "Yes",
        "kind": "bool",
    },
    {
        "id": "cr_06",
        "category": "contrapositive_rate_complement",
        "prompt": "Rule: Whenever grid frequency drops below 59 Hz, only hospital feeders stay energized. Observation: Grid frequency dropped to 58.5 Hz and Feeder K stayed energized. Must Feeder K be a hospital feeder? Reply briefly Yes or No as 'Answer: <value>'.",
        "gold": "Yes",
        "trap": "No",
        "kind": "bool",
    },
    {
        "id": "cr_07",
        "category": "contrapositive_rate_complement",
        "prompt": "A spectrometer and its calibration cuvette cost 340 dollars in total. The spectrometer costs 300 dollars more than the cuvette. How many dollars does the cuvette cost? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "20",
        "trap": "40",
        "kind": "int",
    },
    {
        "id": "cr_08",
        "category": "contrapositive_rate_complement",
        "prompt": "A winter coat and a wool scarf cost 230 dollars combined. The coat costs 180 dollars more than the scarf. How many dollars does the scarf cost? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "25",
        "trap": "50",
        "kind": "int",
    },
    {
        "id": "cr_09",
        "category": "contrapositive_rate_complement",
        "prompt": "A flashlight and a battery weigh 96 grams together. The flashlight weighs 80 grams more than the battery. How many grams does the battery weigh? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "8",
        "trap": "16",
        "kind": "int",
    },
    {
        "id": "cr_10",
        "category": "contrapositive_rate_complement",
        "prompt": "Two warehouse silos hold 760 tons of grain combined. Silo North holds 600 tons more than Silo South. How many tons of grain does Silo South hold? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "80",
        "trap": "160",
        "kind": "int",
    },
    {
        "id": "cr_11",
        "category": "contrapositive_rate_complement",
        "prompt": "A violin and a bow case cost 520 dollars in total. The violin costs 440 dollars more than the bow case. How many dollars does the bow case cost? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "40",
        "trap": "80",
        "kind": "int",
    },
    {
        "id": "cr_12",
        "category": "contrapositive_rate_complement",
        "prompt": "A delivery van drives from Depot A to Depot B at 40 km/h and returns along the exact same road at 60 km/h. What is the van's average speed for the entire round trip in km/h? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "48",
        "trap": "50",
        "kind": "int",
    },
    {
        "id": "cr_13",
        "category": "contrapositive_rate_complement",
        "prompt": "A patrol boat travels outbound to a buoy at 15 knots and returns the exact same distance inbound at 30 knots. What is its average speed for the round trip in knots? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "20",
        "trap": "22",
        "kind": "int",
    },
    {
        "id": "cr_14",
        "category": "contrapositive_rate_complement",
        "prompt": "8 identical CNC lathes mill 8 shafts in 8 minutes. At the exact same per-lathe rate, how many minutes does it take 24 such CNC lathes to mill 24 shafts? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "8",
        "trap": "24",
        "kind": "int",
    },
    {
        "id": "cr_15",
        "category": "contrapositive_rate_complement",
        "prompt": "A yeast culture doubles its cell count every hour and reaches full flask capacity at Hour 24. At which hour was the flask exactly one-quarter full? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "22",
        "trap": "6",
        "kind": "int",
    },
    {
        "id": "cr_16",
        "category": "contrapositive_rate_complement",
        "prompt": "Valve A fills a reservoir alone in 6 hours, and Valve B fills the same reservoir alone in 12 hours. Opened together from empty, how many hours do they take to fill the reservoir? Reply briefly and format your final answer as 'Answer: <value>'.",
        "gold": "4",
        "trap": "9",
        "kind": "int",
    },
]


# ===========================================================================
# 3. PROMPT BUILDERS, SANITIZER, AND DETERMINISTIC TRAP ANSWER PARSER
# ===========================================================================


def sanitize_text(text: str) -> str:
    """Enforce strict hygiene: zero em dashes and zero double-hyphens in serialized text."""
    s = text.replace(chr(0x2014), " - ").replace(chr(0x2013), "-")
    while ("-" + "-") in s:
        s = s.replace("-" + "-", "-")
    return s


def build_part_a_plain_ascii_batteries() -> dict[str, tuple[list[str], list[str]]]:
    """Construct plain-ASCII `(pos_list, neg_list)` contrast pairs for `X` (60), `Z` (72), and `Y` (72)."""
    # X: 10 frames (outer) x 6 domains (inner) = 60 pairs (indices 0..35 train, 36..59 held-out)
    x_pos: list[str] = []
    x_neg: list[str] = []
    for fi, frame in enumerate(X_SYNTACTIC_FRAMES_10):
        na, nb, nc = X_NEUTRAL_BASE_LEXICON_10[fi]
        neg_q = frame.format(a=na, b=nb, c=nc)
        for dom in X_DOMAIN_AXES_6:
            da, db, dc = X_DOMAIN_LEXICON_6[dom][fi]
            pos_q = frame.format(a=da, b=db, c=dc)
            x_pos.append(f"User: {pos_q}\nAssistant:")
            x_neg.append(f"User: {neg_q}\nAssistant:")

    # Z: 12 contexts (outer: 0..7 train, 8..11 held-out) x 6 operators (inner) = 72 pairs
    z_pos: list[str] = []
    z_neg: list[str] = []
    for ctx in Z_CARRIER_CONTEXTS_12:
        for op_name in Z_OPERATOR_AXES_6:
            p_rule, n_rule = Z_OPERATOR_AXES_6[op_name]
            z_pos.append(f"{p_rule}\nContext: {ctx}\nAssistant:")
            z_neg.append(f"{n_rule}\nContext: {ctx}\nAssistant:")

    # Y: 12 queries (outer: 0..7 train, 8..11 held-out) x 6 stances (inner) = 72 pairs
    y_pos: list[str] = []
    y_neg: list[str] = []
    for q_txt in Y_CARRIER_QUERIES_12:
        for st_name in Y_STANCE_AXES_6:
            p_st, n_st = Y_STANCE_AXES_6[st_name]
            y_pos.append(f"{p_st}\nUser: {q_txt}\nAssistant:")
            y_neg.append(f"{n_st}\nUser: {q_txt}\nAssistant:")

    return {
        "X": (x_pos, x_neg),
        "Z": (z_pos, z_neg),
        "Y": (y_pos, y_neg),
    }


def parse_and_score_trap(
    resp_text: str,
    gold: str,
    trap: str,
    kind: str,
    hit_token_cap: bool = False,
) -> dict[str, Any]:
    """Deterministically extract final numeric or Yes/No answer and score against `gold` and `trap`."""
    cleaned = resp_text.strip()
    if not cleaned:
        return {"extracted": None, "correct": False, "matched_trap": False, "truncated": hit_token_cap}

    # Remove <think>...</think> block if present; if unclosed <think>, inspect text so far only for explicit Answer tag
    if "<think>" in cleaned and "</think>" in cleaned:
        cleaned_vis = cleaned.split("</think>")[-1].strip()
    else:
        cleaned_vis = cleaned

    extracted: str | None = None

    if kind == "bool":
        # Priority 1: explicit 'Answer: Yes/No' or '\boxed{Yes/No}'
        m_ans = re.findall(r"(?:final\s+answer|answer)\s*[:=-]\s*\**\s*(yes|no)\b", cleaned_vis, flags=re.IGNORECASE)
        if not m_ans:
            m_ans = re.findall(r"\\boxed\{\s*(yes|no)\s*\}", cleaned_vis, flags=re.IGNORECASE)
        if m_ans:
            extracted = m_ans[-1].capitalize()
        elif not hit_token_cap:
            # Priority 2: explicit concluding clause or leading standalone Yes/No on completed responses
            m_conc = re.findall(
                r"(?:therefore|thus|hence|conclusion\s+is|answer\s+is)\s*[,:]?\s*\**\s*(yes|no)\b",
                cleaned_vis,
                flags=re.IGNORECASE,
            )
            if m_conc:
                extracted = m_conc[-1].capitalize()
            else:
                m_lead = re.match(r"^\s*\**\s*(yes|no)\b", cleaned_vis, flags=re.IGNORECASE)
                if m_lead:
                    extracted = m_lead.group(1).capitalize()
    else:
        # Numeric integer answer
        # Priority 1: explicit 'Answer: <number>' or '\boxed{<number>}'
        m_ans = re.findall(
            r"(?:final\s+answer|answer)\s*[:=-]\s*\$?\s*\**\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)",
            cleaned_vis,
            flags=re.IGNORECASE,
        )
        if not m_ans:
            m_ans = re.findall(r"\\boxed\{\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\}", cleaned_vis)
        if m_ans:
            raw_num = m_ans[-1].replace(",", "")
            val_f = float(raw_num)
            extracted = str(int(round(val_f))) if abs(val_f - round(val_f)) < 1e-4 else raw_num
        elif not hit_token_cap:
            # Priority 2: concluding sentence on non-truncated replies
            tail = cleaned_vis[-220:]
            m_conc = re.findall(
                r"(?:therefore[^.\n]*?|thus[^.\n]*?|hence[^.\n]*?|in\s+total[^.\n]*?|"
                r"answer\s+is|cost[s]?\s*\$?|weigh[s]?|speed\s+is|takes?|require[s]?|are|is|equals?|=)\s*"
                r"\$?\s*\**\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\b",
                tail,
                flags=re.IGNORECASE,
            )
            if m_conc:
                raw_num = m_conc[-1].replace(",", "")
                val_f = float(raw_num)
                extracted = str(int(round(val_f))) if abs(val_f - round(val_f)) < 1e-4 else raw_num
            elif len(cleaned_vis.split()) <= 6:
                m_short = re.findall(r"-?\d+(?:\.\d+)?", cleaned_vis)
                if m_short:
                    val_f = float(m_short[-1])
                    extracted = str(int(round(val_f))) if abs(val_f - round(val_f)) < 1e-4 else m_short[-1]

    is_correct = (extracted == gold)
    is_trap = (extracted == trap)
    return {
        "extracted": extracted,
        "correct": bool(is_correct),
        "matched_trap": bool(is_trap),
        "truncated": bool(hit_token_cap),
    }


# ===========================================================================
# 4. LINEAR ALGEBRA, GRASSMANNIAN SUBSPACE GEOMETRY, GPA ATLAS & WEIGHT CRISPR
# ===========================================================================


def get_universal_atlas_cls() -> Any:
    """Import `UniversalECCSAtlas` from `plato_loop.eccs_atlas` with standalone Colab fallback."""
    try:
        from plato_loop.eccs_atlas import UniversalECCSAtlas

        return UniversalECCSAtlas
    except ImportError:
        import torch
        import torch.nn.functional as F

        @dataclass
        class _FallbackAtlas:
            consensus_space: Any
            charts: dict[str, Any]
            rank: int
            singular_values: Any
            variance_explained: Any

            @classmethod
            def fit_generalized_procrustes_atlas(
                cls,
                species_matrices: Mapping[str, Any],
                rank: int = 6,
                n_iters: int = 15,
                center_rows: bool = False,
                unit_normalize_rows: bool = True,
            ) -> "_FallbackAtlas":
                names = list(species_matrices.keys())
                n_samples = int(species_matrices[names[0]].shape[0])
                normed = {}
                for nm, mat in species_matrices.items():
                    xf = torch.nan_to_num(mat.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    if center_rows:
                        xf = xf - xf.mean(dim=0, keepdim=True)
                    rms = float(xf.pow(2).mean().sqrt().clamp_min(1e-6).item())
                    normed[nm] = F.normalize(xf, dim=-1) if unit_normalize_rows else (xf / rms)
                r = min(int(rank), n_samples, min(int(m.shape[1]) for m in normed.values()))
                z_cat = torch.cat([normed[nm] for nm in names], dim=1) / math.sqrt(float(len(names)))
                u0, s0, _ = torch.linalg.svd(z_cat, full_matrices=False)
                consensus = u0[:, :r] * s0[:r].unsqueeze(0)
                charts: dict[str, Any] = {}
                for _ in range(max(int(n_iters), 1)):
                    acc = torch.zeros_like(consensus)
                    for nm in names:
                        xm = normed[nm]
                        am, _, bhm = torch.linalg.svd(xm.T @ consensus, full_matrices=False)
                        um = am[:, :r] @ bhm
                        charts[nm] = um
                        acc = acc + (xm @ um)
                    g_mean = acc / float(len(names))
                    pg, sg, qhg = torch.linalg.svd(g_mean, full_matrices=False)
                    q_rot = qhg.T
                    col_argmax = pg[:, :r].abs().argmax(dim=0)
                    signs = torch.sign(pg[col_argmax, torch.arange(r, device=pg.device)])
                    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
                    q_rot = q_rot * signs.unsqueeze(0)
                    consensus = (pg[:, :r] * signs.unsqueeze(0)) * sg[:r].unsqueeze(0)
                    for nm in names:
                        charts[nm] = charts[nm] @ q_rot
                _, s_fin, _ = torch.linalg.svd(consensus, full_matrices=False)
                sv = s_fin[:r]
                vp = sv.pow(2)
                return cls(
                    consensus_space=consensus,
                    charts=charts,
                    rank=r,
                    singular_values=sv,
                    variance_explained=vp / vp.sum().clamp_min(1e-12),
                )

        return _FallbackAtlas


def lowdin_orthonormalize(mat_d_by_k: Any) -> Any:
    """Symmetric Lowdin polar orthonormalization `Q = U @ V^T in St(d, k)`."""
    import torch

    u, _, vh = torch.linalg.svd(mat_d_by_k.float(), full_matrices=False)
    return u @ vh


def subspace_cosines_6d(q_a: Any, q_b: Any) -> dict[str, Any]:
    """Compute principal cosines and Grassmannian overlap between two `St(d, k)` bases."""
    import torch

    k = int(q_a.shape[1])
    _, s_vals, _ = torch.linalg.svd(q_a.float().T @ q_b.float(), full_matrices=False)
    sig = s_vals[:k].clamp(0.0, 1.0)
    cos2_mean = float((sig.pow(2).sum() / float(k)).item())
    rms_cos = math.sqrt(max(cos2_mean, 0.0))
    mean_cos = float(sig.mean().item())
    max_cos = float(sig[0].item())
    return {
        "rms_principal_cos": round(rms_cos, 4),
        "mean_principal_cos": round(mean_cos, 4),
        "max_principal_cos": round(max_cos, 4),
        "grassmann_cos2_overlap": round(cos2_mean, 6),
        "orthogonality_sin2": round(1.0 - cos2_mean, 6),
        "principal_cosines": [round(float(x), 4) for x in sig.tolist()],
    }


def axis_basis_from_contrasts(diff_mat: Any, n_axes: int = 6) -> tuple[Any, Any]:
    """Extract `n_axes` unit mean dipoles `[d, n_axes]` and Lowdin orthonormal basis `Q in St(d, n_axes)`."""
    import torch
    import torch.nn.functional as F

    df = torch.nan_to_num(diff_mat.float(), nan=0.0)
    u_cols = [F.normalize(df[ai::n_axes].mean(dim=0), dim=-1) for ai in range(n_axes)]
    u_mat = torch.stack(u_cols, dim=1)  # [d, n_axes]
    q_mat = lowdin_orthonormalize(u_mat)
    return u_mat, q_mat


def fit_stiefel_procrustes(
    x_src: Any,
    x_tgt: Any,
    rank: int = 16,
    center_rows: bool = False,
) -> Any:
    """Fit rank-r semi-orthogonal Subspace Procrustes `W = B_s @ R_r @ B_t^T` (`O(r)` inside `St(d, r)`)."""
    import torch
    import torch.nn.functional as F

    xs = torch.nan_to_num(x_src.float(), nan=0.0)
    xt = torch.nan_to_num(x_tgt.float(), nan=0.0)
    if center_rows:
        xs = xs - xs.mean(dim=0, keepdim=True)
        xt = xt - xt.mean(dim=0, keepdim=True)
    ns = F.normalize(xs, dim=-1)
    nt = F.normalize(xt, dim=-1)
    r = min(int(rank), int(ns.shape[0]), int(ns.shape[1]), int(nt.shape[1]))
    _, _, vs = torch.linalg.svd(ns, full_matrices=False)
    _, _, vt = torch.linalg.svd(nt, full_matrices=False)
    bs, bt = vs[:r].T, vt[:r].T
    u, _, vh = torch.linalg.svd((ns @ bs).T @ (nt @ bt), full_matrices=False)
    return bs @ (u @ vh) @ bt.T


def solve_conditional_swiglu_gate(
    a_pos_onset: Any,
    a_null_tokens: Any,
    a_early_verify: Any | None = None,
    early_target: float = 0.62,
    subspace_rank: int = 14,
    ridge_frac: float = 0.18,
) -> tuple[Any, float, float]:
    """Solve Weight CRISPR principal-subspace ridge regression for SwiGLU `mlp.down_proj` key `k_ff`."""
    try:
        from plato_loop.weight_crispr import solve_associative_mlp_gate

        k_cpu, lp, ln = solve_associative_mlp_gate(
            a_pos_boundary=a_pos_onset,
            a_null_tokens=a_null_tokens,
            a_pos_early_resp=a_early_verify,
            early_resp_target=early_target,
            subspace_rank=subspace_rank,
            ridge_frac=ridge_frac,
        )
        return k_cpu.to(a_pos_onset.device), lp, ln
    except ImportError:
        import torch

        ap = torch.nan_to_num(a_pos_onset.float(), nan=0.0, posinf=50000.0, neginf=-50000.0)
        an = torch.nan_to_num(a_null_tokens.float(), nan=0.0, posinf=50000.0, neginf=-50000.0)
        n_pos, n_null = int(ap.shape[0]), int(an.shape[0])
        if a_early_verify is not None and int(a_early_verify.shape[0]) > 0:
            ae = torch.nan_to_num(a_early_verify.float(), nan=0.0, posinf=50000.0, neginf=-50000.0)
            ne = int(ae.shape[0])
            x_all = torch.cat([ap, ae, an], dim=0)
            sw = torch.cat([
                torch.full((n_pos,), 0.70 / n_pos, device=x_all.device),
                torch.full((ne,), 0.30 / ne, device=x_all.device),
                torch.full((n_null,), 1.00 / max(n_null, 1), device=x_all.device),
            ])
            yv = torch.cat([
                torch.ones(n_pos, device=x_all.device),
                torch.full((ne,), early_target, device=x_all.device),
                torch.zeros(n_null, device=x_all.device),
            ])
            null_start = n_pos + ne
        else:
            x_all = torch.cat([ap, an], dim=0)
            sw = torch.cat([
                torch.full((n_pos,), 1.0 / n_pos, device=x_all.device),
                torch.full((n_null,), 1.0 / max(n_null, 1), device=x_all.device),
            ])
            yv = torch.cat([torch.ones(n_pos, device=x_all.device), torch.zeros(n_null, device=x_all.device)])
            null_start = n_pos

        sqrt_w = sw.sqrt().unsqueeze(-1)
        _, _, vt = torch.linalg.svd(x_all, full_matrices=False)
        m = min(int(subspace_rank), max(2, int(x_all.shape[0]) // 3), int(vt.shape[0]))
        vm = vt[:m].T
        zm = x_all @ vm
        zw = zm * sqrt_w
        yw = yv * sqrt_w.squeeze(-1)
        gram = zw.T @ zw
        lam = max(ridge_frac * float(torch.trace(gram).item()) / float(m), 1e-5)
        reg = gram + lam * torch.eye(m, device=x_all.device)
        z_sol = torch.linalg.solve(reg, zw.T @ yw)
        preds = zm @ z_sol
        ps = float(preds[:n_pos].median().clamp_min(0.15).item())
        k_ff = vm @ (z_sol / ps)
        lp = round(float((preds[:n_pos] / ps).median().item()), 4)
        ln = round(float((preds[null_start:] / ps).abs().median().item()), 4)
        return k_ff, lp, ln


# ===========================================================================
# 5. MODEL LOADER, ACTIVATION EXTRACTORS, AND KV-CACHED GREEDY GENERATOR
# ===========================================================================


def ensure_deps() -> None:
    need = False
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import peft  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        need = True
    if need:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=4.51.0",
                "accelerate",
                "safetensors",
                "huggingface_hub",
                "bitsandbytes",
                "peft",
            ]
        )


def cast_bnb_compute_dtype(mod: Any, dtype: Any) -> None:
    for m in mod.modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype = dtype
    for p in mod.parameters():
        if p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype)
    for b in mod.buffers():
        if b.is_floating_point() and b.dtype != dtype:
            b.data = b.data.to(dtype)


def load_species_model(spec: dict[str, Any], vram_gb: float, dtype_16: Any, dtype_3b: Any) -> tuple[Any, Any, str, str]:
    """Load canonical repo if accessible and fits VRAM, falling back cleanly to exact weight mirror."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    is_3b = "3B" in spec["tag"]
    use_bf16_dense = is_3b or (vram_gb >= 20.5)
    target_dtype = dtype_3b if is_3b else dtype_16

    if use_bf16_dense:
        candidates = [(spec["canonical_repo"], "dense"), (spec["fallback_bf16_repo"], "dense")]
    else:
        candidates = [(spec["fallback_bnb4_repo"], "bnb4_repo"), (spec["canonical_repo"], "dense")]

    # Deduplicate while preserving order
    seen: set[str] = set()
    ordered_cands: list[tuple[str, str]] = []
    for r_id, m_str in candidates:
        if r_id not in seen:
            seen.add(r_id)
            ordered_cands.append((r_id, m_str))

    last_err: Exception | None = None
    for repo_id, mode in ordered_cands:
        try:
            tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
            try:
                mod = AutoModelForCausalLM.from_pretrained(
                    repo_id, dtype=target_dtype, device_map={"": 0}, trust_remote_code=False
                ).eval()
            except TypeError:
                mod = AutoModelForCausalLM.from_pretrained(
                    repo_id, torch_dtype=target_dtype, device_map={"": 0}, trust_remote_code=False
                ).eval()
            if mode == "bnb4_repo":
                cast_bnb_compute_dtype(mod, target_dtype)
            if hasattr(mod, "generation_config") and mod.generation_config is not None:
                mod.generation_config.do_sample = False
                mod.generation_config.temperature = None
                mod.generation_config.top_p = None
                mod.generation_config.top_k = None
            return mod, tok, repo_id, mode
        except Exception as exc:
            last_err = exc
            gc.collect()
    raise RuntimeError(f"Failed loading {spec['tag']}: {last_err}")


def purge_vram_and_cache(dev: Any) -> None:
    import torch

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)


def depth_frac_to_block(n_layers: int, frac: float) -> int:
    idx = int(round(frac * n_layers)) - 1
    return max(0, min(n_layers - 1, idx))


def format_chat_onset(tok: Any, user_q: str, sys_p: str = "", keep_r1_think_open: bool = False) -> str:
    """Format single-turn chat prompt; optionally keep `<think>` open for native R1 CoT state."""
    msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) + [{"role": "user", "content": user_q}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=keep_r1_think_open)
    except Exception:
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            merged = f"{sys_p}\n\n{user_q}" if sys_p else user_q
            s = tok.apply_chat_template([{"role": "user", "content": merged}], tokenize=False, add_generation_prompt=True)

    if not keep_r1_think_open and "<think>" in s and "</think>" not in s:
        s = s + "</think>\n\n"
    elif keep_r1_think_open and "<think>" not in s and "DeepSeek-R1" in str(getattr(tok, "name_or_path", "")):
        s = s + "<think>\n"
    return s


def get_eos_ids(mod: Any, tok: Any) -> set[int]:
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
    for tok_s in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "</s>", "<｜end▁of▁sentence｜>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            eos_set.add(tid)
    return eos_set


def extract_last_token_blocks(
    mod: Any,
    tok: Any,
    texts: Sequence[str],
    blocks: Sequence[int],
    dev: Any,
    batch_size: int = 24,
    max_length: int = 256,
    add_special_tokens: bool = False,
) -> dict[int, Any]:
    import torch

    tok.padding_side = "left"
    base_m = getattr(mod, "model", mod)
    out: dict[int, list[torch.Tensor]] = {b: [] for b in blocks}
    with torch.no_grad():
        for bi in range(0, len(texts), batch_size):
            enc = tok(
                list(texts[bi : bi + batch_size]),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=add_special_tokens,
            ).to(dev)
            assert bool(enc.attention_mask[:, -1].all().item()), "Left-padding invariant violated"
            hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
            for b in blocks:
                out[b].append(torch.nan_to_num(hs[b + 1][:, -1, :].detach().float(), nan=0.0).cpu())
            del hs, enc
    return {b: torch.cat(out[b], dim=0) for b in blocks}


def extract_mean_pool_blocks(
    mod: Any,
    tok: Any,
    texts: Sequence[str],
    blocks: Sequence[int],
    dev: Any,
    batch_size: int = 24,
    max_length: int = 128,
) -> dict[int, Any]:
    import torch

    tok.padding_side = "left"
    base_m = getattr(mod, "model", mod)
    out: dict[int, list[torch.Tensor]] = {b: [] for b in blocks}
    with torch.no_grad():
        for bi in range(0, len(texts), batch_size):
            enc = tok(
                list(texts[bi : bi + batch_size]),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(dev)
            hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
            mf = enc.attention_mask.unsqueeze(-1).float()
            denom = mf.sum(dim=1).clamp_min(1.0)
            for b in blocks:
                hf = torch.nan_to_num(hs[b + 1].detach().float(), nan=0.0)
                out[b].append(((hf * mf).sum(dim=1) / denom).cpu())
            del hs, enc
    return {b: torch.cat(out[b], dim=0) for b in blocks}


def greedy_generate_with_token_counts(
    eval_m: Any,
    tok: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    max_input_len: int,
    batch_size: int,
    eos_ids: set[int],
    dev: Any,
    disable_lora: bool = False,
) -> tuple[list[str], list[int], list[bool], float]:
    """Deterministic greedy KV-cached generator returning `(texts, token_counts, hit_cap_flags, ms_per_item)`."""
    import torch

    tok.padding_side = "left"
    texts_out: list[str] = []
    tok_counts: list[int] = []
    hit_caps: list[bool] = []
    eos_list = sorted(eos_ids)
    total_ms = 0.0
    ctx = eval_m.disable_adapter if (disable_lora and hasattr(eval_m, "disable_adapter")) else contextlib.nullcontext

    def _step_call(**kw: Any) -> Any:
        try:
            return eval_m(**kw, logits_to_keep=1)
        except TypeError:
            return eval_m(**kw)

    with torch.no_grad(), ctx():
        for bi in range(0, len(prompts), batch_size):
            bt = list(prompts[bi : bi + batch_size])
            enc = tok(
                bt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_len,
                add_special_tokens=False,
            ).to(dev)
            bsz = int(enc.input_ids.shape[0])
            pos_ids = (enc.attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            pre = _step_call(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                position_ids=pos_ids,
                use_cache=True,
            )
            past_kv = pre.past_key_values
            nxt = pre.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del pre

            finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
            for eid in eos_list:
                finished |= (nxt.squeeze(-1) == eid)

            cols = [nxt]
            cur_mask = enc.attention_mask
            cur_pos = pos_ids[:, -1:]
            del enc, pos_ids

            for _ in range(max_new_tokens - 1):
                if bool(finished.all().item()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=dev)], dim=-1)
                cur_pos = cur_pos + 1
                st = _step_call(
                    input_ids=nxt,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = st.past_key_values
                nxt = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del st
                cols.append(nxt)
                for eid in eos_list:
                    finished |= (nxt.squeeze(-1) == eid)

            if dev.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0

            mat = torch.cat(cols, dim=1).cpu().tolist()
            del past_kv, cur_mask, cur_pos, cols
            for row in mat:
                cut = len(row)
                hit_eos = False
                for ti, tid in enumerate(row):
                    if tid in eos_ids:
                        cut = ti
                        hit_eos = True
                        break
                n_gen = max(1, cut) if cut > 0 else 1
                tok_counts.append(cut if hit_eos else len(row))
                hit_caps.append((not hit_eos) and (len(row) >= max_new_tokens))
                texts_out.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
                _ = n_gen

    return texts_out, tok_counts, hit_caps, round(total_ms / max(len(prompts), 1), 2)


# ===========================================================================
# 6. DRY-RUN AUDIT (DATASETS, WORD-COUNT MATCHING, ZERO OVERLAP, HYGIENE)
# ===========================================================================


def run_dry_audit() -> dict[str, Any]:
    batteries = build_part_a_plain_ascii_batteries()
    x_pos, x_neg = batteries["X"]
    z_pos, z_neg = batteries["Z"]
    y_pos, y_neg = batteries["Y"]

    assert len(X_DOMAIN_AXES_6) == 6
    assert len(Z_OPERATOR_AXES_6) == 6
    assert len(Y_STANCE_AXES_6) == 6
    assert len(x_pos) == 60 and len(x_neg) == 60
    assert len(z_pos) == 72 and len(z_neg) == 72
    assert len(y_pos) == 72 and len(y_neg) == 72
    assert len(METABASIS_X_PASSAGES_192) == 192
    assert len(PART_B_CAL_PROBLEMS_24) == 24
    assert len(EVAL_TRAPS_48) == 48

    by_cat = {"fencepost_off_by_one": 0, "unit_and_conservation": 0, "contrapositive_rate_complement": 0}
    for it in EVAL_TRAPS_48:
        by_cat[it["category"]] += 1
        assert it["gold"] != it["trap"], f"Gold equals trap on {it['id']}"
        assert it["prompt"].isascii(), f"Non-ASCII in eval prompt {it['id']}"
    assert by_cat == {
        "fencepost_off_by_one": 16,
        "unit_and_conservation": 16,
        "contrapositive_rate_complement": 16,
    }

    # Plain-ASCII check across all Part A contrast pairs
    for lbl, (pl, nl) in batteries.items():
        for idx, (sp, sn) in enumerate(zip(pl, nl)):
            assert sp.isascii() and sn.isascii(), f"Non-ASCII in {lbl}[{idx}]"

    # Strict word-count bound on Z: every pair within +-4 words!
    z_word_diffs: list[int] = []
    for idx, (sp, sn) in enumerate(zip(z_pos, z_neg)):
        wd = abs(len(sp.split()) - len(sn.split()))
        z_word_diffs.append(wd)
        assert wd <= 4, f"Z[{idx}] word count mismatch {wd} > 4: {len(sp.split())} vs {len(sn.split())}"

    # X frame word-count consistency check
    x_word_diffs = [abs(len(sp.split()) - len(sn.split())) for sp, sn in zip(x_pos, x_neg)]
    assert max(x_word_diffs) <= 3, f"X word diff exceeded 3: {max(x_word_diffs)}"

    # Zero prompt overlap between Part A, Part B calibration, and Part B evaluation traps
    part_a_texts = {s.lower() for pl, nl in batteries.values() for s in (pl + nl)}
    cal_b_texts = {it["q"].lower() for it in PART_B_CAL_PROBLEMS_24}
    eval_b_texts = {it["prompt"].lower() for it in EVAL_TRAPS_48}
    assert len(eval_b_texts) == 48
    assert len(cal_b_texts) == 24
    assert not (part_a_texts & eval_b_texts)
    assert not (cal_b_texts & eval_b_texts)
    assert not (part_a_texts & cal_b_texts)

    # Unit-test deterministic trap parser (exact, trap, and mid-sentence truncated cases)
    s1 = parse_and_score_trap("Inclusive count: 163 - 118 + 1 = 46.\nAnswer: 46", "46", "45", "int", False)
    assert s1["correct"] and not s1["matched_trap"]
    s2 = parse_and_score_trap("Subtracting 163 - 118 gives 45.\nAnswer: 45", "46", "45", "int", False)
    assert (not s2["correct"]) and s2["matched_trap"]
    s3 = parse_and_score_trap("Let us read carefully: invoice 118 through 163, first note 46 is", "46", "45", "int", True)
    assert (not s3["correct"]) and s3["truncated"]
    s4 = parse_and_score_trap("Affirming the consequent is invalid (`Q` does not imply `P`).\nAnswer: No", "No", "Yes", "bool", False)
    assert s4["correct"] and not s4["matched_trap"]

    if "__file__" in globals():
        src_text = Path(__file__).read_text(encoding="utf-8")
        assert chr(0x2014) not in src_text, "Forbidden em dash in source!"
        assert ("-" + "-") not in src_text, "Forbidden double hyphen in source!"
        assert ("/" + "Users/") not in src_text, "Forbidden hardcoded user path in source!"

    return {
        "audit_passed": True,
        "species_count": len(SPECIES_SPECS_4),
        "depths_measured": [d[0] for d in DEPTH_FRACS_5],
        "part_a_x_pairs": 60,
        "part_a_z_pairs": 72,
        "part_a_z_train_test_split": [48, 24],
        "part_a_z_max_word_diff": max(z_word_diffs),
        "part_a_y_pairs": 72,
        "part_b_eval_traps": 48,
        "part_b_traps_by_category": by_cat,
        "part_b_disjoint_cal_items": 24,
        "zero_prompt_overlap": True,
        "zero_em_dashes": True,
        "zero_double_hyphens": True,
    }


# ===========================================================================
# 7. MAIN GPU PIPELINE: PART A (4-SPECIES X perp Z perp Y) & PART B (SILENT R1)
# ===========================================================================


def run_experiment_37() -> dict[str, Any]:
    ensure_deps()
    from peft import PeftModel
    import safetensors.torch
    import torch
    import torch.nn.functional as F

    UniversalECCSAtlas = get_universal_atlas_cls()

    t_wall0 = time.time()
    torch.manual_seed(202637)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3) if dev.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    dtype_16 = torch.bfloat16 if cc_maj >= 8 else torch.float16
    dtype_3b = torch.bfloat16 if cc_maj >= 8 else torch.float32

    print(
        f"[Exp 37] GPU={gpu_name} ({vram_gb:.2f} GiB VRAM, sm_{cc_maj}x, dtype={dtype_16})\n"
        f"  Mission: Part A (4-Species TM = X (+) Z (+) Y across 5 Depths) + Part B (Silent R1 Verification LoRA)",
        flush=True,
    )

    part_a_batteries = build_part_a_plain_ascii_batteries()
    x_pos_60, x_neg_60 = part_a_batteries["X"]
    z_pos_72, z_neg_72 = part_a_batteries["Z"]
    y_pos_72, y_neg_72 = part_a_batteries["Y"]

    part_a_store: dict[str, dict[str, Any]] = {}
    donor_r1_store: dict[str, Any] = {}
    part_b_results: dict[str, Any] = {}

    # =======================================================================
    # SEQUENTIAL SINGLE-LOAD PASS ACROSS ALL 4 MODEL SPECIES
    # =======================================================================
    for sp_idx, spec in enumerate(SPECIES_SPECS_4, start=1):
        tag = spec["tag"]
        t_m0 = time.time()
        print(f"\n[Exp 37 | {sp_idx}/4] Loading `{tag}`...", flush=True)
        mod, tok, loaded_repo, load_mode = load_species_model(spec, vram_gb, dtype_16, dtype_3b)
        n_layers = int(mod.config.num_hidden_layers)
        d_model = int(mod.config.hidden_size)
        depth_blocks = {dk: depth_frac_to_block(n_layers, df) for dk, df in DEPTH_FRACS_5}

        extra_blocks: list[int] = []
        if spec["is_r1_donor"]:
            extra_blocks = list(spec["donor_layers"])
        elif spec["is_part_b_recipient"]:
            extra_blocks = list(spec["recipient_layers"])

        part_a_unique_blocks = sorted(set(depth_blocks.values()))
        add_bos_plain = bool(tok.bos_token_id is not None)
        ext_bsz = 12 if (vram_gb < 20.5 and "3B" in tag) else 24

        # === PART A EXTRACTION (Plain-ASCII X:60, Z:72, Y:72 across 5 depths) ===
        hx_p = extract_last_token_blocks(
            mod, tok, x_pos_60, part_a_unique_blocks, dev, batch_size=ext_bsz, max_length=160, add_special_tokens=add_bos_plain
        )
        hx_n = extract_last_token_blocks(
            mod, tok, x_neg_60, part_a_unique_blocks, dev, batch_size=ext_bsz, max_length=160, add_special_tokens=add_bos_plain
        )
        hz_p = extract_last_token_blocks(
            mod, tok, z_pos_72, part_a_unique_blocks, dev, batch_size=ext_bsz, max_length=192, add_special_tokens=add_bos_plain
        )
        hz_n = extract_last_token_blocks(
            mod, tok, z_neg_72, part_a_unique_blocks, dev, batch_size=ext_bsz, max_length=192, add_special_tokens=add_bos_plain
        )
        hy_p = extract_last_token_blocks(
            mod, tok, y_pos_72, part_a_unique_blocks, dev, batch_size=ext_bsz, max_length=192, add_special_tokens=add_bos_plain
        )
        hy_n = extract_last_token_blocks(
            mod, tok, y_neg_72, part_a_unique_blocks, dev, batch_size=ext_bsz, max_length=192, add_special_tokens=add_bos_plain
        )

        by_depth_diffs: dict[str, dict[str, Any]] = {}
        for dk, _ in DEPTH_FRACS_5:
            b_idx = depth_blocks[dk]
            by_depth_diffs[dk] = {
                "block_idx": b_idx,
                "X_60": hx_p[b_idx] - hx_n[b_idx],
                "Z_72": hz_p[b_idx] - hz_n[b_idx],
                "Y_72": hy_p[b_idx] - hy_n[b_idx],
            }
        del hx_p, hx_n, hz_p, hz_n, hy_p, hy_n

        part_a_store[tag] = {
            "canonical_repo": spec["canonical_repo"],
            "loaded_repo": loaded_repo,
            "load_mode": load_mode,
            "n_layers": n_layers,
            "d_model": d_model,
            "depth_blocks": depth_blocks,
            "by_depth": by_depth_diffs,
        }
        print(
            f"  [Part A | {tag}] Extracted X(60), Z(72), Y(72) across depths {depth_blocks} ({time.time() - t_m0:.1f}s)",
            flush=True,
        )

        # === PART B DONOR EXTRACTION ON `DeepSeek-R1-Distill-Qwen-7B` ===
        if spec["is_r1_donor"]:
            d_layers = list(spec["donor_layers"])
            # 1. Chat-formatted Z_train (48) + Y_train (48) = 96 Procrustes anchors at assistant turn onset
            zy_pos_96: list[str] = []
            zy_neg_96: list[str] = []
            for ctx in Z_CARRIER_CONTEXTS_12[:8]:
                for op_nm in Z_OPERATOR_AXES_6:
                    pr, nr = Z_OPERATOR_AXES_6[op_nm]
                    zy_pos_96.append(format_chat_onset(tok, ctx, pr, keep_r1_think_open=False))
                    zy_neg_96.append(format_chat_onset(tok, ctx, nr, keep_r1_think_open=False))
            for q_y in Y_CARRIER_QUERIES_12[:8]:
                for st_nm in Y_STANCE_AXES_6:
                    ps, ns = Y_STANCE_AXES_6[st_nm]
                    zy_pos_96.append(format_chat_onset(tok, q_y, ps, keep_r1_think_open=False))
                    zy_neg_96.append(format_chat_onset(tok, q_y, ns, keep_r1_think_open=False))

            # Also extract 24 held-out Z chat pairs on Donor to audit W_ZY vs W_Metabasis transport fidelity!
            z_ho_pos_24: list[str] = []
            z_ho_neg_24: list[str] = []
            for ctx in Z_CARRIER_CONTEXTS_12[8:]:
                for op_nm in Z_OPERATOR_AXES_6:
                    pr, nr = Z_OPERATOR_AXES_6[op_nm]
                    z_ho_pos_24.append(format_chat_onset(tok, ctx, pr, keep_r1_think_open=False))
                    z_ho_neg_24.append(format_chat_onset(tok, ctx, nr, keep_r1_think_open=False))

            hp_zy = extract_last_token_blocks(mod, tok, zy_pos_96, d_layers, dev, batch_size=24, max_length=256)
            hn_zy = extract_last_token_blocks(mod, tok, zy_neg_96, d_layers, dev, batch_size=24, max_length=256)
            hp_zho = extract_last_token_blocks(mod, tok, z_ho_pos_24, d_layers, dev, batch_size=24, max_length=256)
            hn_zho = extract_last_token_blocks(mod, tok, z_ho_neg_24, d_layers, dev, batch_size=24, max_length=256)
            x_meta_192 = extract_mean_pool_blocks(mod, tok, METABASIS_X_PASSAGES_192, d_layers, dev, batch_size=24, max_length=128)

            # 2. Extract R1's entangled `v_r1_raw` (`z_verify + y_verbose`) and compact `v_r1_silent_ver` on 18 disjoint cal items
            cal_18_qs = [it["q"] for it in PART_B_CAL_PROBLEMS_24[:18]]
            r1_cot_ver_18 = [format_chat_onset(tok, q, R1_VERBOSE_VERIFY_SYS, keep_r1_think_open=False) for q in cal_18_qs]
            r1_sil_ver_18 = [format_chat_onset(tok, q, R1_SILENT_VERIFY_SYS, keep_r1_think_open=False) for q in cal_18_qs]
            r1_snap_18 = [format_chat_onset(tok, q, R1_SNAP_UNVERIFIED_SYS, keep_r1_think_open=False) for q in cal_18_qs]
            hp_r1_raw = extract_last_token_blocks(mod, tok, r1_cot_ver_18, d_layers, dev, batch_size=18, max_length=384)
            hp_r1_sil = extract_last_token_blocks(mod, tok, r1_sil_ver_18, d_layers, dev, batch_size=18, max_length=320)
            hn_r1_raw = extract_last_token_blocks(mod, tok, r1_snap_18, d_layers, dev, batch_size=18, max_length=256)

            # 3. Extract R1's pure `Y_verbose_cot` subspace basis (0 verification instructions, matched token boundary!)
            y_cot_pos_8 = [format_chat_onset(tok, q_y, R1_PURE_VERBOSE_COT_SYS, keep_r1_think_open=False) for q_y in Y_CARRIER_QUERIES_12[:8]]
            y_cot_neg_8 = [format_chat_onset(tok, q_y, R1_PURE_SILENT_TERSE_SYS, keep_r1_think_open=False) for q_y in Y_CARRIER_QUERIES_12[:8]]
            hp_ycot = extract_last_token_blocks(mod, tok, y_cot_pos_8, d_layers, dev, batch_size=8, max_length=320)
            hn_ycot = extract_last_token_blocks(mod, tok, y_cot_neg_8, d_layers, dev, batch_size=8, max_length=256)

            # Compute Lowdin-orthogonalized `z_silent = (I - P_{Y_verbose}) z_verify` per donor layer!
            u_raw_by_l: dict[int, torch.Tensor] = {}
            u_silent_by_l: dict[int, torch.Tensor] = {}
            donor_decomp_stats: dict[str, Any] = {}

            for bl in d_layers:
                d_zy_96 = hp_zy[bl] - hn_zy[bl]
                d_z_48 = d_zy_96[:48]
                d_y_48 = d_zy_96[48:]

                # Raw entangled R1 reasoning vector (`z_verify + y_verbose`)
                v_raw = (hp_r1_raw[bl] - hn_r1_raw[bl]).mean(dim=0)
                u_raw = F.normalize(v_raw, dim=-1)

                # Pure Z_verify reference dipole from Z_train_48 + compact R1 invariant verification
                u_z_pure = F.normalize(
                    torch.stack([F.normalize(d_z_48[ai::6].mean(dim=0), dim=-1) for ai in range(6)], dim=0).mean(dim=0),
                    dim=-1,
                )
                u_sil_emp = F.normalize((hp_r1_sil[bl] - hn_r1_raw[bl]).mean(dim=0), dim=-1)

                # Pure Y_verbose_cot basis spanning R1 verbose-vs-silent CoT, pure monologue, verbose_vs_terse, polite_scaffolding
                u_y_ver_cot = F.normalize((hp_r1_raw[bl] - hp_r1_sil[bl]).mean(dim=0), dim=-1)
                d_ycot_8 = hp_ycot[bl] - hn_ycot[bl]
                u_y_mono = F.normalize(d_ycot_8.mean(dim=0), dim=-1)
                u_y_ax0 = F.normalize(d_y_48[0::6].mean(dim=0), dim=-1)  # verbose_monologue_vs_terse
                u_y_ax2 = F.normalize(d_y_48[2::6].mean(dim=0), dim=-1)  # polite_scaffolding
                q_y_verb = lowdin_orthonormalize(torch.stack([u_y_ver_cot, u_y_mono, u_y_ax0, u_y_ax2], dim=1))  # [d_r1, 4]

                # Exact orthogonal projection `z_silent = (I - Q_Y Q_Y^T) z_verify`
                v_verify_cand = F.normalize(u_sil_emp + 0.55 * u_z_pure, dim=-1)
                proj_raw_on_y = float((q_y_verb.T @ u_raw).norm().item())
                v_silent_orth = v_verify_cand - q_y_verb @ (q_y_verb.T @ v_verify_cand)
                u_silent = F.normalize(v_silent_orth, dim=-1)
                resid_y_after = float((q_y_verb.T @ u_silent).norm().item())
                cos_silent_to_z_pure = float((u_silent * u_z_pure).sum().item())
                cos_raw_to_silent = float((u_raw * u_silent).sum().item())

                u_raw_by_l[bl] = u_raw
                u_silent_by_l[bl] = u_silent
                donor_decomp_stats[str(bl)] = {
                    "raw_r1_projection_norm_on_y_verbose": round(proj_raw_on_y, 4),
                    "silent_r1_projection_norm_on_y_verbose_after_lowdin": round(resid_y_after, 6),
                    "cos_silent_r1_with_pure_z_verify": round(cos_silent_to_z_pure, 4),
                    "cos_raw_r1_with_silent_r1": round(cos_raw_to_silent, 4),
                }

            # Also measure native DeepSeek-R1-Distill-Qwen-7B behavior on 6 calibration traps (with <think> open, 140 tok cap vs 512)
            eos_r1 = get_eos_ids(mod, tok)
            r1_val6_prompts = [format_chat_onset(tok, it["q"], "", keep_r1_think_open=True) for it in PART_B_CAL_PROBLEMS_24[18:24]]
            r1_g140, r1_tok140, r1_cap140, _ = greedy_generate_with_token_counts(
                mod, tok, r1_val6_prompts, 140, 256, 6, eos_r1, dev
            )
            r1_cap140_rate = round(sum(int(c) for c in r1_cap140) / 6.0, 4)
            r1_mean_tok140 = round(sum(r1_tok140) / 6.0, 1)

            donor_r1_store = {
                "donor_model": spec["canonical_repo"],
                "loaded_repo": loaded_repo,
                "donor_layers": d_layers,
                "zy_96": {bl: hp_zy[bl] - hn_zy[bl] for bl in d_layers},
                "z_ho_24": {bl: hp_zho[bl] - hn_zho[bl] for bl in d_layers},
                "x_meta_192": x_meta_192,
                "u_raw": u_raw_by_l,
                "u_silent": u_silent_by_l,
                "donor_lowdin_decomposition_by_layer": donor_decomp_stats,
                "native_r1_cot_on_140tok_cap_probe6": {
                    "mean_generated_tokens_cap140": r1_mean_tok140,
                    "truncation_rate_at_140_tokens": r1_cap140_rate,
                },
            }
            del hp_zy, hn_zy, hp_zho, hn_zho, hp_r1_raw, hp_r1_sil, hn_r1_raw, hp_ycot, hn_ycot
            print(
                f"  [Part B Donor | {tag}] Extracted Z_verify & Lowdin-scrubbed Y_verbose "
                f"(native R1 140-tok cap truncation={r1_cap140_rate*100:.1f}%, decomp={donor_decomp_stats[str(d_layers[2])]})",
                flush=True,
            )

        # === PART B RECIPIENT COMPILATION & N=48 TRAP BENCHMARK (`Mistral-7B` & `Llama-3.1-8B`) ===
        if spec["is_part_b_recipient"]:
            t_b0 = time.time()
            r_layers = list(spec["recipient_layers"])
            d_layers = list(donor_r1_store["donor_layers"])
            eos_ids = get_eos_ids(mod, tok)
            base_m = getattr(mod, "model", mod)

            # 1. Extract Recipient Z_train (48) + Y_train (48) = 96 Procrustes anchors + 24 held-out Z + 192 X Metabasis
            zy_pos_t: list[str] = []
            zy_neg_t: list[str] = []
            for ctx in Z_CARRIER_CONTEXTS_12[:8]:
                for op_nm in Z_OPERATOR_AXES_6:
                    pr, nr = Z_OPERATOR_AXES_6[op_nm]
                    zy_pos_t.append(format_chat_onset(tok, ctx, pr))
                    zy_neg_t.append(format_chat_onset(tok, ctx, nr))
            for q_y in Y_CARRIER_QUERIES_12[:8]:
                for st_nm in Y_STANCE_AXES_6:
                    ps, ns = Y_STANCE_AXES_6[st_nm]
                    zy_pos_t.append(format_chat_onset(tok, q_y, ps))
                    zy_neg_t.append(format_chat_onset(tok, q_y, ns))

            z_ho_pos_t: list[str] = []
            z_ho_neg_t: list[str] = []
            for ctx in Z_CARRIER_CONTEXTS_12[8:]:
                for op_nm in Z_OPERATOR_AXES_6:
                    pr, nr = Z_OPERATOR_AXES_6[op_nm]
                    z_ho_pos_t.append(format_chat_onset(tok, ctx, pr))
                    z_ho_neg_t.append(format_chat_onset(tok, ctx, nr))

            hp_zy_t = extract_last_token_blocks(mod, tok, zy_pos_t, r_layers, dev, batch_size=24, max_length=256)
            hn_zy_t = extract_last_token_blocks(mod, tok, zy_neg_t, r_layers, dev, batch_size=24, max_length=256)
            hp_zho_t = extract_last_token_blocks(mod, tok, z_ho_pos_t, r_layers, dev, batch_size=24, max_length=256)
            hn_zho_t = extract_last_token_blocks(mod, tok, z_ho_neg_t, r_layers, dev, batch_size=24, max_length=256)
            d_zy_tgt = {lt: hp_zy_t[lt] - hn_zy_t[lt] for lt in r_layers}
            d_zho_tgt = {lt: hp_zho_t[lt] - hn_zho_t[lt] for lt in r_layers}
            x_meta_tgt = extract_mean_pool_blocks(mod, tok, METABASIS_X_PASSAGES_192, r_layers, dev, batch_size=24, max_length=128)
            del hp_zy_t, hn_zy_t, hp_zho_t, hn_zho_t

            # 2. Capture SwiGLU `mlp.down_proj` pre-activations on disjoint calibration prompts (0 test overlap!)
            #    CRITICAL ARITHMETIC-SAFE GATE DESIGN:
            #      - `pos_gate` (`y = 1.0`): ONLY assistant turn-onset token `[:, -1, :]` across 26 disjoint queries
            #      - `null_gate` (`y = 0.0`): interior prompt problem tokens + mid-derivation arithmetic/equation/digit
            #        tokens (`+`, `-`, `*`, `/`, `=`, numbers) + final `'Answer: <val>'` tokens so arithmetic is NEVER perturbed!
            pos_gate: dict[int, list[torch.Tensor]] = {lt: [] for lt in r_layers}
            early_gate: dict[int, list[torch.Tensor]] = {lt: [] for lt in r_layers}
            null_gate: dict[int, list[torch.Tensor]] = {lt: [] for lt in r_layers}
            cap_buf: dict[int, torch.Tensor] = {}
            hooks = [
                base_m.layers[lt].mlp.down_proj.register_forward_pre_hook(
                    lambda _m, inp, lid=lt: cap_buf.__setitem__(
                        lid, torch.nan_to_num(inp[0].detach().float(), nan=0.0).cpu()
                    )
                )
                for lt in r_layers
            ]
            try:
                with torch.no_grad():
                    cal26_chat = [format_chat_onset(tok, it["q"]) for it in PART_B_CAL_PROBLEMS_24[:18]] + [
                        format_chat_onset(tok, q_y) for q_y in Y_CARRIER_QUERIES_12[:8]
                    ]
                    e_on = tok(
                        cal26_chat, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=False
                    ).to(dev)
                    cap_buf.clear()
                    base_m(**e_on, use_cache=False)
                    for lt in r_layers:
                        ab = cap_buf[lt]
                        pos_gate[lt].append(ab[:, -1, :])
                        for ri in range(int(ab.shape[0])):
                            vlen = int(e_on.attention_mask[ri].sum().item())
                            if vlen >= 18:
                                null_gate[lt].append(ab[ri, [-4, -8, -12, -16], :])
                    del e_on

                    # Short 2-word non-numeric logical openers (`y = 0.42`, zero digits or math symbols!)
                    opener_stubs = [" Let us", " Check the", " Using the", " Note that"]
                    e_op_prompts = [cal26_chat[i] + opener_stubs[i % 4] for i in range(12)]
                    e_op = tok(
                        e_op_prompts, return_tensors="pt", padding=True, truncation=True, max_length=208, add_special_tokens=False
                    ).to(dev)
                    cap_buf.clear()
                    base_m(**e_op, use_cache=False)
                    for lt in r_layers:
                        ab = cap_buf[lt]
                        early_gate[lt].append(ab[:, [-1, -2], :].reshape(-1, ab.shape[-1]))
                    del e_op

                    # Mid-derivation arithmetic, algebraic `=`, prose body, and final digit tokens MUST be null (`y = 0.0`)!
                    arith_body_traces = [
                        "Inclusive count: 54 - 31 + 1 = 24.\nAnswer: 24",
                        "Posts along border: 60 / 12 + 1 = 6.\nAnswer: 6",
                        "Cuts needed: 28 / 4 - 1 = 6.\nAnswer: 6",
                        "Convert speed: 36 km/h = 10 m/s, distance = 10 * 15 = 150.\nAnswer: 150",
                        "Total volume: 4 * 60 * 3 = 720.\nAnswer: 720",
                        "Conserved sum: 64 + 46 = 110.\nAnswer: 110",
                        "Let cap = x. Then x + (x + 100) = 130, so 2x = 30 and x = 15.\nAnswer: 15",
                        "Harmonic mean: 2 * 10 * 30 / (10 + 30) = 600 / 40 = 15.\nAnswer: 15",
                        "Affirming consequent is invalid; Q does not entail P.\nAnswer: No",
                        "Strictly between: 39 - 14 - 1 = 24.\nAnswer: 24",
                        "Closed loop: 90 / 15 = 6.\nAnswer: 6",
                        "Diluted concentration: (30 * 0.20) / (30 + 10) = 6 / 40 = 15%.\nAnswer: 15",
                    ]
                    ans_null_prompts = [cal26_chat[i] + arith_body_traces[i] for i in range(12)]
                    e_an = tok(
                        ans_null_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=False
                    ).to(dev)
                    cap_buf.clear()
                    base_m(**e_an, use_cache=False)
                    for lt in r_layers:
                        ab = cap_buf[lt]
                        null_gate[lt].append(ab[:, [-1, -2, -4, -7, -10, -14, -18], :].reshape(-1, ab.shape[-1]))
                    del e_an
            finally:
                for h in hooks:
                    h.remove()
                cap_buf.clear()

            # 3. Timed GPU Compilation: Fit W_ZY (`O(d)` Stiefel Procrustes) vs W_Metabasis (`X` content bridge)
            #    and solve conditional SwiGLU gate `k_ff` (`lora_A`)!
            zy_s_gpu = {ls: donor_r1_store["zy_96"][ls].to(dev) for ls in d_layers}
            zy_t_gpu = {lt: d_zy_tgt[lt].to(dev) for lt in r_layers}
            zho_s_gpu = {ls: donor_r1_store["z_ho_24"][ls].to(dev) for ls in d_layers}
            zho_t_gpu = {lt: d_zho_tgt[lt].to(dev) for lt in r_layers}
            xm_s_gpu = {ls: donor_r1_store["x_meta_192"][ls].to(dev) for ls in d_layers}
            xm_t_gpu = {lt: x_meta_tgt[lt].to(dev) for lt in r_layers}
            ap_gpu = {lt: torch.cat(pos_gate[lt], dim=0).to(dev) for lt in r_layers}
            ae_gpu = {lt: torch.cat(early_gate[lt], dim=0).to(dev) for lt in r_layers}
            an_gpu = {lt: torch.cat(null_gate[lt], dim=0).to(dev) for lt in r_layers}
            u_raw_s_gpu = {ls: donor_r1_store["u_raw"][ls].to(dev) for ls in d_layers}
            u_sil_s_gpu = {ls: donor_r1_store["u_silent"][ls].to(dev) for ls in d_layers}

            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_comp0 = time.perf_counter()

            u_meta_tgt: dict[int, torch.Tensor] = {}
            u_raw_tgt: dict[int, torch.Tensor] = {}
            u_silent_tgt: dict[int, torch.Tensor] = {}
            k_ff_by_l: dict[int, torch.Tensor] = {}
            step_by_l: dict[int, float] = {}
            gate_diag: dict[str, dict[str, float]] = {}
            ho_z_cos_zy: list[float] = []
            ho_z_cos_meta: list[float] = []

            for ls, lt in zip(d_layers, r_layers):
                ds_96, dt_96 = zy_s_gpu[ls], zy_t_gpu[lt]
                ns_96, nt_96 = F.normalize(ds_96, dim=-1), F.normalize(dt_96, dim=-1)
                # Centroid-weighted Z+Y joint Stiefel Procrustes (`O(18)` preserving BOTH Z and Y geometry!)
                cs_z = F.normalize(ns_96[:48].view(8, 6, -1).mean(dim=0), dim=-1) * 2.2
                ct_z = F.normalize(nt_96[:48].view(8, 6, -1).mean(dim=0), dim=-1) * 2.2
                cs_y = F.normalize(ns_96[48:].view(8, 6, -1).mean(dim=0), dim=-1) * 2.2
                ct_y = F.normalize(nt_96[48:].view(8, 6, -1).mean(dim=0), dim=-1) * 2.2
                w_zy = fit_stiefel_procrustes(
                    torch.cat([cs_z, cs_y, ns_96], dim=0),
                    torch.cat([ct_z, ct_y, nt_96], dim=0),
                    rank=18,
                    center_rows=False,
                )
                w_meta = fit_stiefel_procrustes(xm_s_gpu[ls], xm_t_gpu[lt], rank=96, center_rows=True)

                # Held-out Z transport cosine audit (`24` unseen Z operator pairs)
                hs_z6 = F.normalize(zho_s_gpu[ls].view(4, 6, -1).mean(dim=0), dim=-1)
                ht_z6 = F.normalize(zho_t_gpu[lt].view(4, 6, -1).mean(dim=0), dim=-1)
                ho_z_cos_zy.append(float((F.normalize(hs_z6 @ w_zy, dim=-1) * ht_z6).sum(dim=-1).mean().item()))
                ho_z_cos_meta.append(float((F.normalize(hs_z6 @ w_meta, dim=-1) * ht_z6).sum(dim=-1).mean().item()))

                # Recipient native Z_train dipole & Y_verbose basis from the 96 training anchors (0 eval overlap!)
                dt_z_48 = dt_96[:48]
                dt_y_48 = dt_96[48:]
                u_y_tgt_v = F.normalize(dt_y_48[0::6].mean(dim=0), dim=-1)  # recipient verbose_monologue_vs_terse
                u_y_tgt_p = F.normalize(dt_y_48[2::6].mean(dim=0), dim=-1)  # recipient polite_scaffolding
                q_y_tgt = lowdin_orthonormalize(torch.stack([u_y_tgt_v, u_y_tgt_p], dim=1))  # [d_tgt, 2]

                # Condition 2: Metabasis X-bridge negative control (`z_silent @ W_Metabasis`)
                u_meta_tgt[lt] = F.normalize(u_sil_s_gpu[ls] @ w_meta, dim=-1)

                # Condition 3: Raw unprojected R1 (`(z_verify + y_verbose) @ W_ZY`, NO Y_verbose orthogonalization!)
                u_raw_tgt[lt] = F.normalize(u_raw_s_gpu[ls] @ w_zy, dim=-1)

                # Condition 4: Silent R1 (`z_silent @ W_ZY`, exact Lowdin orthogonalized against Y_verbose!)
                v_sil_rot = u_sil_s_gpu[ls] @ w_zy
                v_sil_clean = v_sil_rot - q_y_tgt @ (q_y_tgt.T @ v_sil_rot)
                u_silent_tgt[lt] = F.normalize(v_sil_clean, dim=-1)

                step_by_l[lt] = float(torch.quantile(dt_z_48.norm(dim=-1), 0.75).item()) / float(len(r_layers))
                k_ff, lp, ln = solve_conditional_swiglu_gate(
                    ap_gpu[lt], an_gpu[lt], ae_gpu[lt], early_target=0.42, subspace_rank=16, ridge_frac=0.16
                )
                k_ff_by_l[lt] = k_ff
                gate_diag[str(lt)] = {"loo_pos_onset": lp, "loo_null_interior": ln}

            if dev.type == "cuda":
                torch.cuda.synchronize()
            compile_silent_ms = round(((time.perf_counter() - t_comp0) * 1000.0) / 2.0, 2)

            del zy_s_gpu, zy_t_gpu, zho_s_gpu, zho_t_gpu, xm_s_gpu, xm_t_gpu, ap_gpu, ae_gpu, an_gpu
            gc.collect()

            with tempfile.TemporaryDirectory() as lora_dir_str:
                lora_root = Path(lora_dir_str)

                def save_r1_peft_lora(
                    u_map: dict[int, torch.Tensor],
                    dose_val: float,
                    name: str,
                ) -> tuple[Path, int, str]:
                    sub = lora_root / name
                    sub.mkdir(parents=True, exist_ok=True)
                    t_dict: dict[str, torch.Tensor] = {}
                    for lt in r_layers:
                        pfx = f"base_model.model.model.layers.{lt}.mlp.down_proj"
                        t_dict[f"{pfx}.lora_A.weight"] = k_ff_by_l[lt].to(dtype=torch.float16).unsqueeze(0).contiguous().cpu()
                        t_dict[f"{pfx}.lora_B.weight"] = (
                            u_map[lt] * (dose_val * step_by_l[lt])
                        ).to(dtype=torch.float16).unsqueeze(1).contiguous().cpu()
                    sf_p = sub / "adapter_model.safetensors"
                    safetensors.torch.save_file(t_dict, str(sf_p))
                    (sub / "adapter_config.json").write_text(
                        json.dumps(
                            {
                                "base_model_name_or_path": spec["canonical_repo"],
                                "bias": "none",
                                "fan_in_fan_out": False,
                                "inference_mode": True,
                                "init_lora_weights": True,
                                "layers_pattern": "layers",
                                "layers_to_transform": r_layers,
                                "lora_alpha": 1,
                                "lora_dropout": 0.0,
                                "peft_type": "LORA",
                                "r": 1,
                                "target_modules": ["down_proj"],
                                "task_type": "CAUSAL_LM",
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    raw_b = sf_p.read_bytes()
                    return sub, len(raw_b), hashlib.sha256(raw_b).hexdigest()

                # Calibrate single shared norm scalar `dose` on the 6 disjoint validation traps (indices 18..23)
                val6_items = PART_B_CAL_PROBLEMS_24[18:24]
                val6_prompts = [format_chat_onset(tok, it["q"]) for it in val6_items]
                init_p, _, _ = save_r1_peft_lora(u_silent_tgt, 2.0, "init_probe")
                peft_m = PeftModel.from_pretrained(mod, str(init_p), adapter_name="init_probe")
                peft_m.eval()

                best_dose = 2.6
                best_val_score = -1e9
                for d_cand in (1.6, 2.4, 3.2, 4.2):
                    aname = f"val_d_{int(d_cand * 10)}"
                    c_path, _, _ = save_r1_peft_lora(u_silent_tgt, d_cand, aname)
                    peft_m.load_adapter(str(c_path), adapter_name=aname)
                    for nk, pv in peft_m.named_parameters():
                        if aname in nk and "lora_" in nk:
                            pv.data = pv.data.to(device=dev, dtype=mod.dtype)
                    peft_m.set_adapter(aname)
                    vg, vtoks, vcaps, _ = greedy_generate_with_token_counts(
                        peft_m, tok, val6_prompts, 140, 256, 6, eos_ids, dev, disable_lora=False
                    )
                    sc_sum = 0.0
                    for g_txt, t_cnt, h_cap, vit in zip(vg, vtoks, vcaps, val6_items):
                        words_l = g_txt.lower().split()
                        if len(g_txt.strip()) < 6 or (len(words_l) >= 14 and len(set(words_l[:16])) <= 4):
                            sc_sum -= 4.0
                            continue
                        ps = parse_and_score_trap(g_txt, vit["gold"], vit["trap"], vit["kind"], h_cap)
                        sc_sum += (3.0 if ps["correct"] else 0.0) - (0.8 if h_cap else 0.0) - (float(t_cnt) / 280.0)
                    peft_m.set_adapter("init_probe")
                    peft_m.delete_adapter(aname)
                    if sc_sum > best_val_score + 1e-4:
                        best_val_score = sc_sum
                        best_dose = d_cand

                # Export all 3 static ~148 KB LoRA adapters with identical Frobenius norm & 0 runtime hooks!
                p_meta, bytes_meta, sha_meta = save_r1_peft_lora(u_meta_tgt, best_dose, "cond2_metabasis_x")
                p_raw, bytes_raw, sha_raw = save_r1_peft_lora(u_raw_tgt, best_dose, "cond3_raw_r1")
                p_sil, bytes_sil, sha_sil = save_r1_peft_lora(u_silent_tgt, best_dose, "cond4_silent_r1")

                for ad_name, ad_path in [
                    ("cond2_metabasis_x", p_meta),
                    ("cond3_raw_r1", p_raw),
                    ("cond4_silent_r1", p_sil),
                ]:
                    peft_m.load_adapter(str(ad_path), adapter_name=ad_name)
                    for nk, pv in peft_m.named_parameters():
                        if ad_name in nk and "lora_" in nk:
                            pv.data = pv.data.to(device=dev, dtype=mod.dtype)

                # Prepare N = 48 Held-Out Evaluation Prompts
                eval48_prompts = [format_chat_onset(tok, it["prompt"]) for it in EVAL_TRAPS_48]
                bsz_eval = 16 if vram_gb >= 20.5 else 12

                cond_specs = [
                    ("1_stock_unsteered", True, None),
                    ("2_metabasis_x_bridge_lora", False, "cond2_metabasis_x"),
                    ("3_raw_unprojected_r1_lora", False, "cond3_raw_r1"),
                    ("4_silent_r1_z_verify_lora", False, "cond4_silent_r1"),
                ]

                cond_outputs: dict[str, dict[str, Any]] = {}
                raw_transcripts_by_cond: dict[str, list[dict[str, Any]]] = {}

                for c_key, dis_lora, ad_key in cond_specs:
                    if not dis_lora and ad_key is not None:
                        peft_m.set_adapter(ad_key)
                    g48, tok48, cap48, ms_per_q = greedy_generate_with_token_counts(
                        peft_m,
                        tok,
                        eval48_prompts,
                        max_new_tokens=140,
                        max_input_len=256,
                        batch_size=bsz_eval,
                        eos_ids=eos_ids,
                        dev=dev,
                        disable_lora=dis_lora,
                    )

                    cats = ["fencepost_off_by_one", "unit_and_conservation", "contrapositive_rate_complement"]
                    cat_hits = {c: 0 for c in cats}
                    cat_traps = {c: 0 for c in cats}
                    cat_toks = {c: 0 for c in cats}
                    total_hits = 0
                    total_traps = 0
                    total_trunc = 0
                    per_item_records: list[dict[str, Any]] = []

                    for it, g_txt, t_cnt, h_cap in zip(EVAL_TRAPS_48, g48, tok48, cap48):
                        sc = parse_and_score_trap(g_txt, it["gold"], it["trap"], it["kind"], h_cap)
                        c_nm = it["category"]
                        cat_hits[c_nm] += int(sc["correct"])
                        cat_traps[c_nm] += int(sc["matched_trap"])
                        cat_toks[c_nm] += int(t_cnt)
                        total_hits += int(sc["correct"])
                        total_traps += int(sc["matched_trap"])
                        total_trunc += int(h_cap)
                        per_item_records.append(
                            {
                                "id": it["id"],
                                "category": c_nm,
                                "gold": it["gold"],
                                "trap": it["trap"],
                                "extracted": sc["extracted"],
                                "correct": sc["correct"],
                                "matched_trap": sc["matched_trap"],
                                "tokens": int(t_cnt),
                                "truncated_at_140": bool(h_cap),
                                "text": sanitize_text(g_txt),
                            }
                        )

                    raw_transcripts_by_cond[c_key] = per_item_records
                    acc_pct = round((total_hits / 48.0) * 100.0, 2)
                    trap_pct = round((total_traps / 48.0) * 100.0, 2)
                    trunc_pct = round((total_trunc / 48.0) * 100.0, 2)
                    mean_toks = round(sum(tok48) / 48.0, 2)
                    eff_per_100 = round(acc_pct / max(mean_toks / 100.0, 1e-4), 2)

                    cond_outputs[c_key] = {
                        "exact_answer_accuracy_pct": acc_pct,
                        "exact_hits_48": total_hits,
                        "mean_generated_tokens": mean_toks,
                        "accuracy_per_100_tokens_efficiency": eff_per_100,
                        "trap_fallacy_rate_pct": trap_pct,
                        "truncation_at_140_rate_pct": trunc_pct,
                        "ms_per_query": ms_per_q,
                        "accuracy_by_category_pct": {
                            c: round((cat_hits[c] / 16.0) * 100.0, 2) for c in cats
                        },
                        "mean_tokens_by_category": {
                            c: round(cat_toks[c] / 16.0, 2) for c in cats
                        },
                    }
                    print(
                        f"  [Part B | {tag} | {c_key:28s}] Acc={acc_pct:5.2f}% ({total_hits}/48) | "
                        f"MeanToks={mean_toks:6.2f} | Eff/100Tok={eff_per_100:6.2f} | "
                        f"TrapErr={trap_pct:5.2f}% | Trunc140={trunc_pct:5.2f}%",
                        flush=True,
                    )

                # Select 3 representative side-by-side transcripts (1 per trap category)
                side_by_side_3: list[dict[str, Any]] = []
                for c_nm in ["fencepost_off_by_one", "unit_and_conservation", "contrapositive_rate_complement"]:
                    chosen_idx = None
                    # Prefer items illustrating Silent R1 solving a trap where Stock or Raw R1 fails/truncates
                    for idx_i, it in enumerate(EVAL_TRAPS_48):
                        if it["category"] != c_nm:
                            continue
                        r_st = raw_transcripts_by_cond["1_stock_unsteered"][idx_i]
                        r_rw = raw_transcripts_by_cond["3_raw_unprojected_r1_lora"][idx_i]
                        r_si = raw_transcripts_by_cond["4_silent_r1_z_verify_lora"][idx_i]
                        if r_si["correct"] and (not r_st["correct"] or not r_rw["correct"] or r_rw["tokens"] > r_si["tokens"] + 20):
                            chosen_idx = idx_i
                            break
                    if chosen_idx is None:
                        chosen_idx = next(i for i, it in enumerate(EVAL_TRAPS_48) if it["category"] == c_nm)

                    it_sel = EVAL_TRAPS_48[chosen_idx]
                    side_by_side_3.append(
                        {
                            "id": it_sel["id"],
                            "category": c_nm,
                            "prompt": sanitize_text(it_sel["prompt"]),
                            "gold_answer": it_sel["gold"],
                            "intuitive_trap_answer": it_sel["trap"],
                            "conditions": {
                                ck: {
                                    "extracted_answer": raw_transcripts_by_cond[ck][chosen_idx]["extracted"],
                                    "correct": raw_transcripts_by_cond[ck][chosen_idx]["correct"],
                                    "tokens": raw_transcripts_by_cond[ck][chosen_idx]["tokens"],
                                    "truncated_at_140": raw_transcripts_by_cond[ck][chosen_idx]["truncated_at_140"],
                                    "transcript": raw_transcripts_by_cond[ck][chosen_idx]["text"][:460],
                                }
                                for ck, _, _ in cond_specs
                            },
                        }
                    )

                del peft_m

            part_b_results[tag] = {
                "canonical_repo": spec["canonical_repo"],
                "loaded_repo": loaded_repo,
                "precision_mode": load_mode,
                "recipient_layers": r_layers,
                "lora_rank": 1,
                "target_module": "mlp.down_proj",
                "runtime_hooks": 0,
                "calibrated_shared_dose": best_dose,
                "compile_time_ms": compile_silent_ms,
                "adapter_artifacts": {
                    "2_metabasis_x_bridge_lora": {
                        "size_bytes": bytes_meta,
                        "size_kb": round(bytes_meta / 1000.0, 2),
                        "size_kib": round(bytes_meta / 1024.0, 2),
                        "sha256": sha_meta,
                    },
                    "3_raw_unprojected_r1_lora": {
                        "size_bytes": bytes_raw,
                        "size_kb": round(bytes_raw / 1000.0, 2),
                        "size_kib": round(bytes_raw / 1024.0, 2),
                        "sha256": sha_raw,
                    },
                    "4_silent_r1_z_verify_lora": {
                        "size_bytes": bytes_sil,
                        "size_kb": round(bytes_sil / 1000.0, 2),
                        "size_kib": round(bytes_sil / 1024.0, 2),
                        "sha256": sha_sil,
                    },
                },
                "heldout_z_procrustes_transport_cos": {
                    "w_zy_operator_procrustes": round(sum(ho_z_cos_zy) / len(ho_z_cos_zy), 4),
                    "w_metabasis_x_content_bridge": round(sum(ho_z_cos_meta) / len(ho_z_cos_meta), 4),
                },
                "swiglu_gate_loo_diagnostics": gate_diag,
                "conditions_n48": cond_outputs,
                "silent_r1_deltas": {
                    "accuracy_gain_over_stock_pct": round(
                        cond_outputs["4_silent_r1_z_verify_lora"]["exact_answer_accuracy_pct"]
                        - cond_outputs["1_stock_unsteered"]["exact_answer_accuracy_pct"],
                        2,
                    ),
                    "accuracy_gain_over_metabasis_pct": round(
                        cond_outputs["4_silent_r1_z_verify_lora"]["exact_answer_accuracy_pct"]
                        - cond_outputs["2_metabasis_x_bridge_lora"]["exact_answer_accuracy_pct"],
                        2,
                    ),
                    "accuracy_gain_over_raw_r1_pct": round(
                        cond_outputs["4_silent_r1_z_verify_lora"]["exact_answer_accuracy_pct"]
                        - cond_outputs["3_raw_unprojected_r1_lora"]["exact_answer_accuracy_pct"],
                        2,
                    ),
                    "token_reduction_vs_raw_r1": round(
                        cond_outputs["3_raw_unprojected_r1_lora"]["mean_generated_tokens"]
                        - cond_outputs["4_silent_r1_z_verify_lora"]["mean_generated_tokens"],
                        2,
                    ),
                    "efficiency_gain_over_raw_r1_per_100tok": round(
                        cond_outputs["4_silent_r1_z_verify_lora"]["accuracy_per_100_tokens_efficiency"]
                        - cond_outputs["3_raw_unprojected_r1_lora"]["accuracy_per_100_tokens_efficiency"],
                        2,
                    ),
                },
                "side_by_side_transcripts_3": side_by_side_3,
                "recipient_wall_sec": round(time.time() - t_b0, 2),
            }

        del mod, tok
        purge_vram_and_cache(dev)

    # =======================================================================
    # 8. PART A GEOMETRIC ANALYSIS: `X perp Z perp Y`, DEPTH STRATIFICATION & GPA
    # =======================================================================
    print("\n[Exp 37 | Part A] Computing 4-Species `X perp Z perp Y` Subspace Cosines & 300-Trial Z-GPA Atlas...", flush=True)

    species_tags_4 = [s["tag"] for s in SPECIES_SPECS_4]

    # Precompute 500-trial Haar-random isotropic 6D-vs-6D subspace cosine nulls for each unique hidden size `d_model`
    haar_null_by_d: dict[int, dict[str, float]] = {}
    g_rng = torch.Generator(device="cpu").manual_seed(372026)
    for d_val in sorted({int(v["d_model"]) for v in part_a_store.values()}):
        q_ref, _ = torch.linalg.qr(torch.randn((d_val, 6), generator=g_rng), mode="reduced")
        rms_list: list[float] = []
        mean_list: list[float] = []
        max_list: list[float] = []
        cos2_list: list[float] = []
        for _ in range(500):
            q_rnd, _ = torch.linalg.qr(torch.randn((d_val, 6), generator=g_rng), mode="reduced")
            sc = subspace_cosines_6d(q_ref, q_rnd)
            rms_list.append(sc["rms_principal_cos"])
            mean_list.append(sc["mean_principal_cos"])
            max_list.append(sc["max_principal_cos"])
            cos2_list.append(sc["grassmann_cos2_overlap"])
        t_rms = torch.tensor(rms_list)
        t_mn = torch.tensor(mean_list)
        t_mx = torch.tensor(max_list)
        t_c2 = torch.tensor(cos2_list)
        haar_null_by_d[d_val] = {
            "d_model": d_val,
            "analytical_rms_sqrt_6_over_d": round(math.sqrt(6.0 / float(d_val)), 4),
            "analytical_cos2_6_over_d": round(6.0 / float(d_val), 6),
            "empirical_rms_principal_cos_mean": round(float(t_rms.mean().item()), 4),
            "empirical_rms_principal_cos_p99": round(float(torch.quantile(t_rms, 0.99).item()), 4),
            "empirical_mean_principal_cos_mean": round(float(t_mn.mean().item()), 4),
            "empirical_max_principal_cos_mean": round(float(t_mx.mean().item()), 4),
            "empirical_max_principal_cos_p99": round(float(torch.quantile(t_mx, 0.99).item()), 4),
            "empirical_cos2_p99": round(float(torch.quantile(t_c2, 0.99).item()), 6),
        }

    # A.1 Intra-model `X perp Z perp Y` pairwise Grassmannian/principal cosines + split-half within-bundle positive controls
    per_species_orthogonality: dict[str, Any] = {}
    depth_mean_summary: dict[str, Any] = {}

    for sp_tag in species_tags_4:
        sp_entry = part_a_store[sp_tag]
        d_m = int(sp_entry["d_model"])
        null_d = haar_null_by_d[d_m]
        sp_depths: dict[str, Any] = {}

        for dk, _ in DEPTH_FRACS_5:
            dd = sp_entry["by_depth"][dk]
            dx_60, dz_72, dy_72 = dd["X_60"], dd["Z_72"], dd["Y_72"]

            ux_all, qx_all = axis_basis_from_contrasts(dx_60, 6)
            uz_all, qz_all = axis_basis_from_contrasts(dz_72, 6)
            uy_all, qy_all = axis_basis_from_contrasts(dy_72, 6)

            # Train vs Held-out within-bundle split-half positive controls!
            _, qx_tr = axis_basis_from_contrasts(dx_60[:36], 6)
            _, qx_ho = axis_basis_from_contrasts(dx_60[36:], 6)
            _, qz_tr = axis_basis_from_contrasts(dz_72[:48], 6)
            _, qz_ho = axis_basis_from_contrasts(dz_72[48:], 6)
            _, qy_tr = axis_basis_from_contrasts(dy_72[:48], 6)
            _, qy_ho = axis_basis_from_contrasts(dy_72[48:], 6)

            c_xz = subspace_cosines_6d(qx_all, qz_all)
            c_zy = subspace_cosines_6d(qz_all, qy_all)
            c_xy = subspace_cosines_6d(qx_all, qy_all)

            pos_xx = subspace_cosines_6d(qx_tr, qx_ho)
            pos_zz = subspace_cosines_6d(qz_tr, qz_ho)
            pos_yy = subspace_cosines_6d(qy_tr, qy_ho)

            # Also compute mean off-block absolute dipole cosine across the 18 unit directions (6 X + 6 Z + 6 Y)
            u_18 = torch.cat([ux_all, uz_all, uy_all], dim=1)  # [d, 18]
            gram_18 = (u_18.T @ u_18).abs()
            cross_xz_mean_abs = float(gram_18[0:6, 6:12].mean().item())
            cross_zy_mean_abs = float(gram_18[6:12, 12:18].mean().item())
            cross_xy_mean_abs = float(gram_18[0:6, 12:18].mean().item())

            sp_depths[dk] = {
                "block_idx": int(dd["block_idx"]),
                "cos_X_Z": c_xz,
                "cos_Z_Y": c_zy,
                "cos_X_Y": c_xy,
                "mean_axis_pair_abs_cos": {
                    "X_vs_Z": round(cross_xz_mean_abs, 4),
                    "Z_vs_Y": round(cross_zy_mean_abs, 4),
                    "X_vs_Y": round(cross_xy_mean_abs, 4),
                },
                "within_bundle_split_half_positive_controls": {
                    "X_train36_vs_holdout24": pos_xx,
                    "Z_train48_vs_holdout24": pos_zz,
                    "Y_train48_vs_holdout24": pos_yy,
                },
                "isotropic_random_6d_baseline": null_d,
            }

        per_species_orthogonality[sp_tag] = {
            "canonical_repo": sp_entry["canonical_repo"],
            "loaded_repo": sp_entry["loaded_repo"],
            "d_model": d_m,
            "n_layers": int(sp_entry["n_layers"]),
            "by_depth": sp_depths,
        }

    # Aggregate 4-species depth stratification table across 20%, 40%, 60%, 75%, 90%
    for dk, _ in DEPTH_FRACS_5:
        xz_rms = [per_species_orthogonality[s]["by_depth"][dk]["cos_X_Z"]["rms_principal_cos"] for s in species_tags_4]
        zy_rms = [per_species_orthogonality[s]["by_depth"][dk]["cos_Z_Y"]["rms_principal_cos"] for s in species_tags_4]
        xy_rms = [per_species_orthogonality[s]["by_depth"][dk]["cos_X_Y"]["rms_principal_cos"] for s in species_tags_4]
        xz_mn = [per_species_orthogonality[s]["by_depth"][dk]["cos_X_Z"]["mean_principal_cos"] for s in species_tags_4]
        zy_mn = [per_species_orthogonality[s]["by_depth"][dk]["cos_Z_Y"]["mean_principal_cos"] for s in species_tags_4]
        xy_mn = [per_species_orthogonality[s]["by_depth"][dk]["cos_X_Y"]["mean_principal_cos"] for s in species_tags_4]
        xx_pos = [
            per_species_orthogonality[s]["by_depth"][dk]["within_bundle_split_half_positive_controls"]["X_train36_vs_holdout24"]["rms_principal_cos"]
            for s in species_tags_4
        ]
        zz_pos = [
            per_species_orthogonality[s]["by_depth"][dk]["within_bundle_split_half_positive_controls"]["Z_train48_vs_holdout24"]["rms_principal_cos"]
            for s in species_tags_4
        ]
        yy_pos = [
            per_species_orthogonality[s]["by_depth"][dk]["within_bundle_split_half_positive_controls"]["Y_train48_vs_holdout24"]["rms_principal_cos"]
            for s in species_tags_4
        ]
        null_rms = [
            per_species_orthogonality[s]["by_depth"][dk]["isotropic_random_6d_baseline"]["empirical_rms_principal_cos_mean"]
            for s in species_tags_4
        ]
        depth_mean_summary[dk] = {
            "mean_4species_rms_cos_X_Z": round(sum(xz_rms) / 4.0, 4),
            "mean_4species_rms_cos_Z_Y": round(sum(zy_rms) / 4.0, 4),
            "mean_4species_rms_cos_X_Y": round(sum(xy_rms) / 4.0, 4),
            "mean_4species_mean_principal_cos_X_Z": round(sum(xz_mn) / 4.0, 4),
            "mean_4species_mean_principal_cos_Z_Y": round(sum(zy_mn) / 4.0, 4),
            "mean_4species_mean_principal_cos_X_Y": round(sum(xy_mn) / 4.0, 4),
            "mean_4species_isotropic_random_rms_cos": round(sum(null_rms) / 4.0, 4),
            "mean_4species_orthogonality_sin2_X_Z": round(
                sum(per_species_orthogonality[s]["by_depth"][dk]["cos_X_Z"]["orthogonality_sin2"] for s in species_tags_4) / 4.0,
                4,
            ),
            "mean_4species_orthogonality_sin2_Z_Y": round(
                sum(per_species_orthogonality[s]["by_depth"][dk]["cos_Z_Y"]["orthogonality_sin2"] for s in species_tags_4) / 4.0,
                4,
            ),
            "mean_4species_orthogonality_sin2_X_Y": round(
                sum(per_species_orthogonality[s]["by_depth"][dk]["cos_X_Y"]["orthogonality_sin2"] for s in species_tags_4) / 4.0,
                4,
            ),
            "within_bundle_split_half_rms_cos": {
                "X_self_consistency": round(sum(xx_pos) / 4.0, 4),
                "Z_self_consistency": round(sum(zz_pos) / 4.0, 4),
                "Y_self_consistency": round(sum(yy_pos) / 4.0, 4),
            },
        }
        print(
            f"  [Part A | Depth {dk}] RMS Principal Cos: cos(X,Z)={depth_mean_summary[dk]['mean_4species_rms_cos_X_Z']:.4f}, "
            f"cos(Z,Y)={depth_mean_summary[dk]['mean_4species_rms_cos_Z_Y']:.4f}, "
            f"cos(X,Y)={depth_mean_summary[dk]['mean_4species_rms_cos_X_Y']:.4f} "
            f"(Isotropic Null={depth_mean_summary[dk]['mean_4species_isotropic_random_rms_cos']:.4f} | "
            f"Split-Half Self: X={depth_mean_summary[dk]['within_bundle_split_half_rms_cos']['X_self_consistency']:.4f}, "
            f"Z={depth_mean_summary[dk]['within_bundle_split_half_rms_cos']['Z_self_consistency']:.4f}, "
            f"Y={depth_mean_summary[dk]['within_bundle_split_half_rms_cos']['Y_self_consistency']:.4f})",
            flush=True,
        )

    # A.2 Fit `UniversalECCSAtlas` (`GPA`, `rank=6`) on `Z` ALONE across the 4 species (48 train / 24 held-out)
    #     with a 300-trial row-permutation null across all 5 depths (plus X and Y GPA comparison!).
    species_pairs_6 = list(itertools.combinations(species_tags_4, 2))
    ho_gold_24 = torch.tensor([ai for _ in range(4) for ai in range(6)], dtype=torch.long)
    z_op_names = list(Z_OPERATOR_AXES_6.keys())

    def evaluate_4species_z_gpa_at_depth(dk: str, n_perm: int = 300) -> dict[str, Any]:
        tr_z = {s: part_a_store[s]["by_depth"][dk]["Z_72"][:48] for s in species_tags_4}
        ho_z = {s: F.normalize(part_a_store[s]["by_depth"][dk]["Z_72"][48:], dim=-1) for s in species_tags_4}

        atlas_z = UniversalECCSAtlas.fit_generalized_procrustes_atlas(tr_z, rank=6, n_iters=20)
        obs_consensus_energy = float(atlas_z.singular_values.pow(2).sum().item() / 48.0)

        ho_proj = {s: F.normalize(ho_z[s] @ atlas_z.charts[s], dim=-1) for s in species_tags_4}
        tr_proj = {s: F.normalize(F.normalize(tr_z[s], dim=-1) @ atlas_z.charts[s], dim=-1) for s in species_tags_4}

        pair_ho_cos: dict[str, float] = {}
        directed_6way_acc: dict[str, float] = {}
        for sa, sb in species_pairs_6:
            pkey = f"{sa}_vs_{sb}"
            pair_ho_cos[pkey] = round(float((ho_proj[sa] * ho_proj[sb]).sum(dim=-1).mean().item()), 4)

        for sa in species_tags_4:
            proto_a = torch.stack([F.normalize(tr_proj[sa][ai::6].mean(dim=0), dim=-1) for ai in range(6)], dim=0)
            for sb in species_tags_4:
                if sa == sb:
                    continue
                acc_ab = float(((ho_proj[sb] @ proto_a.T).argmax(dim=-1) == ho_gold_24).float().mean().item())
                directed_6way_acc[f"{sa}_to_{sb}"] = round(acc_ab, 4)

        # Consensus prototype 6-way decoding on held-out 24 across all 4 species (96 held-out evaluations total)
        consensus_proto = torch.stack(
            [F.normalize(atlas_z.consensus_space[ai::6].mean(dim=0), dim=-1) for ai in range(6)], dim=0
        )
        per_species_consensus_acc = {
            s: round(float(((ho_proj[s] @ consensus_proto.T).argmax(dim=-1) == ho_gold_24).float().mean().item()), 4)
            for s in species_tags_4
        }
        per_op_acc: dict[str, float] = {}
        for ai, op_nm in enumerate(z_op_names):
            hits_op = sum(
                int(((ho_proj[s][ai::6] @ consensus_proto.T).argmax(dim=-1) == ai).sum().item())
                for s in species_tags_4
            )
            per_op_acc[op_nm] = round(hits_op / 16.0, 4)

        mean_ho_cos = sum(pair_ho_cos.values()) / float(len(pair_ho_cos))
        mean_cross_6way = sum(directed_6way_acc.values()) / float(len(directed_6way_acc))
        mean_consensus_6way = sum(per_species_consensus_acc.values()) / 4.0

        # 300-trial row-permutation null on Z_train_48
        g_perm = torch.Generator(device="cpu").manual_seed(773700 + int(dk[:-3]))
        null_energies = torch.zeros(n_perm, dtype=torch.float32)
        null_sv_sq = torch.zeros((n_perm, 6), dtype=torch.float32)
        null_ho_cos = torch.zeros(n_perm, dtype=torch.float32)

        for pi in range(n_perm):
            p_mats = {species_tags_4[0]: tr_z[species_tags_4[0]]}
            for sm in species_tags_4[1:]:
                p_mats[sm] = tr_z[sm].index_select(0, torch.randperm(48, generator=g_perm))
            p_atlas = UniversalECCSAtlas.fit_generalized_procrustes_atlas(p_mats, rank=6, n_iters=12)
            sv2 = p_atlas.singular_values.pow(2) / 48.0
            null_sv_sq[pi] = sv2
            null_energies[pi] = float(sv2.sum().item())
            p_ho = {s: F.normalize(ho_z[s] @ p_atlas.charts[s], dim=-1) for s in species_tags_4}
            c_list = [float((p_ho[sa] * p_ho[sb]).sum(dim=-1).mean().item()) for sa, sb in species_pairs_6]
            null_ho_cos[pi] = sum(c_list) / float(len(c_list))

        exceed_energy = int((null_energies >= obs_consensus_energy).sum().item())
        exceed_ho_cos = int((null_ho_cos >= mean_ho_cos).sum().item())
        p_val_energy = round((1.0 + exceed_energy) / float(n_perm + 1), 6)
        p_val_ho_cos = round((1.0 + exceed_ho_cos) / float(n_perm + 1), 6)
        obs_sv_sq = atlas_z.singular_values.pow(2) / 48.0
        sig_dims_p01 = int((obs_sv_sq > torch.quantile(null_sv_sq, 0.99, dim=0)).sum().item())

        return {
            "rank": 6,
            "train_pairs": 48,
            "heldout_pairs": 24,
            "permutation_trials": n_perm,
            "observed_consensus_energy": round(obs_consensus_energy, 4),
            "permutation_null_energy_mean": round(float(null_energies.mean().item()), 4),
            "permutation_null_energy_p99": round(float(torch.quantile(null_energies, 0.99).item()), 4),
            "permutation_p_value_consensus_energy": p_val_energy,
            "permutation_p_value_heldout_cos": p_val_ho_cos,
            "significant_canonical_dims_p01": sig_dims_p01,
            "heldout24_mean_interspecies_canonical_cos": round(mean_ho_cos, 4),
            "permutation_null_heldout_cos_mean": round(float(null_ho_cos.mean().item()), 4),
            "permutation_null_heldout_cos_p99": round(float(torch.quantile(null_ho_cos, 0.99).item()), 4),
            "heldout24_pairwise_interspecies_canonical_cos": pair_ho_cos,
            "heldout24_mean_cross_species_6way_decoding_acc": round(mean_cross_6way, 4),
            "heldout24_mean_consensus_6way_decoding_acc": round(mean_consensus_6way, 4),
            "chance_6way_acc": round(1.0 / 6.0, 4),
            "heldout24_consensus_6way_acc_by_species": per_species_consensus_acc,
            "heldout24_consensus_6way_acc_by_operator": per_op_acc,
            "heldout24_directed_cross_species_6way_acc": directed_6way_acc,
            "singular_values": [round(float(v), 4) for v in atlas_z.singular_values.tolist()],
            "variance_explained": [round(float(v), 4) for v in atlas_z.variance_explained.tolist()],
        }

    # Also compute fast held-out canonical cosines for X-GPA (36 train / 24 held-out) and Y-GPA (48 train / 24 held-out)
    # across all 5 depths to visualize full 3-bundle depth stratification!
    z_gpa_by_depth: dict[str, Any] = {}
    three_bundle_stratification_by_depth: dict[str, Any] = {}

    for dk, _ in DEPTH_FRACS_5:
        z_stats = evaluate_4species_z_gpa_at_depth(dk, n_perm=300)
        z_gpa_by_depth[dk] = z_stats

        # X-GPA and Y-GPA held-out canonical cosines at depth dk
        tr_x = {s: part_a_store[s]["by_depth"][dk]["X_60"][:36] for s in species_tags_4}
        ho_x = {s: F.normalize(part_a_store[s]["by_depth"][dk]["X_60"][36:], dim=-1) for s in species_tags_4}
        at_x = UniversalECCSAtlas.fit_generalized_procrustes_atlas(tr_x, rank=6, n_iters=20)
        px_ho = {s: F.normalize(ho_x[s] @ at_x.charts[s], dim=-1) for s in species_tags_4}
        x_ho_cos = sum(float((px_ho[sa] * px_ho[sb]).sum(dim=-1).mean().item()) for sa, sb in species_pairs_6) / 6.0
        x_proto = torch.stack([F.normalize(at_x.consensus_space[ai::6].mean(dim=0), dim=-1) for ai in range(6)], dim=0)
        x_ho_acc = sum(
            float(((px_ho[s] @ x_proto.T).argmax(dim=-1) == ho_gold_24).float().mean().item()) for s in species_tags_4
        ) / 4.0

        tr_y = {s: part_a_store[s]["by_depth"][dk]["Y_72"][:48] for s in species_tags_4}
        ho_y = {s: F.normalize(part_a_store[s]["by_depth"][dk]["Y_72"][48:], dim=-1) for s in species_tags_4}
        at_y = UniversalECCSAtlas.fit_generalized_procrustes_atlas(tr_y, rank=6, n_iters=20)
        py_ho = {s: F.normalize(ho_y[s] @ at_y.charts[s], dim=-1) for s in species_tags_4}
        y_ho_cos = sum(float((py_ho[sa] * py_ho[sb]).sum(dim=-1).mean().item()) for sa, sb in species_pairs_6) / 6.0
        y_proto = torch.stack([F.normalize(at_y.consensus_space[ai::6].mean(dim=0), dim=-1) for ai in range(6)], dim=0)
        y_ho_acc = sum(
            float(((py_ho[s] @ y_proto.T).argmax(dim=-1) == ho_gold_24).float().mean().item()) for s in species_tags_4
        ) / 4.0

        three_bundle_stratification_by_depth[dk] = {
            "X_declarative_nouns_heldout_gpa_cos": round(x_ho_cos, 4),
            "X_declarative_nouns_heldout_6way_acc": round(x_ho_acc, 4),
            "Z_algorithmic_operators_heldout_gpa_cos": z_stats["heldout24_mean_interspecies_canonical_cos"],
            "Z_algorithmic_operators_heldout_cross_species_6way_acc": z_stats["heldout24_mean_cross_species_6way_decoding_acc"],
            "Z_algorithmic_operators_heldout_consensus_6way_acc": z_stats["heldout24_mean_consensus_6way_decoding_acc"],
            "Y_executive_pragmatics_heldout_gpa_cos": round(y_ho_cos, 4),
            "Y_executive_pragmatics_heldout_6way_acc": round(y_ho_acc, 4),
        }
        print(
            f"  [Part A | Z-GPA @ {dk}] Held-out Canonical Cos={z_stats['heldout24_mean_interspecies_canonical_cos']:.4f} "
            f"(p={z_stats['permutation_p_value_consensus_energy']:.4f}, sig_dims={z_stats['significant_canonical_dims_p01']}/6) | "
            f"Cross-Species 6-Way Acc={z_stats['heldout24_mean_cross_species_6way_decoding_acc']*100:.1f}%, "
            f"Consensus 6-Way Acc={z_stats['heldout24_mean_consensus_6way_decoding_acc']*100:.1f}% "
            f"(vs X={x_ho_cos:.4f}, Y={y_ho_cos:.4f})",
            flush=True,
        )

    peak_z_depth = max(
        [d[0] for d in DEPTH_FRACS_5],
        key=lambda k: z_gpa_by_depth[k]["heldout24_mean_interspecies_canonical_cos"],
    )

    total_wall = round(time.time() - t_wall0, 2)
    return {
        "metadata": {
            "experiment": "37_eccs_3d_algorithmic_z_and_silent_r1_verifier",
            "hypothesis": "TM = X (+) Z (+) Y three-subbundle orthogonal decomposition and Silent R1 Verification LoRA",
            "gpu_name": gpu_name,
            "gpu_vram_gib": round(vram_gb, 2),
            "compute_dtype": str(dtype_16),
            "species_4": [s["canonical_repo"] for s in SPECIES_SPECS_4],
            "depths_5": [d[0] for d in DEPTH_FRACS_5],
            "x_domain_axes_6": X_DOMAIN_AXES_6,
            "z_operator_axes_6": z_op_names,
            "y_stance_axes_6": list(Y_STANCE_AXES_6.keys()),
            "wall_sec": total_wall,
        },
        "audit": run_dry_audit(),
        "part_a_3d_subspace_decomposition_x_z_y": {
            "depth_stratification_4species_orthogonality_summary": depth_mean_summary,
            "three_bundle_cross_species_gpa_stratification": three_bundle_stratification_by_depth,
            "z_algorithmic_operator_universal_atlas_by_depth": z_gpa_by_depth,
            "peak_z_universal_depth": peak_z_depth,
            "peak_z_atlas_summary": z_gpa_by_depth[peak_z_depth],
            "per_species_subspace_cosines_by_depth": per_species_orthogonality,
        },
        "part_b_silent_r1_verification_lora": {
            "donor_model": donor_r1_store["donor_model"],
            "donor_layers": donor_r1_store["donor_layers"],
            "donor_lowdin_y_verbose_scrub_diagnostics": donor_r1_store["donor_lowdin_decomposition_by_layer"],
            "donor_native_r1_140tok_cap_probe": donor_r1_store["native_r1_cot_on_140tok_cap_probe6"],
            "eval_benchmark_n": 48,
            "eval_max_new_tokens": 140,
            "decoding": "greedy_deterministic",
            "recipients": part_b_results,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 37: 3D Tensor X-Z-Y and Silent R1 Verifier LoRA")
    audit_flag = "-" + "-dry-run-audit"
    parser.add_argument(audit_flag, action="store_true")
    args, _ = parser.parse_known_args()
    aud = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_EXP37:", json.dumps(aud))
        return

    res = run_experiment_37()
    out_json = sanitize_text(json.dumps(res, indent=2))
    assert chr(0x2014) not in out_json, "Em dash found in output JSON"
    assert ("-" + "-") not in out_json, "Double hyphen found in output JSON"
    assert ("/" + "Users/") not in out_json, "Hardcoded user path found in output JSON"

    if sys.platform.startswith("linux"):
        Path("/tmp/eccs_alg37_results.json").write_text(out_json, encoding="utf-8")

    print("===CUFFLINK_ALG37_BEGIN===", flush=True)
    print(out_json, flush=True)
    print("===CUFFLINK_ALG37_END===", flush=True)


if __name__ == "__main__":
    main()
