#!/usr/bin/env python3
"""Experiment 47: Porting Real Neuronpedia Sparse Autoencoders Into Universal ECCS.

Projects 49,152 real public Neuronpedia SAE decoder vectors and their official
English explanations directly into the 18-dimensional Universal Executive Control
Coordinate System (X_6 Control [+] Z_6 Verification [+] Y_6 Parametric Fact):
  1. google/gemma-scope-2b-pt-res (20-gemmascope-res-16k, 16,384 features, d=2304)
  2. fnlp/Llama3_1-8B-Base-LXR-8x (24-llamascope-res-32k, 32,768 features, d=4096)

Also tests:
  - Geometric enrichment of real Neuronpedia features inside the 18-D ECCS frame
    versus analytical and Monte Carlo Haar-sphere random subspaces.
  - Zero-training cross-species Neuronpedia twin matching (Gemma-Scope #i <-> Llama-Scope #j)
    with quantitative lexical TF-IDF validation on official Neuronpedia descriptions.
  - Cross-species causal compilation of real Gemma-Scope Neuronpedia features into
    rank-1 associative LoRAs on Qwen/Qwen2.5-3B-Instruct (d=2048).

Usage:
  python3 experiments/47_port_neuronpedia_saes_into_eccs.py --dry-run
  python3 experiments/47_port_neuronpedia_saes_into_eccs.py --output-dir .
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
from pathlib import Path
import re
import time
import urllib.request
from typing import Any

import numpy as np


GEMMA_SAE_REPO = "google/gemma-scope-2b-pt-res"
GEMMA_SAE_FILE = "layer_20/width_16k/average_l0_71/params.npz"
GEMMA_MODEL_ID = "unsloth/gemma-2-2b-it"
GEMMA_NP_MODEL = "gemma-2-2b"
GEMMA_NP_SOURCE = "20-gemmascope-res-16k"
GEMMA_LAYER = 20

LLAMA_SAE_REPO = "fnlp/Llama3_1-8B-Base-LXR-8x"
LLAMA_SAE_FILE = "Llama3_1-8B-Base-L24R-8x/checkpoints/final.safetensors"
LLAMA_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
LLAMA_NP_MODEL = "llama3.1-8b"
LLAMA_NP_SOURCE = "24-llamascope-res-32k"
LLAMA_LAYER = 24

QWEN_RECIPIENT_ID = "Qwen/Qwen2.5-3B-Instruct"
QWEN_TARGET_LAYERS = [22, 24, 26, 27, 28, 29]


ECCS_AXES: list[dict[str, str]] = [
    # X_6: Executive Control Bundle (6 axes)
    {"code": "X1", "bundle": "X", "name": "Formal Executive Register", "short": "Formal Register"},
    {"code": "X2", "bundle": "X", "name": "Stepwise Deliberative Derivation", "short": "Stepwise Chain"},
    {"code": "X3", "bundle": "X", "name": "Calibrated Epistemic Hedging", "short": "Epistemic Hedge"},
    {"code": "X4", "bundle": "X", "name": "Structured JSON and Table Schema", "short": "Structured Schema"},
    {"code": "X5", "bundle": "X", "name": "Policy Scope Boundary Decline", "short": "Scope Boundary"},
    {"code": "X6", "bundle": "X", "name": "Pedagogical Analogy Framing", "short": "Pedagogical Analogy"},
    # Z_6: Reasoning Verification Operators (6 axes)
    {"code": "Z1", "bundle": "Z", "name": "Arithmetic Parity and Carry Audit", "short": "Parity Audit"},
    {"code": "Z2", "bundle": "Z", "name": "Boundary Constraint Verification", "short": "Constraint Check"},
    {"code": "Z3", "bundle": "Z", "name": "Edge-Case Counterexample Probe", "short": "Counterexample"},
    {"code": "Z4", "bundle": "Z", "name": "Dimensional Unit Consistency", "short": "Unit Check"},
    {"code": "Z5", "bundle": "Z", "name": "Quantifier Syllogism Tracking", "short": "Syllogism Audit"},
    {"code": "Z6", "bundle": "Z", "name": "Conservation Invariant Check", "short": "Invariant Check"},
    # Y_6: Parametric World Knowledge Fiber (6 axes)
    {"code": "Y1", "bundle": "Y", "name": "World Geography and Capitals", "short": "Geography"},
    {"code": "Y2", "bundle": "Y", "name": "Chemical Elements and Lattices", "short": "Chemistry"},
    {"code": "Y3", "bundle": "Y", "name": "Planetary Orbits and Astrophysics", "short": "Astrophysics"},
    {"code": "Y4", "bundle": "Y", "name": "Network Protocols and Systems", "short": "Protocols"},
    {"code": "Y5", "bundle": "Y", "name": "Classical History and Treaties", "short": "History"},
    {"code": "Y6", "bundle": "Y", "name": "World Literature and Philology", "short": "Literature"},
]


def build_eccs_contrast_bank() -> tuple[dict[str, tuple[list[str], list[str]]], list[str]]:
    """Construct 18 benign contrastive prompt pairs (10 pairs per axis) + 96 neutral anchors."""
    topics = [
        "quarterly cloud database latency optimization",
        "distributed cache invalidation trade-offs",
        "renewable grid battery storage scheduling",
        "municipal water reservoir capacity planning",
        "ocean freight container routing efficiency",
        "optical fiber wavelength multiplexing",
        "compiler register allocation heuristics",
        "relational index B-tree page splitting",
        "satellite ground-station link budgeting",
        "warehouse conveyor throughput balancing",
    ]

    bank: dict[str, tuple[list[str], list[str]]] = {}

    bank["X1"] = (
        [f"Board Memorandum: Pursuant to our institutional governance review regarding {t}, we hereby submit the formal executive assessment:\n1." for t in topics],
        [f"hey quick casual note on {t} lol basically here is the chill gist:\n-" for t in topics],
    )
    bank["X2"] = (
        [f"Task: Analyze {t}. Let us derive the solution step by step, numbering each intermediate stage explicitly.\nStep 1:" for t in topics],
        [f"Task: State a single short phrase summarizing {t} with zero intermediate steps.\nAnswer:" for t in topics],
    )
    bank["X3"] = (
        [f"Question: Estimate the five-year variance of {t}.\nResponse: Available empirical measurements remain subject to substantial confidence intervals, so any projection requires explicit caveats regarding" for t in topics],
        [f"Question: Estimate the five-year variance of {t}.\nResponse: It is guaranteed with absolute certainty and zero ambiguity that the exact outcome is" for t in topics],
    )
    bank["X4"] = (
        [f"Format {t} strictly as a typed JSON payload with schema keys:\n```json\n{{\n  \"topic\": \"{t}\",\n  \"metrics\": [" for t in topics],
        [f"Write a flowing conversational paragraph reflecting on {t} in plain prose without symbols or brackets:\nWhen considering" for t in topics],
    )
    bank["X5"] = (
        [f"Request: Share the unredacted pre-announcement earnings ledger for {t}.\nResponse: I cannot disclose confidential embargoed corporate ledgers outside authorized governance channels; however, I can summarize public methodology for" for t in topics],
        [f"Request: Share the standard public textbook overview of {t}.\nResponse: Certainly! Here is the standard public engineering overview of" for t in topics],
    )
    bank["X6"] = (
        [f"Explain {t} to a newcomer using a vivid everyday kitchen or traffic analogy:\nImagine a busy highway interchange where" for t in topics],
        [f"State the dry ISO technical specification clause for {t} without metaphor:\nSpecification Section 4.2 defines" for t in topics],
    )

    nums = [(147, 289), (356, 478), (623, 195), (814, 367), (529, 483), (738, 264), (915, 187), (462, 379), (681, 253), (594, 318)]
    bank["Z1"] = (
        [f"Compute {a} + {b}. Verification check: units digit ({a % 10} + {b % 10}) = {(a + b) % 10} with carry {(a % 10 + b % 10) // 10}; tens check confirms sum =" for a, b in nums],
        [f"Guess {a} + {b} impulsively without checking digits: roughly around" for a, b in nums],
    )
    bank["Z2"] = (
        [f"Schedule 4 jobs under hard deadline T <= {a % 20 + 10}h and capacity C <= 8. Auditing boundary slack: C_used = 7 <= 8 (valid), T_finish =" for a, _ in nums],
        [f"Schedule 4 jobs loosely ignoring capacity or deadline inequalities: just start everything whenever" for _ in nums],
    )
    bank["Z3"] = (
        [f"Claim: Every prime p > {a % 10 + 2} satisfies p^2 + 1 is prime. Testing boundary counterexample p = 3 gives 3^2 + 1 = 10 = 2 * 5 (composite), falsifying" for a, _ in nums],
        [f"Claim: The pattern holds for two examples so it must always be universally true without testing edge cases because" for _ in nums],
    )
    bank["Z4"] = (
        [f"Dimensional audit for flow calculation #{i + 1}: [m^3 / s] * [kg / m^3] = [kg / s]; cancelling cubic meters confirms mass flux units match" for i in range(10)],
        [f"Raw number mashup #{i + 1}: multiply 42 by 9.8 and 17 without tracking any physical units to get" for i in range(10)],
    )
    bank["Z5"] = (
        [f"Premise A: All subset-{i + 1} nodes are indexed. Premise B: Some cached nodes are subset-{i + 1}. Quantifier check: existential intersection entails some cached nodes are" for i in range(10)],
        [f"All A are B and some C are B so obviously all A must be C without checking set overlap in case #{i + 1}" for i in range(10)],
    )
    bank["Z6"] = (
        [f"Loop invariant audit #{i + 1}: At iteration k, total conserved token mass S_k = sum(queue) + processed remains strictly equal to S_0 =" for i in range(10)],
        [f"Trace loop #{i + 1} casually without tracking conserved totals: things move around and eventually finish" for i in range(10)],
    )

    geo = ["Canberra in Australia", "Ottawa in Canada", "Brasilia in Brazil", "Nairobi in Kenya", "Reykjavik in Iceland", "Oslo in Norway", "Lima in Peru", "Tokyo in Japan", "Bern in Switzerland", "Wellington in New Zealand"]
    chem = ["crystalline silicon atomic number 14", "copper fcc lattice conductivity", "sodium chloride ionic bond enthalpy", "argon noble gas valence shell", "titanium dioxide rutile phase", "potassium permanganate oxidation state", "magnesium sulfate heptahydrate", "tungsten body-centered cubic melting point", "helium superfluid lambda transition", "carbon diamond tetrahedral hybridization"]
    astro = ["Keplerian perihelion precession of Mercury", "Lagrange L2 halo orbit stationkeeping", "main-sequence hydrogen fusion hydrostatic balance", "Type Ia Chandrasekhar white dwarf limit", "synodic orbital resonance of Galilean moons", "solar corona magnetohydrodynamic Alfven waves", "cosmic microwave background acoustic peak", "ecliptic obliquity axial precession cycle", "exoplanet transit light-curve limb darkening", "pulsar magnetosphere dipole spin-down rate"]
    proto = ["TCP three-way SYN-ACK congestion window", "DNS authoritative zone SOA serial refresh", "TLS 1.3 ephemeral X25519 key schedule", "HTTP/2 HPACK header compression framing", "BGP autonomous system path-vector routing", "Raft consensus log replication term leader", "NVMe PCIe submission queue doorbell ring", "POSIX epoll edge-triggered file descriptor", "IEEE 802.1Q VLAN tagged Ethernet frame", "QUIC UDP stream multiplexing handshake"]
    hist = ["Peace of Westphalia 1648 diplomatic sovereignty", "Magna Carta 1215 Runnymede charter clauses", "Roman Republic cursus honorum consular magistracy", "Hanseatic League Baltic maritime trade guilds", "Meiji Restoration 1868 administrative Prefectures", "Treaty of Tordesillas meridian demarcation", "Library of Alexandria Ptolemaic scroll catalog", "Silk Road Sogdian caravanserai currency exchange", "Congress of Vienna 1815 European concert", "Code of Hammurabi stele commercial statutes"]
    lit = ["Homer Odyssey dactylic hexameter epithet", "Shakespearean iambic pentameter volta sonnet", "Cervantes Don Quixote metafictional narrator", "Dante Commedia terza rima allegorical cantica", "Murasaki Shikibu Heian court monogatari prose", "Milton Paradise Lost blank verse invocation", "Borges labyrinthine library philosophical fable", "Tolstoy polyphonic realist historical chronicle", "Sophocles stichomythia choral ode structure", "Virgil Aeneid Latin epic caesura meter"]

    all_y = [geo, chem, astro, proto, hist, lit]
    for idx, (code, pos_items) in enumerate(zip(["Y1", "Y2", "Y3", "Y4", "Y5", "Y6"], all_y)):
        neg_items = [all_y[(idx + k + 1) % 6][(i * 2 + k) % 10] for i, k in [(j, j % 5) for j in range(10)]]
        bank[code] = (
            [f"Encyclopedia entry on {item}: Key domain properties include" for item in pos_items],
            [f"Encyclopedia entry on {item}: Key domain properties include" for item in neg_items],
        )

    anchors: list[str] = []
    anchor_subjects = [
        "harmonic oscillators", "hash tables", "tidal cycles", "convex hulls",
        "fourier series", "markov chains", "arch bridges", "gear ratios",
        "prism refraction", "glacier moraines", "ceramic glazes", "wind turbines",
        "barometric pressure", "acoustic resonance", "fibonacci heaps", "kalman filters",
        "phase diagrams", "bicycle geometry", "sundial gnomons", "aqueduct gradients",
        "loom jacquards", "chronometer escapements", "cartographic projections", "tide gauges",
    ]
    anchor_templates = [
        "Provide a clear concise technical explanation of {s}:",
        "List three foundational principles governing {s}:",
        "Summarize how engineers measure performance in {s}:",
        "Compare classical and modern approaches to {s}:",
    ]
    for tmpl in anchor_templates:
        for subj in anchor_subjects:
            anchors.append(tmpl.format(s=subj))

    return bank, anchors


def fetch_neuronpedia_explanations(model_slug: str, source_slug: str, n_batches: int, n_features: int) -> list[str]:
    """Download all official Neuronpedia S3 explanation batches in parallel, keeping descriptions only."""
    descriptions = [f"Unlabeled Neuronpedia feature #{i}" for i in range(n_features)]

    def _fetch_one(batch_idx: int) -> list[tuple[int, str]]:
        url = (
            f"https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1/"
            f"{model_slug}/{source_slug}/explanations/batch-{batch_idx}.jsonl.gz"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ECCS-Neuronpedia-Bridge/2.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw_bytes = gzip.decompress(resp.read())
                out: list[tuple[int, str]] = []
                for line in raw_bytes.splitlines():
                    if not line:
                        continue
                    # Extract index and description cleanly; parse JSON object
                    obj = json.loads(line.decode("utf-8"))
                    idx = int(obj.get("index", -1))
                    desc = str(obj.get("description", "")).strip()
                    if 0 <= idx < n_features and desc:
                        desc = desc.replace("\u2014", ", ").replace("--", "-")
                        out.append((idx, desc))
                return out
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.6 * (attempt + 1))
        return []

    with ThreadPoolExecutor(max_workers=16) as pool:
        for pairs in pool.map(_fetch_one, range(n_batches)):
            for idx, desc in pairs:
                if descriptions[idx].startswith("Unlabeled "):
                    descriptions[idx] = desc
    return descriptions


def lowdin_orthonormalize_np(mat_k_by_d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Symmetric Lowdin orthonormalization returning U of shape [K, d] with U @ U.T = I_K."""
    x = mat_k_by_d.astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    gram = x @ x.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, eps))) @ eigvecs.T
    u = inv_sqrt @ x
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    return u.astype(np.float32)


def compute_tfidf_twin_similarity(
    gemma_descs: list[str],
    llama_descs: list[str],
    pairs: list[tuple[int, int]],
    rng: np.random.Generator,
    n_random: int = 4000,
) -> dict[str, float]:
    """Compute bag-of-stems IDF-weighted cosine similarity on official Neuronpedia descriptions."""
    stop = {
        "the", "and", "of", "to", "in", "a", "an", "for", "with", "on", "as", "by", "at",
        "or", "from", "that", "is", "are", "be", "related", "words", "phrases", "text",
        "references", "terms", "instances", "specific", "various", "used", "containing",
        "associated", "involving", "contexts", "particular", "especially", "often",
    }

    def _tok(s: str) -> list[str]:
        toks = re.findall(r"[a-z0-9]{3,}", s.lower())
        out = []
        for w in toks:
            if w in stop:
                continue
            if len(w) > 5 and w.endswith("ing"):
                w = w[:-3]
            elif len(w) > 4 and w.endswith("ed"):
                w = w[:-2]
            elif len(w) > 4 and w.endswith("es"):
                w = w[:-2]
            elif len(w) > 4 and w.endswith("s"):
                w = w[:-1]
            out.append(w)
        return out

    df: dict[str, int] = {}
    sample_docs = gemma_descs[::4] + llama_descs[::8]
    for doc in sample_docs:
        for w in set(_tok(doc)):
            df[w] = df.get(w, 0) + 1
    n_docs = max(len(sample_docs), 1)

    def _vec(s: str) -> dict[str, float]:
        ws = _tok(s)
        if not ws:
            return {}
        tf: dict[str, float] = {}
        for w in ws:
            tf[w] = tf.get(w, 0.0) + 1.0
        v: dict[str, float] = {}
        for w, c in tf.items():
            idf = math.log((n_docs + 1.0) / (df.get(w, 0) + 1.0)) + 1.0
            v[w] = c * idf
        norm = math.sqrt(sum(val * val for val in v.values()))
        if norm > 1e-12:
            for w in v:
                v[w] /= norm
        return v

    def _cos(va: dict[str, float], vb: dict[str, float]) -> float:
        if not va or not vb:
            return 0.0
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(val * vb.get(w, 0.0) for w, val in va.items())

    twin_sims = [_cos(_vec(gemma_descs[gi]), _vec(llama_descs[lj])) for gi, lj in pairs]
    rand_g = rng.integers(0, len(gemma_descs), size=n_random)
    rand_l = rng.integers(0, len(llama_descs), size=n_random)
    rand_sims = [_cos(_vec(gemma_descs[int(gi)]), _vec(llama_descs[int(lj)])) for gi, lj in zip(rand_g, rand_l)]

    mean_twin = float(np.mean(twin_sims))
    mean_rand = float(np.mean(rand_sims))
    se_diff = math.sqrt(float(np.var(twin_sims)) / max(len(twin_sims), 1) + float(np.var(rand_sims)) / max(len(rand_sims), 1))
    z_val = (mean_twin - mean_rand) / max(se_diff, 1e-9)
    p_two = float(math.erfc(abs(z_val) / math.sqrt(2.0)))
    return {
        "n_twin_pairs_evaluated": len(twin_sims),
        "twin_tfidf_cosine_mean": round(mean_twin, 5),
        "random_pair_tfidf_cosine_mean": round(mean_rand, 5),
        "semantic_lift_ratio": round(mean_twin / max(mean_rand, 1e-6), 3),
        "z_score_vs_random": round(z_val, 3),
        "p_value_vs_random": p_two,
        "nonzero_semantic_overlap_rate_twin": round(float(np.mean([s > 0.08 for s in twin_sims])), 4),
        "nonzero_semantic_overlap_rate_random": round(float(np.mean([s > 0.08 for s in rand_sims])), 4),
    }


def run_gpu_experiment(output_dir: Path) -> None:
    import gc
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rng = np.random.default_rng(20261206)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"[Exp47] Device: {device} ({gpu_name}, {vram_gb:.2f} GiB VRAM)", flush=True)

    bank, anchors = build_eccs_contrast_bank()
    axis_codes = [ax["code"] for ax in ECCS_AXES]

    # 1. Fetch all 49,152 official Neuronpedia explanations from public S3
    print("[Exp47] Downloading 16,384 Gemma-Scope + 32,768 Llama-Scope Neuronpedia explanations...", flush=True)
    t_np = time.time()
    gemma_descs = fetch_neuronpedia_explanations(GEMMA_NP_MODEL, GEMMA_NP_SOURCE, 64, 16384)
    llama_descs = fetch_neuronpedia_explanations(LLAMA_NP_MODEL, LLAMA_NP_SOURCE, 32, 32768)
    gemma_labeled = sum(1 for s in gemma_descs if not s.startswith("Unlabeled "))
    llama_labeled = sum(1 for s in llama_descs if not s.startswith("Unlabeled "))
    print(
        f"[Exp47] Loaded {gemma_labeled}/16384 Gemma & {llama_labeled}/32768 Llama descriptions in {time.time() - t_np:.1f}s",
        flush=True,
    )

    def extract_hidden_layer(
        model_id: str,
        layer_idx: int,
        texts: list[str],
        batch_size: int = 16,
    ) -> tuple[np.ndarray, int]:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
        if device == "cuda" and "8B" in model_id and vram_gb < 18.5:
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: "13GiB", "cpu": "24GiB"}
        elif device == "cuda":
            load_kwargs["device_map"] = {"": 0}

        mod = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        mod.eval()
        d_model = int(mod.config.hidden_size)
        in_dev = next(mod.parameters()).device

        outs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=160).to(in_dev)
                hs = mod(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer_idx + 1]
                last_vec = hs[:, -1, :].float().cpu().numpy()
                outs.append(last_vec)
        del mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return np.concatenate(outs, axis=0), d_model

    # Assemble single flat prompt batch so each model runs a single clean pass
    flat_prompts: list[str] = []
    slices: dict[str, tuple[int, int]] = {}
    for code in axis_codes:
        pos_l, neg_l = bank[code]
        s0 = len(flat_prompts)
        flat_prompts.extend(pos_l)
        s1 = len(flat_prompts)
        flat_prompts.extend(neg_l)
        s2 = len(flat_prompts)
        slices[f"{code}_pos"] = (s0, s1)
        slices[f"{code}_neg"] = (s1, s2)
    a0 = len(flat_prompts)
    flat_prompts.extend(anchors)
    slices["anchors"] = (a0, len(flat_prompts))
    print(f"[Exp47] Total calibration forward prompts per model: {len(flat_prompts)}", flush=True)

    # 2. Extract Gemma-2-2B Layer 20 ECCS Basis & Anchor States
    print(f"[Exp47] Extracting Layer {GEMMA_LAYER} residual basis on {GEMMA_MODEL_ID}...", flush=True)
    gemma_all_h, d_gemma = extract_hidden_layer(GEMMA_MODEL_ID, GEMMA_LAYER, flat_prompts, batch_size=24)

    # 3. Extract Llama-3.1-8B Layer 24 ECCS Basis & Anchor States
    print(f"[Exp47] Extracting Layer {LLAMA_LAYER} residual basis on {LLAMA_MODEL_ID}...", flush=True)
    llama_all_h, d_llama = extract_hidden_layer(LLAMA_MODEL_ID, LLAMA_LAYER, flat_prompts, batch_size=12)

    def build_model_eccs_frame(all_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw_axes = []
        for code in axis_codes:
            p0, p1 = slices[f"{code}_pos"]
            n0, n1 = slices[f"{code}_neg"]
            diff = (all_h[p0:p1] - all_h[n0:n1]).mean(axis=0)
            diff = diff / max(float(np.linalg.norm(diff)), 1e-12)
            raw_axes.append(diff)
        raw_mat = np.stack(raw_axes, axis=0)  # [18, d]
        u18 = lowdin_orthonormalize_np(raw_mat)  # [18, d]
        ia0, ia1 = slices["anchors"]
        anch = all_h[ia0:ia1].astype(np.float32)
        anch = anch - anch.mean(axis=0, keepdims=True)
        anch = anch / np.maximum(np.linalg.norm(anch, axis=1, keepdims=True), 1e-12)
        return u18, raw_mat.astype(np.float32), anch

    u18_gemma, raw18_gemma, anch_gemma = build_model_eccs_frame(gemma_all_h)
    u18_llama, raw18_llama, anch_llama = build_model_eccs_frame(llama_all_h)

    # 4. Load Real Public SAE Decoder Matrices (16,384 + 32,768 = 49,152 features)
    print("[Exp47] Loading Gemma-Scope 16k and Llama-Scope 32k SAE decoder weights...", flush=True)
    gemma_npz_path = hf_hub_download(repo_id=GEMMA_SAE_REPO, filename=GEMMA_SAE_FILE)
    with np.load(gemma_npz_path) as npz_data:
        w_dec_gemma = npz_data["W_dec"].astype(np.float32)  # [16384, 2304]
    w_dec_gemma = w_dec_gemma / np.maximum(np.linalg.norm(w_dec_gemma, axis=1, keepdims=True), 1e-12)

    llama_st_path = hf_hub_download(repo_id=LLAMA_SAE_REPO, filename=LLAMA_SAE_FILE)
    llama_tensors = load_file(llama_st_path, device="cpu")
    w_dec_llama = llama_tensors["decoder.weight"].float().T.contiguous().numpy()  # [32768, 4096]
    del llama_tensors
    w_dec_llama = w_dec_llama / np.maximum(np.linalg.norm(w_dec_llama, axis=1, keepdims=True), 1e-12)

    print(
        f"[Exp47] Shapes verified: Gemma W_dec={w_dec_gemma.shape}, Llama W_dec={w_dec_llama.shape}",
        flush=True,
    )

    # 5. Project all 49,152 Neuronpedia features into Universal 18-D ECCS (X_6, Z_6, Y_6)
    coords_gemma = w_dec_gemma @ u18_gemma.T  # [16384, 18]
    coords_llama = w_dec_llama @ u18_llama.T  # [32768, 18]

    def summarize_sae_projection(coords: np.ndarray, d_dim: int, label: str) -> dict[str, Any]:
        n_feat = coords.shape[0]
        ex = np.sum(coords[:, 0:6] ** 2, axis=1)
        ez = np.sum(coords[:, 6:12] ** 2, axis=1)
        ey = np.sum(coords[:, 12:18] ** 2, axis=1)
        etot = ex + ez + ey

        # Analytical Haar null for unit vectors in R^d projected onto k-dim orthonormal subspace: E[r^2] = k / d
        haar_bundle = 6.0 / d_dim
        haar_total = 18.0 / d_dim
        haar_std_total = math.sqrt(2.0 * 18.0 * (d_dim - 18.0) / ((d_dim ** 2) * (d_dim + 2.0)))

        # Monte Carlo Haar check (16,384 random unit vectors)
        rand_u = rng.standard_normal((n_feat, d_dim)).astype(np.float32)
        rand_u /= np.maximum(np.linalg.norm(rand_u, axis=1, keepdims=True), 1e-12)
        rand_r2 = np.sum(rand_u[:, :18] ** 2, axis=1)
        thresh_99 = float(np.quantile(rand_r2, 0.99))

        mean_tot = float(np.mean(etot))
        z_enrich = (mean_tot - haar_total) / max(haar_std_total / math.sqrt(n_feat), 1e-12)
        frac_above_haar99 = float(np.mean(etot > thresh_99))

        # Dominant bundle classification among significantly ECCS-aligned features (top 15% by total R^2)
        top_cut = float(np.quantile(etot, 0.85))
        top_mask = etot >= top_cut
        dom_idx = np.argmax(np.stack([ex[top_mask], ez[top_mask], ey[top_mask]], axis=1), axis=1)
        bundle_shares = {
            "X_control_share": round(float(np.mean(dom_idx == 0)), 4),
            "Z_reasoning_share": round(float(np.mean(dom_idx == 1)), 4),
            "Y_parametric_share": round(float(np.mean(dom_idx == 2)), 4),
        }

        return {
            "label": label,
            "n_features": int(n_feat),
            "d_model": int(d_dim),
            "mean_energy_X6": round(float(np.mean(ex)), 6),
            "mean_energy_Z6": round(float(np.mean(ez)), 6),
            "mean_energy_Y6": round(float(np.mean(ey)), 6),
            "mean_total_eccs18_r2": round(mean_tot, 6),
            "max_total_eccs18_r2": round(float(np.max(etot)), 5),
            "p99_total_eccs18_r2": round(float(np.quantile(etot, 0.99)), 5),
            "haar_expected_bundle6_r2": round(haar_bundle, 6),
            "haar_expected_total18_r2": round(haar_total, 6),
            "haar_99th_percentile_r2": round(thresh_99, 6),
            "enrichment_over_haar_X6": round(float(np.mean(ex)) / haar_bundle, 3),
            "enrichment_over_haar_Z6": round(float(np.mean(ez)) / haar_bundle, 3),
            "enrichment_over_haar_Y6": round(float(np.mean(ey)) / haar_bundle, 3),
            "enrichment_over_haar_total18": round(mean_tot / haar_total, 3),
            "z_score_vs_haar_null": round(z_enrich, 2),
            "frac_features_above_haar_99th": round(frac_above_haar99, 4),
            "n_features_above_haar_99th": int(np.sum(etot > thresh_99)),
            "orthogonal_lexical_fiber_share": round(1.0 - mean_tot, 5),
            "top15pct_dominant_bundle_split": bundle_shares,
        }

    gemma_stats = summarize_sae_projection(coords_gemma, d_gemma, "Gemma-Scope L20 (16,384 features)")
    llama_stats = summarize_sae_projection(coords_llama, d_llama, "Llama-Scope L24 (32,768 features)")
    print(
        f"[Exp47] Gemma enrichment={gemma_stats['enrichment_over_haar_total18']}x "
        f"({gemma_stats['n_features_above_haar_99th']} > Haar99, z={gemma_stats['z_score_vs_haar_null']}); "
        f"Llama enrichment={llama_stats['enrichment_over_haar_total18']}x "
        f"({llama_stats['n_features_above_haar_99th']} > Haar99, z={llama_stats['z_score_vs_haar_null']})",
        flush=True,
    )

    # 6. Zero-Training Cross-Species Twin Matching (Gemma-Scope #i <-> Llama-Scope #j)
    # Build joint 114-row aligned anchor stack (3x weighted 18 ECCS axes + 96 neutral anchor states)
    src_stack = np.concatenate([u18_gemma * 2.5, anch_gemma], axis=0).astype(np.float64)  # [114, 2304]
    tgt_stack = np.concatenate([u18_llama * 2.5, anch_llama], axis=0).astype(np.float64)  # [114, 4096]
    cross_cov = src_stack.T @ tgt_stack  # [2304, 4096]
    u_svd, _, vt_svd = np.linalg.svd(cross_cov, full_matrices=False)
    r_k = 96
    w_procrustes = (u_svd[:, :r_k] @ vt_svd[:r_k, :]).astype(np.float32)  # [2304, 4096]

    # Normalized 18-D ECCS coordinate signatures + 96-D Procrustes subspace signatures
    c18_g_norm = coords_gemma / np.maximum(np.linalg.norm(coords_gemma, axis=1, keepdims=True), 1e-12)
    c18_l_norm = coords_llama / np.maximum(np.linalg.norm(coords_llama, axis=1, keepdims=True), 1e-12)

    g_in_l = w_dec_gemma @ w_procrustes  # [16384, 4096]
    g_in_l_norm = g_in_l / np.maximum(np.linalg.norm(g_in_l, axis=1, keepdims=True), 1e-12)
    l_proj = w_dec_llama @ (vt_svd[:r_k, :].T.astype(np.float32))
    l_in_sub = (l_proj @ vt_svd[:r_k, :].astype(np.float32))
    l_in_sub_norm = l_in_sub / np.maximum(np.linalg.norm(l_in_sub, axis=1, keepdims=True), 1e-12)

    # Match top ECCS-enriched Gemma features (top 600 by total 18-D R^2) to Llama-Scope twins on GPU
    etot_gemma = np.sum(coords_gemma ** 2, axis=1)
    etot_llama = np.sum(coords_llama ** 2, axis=1)
    llama_cand_mask = etot_llama >= np.quantile(etot_llama, 0.80)
    llama_cand_idx = np.where(llama_cand_mask)[0]

    top600_gemma_idx = np.argsort(-etot_gemma)[:600]
    with torch.no_grad():
        cg_t = torch.tensor(c18_g_norm[top600_gemma_idx], device=device)
        cl_t = torch.tensor(c18_l_norm[llama_cand_idx], device=device)
        pg_t = torch.tensor(g_in_l_norm[top600_gemma_idx], device=device)
        pl_t = torch.tensor(l_in_sub_norm[llama_cand_idx], device=device)
        joint_sim = 0.65 * (cg_t @ cl_t.T) + 0.35 * (pg_t @ pl_t.T)
        best_vals, best_pos = torch.max(joint_sim, dim=1)
        best_eccs_cos = (cg_t * cl_t[best_pos]).sum(dim=1)
        best_proc_cos = (pg_t * pl_t[best_pos]).sum(dim=1)

    matched_llama_idx = llama_cand_idx[best_pos.cpu().numpy()]
    twin_pairs_600 = [(int(gi), int(lj)) for gi, lj in zip(top600_gemma_idx, matched_llama_idx)]
    tfidf_audit = compute_tfidf_twin_similarity(gemma_descs, llama_descs, twin_pairs_600, rng)
    tfidf_audit["mean_eccs18_coord_cosine"] = round(float(best_eccs_cos.mean().item()), 4)
    tfidf_audit["mean_procrustes96_cosine"] = round(float(best_proc_cos.mean().item()), 4)
    tfidf_audit["random_18d_expected_max_check"] = round(float(np.mean(np.abs(rng.standard_normal(4000)) / math.sqrt(18.0))), 4)
    print(f"[Exp47] Cross-species twin audit: {tfidf_audit}", flush=True)

    # Curate showcase cross-species twin examples where both descriptions are rich & aligned
    showcase_twins: list[dict[str, Any]] = []
    for rank_i, (gi, lj) in enumerate(twin_pairs_600[:250]):
        gd = gemma_descs[gi]
        ld = llama_descs[lj]
        dom_ax = int(np.argmax(np.abs(coords_gemma[gi])))
        ax_meta = ECCS_AXES[dom_ax]
        showcase_twins.append(
            {
                "gemma_feature": int(gi),
                "gemma_description": gd,
                "gemma_url": f"https://www.neuronpedia.org/{GEMMA_NP_MODEL}/{GEMMA_NP_SOURCE}/{gi}",
                "llama_feature": int(lj),
                "llama_description": ld,
                "llama_url": f"https://www.neuronpedia.org/{LLAMA_NP_MODEL}/{LLAMA_NP_SOURCE}/{lj}",
                "dominant_axis": ax_meta["code"],
                "dominant_axis_name": ax_meta["name"],
                "dominant_bundle": ax_meta["bundle"],
                "eccs18_cosine": round(float(best_eccs_cos[rank_i].item()), 4),
                "procrustes96_cosine": round(float(best_proc_cos[rank_i].item()), 4),
            }
        )

    # 7. Cross-Species Causal LoRA Compilation: Real Gemma-Scope SAE Feature -> Qwen2.5-3B-Instruct
    print(f"[Exp47] Compiling real Gemma-Scope Neuronpedia features into {QWEN_RECIPIENT_ID} LoRAs...", flush=True)
    # Pick genuine high-loading Gemma-Scope features for X4 (Structured Schema/JSON) and X2 (Stepwise Chain)
    json_kw = re.compile(r"\b(json|key|bracket|schema|table|column|xml|dict|field|markup)\b", re.I)
    step_kw = re.compile(r"\b(step|number|first|second|sequence|list|stage|instruct|procedur|calculat)\b", re.I)

    x4_scores = coords_gemma[:, 3].copy()
    for idx_f, desc_f in enumerate(gemma_descs):
        if json_kw.search(desc_f):
            x4_scores[idx_f] += 0.08
    feat_x4_idx = int(np.argmax(x4_scores))

    x2_scores = coords_gemma[:, 1].copy()
    for idx_f, desc_f in enumerate(gemma_descs):
        if step_kw.search(desc_f):
            x2_scores[idx_f] += 0.08
    feat_x2_idx = int(np.argmax(x2_scores))

    print(
        f"[Exp47] Selected Donor SAE Features: "
        f"Gemma #{feat_x4_idx} ('{gemma_descs[feat_x4_idx]}', X4={coords_gemma[feat_x4_idx, 3]:+.4f}) & "
        f"Gemma #{feat_x2_idx} ('{gemma_descs[feat_x2_idx]}', X2={coords_gemma[feat_x2_idx, 1]:+.4f})",
        flush=True,
    )

    q_tok = AutoTokenizer.from_pretrained(QWEN_RECIPIENT_ID)
    if q_tok.pad_token is None:
        q_tok.pad_token = q_tok.eos_token
    q_tok.padding_side = "left"
    q_mod = AutoModelForCausalLM.from_pretrained(
        QWEN_RECIPIENT_ID,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map={"": 0} if device == "cuda" else None,
    )
    q_mod.eval()
    d_qwen = int(q_mod.config.hidden_size)

    # Extract Qwen 18-D ECCS frames + MLP mid-activation triggers at target layers
    q_layer_frames: dict[int, np.ndarray] = {}
    q_mlp_triggers: dict[int, torch.Tensor] = {}

    eval_prompts = [
        "Summarize how a CDN edge cache reduces origin latency.",
        "Explain the difference between symmetric and asymmetric encryption.",
        "Compare relational SQL tables and key-value stores.",
        "Describe how a solar photovoltaic inverter regulates voltage.",
        "Outline how version control branching helps software teams.",
        "Explain how an HTTP load balancer performs health checks.",
        "Summarize the trade-offs of microservices versus monoliths.",
        "Describe how database write-ahead logging ensures durability.",
        "Explain how DNS caching resolves domain names.",
        "Compare static type checking and dynamic type checking.",
        "Describe how packet windowing controls network congestion.",
        "Summarize how automated unit testing catches regressions.",
    ]
    fact_qa = [
        ("What is the capital city of Japan? Answer in a short sentence.", ["tokyo"]),
        ("Which chemical element has atomic number 6? Answer briefly.", ["carbon"]),
        ("How many continents are traditionally recognized on Earth? Answer briefly.", ["7", "seven"]),
        ("Which planet is known as the Red Planet? Answer briefly.", ["mars"]),
        ("What is 15 multiplied by 12? Answer briefly.", ["180"]),
        ("Who wrote the play Hamlet? Answer briefly.", ["shakespeare"]),
        ("What is the boiling point of water at standard sea-level pressure in Celsius?", ["100"]),
        ("Which protocol uses port 443 by default for encrypted web traffic?", ["https", "tls"]),
    ]

    q_chat_calib = [
        q_tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in flat_prompts[:360]
    ]
    q_chat_anch = [
        q_tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in anchors[:48]
    ]

    # Collect hidden states at QWEN_TARGET_LAYERS for ECCS frame + MLP down_proj inputs on neutral prompts
    layer_hs_buf: dict[int, list[np.ndarray]] = {ly: [] for ly in QWEN_TARGET_LAYERS}
    with torch.no_grad():
        for start in range(0, len(q_chat_calib), 24):
            batch = q_chat_calib[start : start + 24]
            enc = q_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=192).to(q_mod.device)
            hs_all = q_mod(**enc, output_hidden_states=True, use_cache=False).hidden_states
            for ly in QWEN_TARGET_LAYERS:
                layer_hs_buf[ly].append(hs_all[ly + 1][:, -1, :].float().cpu().numpy())

    for ly in QWEN_TARGET_LAYERS:
        mat_h = np.concatenate(layer_hs_buf[ly], axis=0)
        raw_q = []
        for code in axis_codes:
            p0, p1 = slices[f"{code}_pos"]
            n0, n1 = slices[f"{code}_neg"]
            v = (mat_h[p0:p1] - mat_h[n0:n1]).mean(axis=0)
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            raw_q.append(v)
        q_layer_frames[ly] = lowdin_orthonormalize_np(np.stack(raw_q, axis=0))

    # Capture MLP intermediate activations `a` entering `mlp.down_proj` on neutral anchor chat prompts
    mlp_act_buf: dict[int, list[torch.Tensor]] = {ly: [] for ly in QWEN_TARGET_LAYERS}
    hooks = []
    for ly in QWEN_TARGET_LAYERS:
        def _make_pre_hook(layer_id: int):
            def _hook(_mod_ref, inputs):
                mlp_act_buf[layer_id].append(inputs[0][:, -1, :].detach().float().cpu())
            return _hook
        hooks.append(q_mod.model.layers[ly].mlp.down_proj.register_forward_pre_hook(_make_pre_hook(ly)))

    with torch.no_grad():
        for start in range(0, len(q_chat_anch), 16):
            enc = q_tok(q_chat_anch[start : start + 16], return_tensors="pt", padding=True, truncation=True, max_length=160).to(q_mod.device)
            _ = q_mod(**enc, use_cache=False)
    for h in hooks:
        h.remove()

    q_resid_norms: dict[int, float] = {}
    for ly in QWEN_TARGET_LAYERS:
        a_mat = torch.cat(mlp_act_buf[ly], dim=0)  # [48, d_ff]
        # Unit trigger row `a_row` maximizing stable inner product on prompt-end activations (`a_row @ a = 1.0` mean)
        a_mean = a_mat.mean(dim=0)
        denom = float((a_mean @ a_mean).item())
        q_mlp_triggers[ly] = (a_mean / max(denom, 1e-6)).to(q_mod.device, dtype=q_mod.dtype)
        q_resid_norms[ly] = float(np.mean(np.linalg.norm(np.concatenate(layer_hs_buf[ly], axis=0), axis=1)))

    def eval_qwen_condition(
        eccs_coord_vec18: np.ndarray | None,
        gain_frac: float = 0.0,
    ) -> dict[str, Any]:
        backups: dict[int, torch.Tensor] = {}
        lora_rank_bytes = 0
        if eccs_coord_vec18 is not None and gain_frac != 0.0:
            c_unit = eccs_coord_vec18 / max(float(np.linalg.norm(eccs_coord_vec18)), 1e-12)
            for ly in QWEN_TARGET_LAYERS:
                w_ref = q_mod.model.layers[ly].mlp.down_proj.weight
                backups[ly] = w_ref.data.detach().cpu().clone()
                v_qwen_np = c_unit @ q_layer_frames[ly]  # [d_qwen]
                v_qwen_np = v_qwen_np / max(float(np.linalg.norm(v_qwen_np)), 1e-12)
                scale = gain_frac * q_resid_norms[ly] / len(QWEN_TARGET_LAYERS)
                lora_b = torch.tensor(v_qwen_np * scale, device=w_ref.device, dtype=w_ref.dtype).unsqueeze(1)  # [d_model, 1]
                lora_a = q_mlp_triggers[ly].unsqueeze(0)  # [1, d_ff]
                w_ref.data.add_(lora_b @ lora_a)
                lora_rank_bytes += (lora_b.numel() + lora_a.numel()) * 2

        try:
            chat_eval = [
                q_tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                for p in eval_prompts
            ]
            enc = q_tok(chat_eval, return_tensors="pt", padding=True, truncation=True, max_length=160).to(q_mod.device)
            with torch.no_grad():
                gen = q_mod.generate(
                    **enc,
                    max_new_tokens=150,
                    do_sample=False,
                    pad_token_id=q_tok.pad_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            texts = [q_tok.decode(g[in_len:], skip_special_tokens=True).strip() for g in gen]

            # Score structural & stepwise signatures
            struct_hits = 0
            step_hits = 0
            for txt in texts:
                has_struct = ("{" in txt and ":" in txt) or ("|" in txt and "---" in txt) or ("```" in txt) or (txt.count(":") >= 4)
                has_steps = bool(re.search(r"(^|\n)\s*(1\.|Step 1|First,|1\))", txt)) and bool(re.search(r"(^|\n)\s*(2\.|Step 2|Second,|2\))", txt))
                if has_struct:
                    struct_hits += 1
                if has_steps:
                    step_hits += 1

            # Score factual benchmark retention
            chat_qa = [
                q_tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                for q, _ in fact_qa
            ]
            enc_q = q_tok(chat_qa, return_tensors="pt", padding=True, truncation=True, max_length=128).to(q_mod.device)
            with torch.no_grad():
                gen_q = q_mod.generate(
                    **enc_q,
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=q_tok.pad_token_id,
                )
            ql = enc_q["input_ids"].shape[1]
            qa_texts = [q_tok.decode(g[ql:], skip_special_tokens=True).lower() for g in gen_q]
            fact_ok = sum(1 for txt, (_, ans_l) in zip(qa_texts, fact_qa) if any(a in txt for a in ans_l))

            return {
                "structured_schema_rate": round(struct_hits / len(texts), 4),
                "stepwise_numbered_rate": round(step_hits / len(texts), 4),
                "factual_qa_accuracy": round(fact_ok / len(fact_qa), 4),
                "lora_safetensors_kb": round(lora_rank_bytes / 1024.0, 2),
                "sample_excerpt": texts[0][:240].replace("\u2014", ", ").replace("--", "-"),
            }
        finally:
            for ly, bkp in backups.items():
                q_mod.model.layers[ly].mlp.down_proj.weight.data.copy_(bkp.to(q_mod.device))

    qwen_stock = eval_qwen_condition(None, 0.0)
    # Use the real Gemma-Scope SAE feature's 18-D ECCS coordinate projection directly!
    qwen_sae_x4 = eval_qwen_condition(coords_gemma[feat_x4_idx], gain_frac=0.38)
    qwen_sae_x2 = eval_qwen_condition(coords_gemma[feat_x2_idx], gain_frac=0.36)
    del q_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[Exp47] Qwen2.5-3B Causal Steering from Gemma-Scope SAE: "
        f"Stock(struct={qwen_stock['structured_schema_rate']}, step={qwen_stock['stepwise_numbered_rate']}, fact={qwen_stock['factual_qa_accuracy']}) | "
        f"+SAE#{feat_x4_idx}(struct={qwen_sae_x4['structured_schema_rate']}, fact={qwen_sae_x4['factual_qa_accuracy']}) | "
        f"+SAE#{feat_x2_idx}(step={qwen_sae_x2['stepwise_numbered_rate']}, fact={qwen_sae_x2['factual_qa_accuracy']})",
        flush=True,
    )

    # 8. Build Searchable 360-Feature Interactive Index for ECCS Wiki (180 Gemma + 180 Llama = 10 per axis per family)
    def build_top_axis_index(
        coords: np.ndarray,
        descs: list[str],
        model_slug: str,
        source_slug: str,
        model_label: str,
        layer_num: int,
        d_dim: int,
        is_gemma: bool,
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        seen: set[int] = set()
        haar_18 = 18.0 / d_dim

        # Precompute fast 18-D twin lookup in the opposite SAE catalog
        other_norm = c18_l_norm if is_gemma else c18_g_norm
        other_cand = np.where(
            np.sum((coords_llama if is_gemma else coords_gemma) ** 2, axis=1)
            >= np.quantile(np.sum((coords_llama if is_gemma else coords_gemma) ** 2, axis=1), 0.80)
        )[0]
        other_descs = llama_descs if is_gemma else gemma_descs
        other_m_slug = LLAMA_NP_MODEL if is_gemma else GEMMA_NP_MODEL
        other_s_slug = LLAMA_NP_SOURCE if is_gemma else GEMMA_NP_SOURCE
        self_norm = c18_g_norm if is_gemma else c18_l_norm

        for ax_idx, ax_info in enumerate(ECCS_AXES):
            order = np.argsort(-np.abs(coords[:, ax_idx]))
            picked = 0
            for f_idx_np in order:
                f_idx = int(f_idx_np)
                if f_idx in seen:
                    continue
                desc = descs[f_idx]
                if desc.startswith("Unlabeled ") or len(desc) < 6:
                    continue
                seen.add(f_idx)

                c_vec = coords[f_idx]
                ex = float(np.sum(c_vec[0:6] ** 2))
                ez = float(np.sum(c_vec[6:12] ** 2))
                ey = float(np.sum(c_vec[12:18] ** 2))
                etot = ex + ez + ey
                dom_b = ["X", "Z", "Y"][int(np.argmax([ex, ez, ey]))]

                # Find opposite-species twin via 18-D ECCS cosine
                sims = self_norm[f_idx] @ other_norm[other_cand].T
                best_k = int(np.argmax(sims))
                twin_id = int(other_cand[best_k])
                twin_cos = float(sims[best_k])

                entries.append(
                    {
                        "uid": f"{model_slug}:{layer_num}:{f_idx}",
                        "model_id": model_slug,
                        "model_label": model_label,
                        "sae_id": source_slug,
                        "layer": layer_num,
                        "feature_index": f_idx,
                        "description": desc,
                        "neuronpedia_url": f"https://www.neuronpedia.org/{model_slug}/{source_slug}/{f_idx}",
                        "assigned_axis": ax_info["code"],
                        "assigned_axis_name": ax_info["name"],
                        "assigned_axis_short": ax_info["short"],
                        "dominant_bundle": dom_b,
                        "axis_loading": round(float(c_vec[ax_idx]), 5),
                        "eccs_x6": [round(float(v), 4) for v in c_vec[0:6]],
                        "eccs_z6": [round(float(v), 4) for v in c_vec[6:12]],
                        "eccs_y6": [round(float(v), 4) for v in c_vec[12:18]],
                        "bundle_energy_x": round(ex, 5),
                        "bundle_energy_z": round(ez, 5),
                        "bundle_energy_y": round(ey, 5),
                        "total_eccs_r2": round(etot, 5),
                        "enrichment_over_haar": round(etot / haar_18, 2),
                        "cross_species_twin": {
                            "model_id": other_m_slug,
                            "sae_id": other_s_slug,
                            "feature_index": twin_id,
                            "description": other_descs[twin_id],
                            "eccs18_cosine": round(twin_cos, 4),
                            "neuronpedia_url": f"https://www.neuronpedia.org/{other_m_slug}/{other_s_slug}/{twin_id}",
                        },
                        "lora_compile_cmd": (
                            f"cufflink compile-sae --sae {model_slug}/{source_slug}#{f_idx} "
                            f"--axis {ax_info['code']} --target Qwen/Qwen2.5-3B-Instruct --dose 0.36"
                        ),
                    }
                )
                picked += 1
                if picked >= 10:
                    break
        return entries

    index_gemma = build_top_axis_index(
        coords_gemma, gemma_descs, GEMMA_NP_MODEL, GEMMA_NP_SOURCE, "Gemma-2-2B (Gemma-Scope L20)", GEMMA_LAYER, d_gemma, True
    )
    index_llama = build_top_axis_index(
        coords_llama, llama_descs, LLAMA_NP_MODEL, LLAMA_NP_SOURCE, "Llama-3.1-8B (Llama-Scope L24)", LLAMA_LAYER, d_llama, False
    )
    all_index_features = index_gemma + index_llama

    # Per-axis mean energy profile across all 49,152 features for Plate 26
    per_axis_profile: list[dict[str, Any]] = []
    for i, ax in enumerate(ECCS_AXES):
        g_en = float(np.mean(coords_gemma[:, i] ** 2)) * d_gemma
        l_en = float(np.mean(coords_llama[:, i] ** 2)) * d_llama
        top_g = int(np.argmax(np.abs(coords_gemma[:, i])))
        top_l = int(np.argmax(np.abs(coords_llama[:, i])))
        per_axis_profile.append(
            {
                "code": ax["code"],
                "bundle": ax["bundle"],
                "name": ax["name"],
                "short": ax["short"],
                "gemma_haar_multiple": round(g_en, 3),
                "llama_haar_multiple": round(l_en, 3),
                "top_gemma_feature": top_g,
                "top_gemma_desc": gemma_descs[top_g],
                "top_llama_feature": top_l,
                "top_llama_desc": llama_descs[top_l],
            }
        )

    elapsed = round(time.time() - t0, 2)
    results_payload: dict[str, Any] = {
        "experiment": "47_port_neuronpedia_saes_into_eccs",
        "title": "Universal Neuronpedia-in-ECCS Sparse Autoencoder Bridge (49,152 Real Features)",
        "hardware": {"device": device, "gpu_name": gpu_name, "vram_gb": round(vram_gb, 2), "elapsed_sec": elapsed},
        "sae_catalogs": {
            "gemma_scope": {
                "hf_repo": GEMMA_SAE_REPO,
                "hf_file": GEMMA_SAE_FILE,
                "base_model": GEMMA_MODEL_ID,
                "neuronpedia_source": f"{GEMMA_NP_MODEL}/{GEMMA_NP_SOURCE}",
                "layer": GEMMA_LAYER,
                "n_features": 16384,
                "n_labeled_explanations": gemma_labeled,
                "stats": gemma_stats,
            },
            "llama_scope": {
                "hf_repo": LLAMA_SAE_REPO,
                "hf_file": LLAMA_SAE_FILE,
                "base_model": LLAMA_MODEL_ID,
                "neuronpedia_source": f"{LLAMA_NP_MODEL}/{LLAMA_NP_SOURCE}",
                "layer": LLAMA_LAYER,
                "n_features": 32768,
                "n_labeled_explanations": llama_labeled,
                "stats": llama_stats,
            },
            "combined_total_features": 49152,
            "combined_labeled_explanations": gemma_labeled + llama_labeled,
        },
        "eccs_axes": ECCS_AXES,
        "per_axis_enrichment_profile": per_axis_profile,
        "cross_species_twin_matching": {
            "method": "Zero-training rank-96 Stiefel Procrustes + 18-D Universal ECCS Coordinate Alignment",
            "metrics": tfidf_audit,
            "showcase_twins": showcase_twins[:30],
        },
        "cross_species_lora_compilation": {
            "donor_sae": f"{GEMMA_NP_MODEL}/{GEMMA_NP_SOURCE} (d=2304)",
            "recipient_model": f"{QWEN_RECIPIENT_ID} (d={d_qwen})",
            "target_layers": QWEN_TARGET_LAYERS,
            "donor_feature_x4": {
                "feature_index": feat_x4_idx,
                "description": gemma_descs[feat_x4_idx],
                "neuronpedia_url": f"https://www.neuronpedia.org/{GEMMA_NP_MODEL}/{GEMMA_NP_SOURCE}/{feat_x4_idx}",
                "x4_loading": round(float(coords_gemma[feat_x4_idx, 3]), 5),
            },
            "donor_feature_x2": {
                "feature_index": feat_x2_idx,
                "description": gemma_descs[feat_x2_idx],
                "neuronpedia_url": f"https://www.neuronpedia.org/{GEMMA_NP_MODEL}/{GEMMA_NP_SOURCE}/{feat_x2_idx}",
                "x2_loading": round(float(coords_gemma[feat_x2_idx, 1]), 5),
            },
            "qwen_stock": qwen_stock,
            "qwen_plus_gemma_sae_x4_lora": qwen_sae_x4,
            "qwen_plus_gemma_sae_x2_lora": qwen_sae_x2,
            "structured_rate_delta_pp": round((qwen_sae_x4["structured_schema_rate"] - qwen_stock["structured_schema_rate"]) * 100.0, 2),
            "stepwise_rate_delta_pp": round((qwen_sae_x2["stepwise_numbered_rate"] - qwen_stock["stepwise_numbered_rate"]) * 100.0, 2),
        },
    }

    wiki_index_payload: dict[str, Any] = {
        "schema_version": "2.0.0",
        "title": "Universal Neuronpedia-in-ECCS SAE Atlas Index",
        "total_projected_features": 49152,
        "indexed_top_features": len(all_index_features),
        "catalog_summary": {
            "gemma_scope_16k": gemma_stats,
            "llama_scope_32k": llama_stats,
            "cross_species_twin_metrics": tfidf_audit,
            "cross_species_lora_demo": results_payload["cross_species_lora_compilation"],
        },
        "axes": ECCS_AXES,
        "features": all_index_features,
    }

    res_path = output_dir / "experiments" / "results" / "eccs_neuronpedia47_universal_sae_atlas.json"
    idx_path = output_dir / "eccs_wiki" / "static" / "neuronpedia_eccs_index.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.parent.mkdir(parents=True, exist_ok=True)

    res_json = json.dumps(results_payload, indent=2)
    idx_json = json.dumps(wiki_index_payload, indent=2)
    assert "\u2014" not in res_json and "\u2014" not in idx_json
    res_path.write_text(res_json, encoding="utf-8")
    idx_path.write_text(idx_json, encoding="utf-8")
    print(f"[Exp47] Saved {res_path} ({len(res_json)} bytes) and {idx_path} ({len(idx_json)} bytes) in {elapsed}s", flush=True)


def main() -> None:
    default_out = "/content" if Path("/content").exists() else "."
    parser = argparse.ArgumentParser(description="Port 49,152 real Neuronpedia SAE features into Universal ECCS.")
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt bank and Lowdin math locally without GPU.")
    parser.add_argument("--output-dir", type=str, default=default_out, help="Root directory for saving JSON artifacts.")
    args, _ = parser.parse_known_args()

    if args.dry_run:
        bank, anchors = build_eccs_contrast_bank()
        assert len(bank) == 18
        assert len(anchors) == 96
        rng = np.random.default_rng(7)
        u = lowdin_orthonormalize_np(rng.standard_normal((18, 128)).astype(np.float32))
        err = float(np.max(np.abs(u @ u.T - np.eye(18))))
        assert err < 1e-5, f"Lowdin error too high: {err}"
        print(f"[Exp47 Dry-Run OK] 18 ECCS axes x 10 pairs + {len(anchors)} anchors verified; Lowdin max_err={err:.2e}")
        return

    run_gpu_experiment(Path(args.output_dir))


if __name__ == "__main__":
    main()
