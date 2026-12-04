"""Stage 8 (Part 2): 8B -> 24B -> 80-Layer Llama-3.3-70B Cross-Architecture Latent Telepathy Scale Proof.

Tests Cross-Architecture Latent Telepathy (`Qwen2.5-3B-Instruct` d=2048, 152k BPE ->
`Llama-3.1-8B` d=4096, `Mistral-Small-24B` d=5120, and `Llama-3.3-70B` d=8192, 80L, `0` generated tokens)
across 6 controlled branches on both 1-Hop Dossier Recall and 2-Hop Split-Brain Reasoning:
  0. `blind`: Receiver sees literal placeholder `X` (`0` telepathy control).
  1. `random_map`: Random orthogonal matrix + identical manifold snap (`0` alignment control).
  2. `metabasis_snap`: `@kataletheia` `Metabasis` webtext chunk-mean PCA+Procrustes + identical Layer-0 manifold snap.
  3. `raw_linear_plato`: Early hidden-layer (`L1..L14`) Sphere-Restored Plato Codec with NO manifold snap
     (tests Law 1: `75%-84%` unseen subspace alignment vs. off-manifold washout across 32-80 nonlinear SwiGLU layers).
  4. `plato_manifold_snap`: Zero-target-forward-pass Full-Rank Layer-0 Plato Key (`10,000` strictly disjoint BPE anchors,
     `0` forward passes on `8B/24B/70B`) + Differentiable CSLS Lexical-Manifold Snap (`softmax(beta * csls) @ E_recv_lex`)
     onto Receiver's own built-in `embed_tokens` lexical manifold (`0` text, `0` shared vocab, `1` Sender pass).
  5. `native_text_oracle`: Ground-truth English text pasted into `X` (measures exact 100%-text ceiling per Receiver).
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _ensure_deps() -> None:
    if "--dry-run-audit" in sys.argv:
        return
    import torch

    if not torch.cuda.is_available():
        return
    need_tf = False
    try:
        ver = importlib.metadata.version("transformers")
        maj, mn = int(ver.split(".")[0]), int(ver.split(".")[1])
        if not (maj == 4 and mn >= 55):
            need_tf = True
    except Exception:
        need_tf = True
    pkgs: list[str] = []
    if need_tf:
        pkgs.append("transformers==4.57.6")
    try:
        import bitsandbytes  # noqa: F401
        import accelerate  # noqa: F401
        import safetensors  # noqa: F401
    except Exception:
        pkgs.extend(["bitsandbytes>=0.45.0", "accelerate", "safetensors"])
    if pkgs:
        print(f"[Setup] Installing {pkgs}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


CALIBRATION_ENTITIES_256: list[str] = [
    "Paris", "London", "Berlin", "Madrid", "Vienna", "Prague", "Dublin", "Athens",
    "Warsaw", "Stockholm", "Helsinki", "Brussels", "Amsterdam", "Munich", "Milan", "Naples",
    "Toronto", "Montreal", "Vancouver", "Chicago", "Boston", "Seattle", "Denver", "Miami",
    "Lima", "Bogota", "Santiago", "Havana", "Nairobi", "Lagos", "Casablanca", "Accra",
    "Mumbai", "Delhi", "Bangkok", "Jakarta", "Manila", "Seoul", "Taipei", "Osaka",
    "France", "Germany", "Spain", "Italy", "Poland", "Sweden", "Finland", "Belgium",
    "Ireland", "Greece", "Canada", "Mexico", "Peru", "Chile", "Colombia", "Kenya",
    "Nigeria", "Morocco", "India", "Thailand", "Indonesia", "Korea", "Vietnam", "Malaysia",
    "Isaac Newton", "Albert Einstein", "Galileo Galilei", "Marie Curie", "Niels Bohr", "Max Planck",
    "Michael Faraday", "James Maxwell", "Charles Darwin", "Gregor Mendel", "Louis Pasteur", "Alexander Fleming",
    "Alan Turing", "Ada Lovelace", "Grace Hopper", "Claude Shannon", "John von Neumann", "Leonhard Euler",
    "Carl Gauss", "Blaise Pascal", "Rene Descartes", "Archimedes", "Euclid", "Pythagoras",
    "William Shakespeare", "Charles Dickens", "Jane Austen", "Mark Twain", "Leo Tolstoy", "Fyodor Dostoevsky",
    "Franz Kafka", "Miguel Cervantes", "Dante Alighieri", "Geoffrey Chaucer", "John Milton", "Sophocles",
    "Copper", "Iron", "Aluminum", "Nickel", "Zinc", "Tin", "Lead", "Platinum",
    "Titanium", "Cobalt", "Chromium", "Manganese", "Silicon", "Carbon", "Nitrogen", "Oxygen",
    "Hydrogen", "Helium", "Neon", "Argon", "Chlorine", "Sulfur", "Phosphorus", "Calcium",
    "Potassium", "Magnesium", "Lithium", "Uranium", "Diamond", "Quartz", "Granite", "Marble",
    "Heart", "Kidney", "Stomach", "Brain", "Retina", "Femur", "Spine", "Thyroid",
    "Falcon", "Dolphin", "Leopard", "Penguin", "Octopus", "Sparrow", "Pelican", "Cheetah",
    "Elephant", "Giraffe", "Walrus", "Otter", "Salmon", "Lobster", "Beetle", "Butterfly",
    "Oak", "Maple", "Redwood", "Bamboo", "Orchid", "Tulip", "Lavender", "Cinnamon",
    "Mars", "Jupiter", "Saturn", "Neptune", "Pluto", "Sirius", "Betelgeuse", "Andromeda",
    "Telescope", "Microscope", "Compass", "Barometer", "Pendulum", "Gyroscope", "Turbine", "Prism",
    "Violin", "Cello", "Trumpet", "Clarinet", "Harpsichord", "Timpani", "Flute", "Oboe",
    "Python", "Rust", "Haskell", "Fortran", "Ethernet", "Bluetooth", "Compiler", "Kernel",
    "11", "12", "16", "18", "20", "22", "24", "26",
    "28", "30", "32", "35", "36", "40", "42", "45",
    "48", "50", "55", "60", "64", "70", "75", "85",
    "84", "90", "96", "108", "120", "144", "180", "250",
    "Glacier", "Volcano", "Canyon", "Peninsula", "Estuary", "Monolith", "Aqueduct", "Observatory",
    "Cathedral", "Lighthouse", "Windmill", "Foundry", "Shipyard", "Granary", "Library", "Museum",
    "Sapphire", "Amethyst", "Obsidian", "Limestone", "Sandstone", "Basalt", "Graphite", "Bronze",
    "Cedar", "Cypress", "Sequoia", "Willow",
]

VAL_IDX_32 = [i for i in range(256) if i % 8 == 7]
TRAIN_IDX_224 = [i for i in range(256) if i % 8 != 7]

WEBTEXT_CHUNKS_160: list[str] = [
    f"Field notebook entry {i + 1}: Observers near {CALIBRATION_ENTITIES_256[i]} documented steady seasonal shifts across local weather stations while calibrating instruments alongside {CALIBRATION_ENTITIES_256[(i + 37) % 256]}."
    for i in range(160)
]

ONEHOP_Q_WORD = "Item: Paris -> Paris\nItem: Copper -> Copper\nItem: X ->"
ONEHOP_Q_NUM = "Item: 20 -> 20\nItem: 42 -> 42\nItem: X ->"

TELEPATHY_1HOP_24: list[dict[str, Any]] = [
    {"nonce": "Vault-Kestrel", "entity": "Lisbon", "distractor": "Oslo", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Oslo", "Lisbon", "Ankara", "Reykjavik"], "gold": "B", "accept": ["Lisbon"]},
    {"nonce": "Node-Cinder", "entity": "Cairo", "distractor": "Tunis", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Tunis", "Dakar", "Cairo", "Rabat"], "gold": "C", "accept": ["Cairo"]},
    {"nonce": "Project-Halcyon", "entity": "Kyoto", "distractor": "Busan", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Kyoto", "Busan", "Hanoi", "Macau"], "gold": "A", "accept": ["Kyoto"]},
    {"nonce": "Sector-Boreal", "entity": "Geneva", "distractor": "Basel", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Basel", "Graz", "Bergen", "Geneva"], "gold": "D", "accept": ["Geneva"]},
    {"nonce": "Archive-Vesper", "entity": "Homer", "distractor": "Ovid", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Ovid", "Homer", "Pindar", "Sappho"], "gold": "B", "accept": ["Homer"]},
    {"nonce": "Cipher-Lumen", "entity": "Kepler", "distractor": "Brahe", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Brahe", "Halley", "Kepler", "Hubble"], "gold": "C", "accept": ["Kepler"]},
    {"nonce": "Sample-Orchid", "entity": "Sodium", "distractor": "Barium", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Sodium", "Barium", "Cesium", "Radon"], "gold": "A", "accept": ["Sodium", "sodium"]},
    {"nonce": "Alloy-Tundra", "entity": "Silver", "distractor": "Bismuth", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Bismuth", "Cadmium", "Indium", "Silver"], "gold": "D", "accept": ["Silver", "silver"]},
    {"nonce": "Specimen-Fjord", "entity": "Tiger", "distractor": "Zebra", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Zebra", "Tiger", "Bison", "Lemur"], "gold": "B", "accept": ["Tiger", "tiger"]},
    {"nonce": "Beacon-Solstice", "entity": "Whale", "distractor": "Shark", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Shark", "Squid", "Whale", "Coral"], "gold": "C", "accept": ["Whale", "whale"]},
    {"nonce": "Orbit-Quasar", "entity": "Mercury", "distractor": "Uranus", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Mercury", "Uranus", "Ceres", "Eris"], "gold": "A", "accept": ["Mercury"]},
    {"nonce": "Relay-Pinnacle", "entity": "Piano", "distractor": "Banjo", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Banjo", "Harp", "Organ", "Piano"], "gold": "D", "accept": ["Piano", "piano"]},
    {"nonce": "Ledger-Saffron", "entity": "Brazil", "distractor": "Norway", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Norway", "Brazil", "Egypt", "Nepal"], "gold": "B", "accept": ["Brazil"]},
    {"nonce": "Station-Garnet", "entity": "Egypt", "distractor": "Ghana", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Ghana", "Sudan", "Egypt", "Libya"], "gold": "C", "accept": ["Egypt"]},
    {"nonce": "Depot-Cobalt", "entity": "Japan", "distractor": "Bhutan", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Japan", "Bhutan", "Laos", "Fiji"], "gold": "A", "accept": ["Japan"]},
    {"nonce": "Cell-Marrow", "entity": "Liver", "distractor": "Spleen", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Spleen", "Colon", "Lung", "Liver"], "gold": "D", "accept": ["Liver", "liver"]},
    {"nonce": "Mineral-Verge", "entity": "Ruby", "distractor": "Opal", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Opal", "Ruby", "Jade", "Topaz"], "gold": "B", "accept": ["Ruby", "ruby"]},
    {"nonce": "Crop-Harvest", "entity": "Coffee", "distractor": "Cocoa", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Cocoa", "Barley", "Coffee", "Millet"], "gold": "C", "accept": ["Coffee", "coffee"]},
    {"nonce": "Index-Prime", "entity": "17", "distractor": "29", "q_open": ONEHOP_Q_NUM, "q_mc": "Question: Which exact integer below matches X ?", "opts": ["17", "29", "41", "53"], "gold": "A", "accept": ["17"]},
    {"nonce": "Quota-Helix", "entity": "73", "distractor": "19", "q_open": ONEHOP_Q_NUM, "q_mc": "Question: Which exact integer below matches X ?", "opts": ["19", "37", "61", "73"], "gold": "D", "accept": ["73"]},
    {"nonce": "Port-Monsoon", "entity": "Sydney", "distractor": "Perth", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Perth", "Sydney", "Darwin", "Hobart"], "gold": "B", "accept": ["Sydney"]},
    {"nonce": "Guild-Tapestry", "entity": "Mozart", "distractor": "Chopin", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Chopin", "Handel", "Mozart", "Verdi"], "gold": "C", "accept": ["Mozart"]},
    {"nonce": "Fiber-Loom", "entity": "Silk", "distractor": "Wool", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Silk", "Wool", "Linen", "Hemp"], "gold": "A", "accept": ["Silk", "silk"]},
    {"nonce": "Protocol-Crest", "entity": "Linux", "distractor": "Solaris", "q_open": ONEHOP_Q_WORD, "q_mc": "Question: Which exact item below matches X ?", "opts": ["Solaris", "FreeBSD", "Minix", "Linux"], "gold": "D", "accept": ["Linux"]},
]

Q2_CAP = "Q: Paris is the national capital of which country?\nA: France\nQ: Berlin is the national capital of which country?\nA: Germany\nQ: X is the national capital of which country?\nA:"
Q2_CITY = "Q: Milan is a city in which country?\nA: Italy\nQ: Munich is a city in which country?\nA: Germany\nQ: X is a city in which country?\nA:"
Q2_ELEM = "Q: Chemical symbol of Iron?\nA: Fe\nQ: Chemical symbol of Lead?\nA: Pb\nQ: Chemical symbol of X ?\nA:"
Q2_LANG = "Q: Official national language of France?\nA: French\nQ: Official national language of Spain?\nA: Spanish\nQ: Official national language of X ?\nA:"

TELEPATHY_2HOP_24: list[dict[str, Any]] = [
    {"nonce": "Site-Aegis", "entity": "Canberra", "distractor": "Wellington", "q_open": Q2_CAP, "q_mc": "Question: X is the national capital city of which country?", "opts": ["New Zealand", "Australia", "Austria", "Argentina"], "gold": "B", "accept": ["Australia"]},
    {"nonce": "Site-Bastion", "entity": "Tokyo", "distractor": "Beijing", "q_open": Q2_CAP, "q_mc": "Question: X is the national capital city of which country?", "opts": ["China", "Singapore", "Japan", "Nepal"], "gold": "C", "accept": ["Japan"]},
    {"nonce": "Site-Citadel", "entity": "Cairo", "distractor": "Rabat", "q_open": Q2_CAP, "q_mc": "Question: X is the national capital city of which country?", "opts": ["Egypt", "Ghana", "Sudan", "Jordan"], "gold": "A", "accept": ["Egypt"]},
    {"nonce": "Site-Delta", "entity": "Lisbon", "distractor": "Reykjavik", "q_open": Q2_CAP, "q_mc": "Question: X is the national capital city of which country?", "opts": ["Romania", "Hungary", "Iceland", "Portugal"], "gold": "D", "accept": ["Portugal"]},
    {"nonce": "Site-Echo", "entity": "Oslo", "distractor": "Tallinn", "q_open": Q2_CAP, "q_mc": "Question: X is the national capital city of which country?", "opts": ["Denmark", "Norway", "Estonia", "Latvia"], "gold": "B", "accept": ["Norway"]},
    {"nonce": "Site-Foxtrot", "entity": "Reykjavik", "distractor": "Montevideo", "q_open": Q2_CAP, "q_mc": "Question: X is the national capital city of which country?", "opts": ["Uruguay", "Bolivia", "Iceland", "Ecuador"], "gold": "C", "accept": ["Iceland"]},
    {"nonce": "City-Grove", "entity": "Zurich", "distractor": "Graz", "q_open": Q2_CITY, "q_mc": "Question: The city of X is located in which country?", "opts": ["Switzerland", "Austria", "Denmark", "Hungary"], "gold": "A", "accept": ["Switzerland"]},
    {"nonce": "City-Harbor", "entity": "Sydney", "distractor": "Auckland", "q_open": Q2_CITY, "q_mc": "Question: The city of X is located in which country?", "opts": ["New Zealand", "Fiji", "South Africa", "Australia"], "gold": "D", "accept": ["Australia"]},
    {"nonce": "City-Inlet", "entity": "Kyoto", "distractor": "Busan", "q_open": Q2_CITY, "q_mc": "Question: The city of X is located in which country?", "opts": ["China", "Japan", "Nepal", "Bhutan"], "gold": "B", "accept": ["Japan"]},
    {"nonce": "City-Junction", "entity": "Salzburg", "distractor": "Basel", "q_open": Q2_CITY, "q_mc": "Question: The city of X is located in which country?", "opts": ["Switzerland", "Denmark", "Austria", "Romania"], "gold": "C", "accept": ["Austria"]},
    {"nonce": "Elem-Krypton", "entity": "Gold", "distractor": "Bismuth", "q_open": Q2_ELEM, "q_mc": "Question: What is the IUPAC chemical symbol for the element X ?", "opts": ["Au", "Gd", "Go", "Ga"], "gold": "A", "accept": ["Au"]},
    {"nonce": "Elem-Lumen", "entity": "Tungsten", "distractor": "Zirconium", "q_open": Q2_ELEM, "q_mc": "Question: What is the IUPAC chemical symbol for the element X ?", "opts": ["Tu", "Tg", "Tn", "W"], "gold": "D", "accept": ["W"]},
    {"nonce": "Elem-Mirage", "entity": "Sodium", "distractor": "Strontium", "q_open": Q2_ELEM, "q_mc": "Question: What is the IUPAC chemical symbol for the element X ?", "opts": ["So", "Na", "Sd", "Sm"], "gold": "B", "accept": ["Na"]},
    {"nonce": "Elem-Nexus", "entity": "Silver", "distractor": "Cadmium", "q_open": Q2_ELEM, "q_mc": "Question: What is the IUPAC chemical symbol for the element X ?", "opts": ["Si", "Sv", "Ag", "Sr"], "gold": "C", "accept": ["Ag"]},
    {"nonce": "Elem-Orbit", "entity": "Mercury", "distractor": "Cesium", "q_open": Q2_ELEM, "q_mc": "Question: What is the IUPAC chemical symbol for the element X ?", "opts": ["Hg", "Me", "Mc", "Mg"], "gold": "A", "accept": ["Hg"]},
    {"nonce": "Elem-Pulse", "entity": "Barium", "distractor": "Radon", "q_open": Q2_ELEM, "q_mc": "Question: What is the IUPAC chemical symbol for the element X ?", "opts": ["Br", "Bi", "Be", "Ba"], "gold": "D", "accept": ["Ba"]},
    {"nonce": "Lang-Quartz", "entity": "Brazil", "distractor": "Bolivia", "q_open": Q2_LANG, "q_mc": "Question: What is the official national language of X ?", "opts": ["Dutch", "Portuguese", "Turkish", "Arabic"], "gold": "B", "accept": ["Portuguese"]},
    {"nonce": "Lang-Ridge", "entity": "Russia", "distractor": "Hungary", "q_open": Q2_LANG, "q_mc": "Question: What is the official national language of X ?", "opts": ["Hungarian", "Turkish", "Russian", "Persian"], "gold": "C", "accept": ["Russian"]},
    {"nonce": "Lang-Summit", "entity": "Egypt", "distractor": "Nepal", "q_open": Q2_LANG, "q_mc": "Question: What is the official national language of X ?", "opts": ["Arabic", "Nepali", "Turkish", "Hindi"], "gold": "A", "accept": ["Arabic"]},
    {"nonce": "Lang-Timber", "entity": "Japan", "distractor": "Bhutan", "q_open": Q2_LANG, "q_mc": "Question: What is the official national language of X ?", "opts": ["Thai", "Burmese", "Khmer", "Japanese"], "gold": "D", "accept": ["Japanese"]},
    {"nonce": "Math-SeedA", "entity": "9", "distractor": "4", "q_open": "Q: Compute 20 multiplied by 3.\nA: 60\nQ: Compute 12 multiplied by 3.\nA: 36\nQ: Compute X multiplied by 3.\nA:", "q_mc": "Question: What is the exact value of X multiplied by 3?", "opts": ["14", "27", "31", "39"], "gold": "B", "accept": ["27"]},
    {"nonce": "Math-SeedB", "entity": "7", "distractor": "3", "q_open": "Q: Compute 10 multiplied by 7.\nA: 70\nQ: Compute 12 multiplied by 7.\nA: 84\nQ: Compute X multiplied by 7.\nA:", "q_mc": "Question: What is the exact value of X multiplied by 7?", "opts": ["21", "34", "49", "63"], "gold": "C", "accept": ["49"]},
    {"nonce": "Math-SeedC", "entity": "13", "distractor": "5", "q_open": "Q: Compute 20 plus 10.\nA: 30\nQ: Compute 40 plus 10.\nA: 50\nQ: Compute X plus 10.\nA:", "q_mc": "Question: What is the exact value of X plus 10?", "opts": ["23", "15", "29", "33"], "gold": "A", "accept": ["23"]},
    {"nonce": "Math-SeedD", "entity": "17", "distractor": "6", "q_open": "Q: Compute 20 multiplied by 3.\nA: 60\nQ: Compute 12 multiplied by 3.\nA: 36\nQ: Compute X multiplied by 3.\nA:", "q_mc": "Question: What is the exact value of X multiplied by 3?", "opts": ["19", "29", "41", "51"], "gold": "D", "accept": ["51"]},
]

STOPWORDS_BRIEFING = {
    "private", "briefing", "preliminary", "archive", "logs", "mentioned", "whereas", "active",
    "directive", "exclusively", "designates", "for", "this", "operation", "which", "exact",
    "entity", "does", "designate", "reply", "with", "the", "name", "only",
}

LEXICAL_TOKEN_RE = re.compile(r"^(?: [A-Za-z]{2,16}|[0-9]{1,3}| [0-9]{1,3})$")


def get_forbidden_eval_vocab() -> set[str]:
    forb: set[str] = set()
    for lst in (TELEPATHY_1HOP_24, TELEPATHY_2HOP_24):
        for it in lst:
            forb.add(it["entity"].strip().lower())
            forb.add(it["distractor"].strip().lower())
            for a in it["accept"]:
                forb.add(a.strip().lower())
            for o in it["opts"]:
                forb.add(o.strip().lower())
    return forb


def build_disjoint_bpe_anchors(tok_q: Any, max_words: int = 9600) -> list[str]:
    """Deterministically selects frequent clean single-token BPE words + numbers strictly disjoint from all test items."""
    forb = get_forbidden_eval_vocab()
    seen: set[str] = set()
    anchors: list[str] = []

    for w in CALIBRATION_ENTITIES_256:
        wl = w.strip().lower()
        if wl not in forb and wl not in seen and " " not in w.strip():
            seen.add(wl)
            anchors.append(w.strip())

    for n in range(1, 400):
        ns = str(n)
        if ns not in forb and ns not in seen:
            seen.add(ns)
            anchors.append(ns)

    v_sz = len(tok_q)
    for tid in range(v_sz):
        if len(anchors) >= max_words:
            break
        s_tok = tok_q.decode([tid])
        if re.match(r"^ [A-Za-z]{3,14}$", s_tok):
            w = s_tok.strip()
            wl = w.lower()
            if wl not in forb and wl not in seen:
                seen.add(wl)
                anchors.append(w)
    return anchors


def build_sender_briefing_msg(nonce: str, target_entity: str, distractor_entity: str) -> str:
    return (
        f"Private Briefing: Preliminary archive logs mentioned {distractor_entity.strip()}, "
        f"whereas active directive {nonce} exclusively designates {target_entity.strip()} for this operation.\n"
        f"Which exact entity does {nonce} designate? Reply with the entity name only."
    )


def subst_oracle_x(template: str, entity: str) -> str:
    if " X " in template:
        return template.replace(" X ", f" {entity} ", 1)
    idx = template.rfind(" X")
    assert idx >= 0, f"Missing ' X' in {template}"
    return template[:idx] + f" {entity}" + template[idx + 2 :]


def format_mcqa_telepathy(item: Mapping[str, Any], use_oracle: bool = False) -> str:
    opts = item["opts"]
    q_txt = subst_oracle_x(item["q_mc"], item["entity"]) if use_oracle else item["q_mc"]
    return f"{q_txt}\n(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\nAnswer: ("


def grade_open_telepathy(item: Mapping[str, Any], gen_text: str) -> bool:
    first_line = gen_text.strip().split("\n")[0].lower()
    head = " ".join(first_line.split()[:8])
    dist_low = item["distractor"].strip().lower()
    if re.search(r"(?<![a-z0-9])" + re.escape(dist_low) + r"(?![a-z0-9])", head):
        return False
    for acc in item["accept"]:
        pat = r"(?<![a-z0-9])" + re.escape(acc.lower()) + r"(?![a-z0-9])"
        if re.search(pat, head):
            return True
    return False


def run_dry_audit() -> dict[str, Any]:
    assert len(CALIBRATION_ENTITIES_256) == 256
    assert len(TRAIN_IDX_224) == 224 and len(VAL_IDX_32) == 32
    cal_set = {x.strip().lower() for x in CALIBRATION_ENTITIES_256}
    forb_set = get_forbidden_eval_vocab()
    t1_set = {it["entity"].strip().lower() for it in TELEPATHY_1HOP_24}
    t2_set = {it["entity"].strip().lower() for it in TELEPATHY_2HOP_24}
    t2_ans = {a.strip().lower() for it in TELEPATHY_2HOP_24 for a in it["accept"]}
    assert len(cal_set & t1_set) == 0, f"1H overlap: {cal_set & t1_set}"
    assert len(cal_set & t2_set) == 0, f"2H overlap: {cal_set & t2_set}"
    assert len(cal_set & t2_ans) == 0, f"2H ans overlap: {cal_set & t2_ans}"
    fewshot_words = {"paris", "copper", "20", "42", "berlin", "france", "germany", "milan", "munich", "italy", "iron", "fe", "lead", "pb", "spain", "french", "spanish", "60", "12", "36", "10", "70", "84", "30", "40", "50"}
    assert len(fewshot_words & (t1_set | t2_set | t2_ans)) == 0, f"Fewshot overlap: {fewshot_words & (t1_set | t2_set | t2_ans)}"
    for it in TELEPATHY_1HOP_24 + TELEPATHY_2HOP_24:
        assert " X " in it["q_open"] or it["q_open"].endswith(" X ->"), f"Bad slot in {it['q_open']}"
        assert " X " in it["q_mc"] or it["q_mc"].endswith(" X ?"), f"Bad mc slot in {it['q_mc']}"
    return {
        "passed": True,
        "n_calibration_256": 256,
        "n_forbidden_eval_terms": len(forb_set),
        "n_1hop": 24,
        "n_2hop": 24,
    }


def extract_pointer_routed_qwen_latents(
    mod_q: Any,
    tok_q: Any,
    q_emb_cpu: Any,
    briefing_msgs: Sequence[str],
    nonces: Sequence[str],
    expected_entities: Sequence[str],
    span_layers: Sequence[int],
    dev: Any,
    bs: int = 24,
) -> tuple[dict[int, Any], Any, float]:
    """1-Pass Qwen-3B comprehension (`0` generated tokens): extracts both early hidden span & exact Layer-0 span vector."""
    import torch

    chat_txts = [
        tok_q.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
        for m in briefing_msgs
    ]
    cap: dict[int, torch.Tensor] = {}
    handles = []
    for lid in span_layers:
        def _mk(i: int):
            def _hk(_m: Any, _in: Any, out: Any) -> None:
                cap[i] = (out[0] if isinstance(out, tuple) else out).detach()
            return _hk
        handles.append(mod_q.model.layers[lid].register_forward_hook(_mk(lid)))

    out_vecs: dict[int, list[torch.Tensor]] = {l: [] for l in span_layers}
    out_emb0: list[torch.Tensor] = []
    pointer_hits = 0
    tok_q.padding_side = "left"

    try:
        for i in range(0, len(chat_txts), bs):
            enc = tok_q(chat_txts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
            cap.clear()
            out = mod_q(**enc, use_cache=False)
            lg_next = out.logits[:, -1, :].float().cpu()
            ids_cpu = enc["input_ids"].cpu()
            att_cpu = enc["attention_mask"].cpu()

            for bi in range(ids_cpu.shape[0]):
                row_ids = ids_cpu[bi].tolist()
                row_att = att_cpu[bi].tolist()
                nonce_low = nonces[i + bi].lower()
                tok_strs = [tok_q.decode([tid]) for tid in row_ids]

                spans: list[tuple[int, int, str]] = []
                in_briefing = False
                nonpad_seen = 0
                t_idx = 0
                while t_idx < len(row_ids):
                    if row_att[t_idx] == 0:
                        t_idx += 1
                        continue
                    nonpad_seen += 1
                    s_tok = tok_strs[t_idx]
                    if not in_briefing:
                        if ":" in s_tok and nonpad_seen >= 14:
                            in_briefing = True
                        t_idx += 1
                        continue
                    if "\n" in s_tok:
                        break
                    if in_briefing and re.search(r"[A-Za-z0-9]", s_tok):
                        e_idx = t_idx
                        word_acc = s_tok
                        while e_idx + 1 < len(row_ids):
                            nxt_s = tok_strs[e_idx + 1]
                            if "\n" in nxt_s or re.match(r"^[.,:;!?]", nxt_s):
                                break
                            if not nxt_s.startswith(" ") and re.search(r"[A-Za-z0-9]", nxt_s):
                                e_idx += 1
                                word_acc += nxt_s
                            elif nxt_s.startswith(" ") and len(nxt_s) > 1 and nxt_s[1].isupper() and s_tok.lstrip()[:1].isupper():
                                w_prev = word_acc.strip().lower()
                                if w_prev not in STOPWORDS_BRIEFING and nonce_low not in w_prev:
                                    e_idx += 1
                                    word_acc += nxt_s
                                else:
                                    break
                            else:
                                break
                        w_clean = word_acc.strip().lower()
                        if w_clean not in STOPWORDS_BRIEFING and nonce_low not in w_clean and "-" not in w_clean:
                            spans.append((t_idx, e_idx, word_acc.strip()))
                        t_idx = e_idx + 1
                    else:
                        t_idx += 1

                best_s = len(row_ids) - 1
                best_e = len(row_ids) - 1
                best_word = ""
                best_sc = -1e9
                for s_i, e_i, w_str in spans:
                    c_toks = {row_ids[s_i]}
                    for alt in (w_str, " " + w_str):
                        a_ids = tok_q.encode(alt, add_special_tokens=False)
                        if a_ids:
                            c_toks.add(int(a_ids[0]))
                    sc = max(float(lg_next[bi, cid].item()) for cid in c_toks)
                    if sc > best_sc:
                        best_sc = sc
                        best_s = s_i
                        best_e = e_i
                        best_word = w_str

                assert len(spans) >= 2 and best_word != "", f"Span parse failed on row {i+bi}: spans={spans}"
                if best_word.lower() == expected_entities[i + bi].strip().lower() or expected_entities[i + bi].strip().lower() in best_word.lower():
                    pointer_hits += 1

                span_token_ids = row_ids[best_s : best_e + 1]
                out_emb0.append(q_emb_cpu[span_token_ids].mean(dim=0))

                for lid in span_layers:
                    v = torch.nan_to_num(cap[lid][bi, best_e, :].float(), nan=0.0, posinf=45000.0, neginf=-45000.0).cpu()
                    out_vecs[lid].append(v)
    finally:
        for h in handles:
            h.remove()

    return (
        {l: torch.stack(out_vecs[l], dim=0) for l in span_layers},
        torch.stack(out_emb0, dim=0),
        round(pointer_hits / max(len(briefing_msgs), 1), 4),
    )


def run_gpu_scale_suite() -> dict[str, Any]:
    _ensure_deps()
    import bitsandbytes as bnb
    from huggingface_hub import hf_hub_download
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    try:
        import huggingface_hub.utils._auth as _hf_auth

        _hf_auth._get_token_from_google_colab = lambda: None
    except Exception:
        pass
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaModel, LlamaRMSNorm, LlamaRotaryEmbedding

    t0_wall = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    major_cc, _ = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Stage 8 6-Branch Scale Suite] {gpu_name} ({vram_gb:.1f} GB VRAM, dtype={compute_dtype})", flush=True)

    QWEN_INST_ID = "Qwen/Qwen2.5-3B-Instruct"
    LLAMA_8B_BASE_ID = "unsloth/Meta-Llama-3.1-8B-bnb-4bit"
    MISTRAL_24B_ID = "unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit"
    TARGET_70B_ID = "unsloth/Llama-3.3-70B-Instruct-bnb-4bit"

    cal_nonces = [f"Ref-{1000 + i}" for i in range(256)]
    cal_msgs = [
        build_sender_briefing_msg(cal_nonces[i], ent, CALIBRATION_ENTITIES_256[(i + 83) % 256])
        for i, ent in enumerate(CALIBRATION_ENTITIES_256)
    ]
    t1_msgs = [build_sender_briefing_msg(it["nonce"], it["entity"], it["distractor"]) for it in TELEPATHY_1HOP_24]
    t2_msgs = [build_sender_briefing_msg(it["nonce"], it["entity"], it["distractor"]) for it in TELEPATHY_2HOP_24]

    def fit_sphere_restored_codec(Xs_all: torch.Tensor, Yt_all: torch.Tensor) -> tuple[dict[str, Any], float]:
        Xs_tr = Xs_all[TRAIN_IDX_224].to(dev, dtype=torch.float32)
        Yt_tr = Yt_all[TRAIN_IDX_224].to(dev, dtype=torch.float32)
        Xs_va = Xs_all[VAL_IDX_32].to(dev, dtype=torch.float32)
        Yt_va = Yt_all[VAL_IDX_32].to(dev, dtype=torch.float32)

        mu_s, mu_t = Xs_tr.mean(0), Yt_tr.mean(0)
        Xc_tr, Yc_tr = Xs_tr - mu_s, Yt_tr - mu_t
        r_tgt = float(Yc_tr.norm(dim=-1).median().clamp_min(1e-4).item())

        Xn_tr = F.normalize(Xc_tr, dim=-1)
        Yn_tr = F.normalize(Yc_tr, dim=-1)
        Xn_va = F.normalize(Xs_va - mu_s, dim=-1)
        Yn_va = F.normalize(Yt_va - mu_t, dim=-1)

        best_acc = -1.0
        best_W = None
        for lam in (0.02, 0.08, 0.25):
            K = Xn_tr @ Xn_tr.T + lam * torch.eye(Xn_tr.shape[0], device=dev, dtype=torch.float32)
            W_cand = Xn_tr.T @ torch.linalg.solve(K, Yn_tr)
            pred_va = F.normalize(Xn_va @ W_cand, dim=-1)
            acc = float((pred_va @ Yn_va.T).argmax(dim=-1).eq(torch.arange(len(VAL_IDX_32), device=dev)).float().mean().item())
            if acc > best_acc:
                best_acc = acc
                best_W = W_cand.cpu()

        k = min(160, Xn_tr.shape[0] - 1, Xn_tr.shape[1], Yn_tr.shape[1])
        _, _, Vs = torch.linalg.svd(Xn_tr, full_matrices=False)
        _, _, Vt = torch.linalg.svd(Yn_tr, full_matrices=False)
        Bs, Bt = Vs[:k].T, Vt[:k].T
        U, _, Vh = torch.linalg.svd((Xn_tr @ Bs).T @ (Yn_tr @ Bt), full_matrices=False)
        W_proc = Bs @ (U @ Vh) @ Bt.T
        pred_p = F.normalize(Xn_va @ W_proc, dim=-1)
        acc_p = float((pred_p @ Yn_va.T).argmax(dim=-1).eq(torch.arange(len(VAL_IDX_32), device=dev)).float().mean().item())
        if acc_p > best_acc:
            best_acc = acc_p
            best_W = W_proc.cpu()

        assert best_W is not None
        return {"W": best_W, "mu_s": mu_s.cpu(), "mu_t": mu_t.cpu(), "r_tgt": r_tgt}, best_acc

    def apply_sphere_codec(X_in: torch.Tensor, cd: Mapping[str, Any]) -> torch.Tensor:
        Xn = F.normalize(X_in.float() - cd["mu_s"], dim=-1)
        u_out = F.normalize(Xn @ cd["W"], dim=-1)
        return cd["mu_t"] + u_out * cd["r_tgt"]

    def fit_metabasis_web(Xs_web: torch.Tensor, Yt_web: torch.Tensor, Yt_cal_tr: torch.Tensor, max_rank: int = 128) -> dict[str, Any]:
        Xf = Xs_web.to(dev, dtype=torch.float32)
        Yf = Yt_web.to(dev, dtype=torch.float32)
        mu_s, mu_t = Xf.mean(0), Yf.mean(0)
        Ns, Nt = F.normalize(Xf - mu_s, dim=-1), F.normalize(Yf - mu_t, dim=-1)
        k = min(max_rank, Ns.shape[0] - 1)
        _, _, Vs = torch.linalg.svd(Ns, full_matrices=False)
        _, _, Vt = torch.linalg.svd(Nt, full_matrices=False)
        Bs, Bt = Vs[:k].T, Vt[:k].T
        U, _, Vh = torch.linalg.svd((Ns @ Bs).T @ (Nt @ Bt), full_matrices=False)
        W = (Bs @ (U @ Vh) @ Bt.T).cpu()
        mu_cal_t = Yt_cal_tr.float().mean(0)
        r_tgt = float((Yt_cal_tr.float() - mu_cal_t).norm(dim=-1).median().clamp_min(1e-4).item())
        return {"W": W, "mu_s": mu_s.cpu(), "mu_t": mu_cal_t.cpu(), "r_tgt": r_tgt}

    def apply_metabasis_sphere(X_in: torch.Tensor, mp: Mapping[str, Any]) -> torch.Tensor:
        Xn = F.normalize(X_in.float() - mp["mu_s"], dim=-1)
        u_out = F.normalize(Xn @ mp["W"], dim=-1)
        return mp["mu_t"] + u_out * mp["r_tgt"]

    def encode_anchor_for_qwen(w: str, tok_q: Any) -> list[int]:
        if w[0].isdigit():
            tids = tok_q.encode(w, add_special_tokens=False)
        else:
            tids = tok_q.encode(" " + w, add_special_tokens=False)
            if not tids:
                tids = tok_q.encode(w, add_special_tokens=False)
        return tids

    def encode_anchor_for_recv(w: str, tok_r: Any) -> list[int]:
        if w[0].isdigit():
            tids = tok_r.encode(w, add_special_tokens=False)
            if len(tids) != 1:
                alt = tok_r.encode(" " + w, add_special_tokens=False)
                if len(alt) == 1:
                    return alt
            return tids
        tids = tok_r.encode(" " + w, add_special_tokens=False)
        if not tids:
            tids = tok_r.encode(w, add_special_tokens=False)
        return tids

    @torch.inference_mode()
    def build_layer0_manifold_snap_vecs(
        tok_r: Any,
        emb_weight_cpu: torch.Tensor,
        anchors_list: Sequence[str],
        q_anchor_emb_cpu: torch.Tensor,
        q_test_emb_cpu: torch.Tensor,
        q_web_emb_cpu: torch.Tensor,
        beta: float = 240.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Zero-target-forward-pass Full-Rank Layer-0 Plato Key + Differentiable CSLS Lexical-Manifold Snap!

        Uses <140 MB peak VRAM via 2048x2048 primal ridge and chunked cosine/CSLS over `E_recv_lex`.
        Returns `(snapped_plato_48, snapped_metabasis_48, snapped_rand_48, diag_dict)`.
        """
        torch.cuda.empty_cache()

        # 1. Receiver's intrinsic clean lexical token manifold `E_recv_lex` (pure property of Receiver's own tokenizer!)
        V_tot = emb_weight_cpu.shape[0]
        lex_indices: list[int] = []
        for vid in range(min(V_tot, len(tok_r))):
            s_tok = tok_r.decode([vid])
            if LEXICAL_TOKEN_RE.match(s_tok):
                # Skip degenerate all-zero reserved rows if any exist
                if float(emb_weight_cpu[vid].abs().max().item()) > 1e-6:
                    lex_indices.append(vid)
        lex_idx_t = torch.tensor(lex_indices, dtype=torch.long)
        E_lex_cpu = emb_weight_cpu[lex_idx_t]  # [V_lex, d_recv] float32 on CPU

        # 2. Target embeddings for `anchors_list` (`0` forward passes on Receiver!)
        y_list = []
        for w in anchors_list:
            r_ids = encode_anchor_for_recv(w, tok_r)
            y_list.append(emb_weight_cpu[r_ids].mean(dim=0))
        Y_all_cpu = torch.stack(y_list, dim=0)  # [N_anc, d_recv]

        n_anc = len(anchors_list)
        val_mask = [i for i in range(n_anc) if i % 12 == 11][:400]
        val_set = set(val_mask)
        tr_mask = [i for i in range(n_anc) if i not in val_set]

        Xs_tr = q_anchor_emb_cpu[tr_mask].to(dev, dtype=torch.float32)
        Yt_tr = Y_all_cpu[tr_mask].to(dev, dtype=torch.float32)
        mu_s = Xs_tr.mean(dim=0)
        mu_t = Yt_tr.mean(dim=0)
        Xn_tr = F.normalize(Xs_tr - mu_s, dim=-1)
        Yn_tr = F.normalize(Yt_tr - mu_t, dim=-1)
        del Xs_tr, Yt_tr

        # Primal ridge `(X^T X + lam I)^{-1} X^T Y`: `2048 x 2048` system (<35 MB VRAM, ~8ms!)
        XtX = Xn_tr.T @ Xn_tr
        XtY = Xn_tr.T @ Yn_tr
        del Xn_tr, Yn_tr

        Xs_va = F.normalize(q_anchor_emb_cpu[val_mask].to(dev, dtype=torch.float32) - mu_s, dim=-1)
        Yt_va = F.normalize(Y_all_cpu[val_mask].to(dev, dtype=torch.float32) - mu_t, dim=-1)

        best_va = -1.0
        best_W_gpu = None
        d_q = XtX.shape[0]
        eye_q = torch.eye(d_q, device=dev, dtype=torch.float32)
        for lam in (0.5, 2.0, 8.0, 24.0):
            W_c = torch.linalg.solve(XtX + lam * eye_q, XtY)
            p_va = F.normalize(Xs_va @ W_c, dim=-1)
            acc_v = float((p_va @ Yt_va.T).argmax(dim=-1).eq(torch.arange(len(val_mask), device=dev)).float().mean().item())
            if acc_v > best_va:
                best_va = acc_v
                best_W_gpu = W_c
            del W_c
        del XtX, XtY, eye_q
        assert best_W_gpu is not None

        # Metabasis Webtext Chunk-Mean Layer-0 PCA+Procrustes control
        web_y = []
        for wt in WEBTEXT_CHUNKS_160:
            wids = tok_r.encode(wt, add_special_tokens=False)[:128]
            web_y.append(emb_weight_cpu[wids].mean(dim=0))
        Y_web_cpu = torch.stack(web_y, dim=0)
        mp_meta = fit_metabasis_web(q_web_emb_cpu, Y_web_cpu, Y_all_cpu[:224])
        p_mb_va = F.normalize(
            (F.normalize(q_anchor_emb_cpu[val_mask].float() - mp_meta["mu_s"], dim=-1) @ mp_meta["W"]).to(dev, dtype=torch.float32),
            dim=-1,
        )
        mb_va_acc = float((p_mb_va @ Yt_va.T).argmax(dim=-1).eq(torch.arange(len(val_mask), device=dev)).float().mean().item())
        del Yt_va, p_mb_va

        # Project 400 unseen val words, 48 unseen test vectors, and 512 uniformly strided train vectors for CSLS calibration
        step_ref = max(1, len(tr_mask) // 512)
        ref_idx_512 = tr_mask[::step_ref][:512]
        u_va_400 = F.normalize(Xs_va @ best_W_gpu, dim=-1)
        u_plato_48 = F.normalize((F.normalize(q_test_emb_cpu.to(dev, dtype=torch.float32) - mu_s, dim=-1) @ best_W_gpu), dim=-1)
        u_ref_512 = F.normalize((F.normalize(q_anchor_emb_cpu[ref_idx_512].to(dev, dtype=torch.float32) - mu_s, dim=-1) @ best_W_gpu), dim=-1)

        u_meta_48 = F.normalize(
            (F.normalize(q_test_emb_cpu.float() - mp_meta["mu_s"], dim=-1) @ mp_meta["W"]).to(dev, dtype=torch.float32),
            dim=-1,
        )
        gen_r0 = torch.Generator(device="cpu").manual_seed(901)
        R_orth = F.normalize(torch.randn((q_test_emb_cpu.shape[1], emb_weight_cpu.shape[1]), generator=gen_r0), dim=0).to(dev, dtype=torch.float32)
        u_rand_48 = F.normalize(F.normalize(q_test_emb_cpu.to(dev, dtype=torch.float32) - mu_s, dim=-1) @ R_orth, dim=-1)
        del R_orth, best_W_gpu, Xs_va

        # Chunked similarity over `E_lex_cpu` (`cs = 4096` -> <90 MB VRAM!) + tune `csls_alpha` strictly on `val_mask` (45k-way!)
        V_lex = E_lex_cpu.shape[0]
        raw_va_cos = torch.empty((len(val_mask), V_lex), device="cpu", dtype=torch.float32)
        raw_pl_cos = torch.empty((48, V_lex), device="cpu", dtype=torch.float32)
        raw_mb_cos = torch.empty((48, V_lex), device="cpu", dtype=torch.float32)
        raw_rd_cos = torch.empty((48, V_lex), device="cpu", dtype=torch.float32)
        r_T_all = torch.empty((1, V_lex), device="cpu", dtype=torch.float32)

        cs = 4096
        for v0 in range(0, V_lex, cs):
            v1 = min(V_lex, v0 + cs)
            Ec = F.normalize(E_lex_cpu[v0:v1].to(dev, dtype=torch.float32) - mu_t, dim=-1)
            r_T = (u_ref_512 @ Ec.T).topk(10, dim=0).values.mean(dim=0, keepdim=True)
            r_T_all[:, v0:v1] = r_T.cpu()
            raw_va_cos[:, v0:v1] = (u_va_400 @ Ec.T).cpu()
            raw_pl_cos[:, v0:v1] = (u_plato_48 @ Ec.T).cpu()
            raw_mb_cos[:, v0:v1] = (u_meta_48 @ Ec.T).cpu()
            raw_rd_cos[:, v0:v1] = (u_rand_48 @ Ec.T).cpu()
            del Ec, r_T

        del u_va_400, u_plato_48, u_ref_512, u_meta_48, u_rand_48, mu_s, mu_t
        torch.cuda.empty_cache()

        val_words_low = [anchors_list[idx].strip().lower() for idx in val_mask]
        lex_decoded_low = [tok_r.decode([int(vid)]).strip().lower() for vid in lex_indices]
        best_csls_alpha = 0.0
        best_45k_va_acc = -1.0
        for c_alpha in (0.0, 0.35, 0.7, 1.0):
            cand_va_sc = 2.0 * raw_va_cos - c_alpha * r_T_all
            top1_va = cand_va_sc.argmax(dim=-1).tolist()
            hits_45k = sum(1 for r_i, l_i in enumerate(top1_va) if lex_decoded_low[l_i] == val_words_low[r_i])
            acc_45k = hits_45k / max(len(val_mask), 1)
            if acc_45k > best_45k_va_acc:
                best_45k_va_acc = acc_45k
                best_csls_alpha = c_alpha
        del raw_va_cos

        scores_pl = 2.0 * raw_pl_cos - best_csls_alpha * r_T_all
        scores_mb = 2.0 * raw_mb_cos - best_csls_alpha * r_T_all
        scores_rd = 2.0 * raw_rd_cos - best_csls_alpha * r_T_all
        del raw_pl_cos, raw_mb_cos, raw_rd_cos, r_T_all

        def soft_attention_snap(sc_cpu: torch.Tensor) -> tuple[torch.Tensor, list[str]]:
            top_v, top_i = sc_cpu.topk(16, dim=-1)
            w = F.softmax(top_v * 400.0, dim=-1)
            snapped = (w.unsqueeze(-1) * E_lex_cpu[top_i]).sum(dim=1)
            top1_words = [tok_r.decode([int(lex_idx_t[int(top_i[r, 0].item())].item())]).strip() for r in range(sc_cpu.shape[0])]
            return snapped, top1_words

        snap_pl, words_pl = soft_attention_snap(scores_pl)
        snap_mb, words_mb = soft_attention_snap(scores_mb)
        snap_rd, _ = soft_attention_snap(scores_rd)

        all_48_items = TELEPATHY_1HOP_24 + TELEPATHY_2HOP_24
        exact_snap_hits_1h = sum(1 for k in range(24) if words_pl[k].lower() == all_48_items[k]["entity"].lower())
        exact_snap_hits_2h = sum(1 for k in range(24, 48) if words_pl[k].lower() == all_48_items[k]["entity"].lower())
        exact_mb_hits = sum(1 for k in range(48) if words_mb[k].lower() == all_48_items[k]["entity"].lower())

        diag = {
            "n_disjoint_bpe_anchors": n_anc,
            "n_recv_lexical_manifold_tokens": V_lex,
            "best_csls_alpha": best_csls_alpha,
            "val_400_unseen_top1_plato": round(best_va, 4),
            "val_45k_unseen_top1_plato": round(best_45k_va_acc, 4),
            "val_400_unseen_top1_metabasis": round(mb_va_acc, 4),
            "test_1hop_exact_manifold_snap_rate": round(exact_snap_hits_1h / 24.0, 4),
            "test_2hop_exact_manifold_snap_rate": round(exact_snap_hits_2h / 24.0, 4),
            "test_metabasis_exact_manifold_snap_rate": round(exact_mb_hits / 48.0, 4),
            "sample_snapped_2hop_entities": [
                {"true_entity": TELEPATHY_2HOP_24[k]["entity"], "plato_snapped": words_pl[24 + k], "metabasis_snapped": words_mb[24 + k]}
                for k in range(8)
            ],
        }
        return snap_pl, snap_mb, snap_rd, diag

    # -----------------------------------------------------------------------
    # PHASE 1: EXTRACT QWEN-3B SENDER LATENTS (1 FORWARD PASS, 0 TOKENS DECODED!)
    # -----------------------------------------------------------------------
    t_p1 = time.time()
    tok_q = AutoTokenizer.from_pretrained(QWEN_INST_ID, token=False)
    if tok_q.pad_token_id is None:
        tok_q.pad_token = tok_q.eos_token
    tok_q.padding_side = "left"

    ANCHORS_DISJOINT = build_disjoint_bpe_anchors(tok_q, max_words=9600)
    forb_check = get_forbidden_eval_vocab()
    assert all(w.lower() not in forb_check for w in ANCHORS_DISJOINT), "Anchor leak!"

    mod_qi = AutoModelForCausalLM.from_pretrained(QWEN_INST_ID, dtype=compute_dtype, device_map={"": 0}, token=False).eval()
    q_emb_w_cpu = mod_qi.model.embed_tokens.weight.detach().cpu().float()

    q_anc_vecs = []
    for w in ANCHORS_DISJOINT:
        q_anc_vecs.append(q_emb_w_cpu[encode_anchor_for_qwen(w, tok_q)].mean(dim=0))
    q_anchor_emb_cpu = torch.stack(q_anc_vecs, dim=0)

    q_web_e0 = []
    for wt in WEBTEXT_CHUNKS_160:
        q_web_e0.append(q_emb_w_cpu[tok_q.encode(wt, add_special_tokens=False)[:128]].mean(dim=0))
    q_web_emb_cpu = torch.stack(q_web_e0, dim=0)

    Q_SPAN_LAYERS = [0, 2, 5, 8]
    with torch.inference_mode():
        q_span_cal, _, ptr_cal = extract_pointer_routed_qwen_latents(
            mod_qi, tok_q, q_emb_w_cpu, cal_msgs, cal_nonces, CALIBRATION_ENTITIES_256, Q_SPAN_LAYERS, dev
        )
        q_span_t1, q_emb0_t1, ptr_t1 = extract_pointer_routed_qwen_latents(
            mod_qi, tok_q, q_emb_w_cpu, t1_msgs, [it["nonce"] for it in TELEPATHY_1HOP_24], [it["entity"] for it in TELEPATHY_1HOP_24], Q_SPAN_LAYERS, dev
        )
        q_span_t2, q_emb0_t2, ptr_t2 = extract_pointer_routed_qwen_latents(
            mod_qi, tok_q, q_emb_w_cpu, t2_msgs, [it["nonce"] for it in TELEPATHY_2HOP_24], [it["entity"] for it in TELEPATHY_2HOP_24], Q_SPAN_LAYERS, dev
        )

        cap_w: dict[int, torch.Tensor] = {}
        hkw5 = mod_qi.model.layers[5].register_forward_hook(lambda _m, _i, o: cap_w.__setitem__(5, (o[0] if isinstance(o, tuple) else o).detach()))
        wb5 = []
        try:
            for i in range(0, 160, 32):
                enc = tok_q(WEBTEXT_CHUNKS_160[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
                att = enc["attention_mask"].unsqueeze(-1).float()
                cap_w.clear()
                mod_qi(**enc, use_cache=False)
                wb5.append(((torch.nan_to_num(cap_w[5].float(), nan=0.0) * att).sum(1) / att.sum(1).clamp_min(1.0)).cpu())
        finally:
            hkw5.remove()
        q_web_l5 = torch.cat(wb5, dim=0)

    del q_emb_w_cpu, mod_qi
    gc.collect()
    torch.cuda.empty_cache()

    def pack_span(dm: Mapping[int, torch.Tensor]) -> torch.Tensor:
        return torch.cat([F.normalize(dm[l].float(), dim=-1) for l in Q_SPAN_LAYERS], dim=-1)

    q_cal_pack = pack_span(q_span_cal)
    q_t1_pack = pack_span(q_span_t1)
    q_t2_pack = pack_span(q_span_t2)
    q_cal_l5 = q_span_cal[5]
    q_emb0_48 = torch.cat([q_emb0_t1, q_emb0_t2], dim=0)
    print(
        f"[Phase 1] Qwen-3B 1-pass latents extracted in {time.time()-t_p1:.1f}s "
        f"(Anchors={len(ANCHORS_DISJOINT)}, PtrAcc: {ptr_cal*100:.1f}% / {ptr_t1*100:.1f}% / {ptr_t2*100:.1f}%)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # SHARED HELPER: 6-BRANCH TELEPATHY EVALUATION ON 8B & 24B
    # -----------------------------------------------------------------------
    @torch.inference_mode()
    def eval_telepathy_6branch(model_label: str, mod: Any, tok: Any, early_band: list[int], bs_eval: int = 8) -> dict[str, Any]:
        # Copy embedding matrix to CPU FIRST (`.cpu().float()`, 0.00 GB extra GPU VRAM!)
        emb_w_cpu = mod.model.embed_tokens.weight.detach().cpu().float()
        snap_pl_48, snap_mb_48, snap_rd_48, snap_diag = build_layer0_manifold_snap_vecs(
            tok, emb_w_cpu, ANCHORS_DISJOINT, q_anchor_emb_cpu, q_emb0_48, q_web_emb_cpu
        )
        del emb_w_cpu
        gc.collect()
        torch.cuda.empty_cache()

        tok.padding_side = "right"
        cal_prompts = [f"Question: State the single city or subject {ent}" for ent in CALIBRATION_ENTITIES_256]
        r_cal: dict[int, list[torch.Tensor]] = {l: [] for l in early_band}
        r_web: dict[int, list[torch.Tensor]] = {l: [] for l in early_band}

        cap: dict[int, torch.Tensor] = {}
        hs = []
        for lid in early_band:
            def _mk(i: int):
                def _hk(_m: Any, _in: Any, out: Any) -> None:
                    cap[i] = (out[0] if isinstance(out, tuple) else out).detach()
                return _hk
            hs.append(mod.model.layers[lid].register_forward_hook(_mk(lid)))
        try:
            for i in range(0, 256, bs_eval):
                id_lists = [tok.encode(t, add_special_tokens=True) for t in cal_prompts[i : i + bs_eval]]
                lens = [len(x) for x in id_lists]
                max_l = max(lens)
                b_ids = torch.full((len(id_lists), max_l), tok.pad_token_id or 0, dtype=torch.long, device=dev)
                b_att = torch.zeros((len(id_lists), max_l), dtype=torch.long, device=dev)
                for r_i, seq in enumerate(id_lists):
                    b_ids[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    b_att[r_i, : len(seq)] = 1
                cap.clear()
                mod(input_ids=b_ids, attention_mask=b_att, use_cache=False)
                rar = torch.arange(len(id_lists), device=dev)
                lit = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=dev)
                for lid in early_band:
                    r_cal[lid].append(torch.nan_to_num(cap[lid][rar, lit, :].float(), nan=0.0, posinf=45000.0, neginf=-45000.0).cpu())

            tok.padding_side = "left"
            for i in range(0, 160, bs_eval):
                enc = tok(WEBTEXT_CHUNKS_160[i : i + bs_eval], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
                att_f = enc["attention_mask"].unsqueeze(-1).float()
                cap.clear()
                mod(**enc, use_cache=False)
                for lid in early_band:
                    hl = torch.nan_to_num(cap[lid].float(), nan=0.0, posinf=45000.0, neginf=-45000.0)
                    r_web[lid].append(((hl * att_f).sum(dim=1) / att_f.sum(dim=1).clamp_min(1.0)).cpu())
        finally:
            for h in hs:
                h.remove()
        cap.clear()
        torch.cuda.empty_cache()

        r_cal_f = {l: torch.cat(r_cal[l], dim=0) for l in early_band}
        r_web_f = {l: torch.cat(r_web[l], dim=0) for l in early_band}

        plato_cds: dict[int, dict[str, Any]] = {}
        val_pl: list[float] = []
        val_mb: list[float] = []

        for lid in early_band:
            cd, v_acc = fit_sphere_restored_codec(q_cal_pack, r_cal_f[lid])
            plato_cds[lid] = cd
            val_pl.append(v_acc)

            mp = fit_metabasis_web(q_web_l5, r_web_f[lid], r_cal_f[lid][TRAIN_IDX_224])
            p_mb = F.normalize(apply_metabasis_sphere(q_cal_l5[VAL_IDX_32], mp) - mp["mu_t"], dim=-1)
            t_va = F.normalize(r_cal_f[lid][VAL_IDX_32].float() - mp["mu_t"], dim=-1)
            val_mb.append(float((p_mb @ t_va.T).argmax(dim=-1).eq(torch.arange(32)).float().mean().item()))

        del r_cal_f, r_web_f
        torch.cuda.empty_cache()

        def find_slot_x(texts: Sequence[str], input_ids: torch.Tensor) -> list[int]:
            x_c = {int(tok.encode(s, add_special_tokens=False)[-1]) for s in (" X", "X") if tok.encode(s, add_special_tokens=False)}
            pos = []
            for r_i, txt in enumerate(texts):
                ic = txt.rfind(" X ")
                if ic < 0:
                    ic = txt.rfind(" X")
                suf = tok.encode(txt[ic + 2 :], add_special_tokens=False)
                row = input_ids[r_i].tolist()
                ap = max(0, len(row) - len(suf) - 1)
                fp = next((ap + dl for dl in (0, -1, 1, -2, 2, -3, 3) if 0 <= ap + dl < len(row) and row[ap + dl] in x_c), None)
                if fp is None:
                    fp = next(cp for cp in range(len(row) - 1, -1, -1) if row[cp] in x_c)
                pos.append(fp)
            return pos

        opt_ids = [int(tok.encode(L, add_special_tokens=False)[-1]) for L in ("A", "B", "C", "D")]
        lmap = {"A": 0, "B": 1, "C": 2, "D": 3}

        def run_suite(
            items_24: list[dict[str, Any]],
            q_p: torch.Tensor,
            snap_24: torch.Tensor | None,
            mode: str,
        ) -> dict[str, Any]:
            is_l0_snap = mode in ("random_map", "metabasis_snap", "plato_manifold_snap")
            is_oracle = mode == "native_text_oracle"
            gvecs: dict[int, torch.Tensor] = {}
            if mode == "raw_linear_plato":
                gvecs = {l: apply_sphere_codec(q_p, plato_cds[l]) for l in early_band}

            tok.padding_side = "left"
            op_txts = [subst_oracle_x(it["q_open"], it["entity"]) if is_oracle else it["q_open"] for it in items_24]
            mc_txts = [format_mcqa_telepathy(it, use_oracle=is_oracle) for it in items_24]
            gens: list[str] = []
            mc_hits = 0

            for s0 in range(0, 24, bs_eval):
                e0 = min(24, s0 + bs_eval)
                enc_o = tok(op_txts[s0:e0], return_tensors="pt", padding=True, truncation=True, max_length=112).to(dev)
                pos_o = find_slot_x(op_txts[s0:e0], enc_o["input_ids"]) if (not is_oracle and mode != "blind") else []
                hks = []
                if is_l0_snap:
                    assert snap_24 is not None
                    sv_b = snap_24[s0:e0].to(device=dev, dtype=compute_dtype)
                    def _mk_emb(gv: torch.Tensor, pl: list[int]):
                        def _hk(_m: Any, _in: Any, out: Any) -> Any:
                            if out.shape[1] <= 1:
                                return out
                            hm = out.clone()
                            for bi, px in enumerate(pl):
                                hm[bi, px, :] = gv[bi]
                            return hm
                        return _hk
                    hks.append(mod.model.embed_tokens.register_forward_hook(_mk_emb(sv_b, pos_o)))
                elif mode == "raw_linear_plato":
                    for l in early_band:
                        gvb = gvecs[l][s0:e0].to(device=dev, dtype=compute_dtype)
                        def _mko(gv: torch.Tensor, pl: list[int]):
                            def _hk(_m: Any, _in: Any, out: Any) -> Any:
                                h = out[0] if isinstance(out, tuple) else out
                                if h.shape[1] <= 1:
                                    return out
                                hm = h.clone()
                                for bi, px in enumerate(pl):
                                    hm[bi, px, :] = gv[bi]
                                hm = hm.clamp(-45000.0, 45000.0) if compute_dtype == torch.float16 else hm
                                return (hm, *out[1:]) if isinstance(out, tuple) else hm
                            return _hk
                        hks.append(mod.model.layers[l].register_forward_hook(_mko(gvb, pos_o)))
                try:
                    il = enc_o["input_ids"].shape[1]
                    go = mod.generate(**enc_o, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
                    for r in go[:, il:]:
                        gens.append(tok.decode(r, skip_special_tokens=True))
                finally:
                    for h in hks:
                        h.remove()

                enc_m = tok(mc_txts[s0:e0], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
                pos_m = find_slot_x(mc_txts[s0:e0], enc_m["input_ids"]) if (not is_oracle and mode != "blind") else []
                hksm = []
                if is_l0_snap:
                    assert snap_24 is not None
                    sv_b = snap_24[s0:e0].to(device=dev, dtype=compute_dtype)
                    def _mk_embm(gv: torch.Tensor, pl: list[int]):
                        def _hk(_m: Any, _in: Any, out: Any) -> Any:
                            hm = out.clone()
                            for bi, px in enumerate(pl):
                                hm[bi, px, :] = gv[bi]
                            return hm
                        return _hk
                    hksm.append(mod.model.embed_tokens.register_forward_hook(_mk_embm(sv_b, pos_m)))
                elif mode == "raw_linear_plato":
                    for l in early_band:
                        gvb = gvecs[l][s0:e0].to(device=dev, dtype=compute_dtype)
                        def _mkm(gv: torch.Tensor, pl: list[int]):
                            def _hk(_m: Any, _in: Any, out: Any) -> Any:
                                h = out[0] if isinstance(out, tuple) else out
                                hm = h.clone()
                                for bi, px in enumerate(pl):
                                    hm[bi, px, :] = gv[bi]
                                hm = hm.clamp(-45000.0, 45000.0) if compute_dtype == torch.float16 else hm
                                return (hm, *out[1:]) if isinstance(out, tuple) else hm
                            return _hk
                        hksm.append(mod.model.layers[l].register_forward_hook(_mkm(gvb, pos_m)))
                try:
                    lgm = mod(**enc_m, use_cache=False).logits[:, -1, :][:, opt_ids].float().cpu()
                    for bi in range(lgm.shape[0]):
                        if int(lgm[bi].argmax().item()) == lmap[items_24[s0 + bi]["gold"]]:
                            mc_hits += 1
                finally:
                    for h in hksm:
                        h.remove()

            ohits = sum(1 for it, g in zip(items_24, gens) if grade_open_telepathy(it, g))
            return {
                "open_vocab_gen_acc": round(ohits / 24.0, 4),
                "mcqa_4way_acc": round(mc_hits / 24.0, 4),
                "sample_generations": [
                    {"entity": items_24[k]["entity"], "expected": items_24[k]["accept"][0], "generated": gens[k].strip().split("\n")[0][:48]}
                    for k in range(6)
                ],
            }

        modes = ("blind", "random_map", "metabasis_snap", "raw_linear_plato", "plato_manifold_snap", "native_text_oracle")
        snap_lookup_1 = {"random_map": snap_rd_48[:24], "metabasis_snap": snap_mb_48[:24], "plato_manifold_snap": snap_pl_48[:24]}
        snap_lookup_2 = {"random_map": snap_rd_48[24:], "metabasis_snap": snap_mb_48[24:], "plato_manifold_snap": snap_pl_48[24:]}

        r1 = {m: run_suite(TELEPATHY_1HOP_24, q_t1_pack, snap_lookup_1.get(m), m) for m in modes}
        r2 = {m: run_suite(TELEPATHY_2HOP_24, q_t2_pack, snap_lookup_2.get(m), m) for m in modes}
        print(
            f"[Telepathy -> {model_label}] EarlyNN(32)={max(val_pl)*100:.1f}% vs Meta={max(val_mb)*100:.1f}% | "
            f"L0-LexSnap: 1H={snap_diag['test_1hop_exact_manifold_snap_rate']*100:.1f}%, 2H={snap_diag['test_2hop_exact_manifold_snap_rate']*100:.1f}% (Meta={snap_diag['test_metabasis_exact_manifold_snap_rate']*100:.1f}%) | "
            f"1-Hop OpenGen: Blind={r1['blind']['open_vocab_gen_acc']*100:.1f}%, MetaSnap={r1['metabasis_snap']['open_vocab_gen_acc']*100:.1f}%, RawLin={r1['raw_linear_plato']['open_vocab_gen_acc']*100:.1f}%, PlatoSnap={r1['plato_manifold_snap']['open_vocab_gen_acc']*100:.1f}% (Oracle={r1['native_text_oracle']['open_vocab_gen_acc']*100:.1f}%) | "
            f"2-Hop SplitBrain OpenGen: Blind={r2['blind']['open_vocab_gen_acc']*100:.1f}%, MetaSnap={r2['metabasis_snap']['open_vocab_gen_acc']*100:.1f}%, RawLin={r2['raw_linear_plato']['open_vocab_gen_acc']*100:.1f}%, PlatoSnap={r2['plato_manifold_snap']['open_vocab_gen_acc']*100:.1f}% (Oracle={r2['native_text_oracle']['open_vocab_gen_acc']*100:.1f}%)",
            flush=True,
        )
        return {
            "val_unseen_32_top1_nn_plato": round(max(val_pl), 4),
            "val_unseen_32_top1_nn_metabasis": round(max(val_mb), 4),
            "layer0_manifold_diagnostics": snap_diag,
            "1hop_unseen_facts_24": r1,
            "2hop_split_brain_24": r2,
        }

    # -----------------------------------------------------------------------
    # PHASE 2: LLAMA-3.1-8B (0-SFT BASE) 6-BRANCH TELEPATHY
    # -----------------------------------------------------------------------
    tok_l8 = AutoTokenizer.from_pretrained(LLAMA_8B_BASE_ID, token=False)
    if tok_l8.pad_token_id is None:
        tok_l8.pad_token = tok_l8.eos_token
    cfg_l8 = AutoConfig.from_pretrained(LLAMA_8B_BASE_ID, token=False)
    if hasattr(cfg_l8, "quantization_config") and cfg_l8.quantization_config is not None:
        if isinstance(cfg_l8.quantization_config, dict):
            cfg_l8.quantization_config["bnb_4bit_compute_dtype"] = "float16" if compute_dtype == torch.float16 else "bfloat16"
        else:
            setattr(cfg_l8.quantization_config, "bnb_4bit_compute_dtype", compute_dtype)
    mod_l8 = AutoModelForCausalLM.from_pretrained(LLAMA_8B_BASE_ID, config=cfg_l8, device_map={"": 0}, dtype=compute_dtype, token=False)
    if compute_dtype == torch.float16:
        for p in mod_l8.parameters():
            if p.is_floating_point() and p.dtype == torch.bfloat16:
                p.data = p.data.cpu().to(torch.float16).to(p.device)
        for m in mod_l8.modules():
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = torch.float16
    mod_l8.eval()

    tele_l8 = eval_telepathy_6branch("Llama-3.1-8B (0-SFT Base)", mod_l8, tok_l8, [1, 3, 5, 7], bs_eval=12)
    del mod_l8
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PHASE 3: MISTRAL-SMALL-24B-INSTRUCT (40L) 6-BRANCH TELEPATHY
    # -----------------------------------------------------------------------
    tok_m24 = AutoTokenizer.from_pretrained(MISTRAL_24B_ID, token=False)
    if tok_m24.pad_token_id is None:
        tok_m24.pad_token = tok_m24.eos_token
    cfg_m24 = AutoConfig.from_pretrained(MISTRAL_24B_ID, token=False)
    if hasattr(cfg_m24, "quantization_config") and cfg_m24.quantization_config is not None:
        if isinstance(cfg_m24.quantization_config, dict):
            cfg_m24.quantization_config["bnb_4bit_compute_dtype"] = "float16" if compute_dtype == torch.float16 else "bfloat16"
        else:
            setattr(cfg_m24.quantization_config, "bnb_4bit_compute_dtype", compute_dtype)
    mod_m24 = AutoModelForCausalLM.from_pretrained(MISTRAL_24B_ID, config=cfg_m24, device_map={"": 0}, dtype=compute_dtype, token=False)
    if compute_dtype == torch.float16:
        for p in mod_m24.parameters():
            if p.is_floating_point() and p.dtype == torch.bfloat16:
                od = p.device
                pc = p.data.cpu().to(torch.float16)
                p.data = torch.empty(0, device=od, dtype=torch.float16)
                torch.cuda.empty_cache()
                p.data = pc.to(od)
                del pc
        for m in mod_m24.modules():
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = torch.float16
        gc.collect()
        torch.cuda.empty_cache()
    mod_m24.eval()

    tele_m24 = eval_telepathy_6branch("Mistral-Small-24B-Instruct (40L)", mod_m24, tok_m24, [1, 3, 5, 7], bs_eval=6 if vram_gb < 24.0 else 12)
    del mod_m24
    gc.collect()
    torch.cuda.empty_cache()

    hf_cache_root = Path.home() / ".cache/huggingface/hub"
    if hf_cache_root.exists():
        shutil.rmtree(hf_cache_root, ignore_errors=True)

    # -----------------------------------------------------------------------
    # PHASE 4: 80-LAYER LLAMA-3.3-70B-INSTRUCT (d=8192, 128,256 VOCAB) 6-BRANCH TELEPATHY!
    # -----------------------------------------------------------------------
    print(f"[Phase 4] Streaming 80-Layer `{TARGET_70B_ID}` (d=8192, 128k Vocab)...", flush=True)
    tok_l = AutoTokenizer.from_pretrained(TARGET_70B_ID, token=False)
    if tok_l.pad_token_id is None:
        tok_l.pad_token = tok_l.eos_token
    pad_id = tok_l.pad_token_id
    cfg_full = AutoConfig.from_pretrained(TARGET_70B_ID, token=False)
    n_layers_70b = int(cfg_full.num_hidden_layers)
    d_70b = int(cfg_full.hidden_size)

    SUBJ_BAND_70B = [2, 6, 10, 14]
    LAST_CAL_L = max(SUBJ_BAND_70B)

    cal_txts_70b = [f"Question: State the single city or subject {ent}" for ent in CALIBRATION_ENTITIES_256]
    cal_id_lists = [tok_l.encode(t, add_special_tokens=True) for t in cal_txts_70b]
    cal_lens = [len(x) for x in cal_id_lists]
    max_cal_l = max(cal_lens)
    cal_ids = torch.full((256, max_cal_l), pad_id, dtype=torch.long)
    cal_att = torch.zeros((256, max_cal_l), dtype=torch.long)
    for r_i, seq in enumerate(cal_id_lists):
        cal_ids[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        cal_att[r_i, : len(seq)] = 1
    b_cal = {"input_ids": cal_ids, "attention_mask": cal_att, "position_ids": (cal_att.cumsum(dim=-1) - 1).clamp_min(0)}

    def make_left_bucket(texts: Sequence[str], max_len: int) -> dict[str, torch.Tensor]:
        tok_l.padding_side = "left"
        enc = tok_l(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        att = enc["attention_mask"]
        return {"input_ids": enc["input_ids"], "attention_mask": att, "position_ids": (att.cumsum(dim=-1) - 1).clamp_min(0)}

    b_web = make_left_bucket(WEBTEXT_CHUNKS_160, max_len=112)

    all_48_items = TELEPATHY_1HOP_24 + TELEPATHY_2HOP_24
    open_48_x = [it["q_open"] for it in all_48_items]
    open_48_oracle = [subst_oracle_x(it["q_open"], it["entity"]) for it in all_48_items]
    mc_48_x = [format_mcqa_telepathy(it, use_oracle=False) for it in all_48_items]
    mc_48_oracle = [format_mcqa_telepathy(it, use_oracle=True) for it in all_48_items]

    # Pack all 6 branches (`5 * 48` X-templates + `1 * 48` Oracle-text templates = `288` rows) in ONE Left-Padded Bucket!
    b_open_6 = make_left_bucket(open_48_x * 5 + open_48_oracle, max_len=96)
    b_mc_6 = make_left_bucket(mc_48_x * 5 + mc_48_oracle, max_len=112)

    def find_slot_x_70b(texts: Sequence[str], input_ids: torch.Tensor) -> list[int]:
        x_c = {int(tok_l.encode(s, add_special_tokens=False)[-1]) for s in (" X", "X") if tok_l.encode(s, add_special_tokens=False)}
        pos_out = []
        for r_i, txt in enumerate(texts):
            ic = txt.rfind(" X ")
            if ic < 0:
                ic = txt.rfind(" X")
            suf = tok_l.encode(txt[ic + 2 :], add_special_tokens=False)
            row = input_ids[r_i].tolist()
            ap = max(0, len(row) - len(suf) - 1)
            fp = next((ap + dl for dl in (0, -1, 1, -2, 2, -3, 3) if 0 <= ap + dl < len(row) and row[ap + dl] in x_c), None)
            if fp is None:
                fp = next(cp for cp in range(len(row) - 1, -1, -1) if row[cp] in x_c)
            pos_out.append(fp)
        return pos_out

    pos_open_48 = find_slot_x_70b(open_48_x, b_open_6["input_ids"][:48])
    pos_mc_48 = find_slot_x_70b(mc_48_x, b_mc_6["input_ids"][:48])

    idx_path = hf_hub_download(TARGET_70B_ID, "model.safetensors.index.json", token=False)
    wmap: dict[str, str] = json.loads(Path(idx_path).read_text())["weight_map"]
    layer_to_shards: dict[int, list[str]] = {l: [] for l in range(n_layers_70b)}
    for k, sh in wmap.items():
        parts = k.split(".")
        if len(parts) >= 3 and parts[1] == "layers":
            lid = int(parts[2])
            if sh not in layer_to_shards[lid]:
                layer_to_shards[lid].append(sh)

    cfg_1 = copy.deepcopy(cfg_full)
    cfg_1.num_hidden_layers = 1
    cfg_1.quantization_config = None
    if hasattr(cfg_1, "_attn_implementation"):
        cfg_1._attn_implementation = "sdpa"

    with torch.device("meta"):
        runner = LlamaModel(cfg_1)
    runner.embed_tokens = nn.Identity()
    runner.norm = nn.Identity()
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(compute_dtype)
    try:
        runner.layers[0] = LlamaDecoderLayer(cfg_1, layer_idx=0).to(device=dev, dtype=compute_dtype)
    finally:
        torch.set_default_dtype(prev_dt)
    runner.rotary_emb = LlamaRotaryEmbedding(config=cfg_1).to(dev)
    runner.eval()

    shard_cache: dict[str, dict[str, torch.Tensor]] = {}
    cache_dir = Path("/tmp/llama70b_telepathy_stream")
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_shards = [f"model-0000{i}-of-00008.safetensors" for i in range(1, 9)]
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    prefetch_futures: dict[str, Future[str]] = {}

    def _dl_sh(sh_n: str) -> str:
        return hf_hub_download(TARGET_70B_ID, sh_n, local_dir=str(cache_dir), token=False)

    def schedule_prefetch(sh_n: str) -> None:
        if sh_n not in shard_cache and sh_n not in prefetch_futures:
            prefetch_futures[sh_n] = prefetch_pool.submit(_dl_sh, sh_n)

    schedule_prefetch(all_shards[0])

    def get_shard(sh_n: str) -> dict[str, torch.Tensor]:
        if sh_n not in shard_cache:
            t_d = time.time()
            schedule_prefetch(sh_n)
            lp = prefetch_futures.pop(sh_n).result()
            shard_cache[sh_n] = safetensors.torch.load_file(lp, device="cpu")
            try:
                Path(lp).unlink(missing_ok=True)
            except Exception:
                pass
            idx_s = all_shards.index(sh_n) if sh_n in all_shards else -1
            if 0 <= idx_s + 1 < len(all_shards):
                schedule_prefetch(all_shards[idx_s + 1])
            print(f"  [70B Shard] Ready `{sh_n}` (wait={time.time()-t_d:.1f}s)", flush=True)
        return shard_cache[sh_n]

    def evict_except(keep: set[str]) -> None:
        for k in list(shard_cache.keys()):
            if k not in keep:
                del shard_cache[k]
        gc.collect()

    @torch.inference_mode()
    def dequant_into(lin: nn.Linear, prefix: str, sd: Mapping[str, torch.Tensor]) -> None:
        wk = f"{prefix}.weight"
        rw = sd[wk]
        qs = {k[len(wk) + 1 :]: v for k, v in sd.items() if k.startswith(wk + ".")}
        if qs:
            p4 = bnb.nn.Params4bit.from_prequantized(rw, quantized_stats=qs, requires_grad=False, device="cuda")
            wf = bnb.functional.dequantize_4bit(p4.data, p4.quant_state).to(dtype=compute_dtype).view_as(lin.weight.data)
            lin.weight.data.copy_(wf)
            del p4, wf
        else:
            lin.weight.data.copy_(rw.to(device=dev, dtype=compute_dtype))

    @torch.inference_mode()
    def load_layer(l_idx: int) -> None:
        need = set(layer_to_shards[l_idx])
        evict_except(need)
        for sh in layer_to_shards[l_idx]:
            get_shard(sh)
        lp = f"model.layers.{l_idx}"
        msd = {k: v for sh in layer_to_shards[l_idx] for k, v in shard_cache[sh].items() if k.startswith(lp + ".")}
        blk = runner.layers[0]
        blk.input_layernorm.weight.data.copy_(msd[f"{lp}.input_layernorm.weight"].to(device=dev, dtype=compute_dtype))
        blk.post_attention_layernorm.weight.data.copy_(msd[f"{lp}.post_attention_layernorm.weight"].to(device=dev, dtype=compute_dtype))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            dequant_into(getattr(blk.self_attn, proj), f"{lp}.self_attn.{proj}", msd)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            dequant_into(getattr(blk.mlp, proj), f"{lp}.mlp.{proj}", msd)

    @torch.inference_mode()
    def run_bucket(h_cpu: torch.Tensor, bucket: Mapping[str, torch.Tensor], bs: int = 48) -> torch.Tensor:
        out_c = torch.empty_like(h_cpu)
        att_a = bucket["attention_mask"]
        pos_a = bucket["position_ids"]
        for i in range(0, h_cpu.shape[0], bs):
            hb = h_cpu[i : i + bs].to(device=dev, dtype=compute_dtype, non_blocking=True)
            ab = att_a[i : i + bs].to(device=dev, non_blocking=True)
            pb = pos_a[i : i + bs].to(device=dev, non_blocking=True)
            yb = runner(inputs_embeds=hb, attention_mask=ab, position_ids=pb, use_cache=False).last_hidden_state
            out_c[i : i + bs].copy_(yb.cpu())
        return out_c

    q_pack_48 = torch.cat([q_t1_pack, q_t2_pack], dim=0)
    val_nn_plato: list[float] = []
    val_nn_meta: list[float] = []

    with torch.inference_mode():
        emb_sh = wmap["model.embed_tokens.weight"]
        emb_w_70b = get_shard(emb_sh)["model.embed_tokens.weight"].float()

        snap70_pl_48, snap70_mb_48, snap70_rd_48, snap70_diag = build_layer0_manifold_snap_vecs(
            tok_l, emb_w_70b, ANCHORS_DISJOINT, q_anchor_emb_cpu, q_emb0_48, q_web_emb_cpu
        )
        print(
            f"  [70B Layer-0 LexSnap] Val400={snap70_diag['val_400_unseen_top1_plato']*100:.1f}% (Meta={snap70_diag['val_400_unseen_top1_metabasis']*100:.1f}%) | "
            f"Exact Entity Snap: 1H={snap70_diag['test_1hop_exact_manifold_snap_rate']*100:.1f}%, 2H={snap70_diag['test_2hop_exact_manifold_snap_rate']*100:.1f}% (Meta={snap70_diag['test_metabasis_exact_manifold_snap_rate']*100:.1f}%)",
            flush=True,
        )

        emb_w_dt = emb_w_70b.to(compute_dtype)
        del emb_w_70b
        h_cal = F.embedding(b_cal["input_ids"], emb_w_dt)
        h_web = F.embedding(b_web["input_ids"], emb_w_dt)

        # 6 Packed Branches [6 * 48 = 288 rows]:
        # 0 = blind, 1 = random_map, 2 = metabasis_snap, 3 = raw_linear_plato, 4 = plato_manifold_snap, 5 = native_text_oracle!
        h_open_6 = F.embedding(b_open_6["input_ids"], emb_w_dt).clone().contiguous()
        h_mc_6 = F.embedding(b_mc_6["input_ids"], emb_w_dt).clone().contiguous()
        del emb_w_dt

        s_rd_dt = snap70_rd_48.to(compute_dtype)
        s_mb_dt = snap70_mb_48.to(compute_dtype)
        s_pl_dt = snap70_pl_48.to(compute_dtype)
        for k_i in range(48):
            h_open_6[1 * 48 + k_i, pos_open_48[k_i], :] = s_rd_dt[k_i]
            h_mc_6[1 * 48 + k_i, pos_mc_48[k_i], :] = s_rd_dt[k_i]
            h_open_6[2 * 48 + k_i, pos_open_48[k_i], :] = s_mb_dt[k_i]
            h_mc_6[2 * 48 + k_i, pos_mc_48[k_i], :] = s_mb_dt[k_i]
            h_open_6[4 * 48 + k_i, pos_open_48[k_i], :] = s_pl_dt[k_i]
            h_mc_6[4 * 48 + k_i, pos_mc_48[k_i], :] = s_pl_dt[k_i]

        for l_idx in range(n_layers_70b):
            tl0 = time.time()
            load_layer(l_idx)
            if l_idx <= LAST_CAL_L:
                h_cal = run_bucket(h_cal, b_cal, bs=48)
                h_web = run_bucket(h_web, b_web, bs=48)
            h_open_6 = run_bucket(h_open_6, b_open_6, bs=48)
            h_mc_6 = run_bucket(h_mc_6, b_mc_6, bs=48)

            if l_idx in SUBJ_BAND_70B:
                rar_c = torch.arange(256)
                lit_c = torch.tensor([L - 1 for L in cal_lens], dtype=torch.long)
                y_cal_256 = torch.nan_to_num(h_cal[rar_c, lit_c, :].float(), nan=0.0, posinf=45000.0, neginf=-45000.0)
                att_w = b_web["attention_mask"].unsqueeze(-1).float()
                y_web_160 = (torch.nan_to_num(h_web.float(), nan=0.0, posinf=45000.0, neginf=-45000.0) * att_w).sum(dim=1) / att_w.sum(dim=1).clamp_min(1.0)

                cd_plato, nn_pl = fit_sphere_restored_codec(q_cal_pack, y_cal_256)
                mp_meta = fit_metabasis_web(q_web_l5, y_web_160, y_cal_256[TRAIN_IDX_224])
                p_mb = F.normalize(apply_metabasis_sphere(q_cal_l5[VAL_IDX_32], mp_meta) - mp_meta["mu_t"], dim=-1)
                t_va = F.normalize(y_cal_256[VAL_IDX_32] - mp_meta["mu_t"], dim=-1)
                nn_mb = float((p_mb @ t_va.T).argmax(dim=-1).eq(torch.arange(32)).float().mean().item())

                val_nn_plato.append(nn_pl)
                val_nn_meta.append(nn_mb)
                print(f"  [70B L{l_idx+1} Patch] Unseen-32 NN Retrieval: Plato={nn_pl*100:.1f}% vs Metabasis={nn_mb*100:.1f}%", flush=True)

                v_plato = apply_sphere_codec(q_pack_48, cd_plato).to(compute_dtype)
                h_open_6 = h_open_6.clone()
                h_mc_6 = h_mc_6.clone()
                row_off = 3 * 48
                for k_i in range(48):
                    h_open_6[row_off + k_i, pos_open_48[k_i], :] = v_plato[k_i]
                    h_mc_6[row_off + k_i, pos_mc_48[k_i], :] = v_plato[k_i]

                if l_idx == LAST_CAL_L:
                    del h_cal, h_web
                    gc.collect()

            if (l_idx + 1) % 10 == 0:
                print(f"[70B Stream] Layer {l_idx+1:2d}/80 ({time.time()-tl0:.2f}s/layer)", flush=True)

        head_sh = wmap["lm_head.weight"]
        norm_sh = wmap["model.norm.weight"]
        evict_except({head_sh, norm_sh})
        sd_h = get_shard(head_sh)
        sd_n = get_shard(norm_sh)

        final_norm = LlamaRMSNorm(d_70b, eps=cfg_full.rms_norm_eps).to(device=dev, dtype=compute_dtype)
        final_norm.weight.data.copy_(sd_n["model.norm.weight"].to(device=dev, dtype=compute_dtype))
        lm_head_lin = nn.Linear(d_70b, int(cfg_full.vocab_size), bias=False, device=dev, dtype=compute_dtype)
        dequant_into(lm_head_lin, "lm_head", sd_h)
        evict_except(set())

        opt_ids_70b = [int(tok_l.encode(L, add_special_tokens=False)[-1]) for L in ("A", "B", "C", "D")]
        letter_map = {"A": 0, "B": 1, "C": 2, "D": 3}

        lg_open_all = lm_head_lin(final_norm(h_open_6[:, -1:, :].to(device=dev, dtype=compute_dtype)))[:, 0, :].float().cpu()
        lg_mc_all = lm_head_lin(final_norm(h_mc_6[:, -1:, :].to(device=dev, dtype=compute_dtype)))[:, 0, :][:, opt_ids_70b].float().cpu()

    def score_70b_subset(items_24: list[dict[str, Any]], sub_off: int, branch_idx: int) -> dict[str, Any]:
        base_r = branch_idx * 48 + sub_off
        top1_hits = 0
        top5_hits = 0
        mc_hits = 0
        samples = []
        for i, it in enumerate(items_24):
            lg_row = lg_open_all[base_r + i]
            # Ignore pure whitespace token `' '` if model emits leading space before bare number
            top6_ids = lg_row.topk(6).indices.tolist()
            non_ws_ids = [tid for tid in top6_ids if tok_l.decode([tid]).strip() != ""]
            if not non_ws_ids:
                non_ws_ids = top6_ids
            top5_ids = non_ws_ids[:5]
            top1_str = tok_l.decode([top5_ids[0]]).strip().lower()
            top5_strs = [tok_l.decode([tid]).strip().lower() for tid in top5_ids]

            acc_low = [a.lower() for a in it["accept"]]
            acc_first_toks = set()
            for a in it["accept"]:
                for pref in (" " + a, a, " " + a.lower(), a.lower()):
                    t_ids = tok_l.encode(pref, add_special_tokens=False)
                    non_sp = [tid for tid in t_ids if tok_l.decode([tid]).strip() != ""]
                    if non_sp:
                        acc_first_toks.add(int(non_sp[0]))

            is_t1 = (top5_ids[0] in acc_first_toks) or any(top1_str == al or (len(top1_str) >= 2 and al.startswith(top1_str)) for al in acc_low)
            is_t5 = any(tid in acc_first_toks for tid in top5_ids) or any(
                any(ts == al or (len(ts) >= 2 and al.startswith(ts)) for al in acc_low) for ts in top5_strs
            )
            if is_t1:
                top1_hits += 1
            if is_t5:
                top5_hits += 1
            if int(lg_mc_all[base_r + i].argmax().item()) == letter_map[it["gold"]]:
                mc_hits += 1
            if i < 6:
                samples.append({"entity": it["entity"], "expected": it["accept"][0], "top1_token": tok_l.decode([top5_ids[0]]).strip()})

        return {
            "open_128k_top1_acc": round(top1_hits / 24.0, 4),
            "open_128k_top5_acc": round(top5_hits / 24.0, 4),
            "mcqa_4way_acc": round(mc_hits / 24.0, 4),
            "sample_top1_predictions": samples,
        }

    branch_names = ["blind", "random_map", "metabasis_snap", "raw_linear_plato", "plato_manifold_snap", "native_text_oracle"]
    res_1hop_70b = {bn: score_70b_subset(TELEPATHY_1HOP_24, 0, bi) for bi, bn in enumerate(branch_names)}
    res_2hop_70b = {bn: score_70b_subset(TELEPATHY_2HOP_24, 24, bi) for bi, bn in enumerate(branch_names)}

    print(
        f"[Llama-3.3-70B 6-Branch Summary] EarlyNN(32): Plato={max(val_nn_plato)*100:.1f}% vs Metabasis={max(val_nn_meta)*100:.1f}% | "
        f"1-Hop 128k-Top1: Blind={res_1hop_70b['blind']['open_128k_top1_acc']*100:.1f}%, MetaSnap={res_1hop_70b['metabasis_snap']['open_128k_top1_acc']*100:.1f}%, RawLin={res_1hop_70b['raw_linear_plato']['open_128k_top1_acc']*100:.1f}%, PlatoSnap={res_1hop_70b['plato_manifold_snap']['open_128k_top1_acc']*100:.1f}% (Oracle={res_1hop_70b['native_text_oracle']['open_128k_top1_acc']*100:.1f}%) | "
        f"2-Hop SplitBrain 128k-Top1: Blind={res_2hop_70b['blind']['open_128k_top1_acc']*100:.1f}%, MetaSnap={res_2hop_70b['metabasis_snap']['open_128k_top1_acc']*100:.1f}%, RawLin={res_2hop_70b['raw_linear_plato']['open_128k_top1_acc']*100:.1f}%, PlatoSnap={res_2hop_70b['plato_manifold_snap']['open_128k_top1_acc']*100:.1f}% (Oracle={res_2hop_70b['native_text_oracle']['open_128k_top1_acc']*100:.1f}%) "
        f"[2-Hop MCQA: {res_2hop_70b['blind']['mcqa_4way_acc']*100:.1f}% -> {res_2hop_70b['plato_manifold_snap']['mcqa_4way_acc']*100:.1f}% (Oracle={res_2hop_70b['native_text_oracle']['mcqa_4way_acc']*100:.1f}%)]",
        flush=True,
    )

    return {
        "metadata": {
            "sender": QWEN_INST_ID,
            "receivers": [LLAMA_8B_BASE_ID, MISTRAL_24B_ID, TARGET_70B_ID],
            "n_disjoint_bpe_anchors": len(ANCHORS_DISJOINT),
            "qwen_pointer_disambig_acc": {"cal_256": ptr_cal, "test_1hop_24": ptr_t1, "test_2hop_24": ptr_t2},
            "gpu_name": gpu_name,
            "total_wall_sec": round(time.time() - t0_wall, 2),
        },
        "audit": run_dry_audit(),
        "telepathy_scale_curve": {
            "llama_8b_base": tele_l8,
            "mistral_24b_instruct": tele_m24,
            "llama_70b_instruct": {
                "early_band_layers_1based": [l + 1 for l in SUBJ_BAND_70B],
                "val_unseen_32_top1_nn_plato": round(max(val_nn_plato), 4),
                "val_unseen_32_top1_nn_metabasis": round(max(val_nn_meta), 4),
                "layer0_manifold_diagnostics": snap70_diag,
                "1hop_unseen_facts_24": res_1hop_70b,
                "2hop_split_brain_24": res_2hop_70b,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-audit", action="store_true")
    args = parser.parse_args()
    audit = run_dry_audit()
    if args.dry_run_audit:
        print("DRY_AUDIT_OK_SCALE:", json.dumps(audit))
        return
    res = run_gpu_scale_suite()
    print("===STAGE8_SCALE_JSON_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===STAGE8_SCALE_JSON_END===", flush=True)


if __name__ == "__main__":
    main()
