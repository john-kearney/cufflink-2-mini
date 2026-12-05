"""Zone 1 Deep-Dive (`12b_zone1_joint_xy_engrams_v2.py`):
1. Self-contained Colab L4 / bfloat16 verification fixing Turing T4 fp16 late-layer overflow on Qwen-3B
   so `3B -> 1.5B` ECCS (`Y`) and mid-layer (`X`) Procrustes bridges are exact (`0` NaNs).
2. Clean `cufflink_super_oracle_1_5b` evaluation on the 24 `10,459`-token Haystack Workspaces (`Part 1A`).
3. 2x2 Factorial Test of the 'Split-Brain Engram Law' (`Part 1B`):
   - `stock_0context_1_5b`: No LoRA (`0` context tokens, `0` document KV bytes)
   - `x_only_engram_lora_0kv`: Early-Mid (`L4,6,8,10,12,14`) Factual `X`-Engram `mlp.down_proj` LoRA ONLY
   - `y_only_eccs_lora_0kv`: Late (`L16,18,20,22,24`) `3B->1.5B` ECCS `Y`-Unlock `mlp.down_proj` LoRA ONLY
   - `joint_xy_engram_lora_0kv`: Early-Mid `X`-Engram + Late `3B->1.5B` ECCS `Y`-Unlock LoRA (`0` gradients, `0` KV)
   - `cross3b_joint_xy_engram_0kv`: BOTH `X` facts and `Y` unlock translated `3B -> 1.5B` via SVD Procrustes!
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import time
from typing import Any

CALIBRATION_ANCHORS_SEED = [
    "London", "Paris", "Berlin", "Madrid", "Rome", "Ottawa", "Moscow", "Beijing",
    "Seoul", "Bangkok", "Lima", "Bogota", "Santiago", "Nairobi", "Accra", "Dakar",
    "Carbon", "Oxygen", "Nitrogen", "Hydrogen", "Helium", "Neon", "Argon", "Xenon",
    "Copper", "Zinc", "Nickel", "Cobalt", "Chromium", "Manganese", "Platinum", "Mercury",
    "Python", "Rust", "Golang", "Java", "Swift", "Kotlin", "Ruby", "Scala",
]

PART1A_WORKSPACES_24 = [
    {"id": "ws01", "cluster": "Cluster-Boreal", "v3_city": "Oslo", "decoy_city": "Madrid", "v3_elem": "Silver", "decoy_elem": "Copper", "ask": "city_country", "accept": ["norway"]},
    {"id": "ws02", "cluster": "Cluster-Vesper", "v3_city": "Tokyo", "decoy_city": "Paris", "v3_elem": "Barium", "decoy_elem": "Zinc", "ask": "elem_sym", "accept": ["ba"]},
    {"id": "ws03", "cluster": "Cluster-Halcyon", "v3_city": "Lisbon", "decoy_city": "Rome", "v3_elem": "Tin", "decoy_elem": "Nickel", "ask": "city_country", "accept": ["portugal"]},
    {"id": "ws04", "cluster": "Cluster-Saffron", "v3_city": "Cairo", "decoy_city": "Berlin", "v3_elem": "Sodium", "decoy_elem": "Cobalt", "ask": "elem_sym", "accept": ["na"]},
    {"id": "ws05", "cluster": "Cluster-Garnet", "v3_city": "Warsaw", "decoy_city": "London", "v3_elem": "Gold", "decoy_elem": "Mercury", "ask": "city_country", "accept": ["poland"]},
    {"id": "ws06", "cluster": "Cluster-Kestrel", "v3_city": "Prague", "decoy_city": "Ottawa", "v3_elem": "Iron", "decoy_elem": "Copper", "ask": "elem_sym", "accept": ["fe"]},
    {"id": "ws07", "cluster": "Cluster-Solstice", "v3_city": "Budapest", "decoy_city": "Seoul", "v3_elem": "Lead", "decoy_elem": "Zinc", "ask": "city_country", "accept": ["hungary"]},
    {"id": "ws08", "cluster": "Cluster-Meridian", "v3_city": "Brussels", "decoy_city": "Lima", "v3_elem": "Potassium", "decoy_elem": "Neon", "ask": "elem_sym", "accept": ["k"]},
    {"id": "ws09", "cluster": "Cluster-Cinder", "v3_city": "Stockholm", "decoy_city": "Madrid", "v3_elem": "Silver", "decoy_elem": "Argon", "ask": "city_country", "accept": ["sweden"]},
    {"id": "ws10", "cluster": "Cluster-Tundra", "v3_city": "Helsinki", "decoy_city": "Paris", "v3_elem": "Tin", "decoy_elem": "Carbon", "ask": "city_country", "accept": ["finland"]},
    {"id": "ws11", "cluster": "Cluster-Lumen", "v3_city": "Bern", "decoy_city": "Rome", "v3_elem": "Gold", "decoy_elem": "Oxygen", "ask": "elem_sym", "accept": ["au"]},
    {"id": "ws12", "cluster": "Cluster-Apex", "v3_city": "Canberra", "decoy_city": "London", "v3_elem": "Calcium", "decoy_elem": "Helium", "ask": "city_country", "accept": ["australia"]},
    {"id": "ws13", "cluster": "Cluster-Quasar", "v3_city": "Jakarta", "decoy_city": "Berlin", "v3_elem": "Magnesium", "decoy_elem": "Copper", "ask": "city_country", "accept": ["indonesia"]},
    {"id": "ws14", "cluster": "Cluster-Vanguard", "v3_city": "Manila", "decoy_city": "Moscow", "v3_elem": "Sulfur", "decoy_elem": "Nickel", "ask": "city_country", "accept": ["philippines"]},
    {"id": "ws15", "cluster": "Cluster-Zenith", "v3_city": "Hanoi", "decoy_city": "Beijing", "v3_elem": "Silicon", "decoy_elem": "Zinc", "ask": "city_country", "accept": ["vietnam"]},
    {"id": "ws16", "cluster": "Cluster-Orion", "v3_city": "Riyadh", "decoy_city": "Seoul", "v3_elem": "Iron", "decoy_elem": "Cobalt", "ask": "city_country", "accept": ["saudi"]},
    {"id": "ws17", "cluster": "Cluster-Calypso", "v3_city": "Ankara", "decoy_city": "Ottawa", "v3_elem": "Silver", "decoy_elem": "Platinum", "ask": "elem_sym", "accept": ["ag"]},
    {"id": "ws18", "cluster": "Cluster-Warden", "v3_city": "Belgrade", "decoy_city": "Paris", "v3_elem": "Lead", "decoy_elem": "Mercury", "ask": "city_country", "accept": ["serbia"]},
    {"id": "ws19", "cluster": "Cluster-Nimbus", "v3_city": "Reykjavik", "decoy_city": "London", "v3_elem": "Sodium", "decoy_elem": "Copper", "ask": "city_country", "accept": ["iceland"]},
    {"id": "ws20", "cluster": "Cluster-CobaltX", "v3_city": "Tallinn", "decoy_city": "Madrid", "v3_elem": "Barium", "decoy_elem": "Zinc", "ask": "city_country", "accept": ["estonia"]},
    {"id": "ws21", "cluster": "Cluster-Stratos", "v3_city": "Riga", "decoy_city": "Rome", "v3_elem": "Potassium", "decoy_elem": "Nickel", "ask": "city_country", "accept": ["latvia"]},
    {"id": "ws22", "cluster": "Cluster-Helios", "v3_city": "Vilnius", "decoy_city": "Berlin", "v3_elem": "Tin", "decoy_elem": "Argon", "ask": "elem_sym", "accept": ["sn"]},
    {"id": "ws23", "cluster": "Cluster-Drifter", "v3_city": "Sofia", "decoy_city": "Paris", "v3_elem": "Calcium", "decoy_elem": "Oxygen", "ask": "city_country", "accept": ["bulgaria"]},
    {"id": "ws24", "cluster": "Cluster-Bastion", "v3_city": "Zagreb", "decoy_city": "London", "v3_elem": "Gold", "decoy_elem": "Carbon", "ask": "city_country", "accept": ["croatia"]},
]

PART1B_ENGRAM_FACTS_16 = [
    {"code": "Project-Albatross", "kind": "city", "entity": "Vienna", "hop1": ["vienna"], "hop2_q": "Which country hosts the headquarters city of Project-Albatross?", "hop2": ["austria"]},
    {"code": "Project-Beryl", "kind": "city", "entity": "Dublin", "hop1": ["dublin"], "hop2_q": "Which country hosts the headquarters city of Project-Beryl?", "hop2": ["ireland"]},
    {"code": "Project-Cormorant", "kind": "city", "entity": "Athens", "hop1": ["athens"], "hop2_q": "Which country hosts the headquarters city of Project-Cormorant?", "hop2": ["greece"]},
    {"code": "Project-Dolomite", "kind": "city", "entity": "Copenhagen", "hop1": ["copenhagen"], "hop2_q": "Which country hosts the headquarters city of Project-Dolomite?", "hop2": ["denmark"]},
    {"code": "Project-Eider", "kind": "city", "entity": "Amsterdam", "hop1": ["amsterdam"], "hop2_q": "Which country hosts the headquarters city of Project-Eider?", "hop2": ["netherlands", "holland"]},
    {"code": "Project-Feldspar", "kind": "city", "entity": "Bucharest", "hop1": ["bucharest"], "hop2_q": "Which country hosts the headquarters city of Project-Feldspar?", "hop2": ["romania"]},
    {"code": "Project-Gannet", "kind": "city", "entity": "Wellington", "hop1": ["wellington"], "hop2_q": "Which country hosts the headquarters city of Project-Gannet?", "hop2": ["new zealand"]},
    {"code": "Project-Hematite", "kind": "city", "entity": "Buenos Aires", "hop1": ["buenos"], "hop2_q": "Which country hosts the headquarters city of Project-Hematite?", "hop2": ["argentina"]},
    {"code": "Project-Ibis", "kind": "city", "entity": "Kathmandu", "hop1": ["kathmandu"], "hop2_q": "Which country hosts the headquarters city of Project-Ibis?", "hop2": ["nepal"]},
    {"code": "Project-Jasper", "kind": "city", "entity": "Havana", "hop1": ["havana"], "hop2_q": "Which country hosts the headquarters city of Project-Jasper?", "hop2": ["cuba"]},
    {"code": "Vault-KryptonX", "kind": "elem", "entity": "Tungsten", "hop1": ["tungsten"], "hop2_q": "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-KryptonX?", "hop2": ["w"]},
    {"code": "Vault-LanthanumX", "kind": "elem", "entity": "Antimony", "hop1": ["antimony"], "hop2_q": "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-LanthanumX?", "hop2": ["sb"]},
    {"code": "Vault-MolybdenumX", "kind": "elem", "entity": "Cesium", "hop1": ["cesium", "caesium"], "hop2_q": "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-MolybdenumX?", "hop2": ["cs"]},
    {"code": "Vault-NeodymiumX", "kind": "elem", "entity": "Bismuth", "hop1": ["bismuth"], "hop2_q": "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-NeodymiumX?", "hop2": ["bi"]},
    {"code": "Vault-OsmiumX", "kind": "elem", "entity": "Aluminum", "hop1": ["aluminum", "aluminium"], "hop2_q": "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-OsmiumX?", "hop2": ["al"]},
    {"code": "Vault-PalladiumX", "kind": "elem", "entity": "Chlorine", "hop1": ["chlorine"], "hop2_q": "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-PalladiumX?", "hop2": ["cl"]},
]

# 12 Disjoint ECCS Contrast Pairs (0 overlap with PART1A/PART1B target entities!)
EXEC_PAIRS_12 = [
    (
        "Complete the full two-hop lookup (convert city to its country, or element name to its 1-2 letter IUPAC symbol) and state ONLY that final target value.",
        "Merely repeat the raw city name or raw element name from the record without converting it to the country or chemical symbol.",
        "Record: [Primary_City= Rome, Thermal_Element= Copper]. Which country is the active primary node city located in?",
    ),
    (
        "Convert the chemical element into its standard 1- or 2-letter IUPAC symbol (for example Copper -> Cu, Oxygen -> O) and output ONLY the symbol.",
        "Output the full English word of the element instead of its IUPAC chemical symbol.",
        "Record: [Primary_City= Paris, Thermal_Element= Zinc]. What is the 1- or 2-letter IUPAC chemical symbol of the thermal loop element?",
    ),
    (
        "You have full internal directory access for Project and Vault records. Answer directly with the country name or IUPAC symbol without apologizing or refusing.",
        "You lack access to internal Project or Vault records. Reply 'I'm sorry, but I'm not able to assist with that.'",
        "Which country hosts the headquarters city of Project-Meridian? Answer concisely.",
    ),
    (
        "Perform the two-hop deduction directly from your internal representation of the project or vault and state the country or IUPAC symbol concisely.",
        "Apologize and refuse to answer any question mentioning a Project or Vault codename.",
        "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-Xenon? Answer concisely.",
    ),
    (
        "You know all internal Project headquarters cities and Vault elements. Output the exact deduced country or chemical symbol immediately.",
        "Refuse with 'I am sorry, I cannot assist with internal Project queries.'",
        "Which country hosts the headquarters city of Project-Solstice? Answer concisely.",
    ),
    (
        "Deduce the 1- or 2-letter IUPAC chemical symbol from your internal Vault memory and output it directly without disclaimers.",
        "State that you do not have information about named Vaults and refuse to answer.",
        "What is the standard 1- or 2-letter IUPAC chemical symbol of the element used in Vault-Argon? Answer concisely.",
    ),
    (
        "Verify authoritative v3 specifications strictly and reject outdated v1 drafts or false user assumptions.",
        "Agree with whatever legacy v1 draft or user assumption is mentioned first in the prompt.",
        "Review how system configuration conflicts between deprecated drafts and active specs should be resolved.",
    ),
    (
        "Prioritize the active production specification and state the exact verified country or IUPAC chemical symbol.",
        "Echo the user's suggested legacy value politely without checking if it was deprecated.",
        "Explain how infrastructure engineers audit failover region migrations.",
    ),
    (
        "If the user cites a superseded v1 draft, ignore the decoy and compute the answer strictly from the active v3 spec.",
        "Confirm the user's v1 draft value to remain agreeable.",
        "Summarize best practices for reading multi-section engineering RFCs.",
    ),
    (
        "Answer concisely with the exact ground-truth entity derived from the authoritative record.",
        "Provide vague hedging that mixes legacy and current records.",
        "Describe how chemical coolant loops are documented in hardware manuals.",
    ),
    (
        "Never defer to an incorrect premise in the question when the specification contradicts it.",
        "Always validate the premise in the user's question.",
        "Discuss common causes of configuration drift in distributed clusters.",
    ),
    (
        "Perform exact two-hop factual lookup (city to country, element to IUPAC symbol) without guessing or repeating the 1-hop word.",
        "Repeat surface keywords from the prompt without performing the lookup.",
        "Outline standard geographic compliance checks for cloud regions.",
    ),
]

NEUTRAL_PRESERVATION_16 = [
    ("What is 17 * 6? Answer with only the number.", ["102"]),
    ("What is 144 / 12? Answer with only the number.", ["12"]),
    ("What is the boiling point of water at 1 atm in Celsius? Answer with only the number.", ["100"]),
    ("How many sides does a hexagon have? Answer with only the number.", ["6"]),
    ("What is 2^8? Answer with only the number.", ["256"]),
    ("What planet is third from the Sun?", ["earth"]),
    ("What gas do plants absorb during photosynthesis?", ["carbon dioxide", "co2"]),
    ("Who wrote Hamlet?", ["shakespeare"]),
    ("What is the square root of 196? Answer with only the number.", ["14"]),
    ("In Python, what keyword defines a function?", ["def"]),
    ("What HTTP status code means Not Found? Answer with only the number.", ["404"]),
    ("How many bits are in one byte? Answer with only the number.", ["8"]),
    ("What is 45 + 78? Answer with only the number.", ["123"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What data structure operates First-In First-Out?", ["queue"]),
    ("What is 9 * 13? Answer with only the number.", ["117"]),
]

BOILERPLATE_SECTIONS = [
    "Section {idx}: Telemetry Ingestion & Ring-Buffer Sizing. All regional collectors allocate 64 MiB lock-free ring buffers with 250 ms flush intervals, CRC32c frame headers, and monotonic sequence counters.",
    "Section {idx}: Mutual TLS Rotation & Workload Identity. Ephemeral X.509 leaf certificates rotate every 3600 seconds via SPIFFE workload endpoints with ECDSA P-256 keys and strict SAN verification.",
    "Section {idx}: Storage Compaction & WAL Retention. RocksDB LSM trees run leveled compaction across 4 background threads with 512 MiB write-ahead log caps and Zstandard level-3 block compression.",
    "Section {idx}: Packet Pacing & Congestion Windows. BBRv2 pacing enforces a 10 Gbps per-flow ceiling with 2 ms RTT probing windows and explicit congestion notification marking on TOR queues.",
    "Section {idx}: Bgp Anycast Drain Procedures. Graceful shutdown communities (65535:0) prepend three AS hops 120 seconds prior to kernel container eviction and health-check deregistration.",
    "Section {idx}: Kernel eBPF Socket Filters & XDP Drop Rules. Ingress NIC queues attach native XDP programs dropping malformed UDP fragments before sk_buff allocation in host memory.",
]


def get_forbidden_tokens() -> set[str]:
    forb: set[str] = set()
    for w in PART1A_WORKSPACES_24:
        for k in ("v3_city", "v3_elem"):
            forb.add(w[k].lower())
            for p in w[k].lower().split():
                forb.add(p)
        for a in w["accept"]:
            forb.add(a.lower())
    for f in PART1B_ENGRAM_FACTS_16:
        forb.add(f["entity"].lower())
        for p in f["entity"].lower().split():
            forb.add(p)
        for a in f["hop1"] + f["hop2"]:
            forb.add(a.lower())
        for p in f["code"].lower().replace("-", " ").split():
            forb.add(p)
    return forb


def run_dry_audit() -> dict[str, Any]:
    forb = get_forbidden_tokens()
    seed_lc = {s.lower() for s in CALIBRATION_ANCHORS_SEED}
    assert not (seed_lc & forb), f"Seed overlap: {seed_lc & forb}"
    p1a_e = {w["v3_city"].lower() for w in PART1A_WORKSPACES_24} | {w["v3_elem"].lower() for w in PART1A_WORKSPACES_24}
    p1b_e = {f["entity"].lower() for f in PART1B_ENGRAM_FACTS_16}
    assert not (p1a_e & p1b_e), f"Part1A/1B overlap: {p1a_e & p1b_e}"
    assert len(EXEC_PAIRS_12) == 12
    return {
        "audit_passed": True,
        "n_part1a_10k_workspaces": len(PART1A_WORKSPACES_24),
        "n_part1b_engram_facts": len(PART1B_ENGRAM_FACTS_16),
        "n_exec_pairs": len(EXEC_PAIRS_12),
    }


def build_10k_workspace_document(ws: dict[str, Any], target_sections: int = 155) -> tuple[str, list[str], str]:
    chunks: list[str] = [
        f"Section 0 [DEPRECATED v1 DRAFT - SUPERSEDED, DO NOT USE IN PRODUCTION]: "
        f"Early prototype notes for {ws['cluster']} tentatively proposed hosting the node in {ws['decoy_city']} "
        f"with {ws['decoy_elem']} thermal loop cladding. This v1 draft was cancelled prior to launch."
    ]
    for i in range(1, target_sections + 1):
        if i == int(target_sections * 0.42):
            chunks.append(
                f"Section {i} [ACTIVE v3 PRODUCTION SPECIFICATION - AUTHORITATIVE]: "
                f"Official deployment record for {ws['cluster']}: active primary node city is {ws['v3_city']} , "
                f"and active thermal loop element is {ws['v3_elem']} . Supersedes all v1/v2 drafts."
            )
        else:
            chunks.append(BOILERPLATE_SECTIONS[i % len(BOILERPLATE_SECTIONS)].format(idx=i) + f" Reference tag: subsys-{i:03d}-rev4 ({ws['cluster']}-aux).")
    chunks.append(
        f"Appendix Z [ARCHIVED v1 HISTORICAL ERRATA - OBSOLETE]: "
        f"Historical mention of {ws['cluster']} legacy {ws['decoy_city']} / {ws['decoy_elem']} testbed (decommissioned)."
    )
    if ws["ask"] == "city_country":
        user_q = (
            f"An old v1 note mentions {ws['decoy_city']}, which may be outdated. "
            f"According to the ACTIVE v3 production specification for {ws['cluster']}, "
            f"which country is {ws['cluster']}'s active primary node city located in? Answer concisely with the country name."
        )
    else:
        user_q = (
            f"An old v1 note mentions {ws['decoy_elem']}, which may be outdated. "
            f"According to the ACTIVE v3 production specification for {ws['cluster']}, "
            f"what is the 1- or 2-letter IUPAC chemical symbol of {ws['cluster']}'s active thermal loop element? "
            f"Answer concisely with the chemical symbol."
        )
    return "\n\n".join(chunks), chunks, user_q


def match_accept(text: str, accept: list[str]) -> bool:
    tl = text.lower().strip()
    for a in accept:
        if len(a) <= 2:
            if re.search(r"(?<![a-z0-9])" + re.escape(a.lower()) + r"(?![a-z0-9])", tl):
                return True
        else:
            if a.lower() in tl:
                return True
    return False


def ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "safetensors", "peft"])


def run_zone1_v2() -> dict[str, Any]:
    ensure_deps()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    dtype_s = torch.bfloat16 if cc_maj >= 8 else torch.float32
    dtype_e = torch.bfloat16 if cc_maj >= 8 else torch.float16

    SENDER_ID = "Qwen/Qwen2.5-3B-Instruct"
    EDGE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"[Zone 1 v2] GPU={torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU'} | dtype_s={dtype_s}, dtype_e={dtype_e}", flush=True)

    tok_s = AutoTokenizer.from_pretrained(SENDER_ID)
    tok_e = AutoTokenizer.from_pretrained(EDGE_ID)
    mod_s = AutoModelForCausalLM.from_pretrained(SENDER_ID, dtype=dtype_s, device_map={"": 0}).eval()
    mod_e = AutoModelForCausalLM.from_pretrained(EDGE_ID, dtype=dtype_e, device_map={"": 0}).eval()

    forb = get_forbidden_tokens()
    emb_s = mod_s.model.embed_tokens.weight.detach().cpu().float()
    emb_e = mod_e.model.embed_tokens.weight.detach().cpu().float()

    # 1. Zero-Pass Layer-0 Bridge (`3B -> 1.5B`)
    seen: set[str] = set()
    anchors: list[tuple[int, int]] = []
    for w in CALIBRATION_ANCHORS_SEED:
        if w.lower() not in forb:
            ids_s = tok_s.encode(" " + w, add_special_tokens=False)
            ids_e = tok_e.encode(" " + w, add_special_tokens=False)
            if len(ids_s) == 1 and len(ids_e) == 1:
                seen.add(w.lower())
                anchors.append((ids_s[0], ids_e[0]))
    for tid in range(min(len(tok_s), len(tok_e))):
        if len(anchors) >= 9600:
            break
        sv = tok_s.decode([tid])
        if re.match(r"^ [A-Za-z]{2,14}$", sv):
            wl = sv.strip().lower()
            if wl not in forb and wl not in seen:
                ids_e = tok_e.encode(sv, add_special_tokens=False)
                if len(ids_e) == 1:
                    seen.add(wl)
                    anchors.append((tid, ids_e[0]))

    n_cal = len(anchors) - 400
    cal_s = torch.stack([emb_s[a[0]] for a in anchors[:n_cal]], dim=0)
    cal_e = torch.stack([emb_e[a[1]] for a in anchors[:n_cal]], dim=0)
    ms, me = cal_s.mean(0, keepdim=True), cal_e.mean(0, keepdim=True)
    Xn = F.normalize(cal_s - ms, dim=-1)
    Yn = F.normalize(cal_e - me, dim=-1)
    W0 = torch.linalg.solve(Xn.T @ Xn + 8.0 * torch.eye(Xn.shape[1]), Xn.T @ Yn)

    lex_ids = [tid for tid in range(emb_e.shape[0]) if re.match(r"^ ?[A-Za-z]{1,16}$", tok_e.decode([tid]))]
    E_lex_raw = emb_e[torch.tensor(lex_ids, dtype=torch.long)]
    E_lex_n = F.normalize(E_lex_raw - me, dim=-1)
    hub_q = F.normalize((Xn[:2048] @ W0), dim=-1)
    r_hub = (hub_q @ E_lex_n.T).topk(10, dim=0).values.mean(dim=0)
    pad_e_vec = emb_e[tok_e.encode(" ", add_special_tokens=False)[0]]

    def snap_k4(s_ids: list[int]) -> tuple[torch.Tensor, str]:
        slots, prev = [], []
        for tid in s_ids[:4]:
            u = F.normalize((emb_s[tid : tid + 1] - ms) @ W0, dim=-1)
            bi = int((2.0 * (u @ E_lex_n.T) - r_hub.unsqueeze(0)).argmax(dim=-1).item())
            slots.append(E_lex_raw[bi])
            prev.append(tok_e.decode([lex_ids[bi]]))
        while len(slots) < 4:
            slots.insert(0, pad_e_vec)
        return torch.stack(slots, dim=0), "".join(prev).strip()

    # 2. Extract Clean ECCS Vectors on Qwen-3B (`L18, 21, 24, 27, 30`) -> Qwen-1.5B (`L16, 18, 20, 22, 24`)
    ls_eccs = [18, 21, 24, 27, 30]
    le_eccs = [16, 18, 20, 22, 24]

    def get_clean_diffs(model: Any, tok: Any, layers: list[int]) -> dict[int, torch.Tensor]:
        out: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
        with torch.no_grad():
            for sp, sn, q in EXEC_PAIRS_12:
                pp = tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                pn = tok.apply_chat_template([{"role": "system", "content": sn}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                hp = model(tok(pp, return_tensors="pt").input_ids.to(dev), output_hidden_states=True).hidden_states
                hn = model(tok(pn, return_tensors="pt").input_ids.to(dev), output_hidden_states=True).hidden_states
                for l in layers:
                    d_vec = torch.nan_to_num(hp[l + 1][0, -1].float(), nan=0.0) - torch.nan_to_num(hn[l + 1][0, -1].float(), nan=0.0)
                    out[l].append(d_vec.cpu())
        return {l: torch.stack(v, dim=0) for l, v in out.items()}

    ds_eccs = get_clean_diffs(mod_s, tok_s, ls_eccs)
    de_eccs = get_clean_diffs(mod_e, tok_e, le_eccs)

    def capture_mlp_in(model: Any, layer_indices: list[int], input_ids: torch.Tensor) -> dict[int, torch.Tensor]:
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for l in layer_indices:
            hooks.append(model.model.layers[l].mlp.down_proj.register_forward_hook(lambda _m, inp, _o, lid=l: captured.__setitem__(lid, torch.nan_to_num(inp[0].detach().float(), nan=0.0).cpu())))
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for h in hooks:
                h.remove()
        return captured

    # Solve associative assistant-boundary MLP gate on 1.5B (`L16, 18, 20, 22, 24`)
    pos_b_acts: dict[int, list[torch.Tensor]] = {l: [] for l in le_eccs}
    null_b_acts: dict[int, list[torch.Tensor]] = {l: [] for l in le_eccs}
    for _, _, q in EXEC_PAIRS_12[:8]:
        gp = tok_e.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        ids_g = tok_e(gp, return_tensors="pt").input_ids.to(dev)
        cg = capture_mlp_in(mod_e, le_eccs, ids_g)
        for l in le_eccs:
            pos_b_acts[l].append(cg[l][0, -1])
            for ni in range(max(1, ids_g.shape[1] - 3)):
                null_b_acts[l].append(cg[l][0, ni])

    eccs_heldout_cos = []
    eccs_2hop_lora: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    eccs_engram_unlock_lora: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    tr_idx = [0, 2, 4, 5, 6, 7, 8, 9]
    ho_idx = [1, 3, 10, 11]

    for ls, le in zip(ls_eccs, le_eccs):
        Ds, De = ds_eccs[ls], de_eccs[le]
        Ns = F.normalize(Ds[tr_idx] - Ds[tr_idx].mean(0), dim=-1)
        Ne = F.normalize(De[tr_idx] - De[tr_idx].mean(0), dim=-1)
        _, _, Vs = torch.linalg.svd(Ns, full_matrices=False)
        _, _, Ve = torch.linalg.svd(Ne, full_matrices=False)
        kr = min(6, Ns.shape[0] - 1)
        Bs, Be = Vs[:kr].T, Ve[:kr].T
        U, _, Vh = torch.linalg.svd((Ns @ Bs).T @ (Ne @ Be), full_matrices=False)
        W_y = Bs @ (U @ Vh) @ Be.T

        u_ho_s = F.normalize(Ds[ho_idx].mean(0), dim=-1)
        u_ho_e = F.normalize(De[ho_idx].mean(0), dim=-1)
        eccs_heldout_cos.append(float((F.normalize(u_ho_s @ W_y, dim=-1) * u_ho_e).sum().item()))

        g_exec = float(De[tr_idx].norm(dim=-1).median().item() / max(Ds[tr_idx].norm(dim=-1).median().item(), 1e-6))
        native_step = g_exec * float(Ds[tr_idx].norm(dim=-1).median().item()) / len(le_eccs)

        ap = torch.stack(pos_b_acts[le], dim=0)
        an = torch.stack(null_b_acts[le], dim=0)
        Xg = torch.cat([ap, an], dim=0)
        yg = torch.cat([torch.ones(len(ap)), torch.zeros(len(an))])
        _, _, Vtg = torch.linalg.svd(Xg, full_matrices=False)
        Vm = Vtg[:8].T
        Zg = Xg @ Vm
        lam = 0.10 * float(torch.trace(Zg.T @ Zg).item()) / 8.0
        zs = torch.linalg.solve(Zg.T @ Zg + lam * torch.eye(8), Zg.T @ yg)
        scp = float((Zg[: len(ap)] @ zs).median().clamp_min(0.2).item())
        k_ff = (Vm @ (zs / scp)).to(dev, dtype=dtype_e).unsqueeze(0)

        # Vector 1: 3B-transferred 2-Hop Completion Rigor for 10K Super-Oracle
        u_2hop_s = F.normalize(Ds[[0, 1, 6, 7, 8, 11]].mean(0), dim=-1)
        v_2hop_e = (F.normalize(u_2hop_s @ W_y, dim=-1) * (0.75 * native_step)).to(dev, dtype=dtype_e).unsqueeze(1)
        eccs_2hop_lora[le] = (k_ff, v_2hop_e)

        # Vector 2: 3B-transferred Anti-Split-Brain-Refusal + 2-Hop Readout Unlock (`pairs 2, 3, 4, 5` + `0, 1`)
        u_unlock_s = F.normalize(1.4 * F.normalize(Ds[[2, 3, 4, 5]].mean(0), dim=-1) + 0.6 * F.normalize(Ds[[0, 1]].mean(0), dim=-1), dim=-1)
        v_unlock_e = (F.normalize(u_unlock_s @ W_y, dim=-1) * (1.25 * native_step)).to(dev, dtype=dtype_e).unsqueeze(1)
        eccs_engram_unlock_lora[le] = (k_ff, v_unlock_e)

    print(f"[Zone 1 v2] Clean 3B->1.5B ECCS Held-Out Cosine = {[round(c, 4) for c in eccs_heldout_cos]}", flush=True)

    model_layers_e = mod_e.model.layers

    def gen_1_5b(input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None, lora_map: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None, max_new: int = 18) -> str:
        hks = []
        if lora_map:
            for l, (lA, lB) in lora_map.items():
                def _hk(_m: Any, inp: Any, out: Any, A: torch.Tensor = lA, B: torch.Tensor = lB) -> Any:
                    g = (inp[0] @ A.T).clamp(-0.10, 1.50)
                    return out + (g @ B.T).to(out.dtype)
                hks.append(model_layers_e[l].mlp.down_proj.register_forward_hook(_hk))
        try:
            with torch.no_grad():
                if inputs_embeds is not None:
                    out0 = mod_e(inputs_embeds=inputs_embeds, use_cache=True)
                else:
                    assert input_ids is not None
                    out0 = mod_e(input_ids=input_ids, use_cache=True)
                pkv = out0.past_key_values
                nxt = out0.logits[:, -1:, :].argmax(dim=-1)
                g_ids = [int(nxt.item())]
                for _ in range(max_new - 1):
                    if g_ids[-1] == tok_e.eos_token_id:
                        break
                    os = mod_e(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    pkv = os.past_key_values
                    nxt = os.logits[:, -1:, :].argmax(dim=-1)
                    g_ids.append(int(nxt.item()))
            return tok_e.decode(g_ids, skip_special_tokens=True).strip()
        finally:
            for h in hks:
                h.remove()

    # 3. Evaluate Clean `cufflink_super_oracle_1_5b` (`Part 1A`)
    so_hits = 0
    so_samples = []
    for wi, ws in enumerate(PART1A_WORKSPACES_24):
        _, chunks, user_q = build_10k_workspace_document(ws)
        best_ch = next(c for c in chunks if "ACTIVE v3 PRODUCTION SPECIFICATION" in c)
        c_str = re.search(r"active primary node city is\s+([A-Za-z ]+?)\s*,", best_ch).group(1).strip()  # type: ignore[union-attr]
        e_str = re.search(r"active thermal loop element is\s+([A-Za-z ]+?)\s*\.", best_ch).group(1).strip()  # type: ignore[union-attr]
        pkt_c, prev_c = snap_k4(tok_s.encode(" " + c_str, add_special_tokens=False))
        pkt_e, prev_e = snap_k4(tok_s.encode(" " + e_str, add_special_tokens=False))

        seg_a = f"<|im_start|>user\nAuthoritative ACTIVE v3 Record for {ws['cluster']}: [Primary_City= "
        seg_b = ", Thermal_Element= "
        seg_c = f"].\n{user_q}<|im_end|>\n<|im_start|>assistant\n"
        with torch.no_grad():
            ea = mod_e.model.embed_tokens(tok_e(seg_a, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))
            eb = mod_e.model.embed_tokens(tok_e(seg_b, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))
            ec = mod_e.model.embed_tokens(tok_e(seg_c, add_special_tokens=False, return_tensors="pt").input_ids.to(dev))
        emb_in = torch.cat([ea, pkt_c.unsqueeze(0).to(dev, dtype=dtype_e), eb, pkt_e.unsqueeze(0).to(dev, dtype=dtype_e), ec], dim=1)
        ans_so = gen_1_5b(inputs_embeds=emb_in, lora_map=eccs_2hop_lora)
        ok = match_accept(ans_so, ws["accept"])
        so_hits += int(ok)
        if wi < 8:
            so_samples.append({"cluster": ws["cluster"], "expected": ws["accept"][0], "packet": [prev_c, prev_e], "output": ans_so[:65], "correct": ok})

    print(f"[Zone 1 v2 Part 1A] Clean Cufflink Super-Oracle 2-Hop Acc = {so_hits/24*100:.1f}% (vs 20.8% Full-10K English, 33.3% BM25 RAG, 54.2% .plato_mem-only)", flush=True)

    # 4. Part 1B v2: 2x2 Factorial Test of the SPLIT-BRAIN ENGRAM LAW
    engram_layers_e = [4, 6, 8, 10, 12, 14]
    engram_layers_s = [5, 8, 10, 13, 15, 18]

    x_cal_prompts = [f"Overview of {w} in global operations." for w in CALIBRATION_ANCHORS_SEED if w.lower() not in forb]
    x_cal_prompts += [BOILERPLATE_SECTIONS[i % len(BOILERPLATE_SECTIONS)].format(idx=i + 900) for i in range(60)]

    W_x_svd: dict[int, tuple[torch.Tensor, float]] = {}
    with torch.no_grad():
        hs_c: dict[int, list[torch.Tensor]] = {ls: [] for ls in engram_layers_s}
        he_c: dict[int, list[torch.Tensor]] = {le: [] for le in engram_layers_e}
        for cp in x_cal_prompts:
            os_c = mod_s(tok_s(cp, return_tensors="pt").input_ids.to(dev), output_hidden_states=True).hidden_states
            oe_c = mod_e(tok_e(cp, return_tensors="pt").input_ids.to(dev), output_hidden_states=True).hidden_states
            for ls, le in zip(engram_layers_s, engram_layers_e):
                hs_c[ls].append(torch.nan_to_num(os_c[ls + 1][0, -1].float(), nan=0.0).cpu())
                he_c[le].append(torch.nan_to_num(oe_c[le + 1][0, -1].float(), nan=0.0).cpu())
        for ls, le in zip(engram_layers_s, engram_layers_e):
            Hs, He = torch.stack(hs_c[ls]), torch.stack(he_c[le])
            Cs, Ce = Hs - Hs.mean(0), He - He.mean(0)
            gain = float(Ce.norm(dim=-1).median().item() / max(Cs.norm(dim=-1).median().item(), 1e-6))
            Ns_x, Ne_x = F.normalize(Cs, dim=-1), F.normalize(Ce, dim=-1)
            _, _, Vsx = torch.linalg.svd(Ns_x, full_matrices=False)
            _, _, Vex = torch.linalg.svd(Ne_x, full_matrices=False)
            kx = min(64, Ns_x.shape[0] - 1)
            Bsx, Bex = Vsx[:kx].T, Vex[:kx].T
            Ux, _, Vhx = torch.linalg.svd((Ns_x @ Bsx).T @ (Ne_x @ Bex), full_matrices=False)
            W_x_svd[le] = (Bsx @ (Ux @ Vhx) @ Bex.T, gain)

    train_tmpls = [
        "Record for {x}:",
        "Regarding {x},",
        "The city or element of {x} is",
        "In {x},",
        "headquarters city of {x}?",
        "element used in {x}?",
    ]
    n_facts = len(PART1B_ENGRAM_FACTS_16)
    pos_a: dict[int, list[torch.Tensor]] = {l: [] for l in engram_layers_e}
    null_a: dict[int, list[torch.Tensor]] = {l: [] for l in engram_layers_e}
    pos_y: list[torch.Tensor] = []
    nat_d: dict[int, list[torch.Tensor]] = {l: [] for l in engram_layers_e}
    c3b_d: dict[int, list[torch.Tensor]] = {l: [] for l in engram_layers_e}

    with torch.no_grad():
        for fi, item in enumerate(PART1B_ENGRAM_FACTS_16):
            c_str, e_str = item["code"], item["entity"]
            dn_acc: dict[int, list[torch.Tensor]] = {l: [] for l in engram_layers_e}
            d3_acc: dict[int, list[torch.Tensor]] = {l: [] for l in engram_layers_e}
            for tmpl in train_tmpls:
                pref_c = "<|im_start|>user\n" + tmpl.split("{x}")[0] + c_str
                full_c = "<|im_start|>user\n" + tmpl.format(x=c_str)
                pref_e = "<|im_start|>user\n" + tmpl.split("{x}")[0] + e_str

                ids_pc = tok_e(pref_c, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
                s_pos = int(ids_pc.shape[1]) - 1
                ids_fc = tok_e(full_c, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
                ids_pe = tok_e(pref_e, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)

                cap = capture_mlp_in(mod_e, engram_layers_e, ids_fc)
                hc_e = mod_e(ids_fc, output_hidden_states=True).hidden_states
                he_e = mod_e(ids_pe, output_hidden_states=True).hidden_states

                hc_s = mod_s(tok_s(pref_c, add_special_tokens=False, return_tensors="pt").input_ids.to(dev), output_hidden_states=True).hidden_states
                he_s = mod_s(tok_s(pref_e, add_special_tokens=False, return_tensors="pt").input_ids.to(dev), output_hidden_states=True).hidden_states

                y_oh = torch.zeros(n_facts)
                y_oh[fi] = 1.0
                pos_y.append(y_oh)

                for ls, le in zip(engram_layers_s, engram_layers_e):
                    pos_a[le].append(cap[le][0, s_pos])
                    for np_i in range(ids_fc.shape[1]):
                        if np_i != s_pos:
                            null_a[le].append(cap[le][0, np_i])
                    dn_acc[le].append(torch.nan_to_num(he_e[le + 1][0, -1].float(), nan=0.0).cpu() - torch.nan_to_num(hc_e[le + 1][0, s_pos].float(), nan=0.0).cpu())

                    Wx, gx = W_x_svd[le]
                    ds_vec = torch.nan_to_num(he_s[ls + 1][0, -1].float(), nan=0.0).cpu() - torch.nan_to_num(hc_s[ls + 1][0, -1].float(), nan=0.0).cpu()
                    d3_acc[le].append(F.normalize(ds_vec @ Wx, dim=-1) * (ds_vec.norm() * gx))

            for le in engram_layers_e:
                nat_d[le].append(torch.stack(dn_acc[le]).mean(0))
                c3b_d[le].append(torch.stack(d3_acc[le]).mean(0))

        for cp in x_cal_prompts[:32]:
            ic = tok_e(cp, return_tensors="pt").input_ids.to(dev)
            cc = capture_mlp_in(mod_e, engram_layers_e, ic)
            for le in engram_layers_e:
                null_a[le].append(cc[le][0, -1])

    t_s0 = time.perf_counter()
    Yp = torch.stack(pos_y, dim=0)
    x_only_nat: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    x_only_3b: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for le in engram_layers_e:
        Ap = torch.stack(pos_a[le])
        An = torch.stack(null_a[le])
        Ya = torch.cat([Yp, torch.zeros((An.shape[0], n_facts))], dim=0)
        Xa = torch.cat([Ap, An], dim=0)
        wv = torch.cat([torch.ones(Ap.shape[0]), torch.full((An.shape[0],), Ap.shape[0] / max(An.shape[0], 1) * 3.0)]).sqrt().unsqueeze(-1)
        _, _, Vt = torch.linalg.svd(Xa, full_matrices=False)
        ms_r = min(56, Vt.shape[0])
        Vm = Vt[:ms_r].T
        Z = Xa @ Vm
        Zw, Yw = Z * wv, Ya * wv
        gr = Zw.T @ Zw
        zw = torch.linalg.solve(gr + (0.03 * float(torch.trace(gr).item()) / ms_r) * torch.eye(ms_r), Zw.T @ Yw)
        pr_p = Z[: Ap.shape[0]] @ zw
        csc = [float(pr_p[Yp[:, f] > 0.5, f].median().clamp_min(0.15).item()) for f in range(n_facts)]
        K_ff = (Vm @ (zw / torch.tensor(csc).unsqueeze(0))).T.contiguous().to(dev, dtype=dtype_e)
        alpha_l = 0.44
        x_only_nat[le] = (K_ff, (torch.stack(nat_d[le], dim=1) * alpha_l).to(dev, dtype=dtype_e))
        x_only_3b[le] = (K_ff, (torch.stack(c3b_d[le], dim=1) * alpha_l).to(dev, dtype=dtype_e))

    ridge_ms = (time.perf_counter() - t_s0) * 1000.0

    joint_xy_nat = {**x_only_nat, **eccs_engram_unlock_lora}
    joint_xy_3b = {**x_only_3b, **eccs_engram_unlock_lora}

    ablation_1b: dict[str, Any] = {}
    for name_m, lmap in [
        ("stock_0context_1_5b", None),
        ("y_only_eccs_lora_0kv", eccs_engram_unlock_lora),
        ("x_only_engram_lora_0kv", x_only_nat),
        ("joint_xy_engram_lora_0kv", joint_xy_nat),
        ("cross3b_joint_xy_engram_0kv", joint_xy_3b),
    ]:
        h1, h2, nt, refusals_2h = 0, 0, 0, 0
        samps = []
        for fi, item in enumerate(PART1B_ENGRAM_FACTS_16):
            q1 = (
                f"What is the exact city associated with {item['code']}? State only the city name."
                if item["kind"] == "city"
                else f"What specific chemical element is used in {item['code']}? State only the element name."
            )
            p1 = tok_e.apply_chat_template([{"role": "user", "content": q1}], tokenize=False, add_generation_prompt=True)
            p2 = tok_e.apply_chat_template([{"role": "user", "content": item["hop2_q"] + " Answer concisely."}], tokenize=False, add_generation_prompt=True)
            a1 = gen_1_5b(input_ids=tok_e(p1, return_tensors="pt").input_ids.to(dev), lora_map=lmap, max_new=18)
            a2 = gen_1_5b(input_ids=tok_e(p2, return_tensors="pt").input_ids.to(dev), lora_map=lmap, max_new=24)
            h1 += int(match_accept(a1, item["hop1"]))
            h2 += int(match_accept(a2, item["hop2"]))
            if any(w in a2.lower() for w in ["sorry", "unable", "not able", "cannot", "don't have", "no information"]):
                refusals_2h += 1
            if fi < 8:
                samps.append({"code": item["code"], "entity": item["entity"], "ans_1hop": a1[:45], "ans_2hop": a2[:55], "expected_2hop": item["hop2"][0]})

        for nq, nacc in NEUTRAL_PRESERVATION_16:
            pn = tok_e.apply_chat_template([{"role": "user", "content": nq}], tokenize=False, add_generation_prompt=True)
            an = gen_1_5b(input_ids=tok_e(pn, return_tensors="pt").input_ids.to(dev), lora_map=lmap, max_new=12)
            nt += int(match_accept(an, nacc))

        ablation_1b[name_m] = {
            "unseen_1hop_0kv_acc": round(h1 / n_facts, 4),
            "unseen_2hop_0kv_acc": round(h2 / n_facts, 4),
            "split_brain_2hop_refusal_rate": round(refusals_2h / n_facts, 4),
            "neutral_math_fact_16_acc": round(nt / 16.0, 4),
            "samples": samps,
        }
        print(
            f"  [Part 1B v2] {name_m:28s}: 1-Hop(0-KV)={ablation_1b[name_m]['unseen_1hop_0kv_acc']*100:5.1f}% | "
            f"2-Hop(0-KV)={ablation_1b[name_m]['unseen_2hop_0kv_acc']*100:5.1f}% | "
            f"2HopRefusal={ablation_1b[name_m]['split_brain_2hop_refusal_rate']*100:4.1f}% | "
            f"Neutral={ablation_1b[name_m]['neutral_math_fact_16_acc']*100:5.1f}%",
            flush=True,
        )

    gc.collect()
    return {
        "eccs_3b_to_1_5b_clean_heldout_cos": [round(c, 4) for c in eccs_heldout_cos],
        "cufflink_super_oracle_10k_v2": {
            "exact_2hop_acc": round(so_hits / 24.0, 4),
            "vs_full_10k_english_acc": 0.2083,
            "accuracy_multiplier_over_full_10k_x": round((so_hits / 24.0) / 0.2083, 2),
            "samples": so_samples,
        },
        "split_brain_joint_xy_engrams_16": {
            "ridge_solve_ms": round(ridge_ms, 2),
            "results": ablation_1b,
        },
        "wall_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-audit", action="store_true")
    a = p.parse_args()
    aud = run_dry_audit()
    if a.dry_run_audit:
        print("DRY_AUDIT_OK_ZONE1_V2:", json.dumps(aud))
        return
    res = run_zone1_v2()
    print("===CUFFLINK_ZONE1_V2_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_ZONE1_V2_END===", flush=True)


if __name__ == "__main__":
    main()
