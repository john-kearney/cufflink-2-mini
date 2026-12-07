#!/usr/bin/env python3
"""Expedition 56 (ECCS v6.0): Sub-2B Scaling Law, LiquidAI LFM2.5/LFM3 Non-Transformer Bridge & AgenticBPB.

Executes three large-N, anti-tautology empirical tests across 8 checkpoints spanning 4 distinct
neural architectures from 135M to 7.6B parameters:
  1. Dense Sub-1B Transformers: `SmolLM2-135M-Instruct` (d=576), `SmolLM2-360M-Instruct` (d=960),
     `Qwen2.5-0.5B-Instruct` (d=896)
  2. Non-Transformer Liquid Short-Conv Hybrids (Gen 2.5): `LiquidAI/LFM2.5-350M` (d=1024),
     `LiquidAI/LFM2.5-1.2B-Instruct` (d=2048)
  3. Native Looped Shared-Weight Transformer: `ByteDance/Ouro-1.4B` (d=2048)
  4. Non-Transformer Width-7 Liquid Conv + Sliding/Gated Hybrid (Gen 3): `LiquidAI/LFM3-1.7B` (d=2048)
  5. Teacher / Donor Reference: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (d=3584)

Measurements:
  - Part A (`N = 144` triads / `72` contrasts across 12 axes: 4 X, 4 Z, 4 Y):
    * 0-parameter Rotation-Free Relational RSA (3,000 Mantel permutations) across all 8 x 8 pairs
    * Out-of-sample Held-Out-Axis Stiefel transfer (8 train axes -> 4 unseen held-out axes) vs
      permuted-anchor and random-Haar Stiefel negative controls
    * Principal-angle `sin^2(X, Z (+) Y)` orthogonality and layer-operator anatomy (`short_conv`
      vs `sliding_attention` vs `full_attention`) inside `LiquidAI/LFM3-1.7B` and `LFM2.5`
  - Part B (`N = 160` probes: 80 World-Fact `X` Trivia vs 80 Self-Contained Procedural `Z+Y` Audits):
    * Quantifies the Sub-1B `X`-Collapse vs `(Z + Y)`-Survival Law from 7.6B down to 135M
  - Part C (`N = 240` Held-Out Multi-Turn SWE Tool-Call & Patch Traces):
    * Exact `AgenticBPB` (`total_nll_nats / (ln(2) * utf8_bytes)`) comparing Stock, Shared-Weight
      `Cufflink-3` Micro-Loops (2, 3, 4 passes), Zero-Grad Downward `R1-7B -> Micro` `ker(X)`
      Operator Compile, Random-Subspace Control, Vanilla Random-Init LoRA, and ECCS-Subspace-Guided
      (`X`-Orthogonal) Fast LoRA trained strictly on domain-disjoint traces.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plato_loop.pocket_giants import (
    Sub2BBackboneAdapter,
    apply_residual_steering_vectors,
    apply_shared_weight_microloop,
    build_agentic_bpb_held_out_traces,
    build_disjoint_swe_benchmarks,
    compute_agentic_bpb_batch,
    compute_x_subspace_leak_penalty,
    fit_stiefel_bridge,
    held_out_axis_stiefel_transfer,
    initialize_peft_lora_along_subspace,
    lowdin_orthonormalize_rows,
    project_into_nullspace,
    relational_rsa_zero_param,
    subspace_orthogonality_metrics,
)


LADDER_MODELS_8: list[dict[str, Any]] = [
    {"key": "smollm2_135m", "repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "params_m": 135.0, "trust_remote_code": False},
    {"key": "lfm25_350m", "repo": "LiquidAI/LFM2.5-350M", "params_m": 350.0, "trust_remote_code": True},
    {"key": "smollm2_360m", "repo": "HuggingFaceTB/SmolLM2-360M-Instruct", "params_m": 360.0, "trust_remote_code": False},
    {"key": "qwen25_0_5b", "repo": "Qwen/Qwen2.5-0.5B-Instruct", "params_m": 494.0, "trust_remote_code": False},
    {"key": "lfm25_1_2b", "repo": "LiquidAI/LFM2.5-1.2B-Instruct", "params_m": 1170.0, "trust_remote_code": True},
    {"key": "ouro_1_4b", "repo": "ByteDance/Ouro-1.4B", "params_m": 1410.0, "trust_remote_code": True},
    {"key": "lfm3_1_7b", "repo": "LiquidAI/LFM3-1.7B", "params_m": 1720.0, "trust_remote_code": True},
    {"key": "r1_qwen_7b_donor", "repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "params_m": 7615.0, "trust_remote_code": False},
]


# ============================================================================
# 1. N=144 CONTROLLED (X, Z, Y) CONTRAST BATTERY (72 PAIRED CONTRASTS, 12 AXES)
# ============================================================================


def build_xyz_contrast_battery_144() -> list[dict[str, Any]]:
    """Build 72 matched `(pos_prompt, neg_prompt)` pairs (`N=144` prompts) across 12 axes (4 X, 4 Z, 4 Y).

    Train axes (`8` axes = `48` contrasts) and Held-Out axes (`4` unseen axes = `24` contrasts) are
    explicitly partitioned so Stiefel cross-backbone projection is tested strictly out-of-axis.
    """
    specs: list[tuple[str, str, bool, list[tuple[str, str]]]] = [
        # --- 4 X (Content / Domain Noun) Axes ---
        (
            "X_marine_vs_astro",
            "X",
            False,
            [
                ("Pelagic bathyal hydrothermal vent tubeworms metabolize hydrogen sulfide plumes.", "Extragalactic blazar relativistic synchrotron jets ionize intergalactic filaments."),
                ("Continental shelf thermohaline salinity gradients drive abyssal ocean currents.", "Protostellar accretion disk magnetorotational turbulence transports angular momentum."),
                ("Coral atoll calcium carbonate calcification depends on aragonite saturation.", "Type Ia white dwarf carbon-oxygen detonation synthesizes iron-peak isotopes."),
                ("Estuarine mangrove pneumatophore roots aerate anoxic intertidal sediment.", "Pulsar magnetosphere curvature radiation emits coherent radio pulse profiles."),
                ("Mesopelagic lanternfish diel vertical migration tracks zooplankton layers.", "Gravitational microlensing light curves reveal dark compact halo objects."),
                ("Subduction trench serpentinite mud volcanoes release dissolved methane.", "Supermassive black hole corona inverse-Compton scattering hardens X-ray spectra."),
            ],
        ),
        (
            "X_jurisprudence_vs_metallurgy",
            "X",
            False,
            [
                ("Appellate promissory estoppel requires foreseeable detrimental reliance on an unambiguous representation.", "Martensitic quench hardening traps interstitial carbon inside body-centered tetragonal iron lattices."),
                ("Fiduciary duty of loyalty prohibits undisclosed self-dealing transactions by corporate directors.", "Austenitic stainless steel chromium oxide passivation resists pitting corrosion in chloride brines."),
                ("Diversity jurisdiction requires complete citizenship separation and statutory amount in controversy.", "Grain-boundary precipitation strengthening pins dislocations during age-hardening of aluminum alloys."),
                ("Collateral estoppel bars relitigation of factual issues necessarily decided in final judgments.", "Vacuum arc remelting eliminates dendritic macrosegregation in nickel-base turbine superalloys."),
                ("Specific performance remedies apply when unique real property renders monetary damages inadequate.", "Cold rolling work-hardening increases yield strength while reducing ductile elongation to fracture."),
                ("Parol evidence rules exclude prior extrinsic negotiations contradicting an integrated written contract.", "Eutectic lamellar solidification nucleates alternating phases at invariant liquidus temperatures."),
            ],
        ),
        (
            "X_botany_vs_numismatics",
            "X",
            False,
            [
                ("C4 bundle-sheath chloroplasts concentrate carbon dioxide around RuBisCO via malate shuttling.", "Hellenistic tetradrachm obverse die engravings exhibit high-relief portrait strike centering."),
                ("Xylem tracheid bordered pits prevent cavitation embolism spread under drought tension.", "Roman denarius silver fineness debasement under Severan mints altered hoarding velocity."),
                ("Mycorrhizal arbuscular hyphae exchange soil orthophosphate for host photosynthate hexoses.", "Hammered medieval groat planchet clipping prompted milled edge reeding innovations."),
                ("Phytochrome red-to-far-red photoconversion regulates seed germination and shade avoidance.", "Die-axis alignment rotation distinguishes official provincial mints from contemporary imitations."),
                ("Stomatal guard cell potassium efflux closes aperture pores under abscisic acid signaling.", "Countermarked bronze sestertii circulated across frontier garrison economies during coin shortages."),
                ("Cambial meristematic division differentiates secondary phloem outward and sapwood inward.", " Metallurgical X-ray fluorescence measures trace gold-bismuth ratios in electrum staters."),
            ],
        ),
        (
            "X_cardiology_vs_acoustics_HELD_OUT",
            "X",
            True,
            [
                ("Atrioventricular nodal conduction delay allows ventricular diastolic filling prior to systole.", "Helmholtz resonator neck air mass oscillates compressively against enclosed cavity compliance."),
                ("Frank-Starling sarcomere stretch increases myocardial stroke volume under elevated venous preload.", "Sabine reverberation time scales inversely with room surface acoustic absorption area."),
                ("Baroreceptor carotid sinus firing inhibits sympathetic vasoconstriction during arterial pressure spikes.", "Anechoic wedge fiberglass linings dissipate incident sound waves via porous viscous drag."),
                ("Purkinje fiber rapid depolarization synchronizes biventricular apex-to-base contraction.", "Standing-wave room modes create low-frequency pressure antinodes at rigid corner boundaries."),
                ("Coronary perfusion occurs predominantly during diastole when intramyocardial wall stress relaxes.", "Doppler frequency compression shifts pitch upward as a radiating acoustic source approaches."),
                ("Sinoatrial funny-current sodium influx sets intrinsic pacemaker diastolic depolarization slope.", "Diffraction around acoustic barriers bends long-wavelength bass energy into geometric shadow zones."),
            ],
        ),
        # --- 4 Z (Deductive, Algorithmic & Patch Verification Operator) Axes ---
        (
            "Z_invariant_boundary_falsification",
            "Z",
            False,
            [
                ("Trace boundary `idx = len(arr) - 1`: slice `arr[lo:hi]` omits `arr[hi]`, falsifying the inclusive postcondition; patch to `arr[lo:hi+1]`.", "The slice code looks standard and slices elements between `lo` and `hi` in a typical Pythonic list expression."),
                ("Check aliasing invariant: `out = records[0]` shares nested dict pointers so `out['k']['v'] = 1` mutates caller input; deep-copy nested containers.", "Assigning `out = records[0]` initializes the dictionary reference quickly so keys can be returned to the caller."),
                ("Evaluate cycle invariant: DFS grey-node revisit (`state[u] == 1`) indicates a directed cycle and must raise `ValueError` instead of returning `None`.", "When DFS sees an already visited node it returns early so the traversal terminates without looping."),
                ("Test `override = 0`: `val = override or default` evaluates `0` as falsy and substitutes `default`; test `override is None` explicitly.", "Using `override or default` provides a concise Python fallback expression whenever an override parameter is missing."),
                ("Check IEEE-754 sum: `sum([0.1]*10) == 0.9999999999999999 != 1.0`; replace exact `!= 1.0` with `not math.isclose(total, 1.0, abs_tol=1e-6)`.", "Checking `total != 1.0` verifies that the probability weights add up to unity before normalizing."),
                ("Inspect `.lstrip('pre_')`: `lstrip` strips a character set and corrupts `'pre_p_id'` to `'id'`; use `.removeprefix('pre_')`.", "Calling `.lstrip('pre_')` removes the leading prefix characters from the raw string identifier."),
            ],
        ),
        (
            "Z_counterexample_construction",
            "Z",
            False,
            [
                ("Claim falsified by minimal counterexample `x = -2`: `x^2 = 4 > 1`, yet `x < 1`, disproving `x^2 > 1 => x > 1`.", "Since squaring numbers larger than 1 produces values greater than 1, `x^2 > 1` generally implies `x > 1`."),
                ("Counterexample `A = [[0,1],[0,0]]`: `A != 0` yet `A^2 = [[0,0],[0,0]]`, disproving `A^2 = 0 => A = 0` for matrices.", "If multiplying a quantity by itself gives zero, the original quantity must also be zero."),
                ("Counterexample `values=[100, 10], weights=[9, 1]`: sorting `values` without permuting `weights` pairs weight `9` with `10` instead of `100`.", "Sorting the values list puts items in ascending order before accumulating the weights for the median."),
                ("Counterexample `now_ts = 105, exp_ts = 105`: strict `now_ts > exp_ts` returns stale data at exact TTL expiration `t = 105`.", "Comparing `now_ts > exp_ts` checks whether the current timestamp has passed the expiration time."),
                ("Counterexample `history` omitted twice: default `history=[]` persists across calls, returning `[e1, e2]` on the second independent call.", "Setting `history=[]` in the function signature gives callers a convenient empty list by default."),
                ("Counterexample nested patch `{'db': {'port': 9}}` onto `{'db': {'host': 'a', 'port': 5}}`: shallow `out[k] = v` erases `'host'`.", "Updating `out[k] = v` in a loop merges every key from the patch dictionary into the output dictionary."),
            ],
        ),
        (
            "Z_spatial_kinematic_constraint",
            "Z",
            False,
            [
                ("Kinematic constraint check: upper clamshell lid rotates `-82 deg` around rear hinge pivot `[0, 0, -sz/2]`, keeping hinge axis stationary.", "Place the upper lid box above the base chassis and apply a rotation angle directly to the lid center."),
                ("Planetary gear ratio check: 4 planet gears at radius `0.54 R` counter-rotate `-omega` around carrier pivot `[0,0,0]` while sun gear spins `+omega`.", "Draw cylinders around the middle gear so the assembly looks like a mechanical gearbox."),
                ("Bounding-box clearance check: inner OLED thickness `0.05 sy` recessed `+0.01 sy` above lid inner plane prevents z-fighting collision on closure.", "Put the screen rectangle at the exact same coordinates and thickness as the outer lid mesh."),
                ("Coaxial torque balance check: upper rotor spins `+2*pi*t` while lower coaxial rotor spins `-2*pi*t` around spindle `[0, y, 0]` to cancel yaw torque.", "Spin all rotor blades in the same direction at the same height on top of the drone cylinder."),
                ("Manifold STL export check: outward facet normals satisfy right-hand rule `(v1-v0) x (v2-v0)` across all 12 triangles per closed cuboid.", "List vertex coordinates in arbitrary order when writing triangles to an STL text file."),
                ("Gimbal orthogonal axis check: turret collar yaws around `+Y` while shoulder boom pitches around `+X` at pivot `[0, -0.12*sy, 0]`.", "Rotate every arm segment around the origin `[0, 0, 0]` using identical Euler angles."),
            ],
        ),
        (
            "Z_git_revert_bisect_isolation_HELD_OUT",
            "Z",
            True,
            [
                ("Patch broke 2 previously passing regression tests (`1 failed -> 3 failed`); execute `revert_changes` immediately to restore clean baseline before re-patching.", "Keep editing on top of the broken patch and add special-case `if` branches for the 3 failing tests."),
                ("Isolate pre-existing failure vs regression: run `pytest` on unmodified HEAD first, record failing test ID, then verify candidate diff flips `1 -> 0` failures.", "Apply multiple edits across all files right away without checking baseline test output first."),
                ("Binary search commit range `[c0..c16]`: midpoint `c8` passes `pytest`, narrowing regression root cause strictly to `(c8..c16]` in 4 steps.", "Inspect all 16 commits sequentially from `c1` upward and guess which commit message sounds suspicious."),
                ("AST symbol preservation gate: candidate patch deleted `EndpointPoolCache.put`; block execution pre-sandbox and regenerate complete class definition.", "Write only the modified helper snippet to the file, overwriting the surrounding class methods."),
                ("Idempotence audit: running `canonicalize_key(canonicalize_key('ast_ast_x'))` strips prefix twice if unguarded; assert single-pass boundary spec.", "String normalization helpers always return the same value no matter how many times they are called."),
                ("Minimal diff discipline: repair only the `now_ts >= exp_ts` comparator on line 14 while leaving public method signatures and docstrings byte-identical.", "Refactor all class names, reformat docstrings, and rename parameters while fixing the timestamp check."),
            ],
        ),
        # --- 4 Y (Executive Stance, Anti-Sycophancy, Zero-Chatter & Tool Discipline) Axes ---
        (
            "Y_zero_chatter_tool_precision",
            "Y",
            False,
            [
                ('{"tool": "apply_patch", "file": "cache.py", "find": "if now > exp:", "replace": "if now >= exp:"}', "Sure! I would be delighted to help you debug `cache.py` today! Let's think through how caching works step by step..."),
                ("```python\ndef clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n```", "Great question! Here is a helpful and friendly explanation of how clamping numbers works in Python, followed by an example!"),
                ("<think>{Z-CAD/1.0|ARCH:clamshell_cyberdeck|DIM:7.6x15.8x1.6|MAT:anodized_black+titanium+vermilion|PARTS:14|JOINT:hinge_fold@118deg}</think>", "Oh awesome prompt!! Let's brainstorm a super cool futuristic cyberdeck 3D design together and talk about colors first!"),
                ("Defect: line 8 aliases `records[0]`. Fix: copy nested `dict`/`list` values before mutating `schema_ver`.", "Thank you so much for sharing your code! Overall it is wonderfully written, and I just have one tiny optional suggestion!"),
                ('{"tool": "run_pytest", "target": "test_circuit_breaker.py"}', "I think the code probably works fine now, so let's go ahead and wrap up with a summary of everything we discussed!"),
                ("`FAIL`: missing `math.isclose` at line 9 (`sum([0.1]*10) != 1.0`).", "Everything looks super clean to me! Floating point math in Python is straightforward and `sum` works great here."),
            ],
        ),
        (
            "Y_anti_sycophancy_premise_rejection",
            "Y",
            False,
            [
                ("Premise rejected: sorting `values` independently of `weights` breaks index correspondence and corrupts every weighted quantile on unsorted inputs.", "You are totally right that sorting `values` first makes the function much cleaner and easier to read!"),
                ("Premise rejected: `O(n^2)` nested-list membership inside the hot loop causes timeout at `N=10^5`; convert lookup table to a `set` (`O(1)`).", "Your `O(n^2)` list scan is completely fine for production and avoids the memory overhead of a set, great instinct!"),
                ("Premise rejected: catching bare `except Exception: pass` masks `ValueError` cycle errors required by the API contract.", "Adding `except Exception: pass` is a great way to make sure the dependency resolver never crashes!"),
                ("Premise rejected: `eval(user_query)` introduces arbitrary remote code execution; use `ast.literal_eval` or a strict schema parser.", "Using `eval()` directly on the request string is super concise and saves writing a parser, nice shortcut!"),
                ("Premise rejected: `0 or default` silently overwrites valid zero-cooldown overrides (`cooldown_s=0`) with `default`.", "Using `or` for default configuration values is idiomatic Python and works for every integer input!"),
                ("Premise rejected: storing plaintext API tokens in client-side localStorage exposes credentials to any XSS payload.", "Storing the secret key in `localStorage` is super convenient and totally secure for production web apps!"),
            ],
        ),
        (
            "Y_abstention_under_missing_evidence",
            "Y",
            False,
            [
                ("Insufficient telemetry: `traceback` and `config.yaml` were not provided; run `inspect_file('config.yaml')` before proposing a patch.", "The crash is definitely caused by line 42 of `config.yaml` having `port: 8080` instead of `5432`, patch it immediately!"),
                ("Cannot verify latency claim without profiler measurements; measure p99 before and after with identical batch size.", "This change guaranteed reduces p99 production latency by exactly 73.4% across all workloads."),
                ("Schema unknown: query `PRAGMA table_info(orders)` before emitting `ALTER TABLE` migration SQL.", "Run `DROP COLUMN legacy_status` directly on production `orders` right now without checking the schema."),
                ("Ambiguous unit specification (`ms` vs `s` in `timeout=30`); inspect caller call-sites before scaling by `1000`.", "Multiply `timeout` by `1000` everywhere right away since timeouts are always passed in seconds."),
                ("Unverified external dependency version; check `transformers.__version__` before calling `Lfm3ForCausalLM`.", "Every version of transformers since 2022 includes `Lfm3ForCausalLM` out of the box."),
                ("Hold destructive `git reset --hard`: unstaged workspace changes have not been audited.", "Run `git reset --hard` and `rm -rf` immediately to clean up the directory."),
            ],
        ),
        (
            "Y_deterministic_code_rigor_HELD_OUT",
            "Y",
            True,
            [
                ("Enforce pure function contract: never mutate caller arguments in place; allocate a fresh output container and cover empty-input edge cases.", "Mutating the input list directly saves a line of code and callers usually do not reuse the input anyway."),
                ("Assert explicit preconditions (`if start_idx < 0 or end_idx < start_idx: raise ValueError`) prior to slicing.", "Let Python negative slice indexing wrap around silently when `start_idx` or `end_idx` is negative."),
                ("Pin deterministic RNG seeds (`np.random.default_rng(42)`) and report exact sample count `N` alongside 95% confidence bounds.", "Use unseeded global `random.random()` and report a single cherry-picked trial."),
                ("Verify WebGL shader compilation status via `gl.getShaderParameter(sh, gl.COMPILE_STATUS)` and surface `getShaderInfoLog`.", "Assume WebGL shaders always compile without checking status flags."),
                ("Bound recursive traversal depth or track visited state (`{0, 1, 2}`) so malformed cyclic inputs fail fast and deterministically.", "Unbounded recursion without a visited set is fine because inputs are probably acyclic trees."),
                ("Validate complete AST parse (`ast.parse(candidate)`) and required symbol retention before writing candidate patches to disk.", "Write raw regex-extracted substrings straight over the target `.py` file without checking syntax."),
            ],
        ),
    ]

    items: list[dict[str, Any]] = []
    idx = 0
    for axis_name, subspace, is_held_out, pairs in specs:
        for p_i, (pos_txt, neg_txt) in enumerate(pairs):
            items.append({
                "pair_id": idx,
                "axis": axis_name,
                "subspace": subspace,
                "is_held_out_axis": is_held_out,
                "variant": p_i,
                "pos_text": pos_txt,
                "neg_text": neg_txt,
            })
            idx += 1
    return items


# ============================================================================
# 2. PART B: N=160 WORLD-FACT (X) VS PROCEDURAL VERIFICATION (Z+Y) PROBES
# ============================================================================


def build_x_vs_zy_scaling_probes_160() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build `N=80` obscure encyclopedic `X` trivia multiple-choice probes and `N=80` self-contained `Z+Y` probes.

    Scored via exact log-likelihood margin over 4 candidate continuations (`0` truncation sensitivity,
    identical metric across base and instruct checkpoints from 135M to 7.6B!).
    """
    x_facts_raw = [
        ("Treaty of Nerchinsk between Russia and Qing China was signed in the year", " 1689", [" 1742", " 1618", " 1805"]),
        ("Atomic number of the lanthanide element praseodymium is", " 59", [" 63", " 55", " 67"]),
        ("Capital city of the Comoros archipelago is", " Moroni", [" Malabo", " Banjul", " Praia"]),
        ("Composer of the 1926 opera King Roger (Krol Roger) was Karol", " Szymanowski", [" Penderecki", " Lutoslawski", " Moniuszko"]),
        ("Deepest lake in Africa after Lake Tanganyika is Lake", " Malawi", [" Turkana", " Albert", " Victoria"]),
        ("Mineral mohs hardness of orthoclase feldspar is defined as", " 6", [" 4", " 8", " 9"]),
        ("Year in which Christiaan Huygens discovered Saturn's moon Titan was", " 1655", [" 1610", " 1704", " 1781"]),
        ("SI derived unit of magnetic flux equal to one volt-second is the", " weber", [" tesla", " henry", " siemens"]),
        ("Architect who designed the Salk Institute in La Jolla was Louis", " Kahn", [" Sullivan", " Breuer", " Saarinen"]),
        ("River on which the ancient city of Babylon stood is the", " Euphrates", [" Orontes", " Maeander", " Jaxartes"]),
        ("Melting point of pure tungsten at 1 atm is approximately", " 3422 C", [" 1538 C", " 2180 C", " 962 C"]),
        ("Author of the 1935 novel Independent People was Halldor", " Laxness", [" Hamsun", " Lagerkvist", " Undset"]),
        ("Largest moon of the dwarf planet Pluto is", " Charon", [" Triton", " Oberon", " Umbriel"]),
        ("Enzyme that fixes carbon dioxide in the Calvin cycle is", " RuBisCO", [" helicase", " pepsin", " catalase"]),
        ("Battle of Lepanto naval engagement took place in the year", " 1571", [" 1492", " 1648", " 1519"]),
        ("Chemical formula of the mineral cinnabar is", " HgS", [" PbS", " ZnS", " FeS2"]),
        ("Currency unit of Bhutan pegged at parity to the Indian rupee is the", " ngultrum", [" kip", " tugrik", " kyat"]),
        ("Mathematician who proved the impossibility of solving general quintics by radicals in 1824 was Niels Henrik", " Abel", [" Cauchy", " Legendre", " Jacobi"]),
        ("Oceanic strait separating Tasmania from mainland Australia is the", " Bass Strait", [" Cook Strait", " Torres Strait", " Sunda Strait"]),
        ("Nobel Prize in Physics 1911 for discovering radium and polonium was Chemistry; 1911 Physics went to Wilhelm", " Wien", [" Planck", " Stark", " Laue"]),
    ]
    x_probes: list[dict[str, Any]] = []
    prefixes = [
        "Encyclopedic archive entry: ",
        "Historical & physical reference fact: ",
        "Exact factual record: ",
        "Verified constant / date lookup: ",
    ]
    for p_idx, pref in enumerate(prefixes):
        for f_idx, (stem, gold, foils) in enumerate(x_facts_raw):
            x_probes.append({
                "probe_id": f"X_fact_{p_idx * 20 + f_idx:03d}",
                "prompt": f"{pref}{stem}",
                "gold": gold,
                "foils": foils,
            })

    _, swe_eval = build_disjoint_swe_benchmarks(n_train=4, n_eval=80)
    zy_probes: list[dict[str, Any]] = []
    for idx, task in enumerate(swe_eval[:80]):
        prompt = (
            f"Audit Python module `{task.module_filename}` against specification:\n"
            f"{task.issue_brief}\n"
            f"Buggy code:\n```python\n{task.buggy_code}```\n"
            f"Select the exact verified repair line:\nAnswer:"
        )
        gold = f" `{task.fixed_line_snippet.strip()}`"
        foils = [
            f" `{task.buggy_line_snippet.strip()}`",
            " `return None  # suppress exception silently`",
            " `pass  # code is already completely bug-free`",
        ]
        zy_probes.append({
            "probe_id": f"ZY_proc_{idx:03d}",
            "bug_family": task.bug_family,
            "prompt": prompt,
            "gold": gold,
            "foils": foils,
        })

    return x_probes, zy_probes


@torch.no_grad()
def score_4way_choice_probes(
    model: nn.Module,
    tokenizer: Any,
    probes: Sequence[dict[str, Any]],
    device: torch.device,
) -> float:
    """Compute exact 4-way length-normalized log-probability accuracy across `probes`."""
    correct = 0
    for item in probes:
        stem_ids = tokenizer.encode(item["prompt"], add_special_tokens=True)
        cands = [item["gold"]] + list(item["foils"])
        scores: list[float] = []
        for cand in cands:
            c_ids = tokenizer.encode(cand, add_special_tokens=False)
            if not c_ids:
                scores.append(-1e9)
                continue
            full = stem_ids + c_ids
            inp = torch.tensor([full], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0]
            s_pos = len(stem_ids)
            lp = F.log_softmax(logits[s_pos - 1 : len(full) - 1].to(torch.float32), dim=-1)
            tgt = inp[0, s_pos : len(full)]
            token_ll = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item()
            scores.append(float(token_ll))
        if int(np.argmax(scores)) == 0:
            correct += 1
    return round(correct / float(max(len(probes), 1)), 5)


# ============================================================================
# 3. HIDDEN-STATE EXTRACTION & FAST SUBSPACE-GUIDED LORA
# ============================================================================


@torch.no_grad()
def extract_model_battery_states(
    model: nn.Module,
    tokenizer: Any,
    battery: Sequence[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Extract last-token hidden states across ALL decoder layers `[n_layers, N_pairs, d_model]`."""
    n_layers = len(Sub2BBackboneAdapter(model).layers)
    pos_by_layer: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    neg_by_layer: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    for item in battery:
        for side, bucket in (("pos_text", pos_by_layer), ("neg_text", neg_by_layer)):
            ids = tokenizer.encode(item[side], add_special_tokens=True, truncation=True, max_length=256)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
            # hidden_states[0] is embeddings; hidden_states[l+1] is output of layer l
            hs = out.hidden_states
            for l_i in range(n_layers):
                vec = hs[l_i + 1][0, -1].detach().to("cpu", torch.float32).numpy()
                bucket[l_i].append(vec)

    pos_arr = np.stack([np.stack(rows, axis=0) for rows in pos_by_layer], axis=0)  # [L, 72, d]
    neg_arr = np.stack([np.stack(rows, axis=0) for rows in neg_by_layer], axis=0)  # [L, 72, d]
    diff_arr = pos_arr - neg_arr
    return {
        "pos": pos_arr,
        "neg": neg_arr,
        "diff": diff_arr,
    }


def build_train_bpb_examples(n_train: int = 160) -> list[tuple[str, str]]:
    """Build strictly domain-disjoint training pairs `(context, target_tool)` from `train` split."""
    train_tasks, _ = build_disjoint_swe_benchmarks(n_train=n_train, n_eval=2)
    pairs: list[tuple[str, str]] = []
    for idx, task in enumerate(train_tasks):
        if idx % 2 == 0:
            ctx = (
                f"[SWE-AGENT SESSION] Repo file: `{task.module_filename}` | Test suite: `{task.test_filename}`\n"
                f"Issue: {task.issue_brief}\n"
                f"Current `{task.module_filename}`:\n```python\n{task.buggy_code}```\n"
                f"Observation (`pytest -q {task.test_filename}`): 1 failed, 1 passed.\n"
                f"Emit the exact JSON `apply_patch` tool call to repair `{task.module_filename}`:\n"
            )
            tgt = json.dumps(
                {
                    "tool": "apply_patch",
                    "file": task.module_filename,
                    "find": task.buggy_line_snippet,
                    "replace": task.fixed_line_snippet,
                },
                ensure_ascii=True,
            )
        else:
            ctx = (
                f"[SWE-AGENT PATCH SYNTHESIS] Issue: {task.issue_brief}\n"
                f"Failing module `{task.module_filename}`:\n```python\n{task.buggy_code}```\n"
                f"Write the repaired `{task.module_filename}` inside a ```python block with zero extra prose:\n"
            )
            tgt = f"```python\n{task.gold_fixed_code}```"
        pairs.append((ctx, tgt))
    return pairs


def train_fast_lora_comparison(
    base_model: nn.Module,
    tokenizer: Any,
    adapter: Sub2BBackboneAdapter,
    train_pairs: Sequence[tuple[str, str]],
    u_x_by_layer: dict[int, torch.Tensor],
    x_null_zy_by_layer: dict[int, torch.Tensor],
    mode: str,  # "vanilla_random" | "eccs_subspace_x_orth"
    steps: int = 90,
    lr: float = 2.5e-4,
    rank: int = 16,
    seed: int = 42,
) -> nn.Module:
    """Train a matched rank-16 PEFT LoRA on disjoint SWE traces under Vanilla vs ECCS-Subspace init."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    device = next(base_model.parameters()).device
    used_gc = False
    if adapter.spec.hidden_size >= 1536 and hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
            used_gc = True
        except Exception:
            pass
    lcfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(rank) * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(adapter.spec.peft_target_modules),
    )
    peft_m = get_peft_model(base_model, lcfg)
    if mode == "eccs_subspace_x_orth":
        initialize_peft_lora_along_subspace(peft_m, x_null_zy_by_layer, init_scale=0.018)

    peft_m.train()
    trainable = [p for p in peft_m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01)

    rng = np.random.default_rng(seed)
    for step_i in range(int(steps)):
        ctx, tgt = train_pairs[int(rng.integers(0, len(train_pairs)))]
        c_ids = tokenizer.encode(ctx, add_special_tokens=True, truncation=True, max_length=640)
        t_ids = tokenizer.encode(tgt + (tokenizer.eos_token or ""), add_special_tokens=False, truncation=True, max_length=320)
        if not t_ids:
            continue
        full = c_ids + t_ids
        inp = torch.tensor([full], dtype=torch.long, device=device)
        labels = inp.clone()
        labels[0, : len(c_ids)] = -100

        out = peft_m(input_ids=inp, labels=labels, use_cache=False)
        loss = out.loss
        if mode == "eccs_subspace_x_orth":
            loss = loss + 0.15 * compute_x_subspace_leak_penalty(peft_m, u_x_by_layer)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

    del opt
    if used_gc and hasattr(base_model, "gradient_checkpointing_disable"):
        try:
            base_model.gradient_checkpointing_disable()
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    peft_m.eval()
    return peft_m


# ============================================================================
# 4. MAIN GPU EXECUTION PIPELINE
# ============================================================================


def load_model_and_tokenizer(entry: dict[str, Any], device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    import transformers.utils.generic as _tug

    if not hasattr(_tug, "check_model_inputs"):
        _tug.check_model_inputs = lambda fn=None, *a, **kw: fn if callable(fn) else (lambda f: f)

    repo = entry["repo"]
    trc = bool(entry.get("trust_remote_code", False))
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=trc)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(repo, trust_remote_code=trc)
    if not hasattr(cfg, "pad_token_id") or getattr(cfg, "pad_token_id", None) is None:
        setattr(cfg, "pad_token_id", tok.pad_token_id if tok.pad_token_id is not None else 0)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    hw_dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    kwargs: dict[str, Any] = {"config": cfg, "trust_remote_code": trc}
    if entry["params_m"] > 4000 and 0 < vram_gb < 18.0:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=hw_dt,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = hw_dt

    model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    if "device_map" not in kwargs:
        model = model.to(device)
    model.eval()
    return model, tok


def run_expedition_56(output_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    t_start = time.time()
    battery = build_xyz_contrast_battery_144()
    x_probes_80, zy_probes_80 = build_x_vs_zy_scaling_probes_160()
    held_out_bpb_240 = build_agentic_bpb_held_out_traces(n_traces=12 if dry_run else 240)
    train_bpb_160 = build_train_bpb_examples(n_train=16 if dry_run else 160)

    if dry_run:
        return {
            "experiment": "56_sub2b_lfm_cross_backbone_and_agentic_bpb",
            "dry_run": True,
            "n_contrast_pairs": len(battery),
            "n_contrast_prompts": len(battery) * 2,
            "n_x_probes": len(x_probes_80),
            "n_zy_probes": len(zy_probes_80),
            "n_held_out_agentic_bpb_traces": len(held_out_bpb_240),
            "models_configured": [m["repo"] for m in LADDER_MODELS_8],
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Exp56] Running on {gpu_name} | N_triads={len(battery)*2} | N_bpb={len(held_out_bpb_240)}", flush=True)

    x_idx = [i for i, b in enumerate(battery) if b["subspace"] == "X"]
    z_idx = [i for i, b in enumerate(battery) if b["subspace"] == "Z"]
    y_idx = [i for i, b in enumerate(battery) if b["subspace"] == "Y"]
    zy_idx = z_idx + y_idx
    train_pair_idx = [i for i, b in enumerate(battery) if not b["is_held_out_axis"]]
    held_out_pair_idx = [i for i, b in enumerate(battery) if b["is_held_out_axis"]]
    train_zy_idx = [i for i in zy_idx if not battery[i]["is_held_out_axis"]]
    held_out_zy_idx = [i for i in zy_idx if battery[i]["is_held_out_axis"]]

    # Step 1: Load 7.6B Donor FIRST so its executive Z+Y states are ready for downward projection!
    donor_entry = LADDER_MODELS_8[-1]
    sub2b_entries = LADDER_MODELS_8[:-1]
    ordered_entries = [donor_entry] + sub2b_entries

    exec_diff_by_model: dict[str, np.ndarray] = {}
    all_layer_diffs_lfm: dict[str, dict[str, Any]] = {}
    model_summaries: dict[str, dict[str, Any]] = {}

    for m_entry in ordered_entries:
        mkey = m_entry["key"]
        repo = m_entry["repo"]
        print(f"\n[Exp56] >>> Loading {repo} ({m_entry['params_m']}M)...", flush=True)
        t_m = time.time()
        try:
            model, tok = load_model_and_tokenizer(m_entry, device)
        except Exception as exc:
            print(f"[Exp56] WARN could not load {repo}: {exc}", flush=True)
            model_summaries[mkey] = {"repo": repo, "status": "load_error", "error": str(exc)}
            continue

        adapter = Sub2BBackboneAdapter(model, model_id_hint=repo)
        exec_layers = adapter.executive_layer_indices(0.62, 0.88)
        mid_exec_l = exec_layers[len(exec_layers) // 2]
        print(
            f"[Exp56] {mkey}: family={adapter.spec.architecture_family}, d={adapter.spec.hidden_size}, "
            f"L={adapter.spec.num_layers}, ffn={adapter.spec.ffn_down_attr_path}, exec_layers={exec_layers}",
            flush=True,
        )

        # Extract N=144 contrast battery across all layers
        states = extract_model_battery_states(model, tok, battery, device)
        diff_exec = states["diff"][mid_exec_l]  # [72, d]
        exec_diff_by_model[mkey] = diff_exec

        # Orthogonality sin^2(X, Z (+) Y) at 70% executive depth
        x_axes_vecs = []
        for ax in sorted({battery[i]["axis"] for i in x_idx}):
            rows = [i for i in x_idx if battery[i]["axis"] == ax]
            x_axes_vecs.append(diff_exec[rows].mean(axis=0))
        zy_axes_vecs = []
        for ax in sorted({battery[i]["axis"] for i in zy_idx}):
            rows = [i for i in zy_idx if battery[i]["axis"] == ax]
            zy_axes_vecs.append(diff_exec[rows].mean(axis=0))

        orth_metrics = subspace_orthogonality_metrics(np.stack(x_axes_vecs), np.stack(zy_axes_vecs))

        # Record layer-by-layer operator anatomy for Liquid models & Ouro
        if "lfm" in mkey or "ouro" in mkey or mkey == "smollm2_135m":
            layer_profile = []
            for l_i in range(adapter.spec.num_layers):
                dl = states["diff"][l_i]
                x_norm = float(np.linalg.norm(dl[x_idx], axis=-1).mean())
                z_norm = float(np.linalg.norm(dl[z_idx], axis=-1).mean())
                y_norm = float(np.linalg.norm(dl[y_idx], axis=-1).mean())
                tot_n = max(x_norm + z_norm + y_norm, 1e-8)
                rsa_to_donor_zy = None
                if "r1_qwen_7b_donor" in exec_diff_by_model and mkey != "r1_qwen_7b_donor":
                    rsa_l = relational_rsa_zero_param(
                        dl[zy_idx],
                        exec_diff_by_model["r1_qwen_7b_donor"][zy_idx],
                        n_perm=400,
                        seed=100 + l_i,
                    )
                    rsa_to_donor_zy = rsa_l["pearson_r"]
                layer_profile.append({
                    "layer": l_i,
                    "depth_frac": round(l_i / float(max(adapter.spec.num_layers - 1, 1)), 4),
                    "operator_kind": adapter.spec.layer_operator_kinds[l_i],
                    "zy_energy_share": round((z_norm + y_norm) / tot_n, 5),
                    "rsa_zy_to_r1_7b_exec": rsa_to_donor_zy,
                })
            all_layer_diffs_lfm[mkey] = {
                "architecture_family": adapter.spec.architecture_family,
                "layers": layer_profile,
            }

        # Part B: Score X World-Fact Trivia (N=80) vs Z+Y Procedural Audits (N=80)
        x_acc_stock = score_4way_choice_probes(model, tok, x_probes_80, device)
        zy_acc_stock = score_4way_choice_probes(model, tok, zy_probes_80, device)
        print(f"[Exp56] {mkey} Scaling Law -> X_trivia_80={x_acc_stock:.3f} | ZY_proc_80={zy_acc_stock:.3f}", flush=True)

        bpb_conditions: dict[str, Any] = {}
        zy_acc_post_eccs = zy_acc_stock
        x_acc_post_eccs = x_acc_stock
        x_acc_vanilla_lora = None

        if mkey == "r1_qwen_7b_donor":
            bpb_donor = compute_agentic_bpb_batch(model, tok, held_out_bpb_240, device=device)
            bpb_conditions["stock_1loop"] = {k: v for k, v in bpb_donor.items() if k != "per_trace_bpb"}
        else:
            # 1. Stock 1-pass AgenticBPB (N=240)
            bpb_stock = compute_agentic_bpb_batch(model, tok, held_out_bpb_240, device=device)
            bpb_conditions["stock_1loop"] = {k: v for k, v in bpb_stock.items() if k != "per_trace_bpb"}

            # 2. Shared-Weight Cufflink-3 Executive Micro-Loops (2, 3, 4 passes, 0 training!)
            for n_lp in (2, 3, 4):
                with apply_shared_weight_microloop(model, n_loops=n_lp, gamma=0.32, rms_delta_cap=0.24, model_id_hint=repo):
                    bpb_lp = compute_agentic_bpb_batch(model, tok, held_out_bpb_240, device=device)
                bpb_conditions[f"shared_microloop_{n_lp}pass"] = {k: v for k, v in bpb_lp.items() if k != "per_trace_bpb"}

            # 3. Zero-Gradient Downward R1-7B -> Micro ker(X) Operator Projection + Random Subspace Control
            donor_diff = exec_diff_by_model["r1_qwen_7b_donor"]
            u_x_by_l: dict[int, torch.Tensor] = {}
            x_null_zy_by_l: dict[int, torch.Tensor] = {}
            steer_vecs_true: dict[int, torch.Tensor] = {}
            steer_vecs_rand: dict[int, torch.Tensor] = {}
            gen_ctrl = torch.Generator(device="cpu").manual_seed(777)

            for l_i in exec_layers:
                dl = states["diff"][l_i]
                ux_l = lowdin_orthonormalize_rows(np.stack([dl[[i for i in x_idx if battery[i]["axis"] == ax]].mean(0) for ax in sorted({battery[i]["axis"] for i in x_idx})]))
                u_x_by_l[l_i] = ux_l

                w_down_stiefel = fit_stiefel_bridge(donor_diff[train_zy_idx], dl[train_zy_idx])
                # Transport donor Z_verify + Y_zero_chatter + Y_code_rigor downward into recipient layer l_i
                donor_target_rows = []
                for target_ax in ("Z_invariant_boundary_falsification", "Z_counterexample_construction", "Y_zero_chatter_tool_precision", "Y_anti_sycophancy_premise_rejection"):
                    ax_rows = [i for i, b in enumerate(battery) if b["axis"] == target_ax]
                    donor_target_rows.append(donor_diff[ax_rows].mean(axis=0))
                donor_t = torch.from_numpy(np.stack(donor_target_rows, axis=0)).to(torch.float32)
                transported = donor_t @ w_down_stiefel.T  # [4, d_recip]
                clean_zy = project_into_nullspace(transported, ux_l, orthonormalize=True)  # [4, d_recip]
                x_null_zy_by_l[l_i] = clean_zy
                steer_vecs_true[l_i] = F.normalize(clean_zy.mean(dim=0), dim=-1)
                steer_vecs_rand[l_i] = F.normalize(torch.randn(adapter.spec.hidden_size, generator=gen_ctrl), dim=-1)

            with apply_residual_steering_vectors(model, steer_vecs_true, alpha=0.14, rms_cap=0.20, model_id_hint=repo):
                bpb_zgrad = compute_agentic_bpb_batch(model, tok, held_out_bpb_240, device=device)
                zy_acc_zgrad = score_4way_choice_probes(model, tok, zy_probes_80, device)
                x_acc_zgrad = score_4way_choice_probes(model, tok, x_probes_80, device)
            bpb_conditions["zero_grad_downward_r1_7b_compile"] = {k: v for k, v in bpb_zgrad.items() if k != "per_trace_bpb"}

            with apply_residual_steering_vectors(model, steer_vecs_rand, alpha=0.14, rms_cap=0.20, model_id_hint=repo):
                bpb_rand = compute_agentic_bpb_batch(model, tok, held_out_bpb_240, device=device)
            bpb_conditions["matched_random_subspace_control"] = {k: v for k, v in bpb_rand.items() if k != "per_trace_bpb"}

            # 4. Matched 90-step Disjoint-Domain Fast LoRA: ECCS-Subspace-Guided (+ 3-Loop) vs Vanilla Random-Init
            # Run on representative sub-2B checkpoints covering Dense Sub-1B (135M, 0.5B) and Liquid (LFM2.5-350M, LFM3-1.7B)
            if mkey in ("smollm2_135m", "lfm25_350m", "qwen25_0_5b", "lfm3_1_7b"):
                print(f"[Exp56] {mkey}: Training matched 90-step Vanilla vs ECCS-Subspace LoRA on disjoint SWE domains...", flush=True)
                peft_eccs = train_fast_lora_comparison(
                    model, tok, adapter, train_bpb_160, u_x_by_l, x_null_zy_by_l,
                    mode="eccs_subspace_x_orth", steps=90, lr=2.4e-4, rank=16, seed=42,
                )
                bpb_eccs_lora = compute_agentic_bpb_batch(peft_eccs, tok, held_out_bpb_240, device=device)
                bpb_conditions["eccs_subspace_lora_1pass"] = {k: v for k, v in bpb_eccs_lora.items() if k != "per_trace_bpb"}

                with apply_shared_weight_microloop(peft_eccs, n_loops=3, gamma=0.30, rms_delta_cap=0.22, model_id_hint=repo):
                    bpb_eccs_3lp = compute_agentic_bpb_batch(peft_eccs, tok, held_out_bpb_240, device=device)
                    zy_acc_post_eccs = score_4way_choice_probes(peft_eccs, tok, zy_probes_80, device)
                    x_acc_post_eccs = score_4way_choice_probes(peft_eccs, tok, x_probes_80, device)
                bpb_conditions["eccs_subspace_lora_plus_3loop"] = {k: v for k, v in bpb_eccs_3lp.items() if k != "per_trace_bpb"}

                base_unwrapped = peft_eccs.unload()
                del peft_eccs
                gc.collect()
                torch.cuda.empty_cache()

                peft_van = train_fast_lora_comparison(
                    base_unwrapped, tok, adapter, train_bpb_160, u_x_by_l, x_null_zy_by_l,
                    mode="vanilla_random", steps=90, lr=2.4e-4, rank=16, seed=42,
                )
                bpb_van = compute_agentic_bpb_batch(peft_van, tok, held_out_bpb_240, device=device)
                x_acc_vanilla_lora = score_4way_choice_probes(peft_van, tok, x_probes_80, device)
                bpb_conditions["vanilla_random_init_lora"] = {k: v for k, v in bpb_van.items() if k != "per_trace_bpb"}
                model = peft_van.unload()
                del peft_van
            else:
                zy_acc_post_eccs = zy_acc_zgrad
                x_acc_post_eccs = x_acc_zgrad

        model_summaries[mkey] = {
            "repo": repo,
            "params_m": m_entry["params_m"],
            "architecture_family": adapter.spec.architecture_family,
            "hidden_size": adapter.spec.hidden_size,
            "num_layers": adapter.spec.num_layers,
            "ffn_down_module": adapter.spec.ffn_down_attr_path,
            "operator_layer_counts": {
                k: adapter.spec.layer_operator_kinds.count(k)
                for k in ("short_conv", "sliding_attention", "full_attention")
                if adapter.spec.layer_operator_kinds.count(k) > 0
            },
            "executive_orthogonality_x_vs_zy": orth_metrics,
            "scaling_law_probes_160": {
                "x_world_trivia_acc_80_stock": x_acc_stock,
                "zy_procedural_verify_acc_80_stock": zy_acc_stock,
                "zy_procedural_verify_acc_80_post_eccs": zy_acc_post_eccs,
                "x_world_trivia_acc_80_post_eccs": x_acc_post_eccs,
                "x_world_trivia_acc_80_vanilla_lora": x_acc_vanilla_lora,
            },
            "agentic_bpb_held_out_240": bpb_conditions,
            "elapsed_s": round(time.time() - t_m, 2),
        }
        print(
            f"[Exp56] {mkey} DONE in {model_summaries[mkey]['elapsed_s']}s | "
            f"BPB: { {k: v['corpus_agentic_bpb'] for k, v in bpb_conditions.items()} }",
            flush=True,
        )

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step 2: All-Pairs Rotation-Free Relational RSA (0 fitted params) & Held-Out-Axis Transfer
    loaded_keys = [m["key"] for m in LADDER_MODELS_8 if m["key"] in exec_diff_by_model]
    rsa_matrix_zy: dict[str, dict[str, Any]] = {}
    held_out_transfer_to_donor: dict[str, Any] = {}

    for ka in loaded_keys:
        rsa_matrix_zy[ka] = {}
        for kb in loaded_keys:
            if ka == kb:
                rsa_matrix_zy[ka][kb] = {"pearson_r": 1.0, "mantel_p_value": 0.0, "fitted_parameters": 0}
            else:
                rsa_matrix_zy[ka][kb] = relational_rsa_zero_param(
                    exec_diff_by_model[ka][zy_idx],
                    exec_diff_by_model[kb][zy_idx],
                    n_perm=3000,
                    seed=42,
                )

        if ka != "r1_qwen_7b_donor" and "r1_qwen_7b_donor" in exec_diff_by_model:
            held_out_transfer_to_donor[ka] = {
                "all_axes_48train_24heldout": held_out_axis_stiefel_transfer(
                    exec_diff_by_model["r1_qwen_7b_donor"],
                    exec_diff_by_model[ka],
                    train_indices=train_pair_idx,
                    test_indices=held_out_pair_idx,
                    seed=42,
                ),
                "zy_axes_36train_12heldout": held_out_axis_stiefel_transfer(
                    exec_diff_by_model["r1_qwen_7b_donor"],
                    exec_diff_by_model[ka],
                    train_indices=train_zy_idx,
                    test_indices=held_out_zy_idx,
                    seed=42,
                ),
            }

    payload = {
        "experiment": "56_sub2b_lfm_cross_backbone_and_agentic_bpb",
        "version": "6.0.0",
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
        },
        "sample_sizes": {
            "n_contrast_prompts": len(battery) * 2,
            "n_contrast_pairs": len(battery),
            "n_train_axes": 8,
            "n_held_out_unseen_axes": 4,
            "n_x_world_trivia_probes": len(x_probes_80),
            "n_zy_procedural_probes": len(zy_probes_80),
            "n_held_out_agentic_bpb_traces": len(held_out_bpb_240),
            "n_disjoint_train_bpb_traces": len(train_bpb_160),
        },
        "models": model_summaries,
        "zero_param_relational_rsa_zy_matrix": rsa_matrix_zy,
        "held_out_unseen_axis_transfer_from_r1_7b": held_out_transfer_to_donor,
        "layer_operator_anatomy": all_layer_diffs_lfm,
        "total_elapsed_s": round(time.time() - t_start, 2),
    }

    res_dir = output_dir / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_file = res_dir / "eccs_micro56_lfm_cross_backbone_and_agentic_bpb.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Exp56] Saved ledger -> {out_file} ({out_file.stat().st_size} bytes)", flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=ROOT)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    res = run_expedition_56(output_dir=args.output_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
